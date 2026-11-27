import os
import json
from typing import Dict, Any, List, Optional
from datetime import datetime
import uuid

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from schemas import SessionState
from retrieval import SimulatedRetriever
from tools import get_all_tools, ToolLogger
from agent import create_workflow, AgentState
from prompts import MEMORY_SUMMARY_PROMPT


def _to_jsonable(obj: Any) -> Any:
    """Recursively convert messages, pydantic models and datetimes into JSON-compatible data."""
    if isinstance(obj, BaseModel):  # includes LangChain messages
        return obj.model_dump(mode="json")
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, datetime):
        return obj.isoformat()
    return obj


class DocumentAssistant:
    """
    The assistant creates and loads sessions and
    stores state/session data within a file.
    """

    def __init__(
            self,
            openai_api_key: str,
            model_name: str = "gpt-4o",
            temperature: float = 0.1,
            session_storage_path: str = "./sessions"
    ):
        # Initialize LLM
        self.llm = ChatOpenAI(
            api_key=openai_api_key,
            model=model_name,
            temperature=temperature,
            base_url="https://openai.vocareum.com/v1"
        )

        # Initialize components
        self.retriever = SimulatedRetriever()
        self.tool_logger = ToolLogger(logs_dir="./logs")
        self.tools = get_all_tools(self.retriever, self.tool_logger)

        # Create workflow (compiled with checkpointer inside create_workflow)
        self.workflow = create_workflow(self.llm, self.tools)

        # Session management
        self.session_storage_path = session_storage_path
        os.makedirs(session_storage_path, exist_ok=True)

        # Current session
        self.current_session: Optional[SessionState] = None

    def start_session(self, user_id: str, session_id: Optional[str] = None) -> str:
        """Start a new session or resume an existing one."""
        if session_id and self._session_exists(session_id):
            # Load existing session
            self.current_session = self._load_session(session_id)
            print(f"Resumed session {session_id}")
        else:
            # Create new session
            session_id = session_id or str(uuid.uuid4())
            self.current_session = SessionState(
                session_id=session_id,
                user_id=user_id,
                conversation_history=[],
                document_context=[]
            )
            print(f"Started new session {session_id}")
        self._use_session_log(session_id)
        return session_id

    def _use_session_log(self, session_id: str) -> None:
        """Point the shared ToolLogger at logs/session_<id>.json so each session has its own tool-call history."""
        log_file = os.path.join(self.tool_logger.logs_dir, f"session_{session_id}.json")
        self.tool_logger.session_id = session_id
        self.tool_logger.log_file = log_file
        self.tool_logger.logs = []
        if os.path.exists(log_file):  # resuming: keep the earlier tool calls
            try:
                with open(log_file, 'r') as f:
                    self.tool_logger.logs = json.load(f)
            except (OSError, json.JSONDecodeError):
                self.tool_logger.logs = []

    def _session_exists(self, session_id: str) -> bool:
        filepath = os.path.join(self.session_storage_path, f"{session_id}.json")
        return os.path.exists(filepath)

    def _load_session(self, session_id: str) -> SessionState:
        filepath = os.path.join(self.session_storage_path, f"{session_id}.json")
        with open(filepath, 'r') as f:
            data = json.load(f)
        return SessionState(**data)

    def _save_session(self) -> None:
        if self.current_session:
            filepath = os.path.join(
                self.session_storage_path,
                f"{self.current_session.session_id}.json"
            )
            session_dict = self.current_session.dict()

            def serialize_datetime(obj):
                if isinstance(obj, datetime):
                    return obj.isoformat()
                return obj

            with open(filepath, 'w') as f:
                json.dump(session_dict, f, indent=2, default=serialize_datetime)

    def _get_conversation_summary(self, config) -> str:
        if not self.current_session or not self.current_session.conversation_history:
            return "No previous conversation."

        current_state = self.workflow.get_state(config).values

        summary = current_state.get("conversation_summary")
        if not summary:
            # Resumed session in a new process: the in-memory checkpointer is empty, so use the saved summary
            summary = self.current_session.conversation_history[-1].get("conversation_summary") or ""
        return summary

    def _restore_messages(self, config) -> List[BaseMessage]:
        """
        When a saved session is resumed in a new process, the InMemorySaver has no state for this thread.
        Rebuild the user/assistant text messages from the last saved turn so follow-up questions keep context.
        (Tool calls and tool results are not restored, so facts that appeared only in tool output must be looked up
        again; the restored assistant answers usually contain them.)
        """
        if not self.current_session or not self.current_session.conversation_history:
            return []
        if self.workflow.get_state(config).values.get("messages"):
            return []  # the checkpointer already holds this thread's history
        restored: List[BaseMessage] = []
        for m in self.current_session.conversation_history[-1].get("messages", []):
            if not isinstance(m, dict) or not m.get("content") or m.get("tool_calls"):
                continue
            if m.get("type") == "human":
                restored.append(HumanMessage(content=m["content"]))
            elif m.get("type") == "ai":
                restored.append(AIMessage(content=m["content"]))
        return restored

    def _get_conversation_history(self, config) -> List[BaseMessage]:
        if not self.current_session or not self.current_session.conversation_history:
            return []

        current_state = self.workflow.get_state(config).values

        history = current_state.get("messages", [])
        return history


    def process_message(self, user_input: str) -> Dict[str, Any]:
        """Process a user message using the LangGraph workflow."""

        if not self.current_session:
            raise ValueError("No active session. Call start_session() first.")

        # thread_id ties every turn of this session to the same checkpointer thread, so the
        # graph state (messages, summary, actions_taken) carries over between turns.
        # The LLM and tools are passed through the config so every node can reach them.
        config = {
            "configurable": {
                "thread_id": self.current_session.session_id,
                "llm": self.llm,
                "tools": self.tools,
            }
        }
        initial_state: AgentState = {
            "messages": self._restore_messages(config),
            "user_input": user_input,
            "intent": None,
            "next_step": "classify_intent",
            "conversation_history": self.current_session.conversation_history,
            "conversation_summary": self._get_conversation_summary(config),
            "active_documents": self.current_session.document_context,
            "current_response": None,
            "tools_used": [],
            "session_id": self.current_session.session_id,
            "user_id": self.current_session.user_id,
            # Initialise actions_taken list for this turn
            "actions_taken": []
        }
        try:
            # Invoke the workflow with a thread_id equal to the session_id
            final_state = self.workflow.invoke(initial_state, config=config)
            # Update session with new state
            if final_state.get("messages"):

                # Stored as plain JSON data (messages and pydantic objects converted) so the file can be reloaded
                self.current_session.conversation_history.append(_to_jsonable(final_state))
                self.current_session.last_updated = datetime.now()
                if final_state.get("active_documents"):
                    self.current_session.document_context = list(set(
                        self.current_session.document_context +
                        final_state["active_documents"]
                    ))
                self._save_session()
            return {
                "success": True,
                "response": final_state.get("messages")[-1].content if final_state.get("messages") else None,
                "intent": final_state.get("intent").dict() if final_state.get("intent") else None,
                "tools_used": final_state.get("tools_used", []),
                "sources": final_state.get("active_documents", []),
                "actions_taken": final_state.get("actions_taken", []),
                "summary": final_state.get("conversation_summary", [])
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "response": None
            }