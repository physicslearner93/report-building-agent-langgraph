from typing import TypedDict, Annotated, List, Dict, Any, Optional, Literal

from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import create_react_agent, tools_condition, ToolNode
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage
import re
import operator
from datetime import datetime
from schemas import (
    UserIntent, SessionState,
    AnswerResponse, SummarizationResponse, CalculationResponse, UpdateMemoryResponse
)
from prompts import (
    get_intent_classification_prompt, get_chat_prompt_template, MEMORY_SUMMARY_PROMPT, STRUCTURED_RESPONSE_PROMPT
)


class AgentState(TypedDict):
    """
    The agent state object
    """
    # Current conversation
    user_input: Optional[str]
    messages: Annotated[List[BaseMessage], add_messages]

    # Intent and routing
    intent: Optional[UserIntent]
    next_step: str

    # Memory and context
    conversation_summary: str
    active_documents: Optional[List[str]]

    # Current task state
    current_response: Optional[Dict[str, Any]]
    tools_used: List[str]

    # Session management
    session_id: Optional[str]
    user_id: Optional[str]

    # Names of the graph nodes that have run. The operator.add reducer appends each node's
    # list to the existing one instead of overwriting it, and the checkpointer keeps it
    # across turns of the same session (thread).
    actions_taken: Annotated[List[str], operator.add]


# Intent type -> graph node that handles it
INTENT_TO_NODE = {
    "qa": "qa_agent",
    "summarization": "summarization_agent",
    "calculation": "calculation_agent",
}


def invoke_react_agent(response_schema: type[BaseModel], messages: List[BaseMessage], llm, tools) -> (
Dict[str, Any], List[str]):
    llm_with_tools = llm.bind_tools(
        tools
    )

    agent = create_react_agent(
        model=llm_with_tools,  # Use the bound model
        tools=tools,
    )

    result = agent.invoke({"messages": messages})
    # Only this turn's messages: the result also echoes the input messages, which include the whole
    # conversation history (and tool results from earlier turns).
    new_messages = result.get("messages", [])[len(messages):]
    tools_used = [t.name for t in new_messages if isinstance(t, ToolMessage)]

    # Structured output for THIS turn. create_react_agent's built-in response_format step reads the whole
    # history, and in testing it sometimes filled the schema from an earlier question. Here the schema is
    # filled from the current user message plus this turn's tool calls, tool results and final answer only.
    # Earlier turns are supplied as labelled background text so answers that reuse earlier results
    # (e.g. "the average we calculated earlier") can be filled with the real numbers.
    earlier = _format_history([m for m in messages[:-1] if not isinstance(m, SystemMessage)], max_messages=20)
    instructions = f"{STRUCTURED_RESPONSE_PROMPT}\n\nEarlier conversation (background only, do not describe it):\n{earlier}"
    current_turn = [SystemMessage(content=instructions), messages[-1], *new_messages]
    structured = llm.with_structured_output(response_schema).invoke(current_turn)

    # Measured, not estimated: the length of the document text read in this turn
    if isinstance(structured, BaseModel) and "original_length" in type(structured).model_fields:
        read_lengths = [len(str(m.content)) for m in new_messages
                        if isinstance(m, ToolMessage) and m.name == "document_reader"]
        if read_lengths:
            structured = structured.model_copy(update={"original_length": sum(read_lengths)})
    result["structured_response"] = structured

    return result, tools_used


def _without_system_messages(messages: List[BaseMessage]) -> List[BaseMessage]:
    """Drop system prompts so they are not accumulated in the stored conversation history."""
    return [m for m in messages if not isinstance(m, SystemMessage)]


def _structured(result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the agent's validated structured response (AnswerResponse etc.) as a JSON-ready dict."""
    structured = result.get("structured_response")
    if structured is None:
        return None
    if isinstance(structured, BaseModel):
        # The timestamp records when the response was generated, so it is set here rather than
        # trusted from the model (which otherwise invents dates such as the document's date).
        if "timestamp" in type(structured).model_fields:
            structured = structured.model_copy(update={"timestamp": datetime.now()})
        return structured.model_dump(mode="json")
    return structured


def _format_history(messages: List[BaseMessage], max_messages: int = 10) -> str:
    """Render the most recent human/AI messages as plain text for the intent prompt."""
    lines = []
    # Filter first, then keep the most recent ones, so tool traffic cannot push user requests out of view
    conversational = [m for m in messages if isinstance(m, HumanMessage) or (isinstance(m, AIMessage) and m.content)]
    for message in conversational[-max_messages:]:
        if isinstance(message, HumanMessage):
            role = "User"
        elif isinstance(message, AIMessage) and message.content:
            role = "Assistant"
        else:
            continue  # skip tool calls, tool results and system prompts
        content = message.content if isinstance(message.content, str) else str(message.content)
        lines.append(f"{role}: {content}")
    return "\n".join(lines) if lines else "No previous conversation."


def classify_intent(state: AgentState, config: RunnableConfig) -> AgentState:
    """
    Classify user intent and update next_step. Also records that this
    function executed by appending "classify_intent" to actions_taken.
    """

    llm = config.get("configurable").get("llm")
    history = state.get("messages", [])

    # Configure the llm chat model for structured output
    structured_llm = llm.with_structured_output(UserIntent)

    # Create a formatted prompt with conversation history and user input
    prompt = get_intent_classification_prompt().format(
        user_input=state["user_input"],
        conversation_history=_format_history(history),
    )
    intent: UserIntent = structured_llm.invoke(prompt)

    # Route to the matching agent; unknown or unexpected intents fall back to the Q&A agent
    next_step = INTENT_TO_NODE.get(intent.intent_type, "qa_agent")

    return {
        "actions_taken": ["classify_intent"],
        "intent": intent,
        "next_step": next_step,
    }


def _run_task_agent(state: AgentState, config: RunnableConfig, intent_type: str,
                    response_schema: type[BaseModel], node_name: str) -> AgentState:
    """Shared body of the three task agents (same pattern as the provided qa_agent)."""
    llm = config.get("configurable").get("llm")
    tools = config.get("configurable").get("tools")

    prompt_template = get_chat_prompt_template(intent_type)

    messages = prompt_template.invoke({
        "input": state["user_input"],
        "chat_history": state.get("messages", []),
    }).to_messages()

    result, tools_used = invoke_react_agent(response_schema, messages, llm, tools)

    return {
        # The system prompt is rebuilt for each turn, so it is not stored in the conversation history
        "messages": _without_system_messages(result.get("messages", [])),
        "actions_taken": [node_name],
        "current_response": _structured(result),
        "tools_used": tools_used,
        "next_step": "update_memory",
    }


def qa_agent(state: AgentState, config: RunnableConfig) -> AgentState:
    """
    Handle Q&A tasks and record the action.
    """
    llm = config.get("configurable").get("llm")
    tools = config.get("configurable").get("tools")

    prompt_template = get_chat_prompt_template("qa")

    messages = prompt_template.invoke({
        "input": state["user_input"],
        "chat_history": state.get("messages", []),
    }).to_messages()

    result, tools_used = invoke_react_agent(AnswerResponse, messages, llm, tools)

    return {
        "messages": _without_system_messages(result.get("messages", [])),
        "actions_taken": ["qa_agent"],
        "current_response": _structured(result),
        "tools_used": tools_used,
        "next_step": "update_memory",
    }


def summarization_agent(state: AgentState, config: RunnableConfig) -> AgentState:
    """
    Handle summarization tasks and record the action.
    """
    return _run_task_agent(state, config, "summarization", SummarizationResponse, "summarization_agent")


def calculation_agent(state: AgentState, config: RunnableConfig) -> AgentState:
    """
    Handle calculation tasks and record the action.
    """
    return _run_task_agent(state, config, "calculation", CalculationResponse, "calculation_agent")


def update_memory(state: AgentState, config: RunnableConfig) -> AgentState:
    """
    Update conversation memory and record the action.
    """

    # Retrieve the LLM from config
    llm = config.get("configurable").get("llm")

    prompt_with_history = ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(MEMORY_SUMMARY_PROMPT),
        MessagesPlaceholder("chat_history"),
        # Name the latest request explicitly so document_ids describe this turn, not the whole session
        SystemMessagePromptTemplate.from_template(
            "The user's most recent message was: {latest_input}\n"
            "Set document_ids to only the documents that this message and its answer used."
        ),
    ]).invoke({
        "chat_history": state.get("messages", []),
        "latest_input": state.get("user_input") or "",
    })

    structured_llm = llm.with_structured_output(UpdateMemoryResponse)

    response: UpdateMemoryResponse = structured_llm.invoke(prompt_with_history)
    return {
        "conversation_summary": response.summary,
        "active_documents": response.document_ids,
        "actions_taken": ["update_memory"],
        "next_step": "end",
    }


def should_continue(state: AgentState) -> str:
    """Router function"""
    return state.get("next_step", "end")


def create_workflow(llm, tools):
    """
    Creates the LangGraph agents.
    Compiles the workflow with an InMemorySaver checkpointer to persist state.
    """
    workflow = StateGraph(AgentState)

    # Add all the nodes to the workflow
    workflow.add_node("classify_intent", classify_intent)
    workflow.add_node("qa_agent", qa_agent)
    workflow.add_node("summarization_agent", summarization_agent)
    workflow.add_node("calculation_agent", calculation_agent)
    workflow.add_node("update_memory", update_memory)

    workflow.set_entry_point("classify_intent")
    workflow.add_conditional_edges(
        "classify_intent",
        should_continue,
        {
            "qa_agent": "qa_agent",
            "summarization_agent": "summarization_agent",
            "calculation_agent": "calculation_agent",
            "end": END
        }
    )

    # Every task agent hands off to update_memory
    workflow.add_edge("qa_agent", "update_memory")
    workflow.add_edge("summarization_agent", "update_memory")
    workflow.add_edge("calculation_agent", "update_memory")

    workflow.add_edge("update_memory", END)

    # Compile with a checkpointer so state persists across invocations of the same thread_id
    return workflow.compile(checkpointer=InMemorySaver())
