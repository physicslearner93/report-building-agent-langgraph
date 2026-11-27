"""Offline checks (no API calls): schemas, calculator tool, prompt selection, graph structure.

Run from the project root:  python -m pytest tests -q   (or: python tests/test_offline.py)
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
from pydantic import ValidationError

from schemas import AnswerResponse, UserIntent
from tools import ToolLogger, create_calculator_tool
from prompts import (
    get_chat_prompt_template, QA_SYSTEM_PROMPT, SUMMARIZATION_SYSTEM_PROMPT, CALCULATION_SYSTEM_PROMPT,
    get_intent_classification_prompt,
)
from agent import create_workflow, AgentState, should_continue


def _calculator():
    logger = ToolLogger(logs_dir=tempfile.mkdtemp())
    return create_calculator_tool(logger), logger


def test_answer_response_fields_and_bounds():
    r = AnswerResponse(question="q", answer="a", sources=["INV-001"], confidence=0.9)
    assert r.timestamp is not None and r.sources == ["INV-001"]
    for bad in (-0.1, 1.5):
        with pytest.raises(ValidationError):
            AnswerResponse(question="q", answer="a", sources=[], confidence=bad)


def test_user_intent_restricts_types():
    assert UserIntent(intent_type="calculation", confidence=1.0, reasoning="sum").intent_type == "calculation"
    with pytest.raises(ValidationError):
        UserIntent(intent_type="chitchat", confidence=0.5, reasoning="x")
    with pytest.raises(ValidationError):
        UserIntent(intent_type="qa", confidence=2, reasoning="x")


def test_calculator_returns_strings_and_logs():
    calc, logger = _calculator()
    assert calc.name == "calculator"
    assert calc.invoke({"expression": "2 + 3"}) == "5"
    assert calc.invoke({"expression": "69300 + 214500"}) == "283800"
    assert calc.invoke({"expression": "10 / 4"}) == "2.5"
    assert calc.invoke({"expression": "(180000 / 12) * 3"}) == "45000"
    assert calc.invoke({"expression": "(22000 + 69300 + 214500) / 3"}) == "101933.3333333333"
    assert calc.invoke({"expression": "1 / 100000000000"}) == "1e-11"
    assert logger.get_logs()[-1]["tool_name"] == "calculator"
    assert os.path.exists(logger.log_file)


@pytest.mark.parametrize("expr", ["__import__('os')", "2**999999", "abc", "", "1/0", "2 +", "open('x')"])
def test_calculator_rejects_unsafe_or_bad_input(expr):
    calc, logger = _calculator()
    out = calc.invoke({"expression": expr})
    assert out.startswith("Error:")
    assert "error" in logger.get_logs()[-1]["output"]


def test_document_search_applies_amount_filter_with_keyword_search():
    from retrieval import SimulatedRetriever
    from tools import create_document_search_tool
    search = create_document_search_tool(SimulatedRetriever(), ToolLogger(logs_dir=tempfile.mkdtemp()))
    out = search.invoke({"query": "documents over $50,000", "search_type": "keyword",
                         "comparison": "over", "amount": 50000})
    for doc_id in ("INV-002", "INV-003", "CON-001"):
        assert doc_id in out
    assert "INV-001" not in out and "CLM-001" not in out


def _search_tool():
    from retrieval import SimulatedRetriever
    from tools import create_document_search_tool
    return create_document_search_tool(SimulatedRetriever(), ToolLogger(logs_dir=tempfile.mkdtemp()))


def test_document_search_other_filter_combinations():
    search = _search_tool()
    # "all" with an amount filter applies the filter
    out = search.invoke({"query": "anything", "search_type": "all", "comparison": "over", "amount": 100000})
    assert "INV-003" in out and "CON-001" in out and "INV-002" not in out
    # plain keyword query with the amount and type written in the text
    out = search.invoke({"query": "invoices over $50,000"})
    assert "INV-002" in out and "INV-003" in out and "CON-001" not in out
    # amount search narrowed by doc_type
    out = search.invoke({"query": "x", "search_type": "amount", "doc_type": "contract",
                         "comparison": "over", "amount": 50000})
    assert "CON-001" in out and "INV-003" not in out
    # "all" with no filters returns every document
    out = search.invoke({"query": "", "search_type": "all"})
    for doc_id in ("INV-001", "INV-002", "INV-003", "CON-001", "CLM-001"):
        assert doc_id in out


def test_saved_session_reloads():
    from datetime import datetime
    from langchain_core.messages import HumanMessage, AIMessage
    from assistant import _to_jsonable
    from schemas import SessionState
    turn = {"messages": [HumanMessage(content="hi"), AIMessage(content="hello")],
            "intent": UserIntent(intent_type="qa", confidence=0.9, reasoning="r"),
            "conversation_summary": "s", "actions_taken": ["classify_intent"], "when": datetime.now()}
    import json
    s = SessionState(session_id="x", user_id="u", conversation_history=[_to_jsonable(turn)])
    reloaded = SessionState(**json.loads(json.dumps(s.model_dump(mode="json"))))
    msgs = reloaded.conversation_history[0]["messages"]
    assert [m["type"] for m in msgs] == ["human", "ai"]


def test_chat_prompt_selection():
    for intent, prompt in (("qa", QA_SYSTEM_PROMPT), ("summarization", SUMMARIZATION_SYSTEM_PROMPT),
                           ("calculation", CALCULATION_SYSTEM_PROMPT), ("unknown", QA_SYSTEM_PROMPT)):
        msgs = get_chat_prompt_template(intent).invoke({"input": "hi", "chat_history": []}).to_messages()
        assert msgs[0].content == prompt
        assert msgs[-1].content == "hi"
    assert "calculator tool" in CALCULATION_SYSTEM_PROMPT and "document_reader" in CALCULATION_SYSTEM_PROMPT


def test_intent_prompt_has_examples_and_confidence_guidance():
    text = get_intent_classification_prompt().format(user_input="x", conversation_history="none")
    assert "Examples" in text and "Confidence scoring" in text


def test_workflow_structure():
    graph = create_workflow(llm=None, tools=[])
    assert graph.checkpointer is not None
    g = graph.get_graph()
    nodes = set(g.nodes)
    assert {"classify_intent", "qa_agent", "summarization_agent", "calculation_agent", "update_memory"} <= nodes
    edges = {(e.source, e.target) for e in g.edges}
    for agent in ("qa_agent", "summarization_agent", "calculation_agent"):
        assert ("classify_intent", agent) in edges
        assert (agent, "update_memory") in edges
    assert ("update_memory", "__end__") in edges
    assert should_continue({"next_step": "calculation_agent"}) == "calculation_agent"


def test_actions_taken_uses_add_reducer():
    import operator
    from typing import get_type_hints
    hint = get_type_hints(AgentState, include_extras=True)["actions_taken"]
    assert operator.add in hint.__metadata__


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
