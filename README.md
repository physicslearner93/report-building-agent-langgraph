# Document Assistant for Invoices and Contracts (LangGraph)

Can a LangGraph multi-agent assistant answer questions about invoices, contracts and claims, do the arithmetic with a calculator tool, and remember the conversation after a restart?

## Key findings

- In an 8-turn demo the assistant sent each question to a Q&A, summarization or calculation agent and returned a validated structured response on every turn.
- Every new calculation went through the calculator tool: the INV-001 total ($22,000), the sum of three invoice totals ($305,800) and their average ($101,933.33).
- After a restart, a new assistant reloaded the saved session and answered "What was the average invoice total we calculated earlier?" with $101,933.33.
- Fixing the provided search tool made "documents with amounts over $50,000" return all 3 matches (INV-003 $214,500, CON-001 $180,000, INV-002 $69,300). The first demo run returned 1 of 3.
- Limits: the data is 5 sample documents. INV-001 has no total in its metadata, so amount searches skip it. On recall questions the agent may answer from history without calling the calculator again. The full history is kept with no trimming.

## What I did

- Built the graph: an intent classifier, three task agents (ReAct with four tools) and a memory update node, with a checkpointer per session thread.
- Defined Pydantic schemas with range limits on confidence and a fixed list of intents. Fixed provided schema bugs, such as `default_factory=lambda: list`.
- Ran the structured-output step on the current turn only. The first version sometimes filled the schema from an earlier question.
- Set timestamps and document length in code, because the model invented dates.
- Built a calculator that accepts only digits and arithmetic operators (200 characters at most, no `**` or `//`) and logs every call.
- Saved each turn to a session file, so a new process can resume the conversation.
- Wrote 17 offline tests that make no API calls. All 17 succeed.

## Tools

Python 3.13, LangGraph 0.5.2, LangChain 0.3.26, OpenAI-compatible LLM API, Pydantic, pytest.

## Files

| File | What it is |
|---|---|
| `doc_assistant_project/src/agent.py` | LangGraph workflow and nodes |
| `doc_assistant_project/src/assistant.py` | Sessions, saving and resuming |
| `doc_assistant_project/src/tools.py` | Calculator, search, reader and statistics tools |
| `doc_assistant_project/src/retrieval.py` | Document store and search |
| `doc_assistant_project/src/schemas.py` | Pydantic schemas |
| `doc_assistant_project/src/prompts.py` | Intent and agent prompts |
| `doc_assistant_project/main.py` | Interactive assistant |
| `doc_assistant_project/demo.py` | Scripted 8-turn demo with a restart |
| `doc_assistant_project/tests/test_offline.py` | Offline tests |
| `doc_assistant_project/docs/example_conversation.md` | Full demo transcript with metadata |
| `doc_assistant_project/docs/demo_run_output.txt` | Console output of the demo |
| `doc_assistant_project/docs/test_output.txt`, `docs/tested_versions.txt` | Test result and package versions |
| `doc_assistant_project/docs/langgraph_agent_architecture.png` | Architecture diagram |
| `doc_assistant_project/docs/PROJECT_INSTRUCTIONS.md` | Original project brief |
| `doc_assistant_project/logs/`, `sessions/` | Tool-call log and saved session from the demo |
| `doc_assistant_project/README.md` | Implementation notes |
| `doc_assistant_project/.env.example`, `requirements.txt` | Environment template (placeholder only) and dependencies |
| `NOTICE.md` | Terms of use |
