# DocDacity Document Assistant: Implementation Notes

A LangGraph multi-agent assistant that answers questions about, summarizes, and calculates with a small set of
financial and healthcare documents (three invoices, a service contract, an insurance claim). The original project
instructions are kept in [`docs/PROJECT_INSTRUCTIONS.md`](docs/PROJECT_INSTRUCTIONS.md).

## How to run

```bash
cp .env.example .env              # set OPENAI_API_KEY (Vocareum key)
pip install -r requirements.txt   # only needed outside the Udacity workspace
python main.py                    # interactive assistant (/help, /docs, /quit)
python demo.py                    # scripted 8-turn session incl. a restart; writes docs/example_conversation.md
python -m pytest tests -q         # offline checks, no API calls (pip install pytest if needed)
```

Tested in the Udacity workspace with the versions in [`docs/tested_versions.txt`](docs/tested_versions.txt)
(Python 3.13, langchain 0.3.26, langgraph 0.5.2, langchain-openai 0.3.28, pydantic 2.11.7). The provided
`requirements.txt` was left unchanged; it asks for newer LangGraph releases than the workspace has. To reproduce
the tested setup exactly outside the workspace:
`pip install langchain==0.3.26 langchain-core==0.3.68 langchain-openai==0.3.28 langgraph==0.5.2 pydantic==2.11.7 python-dotenv print-color`.

## Evidence included

| File | What it shows |
|---|---|
| `docs/example_conversation.md` | The full demo session: 7 turns, a restart, and 1 turn in the resumed session. For every turn: answer, structured response, intent with confidence and reasoning, tools used, active documents, actions taken, conversation summary |
| `docs/demo_run_output.txt` | Console output of that run |
| `logs/session_<id>.json` | Automatically written log of every tool call in that session (tool name, input, output, timestamp) |
| `sessions/<id>.json` | Automatically written session file with the final state of each turn (reloaded by turn 8) |
| `docs/test_output.txt` | Result of the offline test suite (17 passed) |

## Architecture

```
classify_intent --(qa)-----------> qa_agent ------------\
                --(summarization)-> summarization_agent --> update_memory --> END
                --(calculation)---> calculation_agent ---/
```

* **classify_intent** asks the LLM for a `UserIntent` (structured output) and sets `next_step` to the agent node
  for that intent. `unknown` (or anything unexpected) falls back to `qa_agent`.
* **qa_agent / summarization_agent / calculation_agent** build a chat prompt from their own system prompt plus
  the conversation history and run a LangGraph ReAct agent (`create_react_agent`) with the four tools
  (`calculator`, `document_search`, `document_reader`, `document_statistics`). The turn's result is then turned
  into the agent's schema (`AnswerResponse`, `SummarizationResponse`, `CalculationResponse`).
* **update_memory** asks the LLM for an `UpdateMemoryResponse` (conversation summary + the document IDs the
  latest turn used) and stores them in `conversation_summary` and `active_documents`.

## Implementation decisions

* **Schemas (`src/schemas.py`).** `AnswerResponse` has `question`, `answer`, `sources` (list of document IDs),
  `confidence` and `timestamp`. `UserIntent` has `intent_type`, `confidence` and `reasoning`. Both confidences
  use `Field(ge=0.0, le=1.0)` and `intent_type` is `Literal["qa", "summarization", "calculation", "unknown"]`,
  so pydantic rejects out-of-range or unknown values (covered by tests). The provided schemas used
  `default_factory=lambda: list`, which returns the `list` type rather than an empty list; these are now
  `default_factory=list` / `dict`. `SessionState.conversation_history` was a bare `List[TypedDict]`, which
  pydantic cannot validate when a saved session is loaded; it is now `List[Dict[str, Any]]`.
* **Routing.** One `INTENT_TO_NODE` dictionary maps intents to nodes; the conditional edge after
  `classify_intent` uses `should_continue`, which reads `next_step`.
* **Shared agent body.** `summarization_agent` and `calculation_agent` follow the provided `qa_agent` pattern
  through one helper (`_run_task_agent`) that differs only in prompt, schema and node name. All task agents
  return the same state fields: `messages`, `actions_taken`, `current_response`, `tools_used` and `next_step`.
* **Structured response per turn.** The first version passed the schema to `create_react_agent` as
  `response_format`. That final structured step reads the whole history, and in testing it sometimes filled the
  schema from an *earlier* question (e.g. a summary record describing the previous turn). `invoke_react_agent`
  now runs the ReAct loop and then calls `llm.with_structured_output(schema)` on the current user message plus
  this turn's tool calls, tool results and final answer, with the earlier conversation given only as labelled
  background (so answers that reuse earlier results get the real numbers). In the final run every turn's
  structured response matches the answer shown to the user.
* **Timestamps** are set by the code when the response is generated; the model otherwise invented dates.
  Likewise, `SummarizationResponse.original_length` is measured from the document text read in that turn
  instead of being estimated by the model.
* **Clean history.** System prompts are rebuilt every turn and are not written back into `messages`.
* **Per-turn tool list.** `tools_used` counts only tool messages produced in the current turn (the ReAct result
  also echoes the input history).
* **`current_response`** holds the validated structured response as a JSON-ready dict.
* **Calculator (`src/tools.py`).** Uses `@tool`; accepts only digits, whitespace, `. + - * / %` and parentheses
  (regex allow-list), at most 200 characters, and rejects `**` and `//` (so `9**9**9`-style expressions cannot
  hang the process). Since no names can pass the allow-list, `eval` runs with empty builtins and cannot reach any
  Python object. Results are strings ("5", not 5; `305800 / 3` gives "101933.3333333333"). Every call, including
  failures, is logged through `ToolLogger`; errors are returned as text starting with `Error:` so the agent can
  recover.
* **Search tool fixes.** In the provided `document_search`, amount filters were ignored for `search_type`
  `"keyword"` and `"all"` (the first demo run returned 1 of the 3 documents over $50,000), the `"all"` result was
  overwritten by the final `else` branch, and `"amount"` searches ignored `doc_type`. Now explicit amount
  criteria are always applied, amounts written in the query text ("invoices over $50,000") are parsed, and a
  document type given in `doc_type` or named in an amount query narrows the results. Tests cover keyword + amount,
  all + amount, query-text amount + type, amount + `doc_type`, and plain `"all"`.
* **Session-specific tool logs.** `start_session` points the shared `ToolLogger` at `logs/session_<id>.json`, so
  each session has its own tool-call history (a resumed session keeps its earlier entries).
* **Prompts (`src/prompts.py`).** The intent prompt lists the four categories with labelled examples, says that
  any request that may need arithmetic (including an invoice "total", since INV-001 lists only subtotal and tax)
  is `calculation`, explains follow-ups, and gives confidence bands (0.9-1.0 / 0.6-0.89 / below 0.6) plus a
  reasoning requirement. `get_chat_prompt_template` selects `QA_SYSTEM_PROMPT`, `SUMMARIZATION_SYSTEM_PROMPT` or
  `CALCULATION_SYSTEM_PROMPT` (falling back to Q&A). `CALCULATION_SYSTEM_PROMPT` tells the model to find and read
  the document with `document_reader`, write the expression, and use the calculator tool for every calculation,
  however simple; the Q&A prompt also forbids doing arithmetic without the calculator.

## How state and memory work

* `AgentState` is the graph state. `messages` uses the `add_messages` reducer (new messages appended, messages
  with the same id replaced) and `actions_taken` uses `operator.add`, so each node's `["node_name"]` is appended.
* The graph is compiled with `InMemorySaver`. `process_message` passes
  `{"configurable": {"thread_id": session_id, "llm": llm, "tools": tools}}`, so every turn of a session resumes the
  same checkpoint thread: message history, running summary and accumulated `actions_taken` carry over (in the
  example, `actions_taken` grows by three nodes per turn).
* Follow-ups work without repeating context: turn 6 ("the average of those three invoice totals") uses the
  figures from turn 5, and turn 7 lists every document discussed so far.
* **Persistence across restarts.** `InMemorySaver` lives only as long as the process. `DocumentAssistant` also
  saves each turn's final state (as plain JSON) to `sessions/<id>.json`. When a saved session is resumed in a new
  process, the user and assistant messages of the last saved turn and its summary are loaded into the new
  thread. Turn 8 of the demo runs in a new `DocumentAssistant` and correctly answers "What was the average invoice
  total we calculated earlier?" ($101,933.33). Tool calls are not restored, and `actions_taken` starts again in
  the new checkpointer (visible in turn 8).
* `update_memory` keeps a short summary and the document IDs of the latest turn; the session's
  `document_context` accumulates every active document.
* The LLM and tools travel in the config rather than the state, so every node can use them but they are never
  checkpointed or saved.

## How structured outputs are enforced

* `classify_intent` and `update_memory` call `llm.with_structured_output(UserIntent)` /
  `with_structured_output(UpdateMemoryResponse)` and receive validated pydantic objects, not text.
* Each task agent calls `llm.with_structured_output(AnswerResponse | SummarizationResponse | CalculationResponse)`
  on the current turn (see above); the validated object is stored in `current_response`.
* Field constraints (`ge`/`le` on confidence, the `Literal` intent type) make pydantic reject invalid values.

## Example conversation

Full transcript with all metadata: [`docs/example_conversation.md`](docs/example_conversation.md). Shortened:

| # | User | Intent | Tools used | Result |
|---|---|---|---|---|
| 1 | What is the total amount on invoice INV-001 and who is the client? | calculation | document_reader, calculator | 20000 + 2000 = $22,000; client Acme Corporation |
| 2 | What is the status of claim CLM-001 and who is the claimant? | qa | document_reader | Under Review; John Doe |
| 3 | Find all documents with amounts over $50,000 | qa | document_search | INV-003 $214,500, CON-001 $180,000, INV-002 $69,300 |
| 4 | Summarize the service agreement CON-001 | summarization | document_reader | Parties, services, $15,000/month, $180,000, 12 months, 60-day termination |
| 5 | What is the sum of the totals of invoices INV-001, INV-002 and INV-003? | calculation | document_reader, calculator | 22000 + 69300 + 214500 = $305,800 |
| 6 | What is the average of those three invoice totals? | calculation | calculator | 305800 / 3 = 101933.3333333333 ($101,933.33 rounded) |
| 7 | Which documents have we discussed so far in this conversation? | qa | none (from memory) | INV-001, CLM-001, INV-002, INV-003, CON-001 |
| 8 | *(after restart)* What was the average invoice total we calculated earlier? | calculation | none (from the saved session) | $101,933.33 |

## Known limitations

* The sample INV-001 has no `total` in its metadata and no "Total" line (only subtotal and tax), so amount
  searches and `document_statistics` do not include it. The sample data was left as provided; the agent computes
  its total with the calculator when asked.
* The provided retriever treats "over"/"under" as inclusive (>= / <=), and the query-text amount parser only
  recognises the words over, under, above, below, between, around, exactly and "$" (not "more than").
* The saved `conversation_summary` is shown to the user and restored on resume, but the task agents' prompts use
  the message history, not the summary. The full history is kept for the session (no trimming); for long
  sessions a trimming or summarise-and-trim step would be the next improvement.
* When the user asks to recall an earlier result, the calculation agent may answer from history without calling
  the calculator again (demo turn 8); new arithmetic in the demo always went through the calculator.
* Which documents count as "active" is decided by the LLM in `update_memory`, so it can occasionally include a
  document that was mentioned but not used.

## Tests

`tests/test_offline.py` (no API calls, 17 tests) checks schema fields and validation limits; calculator results,
string output, and rejection plus logging of unsafe or invalid expressions; the search-tool filter combinations;
that a turn's state converted with `_to_jsonable` survives a JSON round trip into `SessionState` (the real
save, reload and resumed conversation are shown by demo turn 8, not by a unit test); chat-prompt selection for
every intent; the intent prompt's examples and
confidence guidance; the compiled graph's nodes, edges and checkpointer; and the `operator.add` reducer.
