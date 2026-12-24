# Cross-contract question set — spec

_Written 2026-11-10. Builds on `docs/synthetic_corpus.md` (the corpus) and `docs/evals_spec.md` (the harness)._

## 1. Purpose

The scalar suite hands a system one contract and asks for nine fields. This suite hands it the whole 25-document corpus and a question in plain language. The system has to find the right document and section, then answer. That adds the failure class the scalar suite cannot see: **retrieval**.

The question set is the fixture. Everything that turns it into an answer (chunking, search, reading, the LLM) is the system under test (corpus spec, section 0, point 5).

## 2. Case format: `src/evals/synthetic/qa.jsonl`

```json
{"id": "qa-007", "question": "...", "qtype": "definition", "tags": ["defined_term", "dev"],
 "documents": ["ifm-0007"],
 "expected": {"kind": "days", "value": 60},
 "evidence": [{"doc_id": "ifm-0007", "section": "Amendment No. 1"}]}
```

- `expected` is typed: `days`, `months`, `date`, `percent`, `yes_no`, `documents` (a set of document ids) or `not_found`.
- `documents`: the documents the question is about. Empty when it names a contract that does not exist.
- `evidence`: the sections that state the answer. Any one of them is enough for a single-value question; a list question needs each listed document's section.
- **Answers are computed from the sampled facts and golden lines, never written by an LLM.** Questions come from templates.

## 3. Question types

| `qtype` | Example | What it tests |
|---|---|---|
| `lookup` | payment terms of a named agreement | finding a document by its parties |
| `trap` | cure period where only a breach notice exists | corpus traps, now behind retrieval |
| `definition` | payment "within the Credit Period" | Definitions plus Consideration |
| `precedence` | Annexure I's "Other terms" against the body | the precedence clause |
| `amendment` | value changed by Amendment No. 1 | supersession inside one document |
| `temporal` | notice period of the Amrutdhara agreement on a date | the same-vendor cluster |
| `list` | which agreements have no cure period | many documents at once |
| `negative` | security deposit, interest rate on late payment | answer is `not_found` |
| `no_such_contract` | a real client paired with a provider it never contracted with | answer is `not_found` |

## 4. Systems

All use `gpt-5.6` through the `tether` runtime, answering with a typed `QAResponse` terminal tool.

| System | Context | Measures |
|---|---|---|
| `gold` | full text of the question's `documents` (a directory of parties when there are none) | answering with perfect retrieval |
| `full` | all 25 documents | whether retrieval is needed at all |
| `rag` | top-8 BM25 chunks; one chunk per section, long sections windowed; each chunk prefixed with its document's parties | the pipeline you would ship |
| `agent` | tools `list_contracts`, `search_contracts`, `read_section` | whether iterative search helps |
| `strands` | as `agent`, on Strands Agents 1.64 | the framework, with everything else held equal |
| `langgraph` | as `agent`, on LangChain 1.3 `create_agent` (LangGraph 1.2) | the framework, with everything else held equal |

**Held equal across `agent`, `strands` and `langgraph`** (`evals/qa/tools.py`, `evals/framework_support.py`): the model, system prompt, the three tools (same code and parameter descriptions), a 10-turn cap, and the terminal tool's name, description, instruction and schema. Strands also gets the 300k-token cap; LangGraph has no token cap, only the turn cap. The single-contract suite has matching `strands` and `langgraph` extraction systems (`evals/frameworks.py`).

**Why a canonical schema:** Strands 1.64 converts pydantic union fields to untyped properties (every `ScalarTerms` field arrives as a bare title) and leaves dangling `$defs` references for discriminated unions; LangChain leaves dangling references in the `discriminator` mapping. Left alone, the eval would score the SDKs' schema converters, not the frameworks. `tool_schema()` inlines every reference and drops `discriminator`; both frameworks receive it and the submission is validated with pydantic, as the tether runtime does.

The shared prompt states the answer format, the citation label format and the unit convention (a month is 30 days, a year is 12 months). It states no labelling rules.

## 5. Scoring

- **Answer:** `correct`, `wrong`, `missed` (expected a value, got `not_found`), `hallucinated` (expected `not_found`, got a value). `documents` answers must match as sets; partial overlap is also reported.
- **Retrieval recall** (`rag`, `agent`): share of gold evidence sections the system saw.
- **Citation:** whether the system's own evidence includes a gold section.
- **Report:** accuracy, retrieval and citation overall, by question type, by split and (with more than one trial) by trial. Accuracy counts only completed runs; `all runs` counts an incomplete run as wrong, so a system that gives up (a `cannot_complete`, a turn or recursion limit) cannot look more accurate than one that answers. Each row also shows its incomplete runs. A per-question histogram counts how many trials each question got right, then lists every question not right in all trials with one letter per trial (`C` correct, `W` wrong, `M` missed, `H` hallucinated, `I` incomplete).

## 6. Results (2026-11-26, `gpt-5.6-luna`)

51 questions (25 dev, 26 test), 5 trials, 255 runs per system, on the current corpus. The agentic systems get the same model, prompt, tools, turn cap, answer tool and request settings (`reasoning_effort=none`, per-call output cap). LangGraph unforced ran on 2026-12-01 with the same settings. Accuracy over completed runs / over all runs (an incomplete run counted wrong):

| System | Accuracy | Retrieval recall | Incomplete runs | List questions | Trap questions | Precedence |
|---|---|---|---|---|---|---|
| `gold` | 0.847 / 0.847 | 1.000 (given) | 0 | 0.550 | 0.826 | 0.000 |
| `rag` | 0.608 / 0.608 | 0.625 | 0 | 0.000 | 0.565 | 0.000 |
| tether (`agent`) | 0.863 / 0.863 | 0.948 | 0 | 0.600 | 0.852 | 0.000 |
| Strands | 0.882 / 0.847 | 0.955 | 10 | 0.857 / 0.600 | 0.835 | 0.000 |
| LangGraph, forced | 0.871 / 0.871 | 0.916 | 0 | 0.600 | 0.826 | 0.000 |
| LangGraph, unforced | 0.894 / 0.859 | 0.959 | 10 | 0.923 / 0.600 | 0.860 / 0.852 | 0.000 |

- **The agentic systems are at the ceiling `gold` sets with perfect retrieval.** What remains are reading errors they share: the precedence question (the answer is in an annexure none of them opens) scores 0 for every system, and the trap questions (a notice period where a cure period is asked for, silence on renewal) score about 0.83 to 0.86.
- **Single-shot RAG is limited by search:** retrieval recall 0.625, and 0 on list questions, which 8 retrieved sections cannot cover.
- **How a run ends is the one behavioural difference.** Strands and unforced LangGraph run out of turns on list and negative questions (10 runs each); tether asks for the answer on its last turn and forced LangGraph forces a tool on every turn, so neither does.

Re-score without model calls: `uv run python -m evals.qa.run --report <file>`, with the files listed in the README, "Where the numbers come from".

### 6.1 Request-level findings, with their own records

**Outcomes and tool calls** (`uv run python scripts/outcomes.py`, from the question records). Right, wrong and no answer per system; model calls and contract-tool calls per run; tokens not served from cache. Two readings: with a tool required on every turn, Luna called `list_contracts` in 44 of 255 runs against 231 unforced, which is the saved model call; and the runs that end with no answer are search loops (7.4 searches per run on Luna; 9.6 on Haiku 5.5 with a tool required).

**Requests on the wire** (2026-12-23, no model call; `uv run python scripts/request_capture.py`, digest in `docs/request_capture_2026-12-23.json`). One question driven through a scripted stand-in for the model, to its turn limit and through an invalid answer:

| | tether (`agent`) | Strands | LangGraph, forced | LangGraph, unforced |
|---|---|---|---|---|
| Tool choice, by turn | `auto`, then the answer tool by name on the last | not sent | `required` | `auto` |
| Model calls at the limit of 10 | 10 | 10 | 11 | 11 |
| Newest message on the last call | a user message ("This is your last turn…") | the tool result | the tool result | the tool result |
| A tool's text result is sent as | a JSON string (quoted, newlines escaped) | plain text | plain text | plain text |
| After an invalid answer | validation error returned to the model | error returned, with other wording | the run ends | the run ends |
| Answer tool's top-level fields | `outcome`, `payload`, `reason` | `answer`, `evidence` | `answer`, `evidence` | `answer`, `evidence` |

So the systems are not given byte-equal requests. Known and not yet corrected: tether encodes a string tool result as JSON; the LangGraph adapter passes a raw schema to `ToolStrategy`, so an invalid submission is accepted by LangChain and the run ends with "no valid structured response" and no retry; and the LangGraph recursion limit allows an eleventh model call.

**Strict mode** (2026-11-26, tether, 25 dev questions × 3 trials). Date answers with a garbled year:

| Schema titles | Strict mode | Garbled | Record |
|---|---|---|---|
| kept | on | 0 of 11 | `qa_agent@gpt-5.6-luna+strict+titles/1795708164-68599.jsonl` |
| removed | off | 0 of 12 | `qa_agent@gpt-5.6-luna+not-strict-control/1795709859-72254.jsonl` |
| removed | on | 4 of 12 | `qa_agent@gpt-5.6-luna+strict/1795709579-71713.jsonl` |

In the third run `qa-026` answered `1509-09-15` twice and `qa-034` answered `1623-02-16` and `1650-02-16`; in the second run the same questions answered `2024-09-15` and `2025-02-16` in every trial. One run of each, on one model. Strict mode is off in every other run here. The folder names mark the setting; each record keeps the system id it was written with.

**Schema conversion** (2026-12-23, no model call). Each SDK's own converter, given the two answer types:

| Type | Converter | Properties | Untyped properties | Dangling references |
|---|---|---|---|---|
| `ScalarTerms` | pydantic | 9 | 0 | 0 |
| `ScalarTerms` | Strands 1.64.0 (`convert_pydantic_to_tool_spec`) | 9 | 9 | 0 |
| `ScalarTerms` | LangChain (`convert_to_openai_tool`, langchain-core 1.7.7) | 9 | 0 | 0 |
| `QAResponse` | pydantic | 2 | 0 | 0 |
| `QAResponse` | Strands 1.64.0 | 2 | 0 | 7 |
| `QAResponse` | LangChain | 2 | 0 | 7 |

Strands leaves each union field as a bare title, and for the discriminated union keeps the `$ref`s without their definitions. LangChain inlines the alternatives and leaves the discriminator mapping pointing at definitions that are gone. This is why both frameworks are given one inlined schema (`tool_schema`). Rerun: `uv run python scripts/schema_conversion.py`; the schemas are in `docs/schema_conversion_2026-12-23.json`.

### 6.2 Predictions for the tool-choice runs (written 2026-12-23, before the runs)

| Run | Prediction |
|---|---|
| Haiku, tool required, 5 trials | Between 20 and 50 of 255 runs end with no answer (the single trial had 7 of 51) |
| Haiku, tool choice left to the model, 5 trials | 0 to 3 of 255 end with no answer |
| `langgraph_last`, Luna, 5 trials | 0 of 255 end with no answer; model calls and tokens within 5% of `langgraph_auto` |
| `langgraph_last`, Haiku, 5 trials | 0 of 255 end with no answer |
| Accuracy over all runs, `langgraph_last` against `langgraph_auto` | Higher or equal on both models. Wrong answers also rise, because a forced answer can be wrong |

### 6.3 Results of the tool-choice runs (2026-12-23 and 12-24)

51 questions × 5 trials each; Haiku 5.5 with `EVAL_THINKING=disabled`. Counts from `uv run python scripts/outcomes.py`. The section above is left as written before the runs.

| Prediction | Result | |
|---|---|---|
| Haiku, tool required: 20 to 50 of 255 with no answer | 32 of 255, every one a `GraphRecursionError` after 11 model calls | hit |
| Haiku, tool choice left to the model: 0 to 3 of 255 | 0 of 255 | hit |
| `langgraph_last`, Luna: 0 of 255 with no answer | 0 of 255 | hit |
| `langgraph_last`, Luna: model calls within 5% of `langgraph_auto` | 4.08 against 4.24 per run, −3.7% | hit |
| `langgraph_last`, Luna: tokens within 5% of `langgraph_auto` | 10.6k against 11.3k per run, −6.2% | miss (lower) |
| `langgraph_last`, Haiku: 0 of 255 with no answer | 0 of 255 | hit |
| Accuracy over all runs, `langgraph_last` ≥ `langgraph_auto` | Luna 0.878 against 0.859; Haiku 0.922 against 0.918 | hit on both |
| Wrong answers rise with `langgraph_last` | Luna 31 against 26: rose. Haiku 20 against 21: did not | hit on Luna, miss on Haiku |

The Haiku miss on wrong answers follows from the row above it: with the tool choice left to the model no Haiku run ran out of turns, so the last-turn rule had nothing to force. One Haiku run and seven Luna runs reached the 10th call under `langgraph_last` and answered there; no run made an 11th call.

**The three policies in the LangChain agent** (right / wrong / no answer, of 255):

| Policy, in the LangChain agent | Luna | Haiku 5.5 |
|---|---|---|
| A tool required on every turn (`langgraph`) | 222 / 33 / 0 | 196 / 27 / 32 |
| Tool choice left to the model (`langgraph_auto`) | 219 / 26 / 10 | 234 / 21 / 0 |
| Left to the model; answer tool named on the last call (`langgraph_last`) | 224 / 31 / 0 | 235 / 20 / 0 |

Luna rows 1 and 2 are the saved runs of 2026-11-26 and 12-01; every other cell is new. Tokens per run, same order: Luna 6.5k, 11.3k, 10.6k; Haiku 36.1k, 22.0k, 21.9k.

How `langgraph_last` is built, and how it differs from the other two:

- LangChain's `ToolStrategy` binds `tool_choice="any"` whatever a middleware sets (`langchain/agents/factory.py`, langchain 1.3.14), so the answer tool cannot be named under it. `langgraph_last` has no response format: `submit_answer` is an ordinary tool with the same schema, name and description `ToolStrategy` sends, after the contract tools, and a `wrap_model_call` middleware sets the tool choice and ends the run on an answer (`last_turn_middleware` in `src/evals/qa/frameworks.py`).
- Requests on the wire (no model call; `docs/request_capture_langgraph_last_2026-12-23.json`): at the limit, 10 requests; tools, settings and calls 1 to 9 identical to `langgraph_auto`; call 10 adds tether's notice, word for word from `TERMINAL.notice`, and names `submit_answer`. After an invalid answer the run ends, as in `langgraph_auto`.
- Two differences from `ToolStrategy`, neither seen to matter here: two answers in one turn keep the first (`ToolStrategy` returns an error and retries), and contract tools called in the same turn as an answer are not run.
- The existing systems are unchanged, so `langgraph` and `langgraph_auto` still permit an eleventh model call (6.1). `langgraph_last` does not: its 10th call names the answer tool, and a guard ends the run before an 11th.

### 6.4 Predictions for the Strands runs (written 2026-12-24, before the runs, by Claude Code)

`strands_last` is `qa_strands` with the last-turn rule added as a Strands middleware (`strands_last_turn` in `src/evals/qa/frameworks.py`). These were written by the agent that built it, after seeing the LangGraph results in 6.3, not by the author of 6.2.

| Run | Prediction |
|---|---|
| Haiku, `strands`, 5 trials | 0 to 3 of 255 end with no answer (the single trial had 0 of 51) |
| `strands_last`, Haiku, 5 trials | 0 of 255 end with no answer |
| `strands_last`, Luna, 5 trials | 0 of 255 end with no answer (the saved `strands` run had 10); model calls and tokens within 10% of `strands` |
| Accuracy over all runs, `strands_last` against `strands` | Higher or equal on Luna; within 2 runs either way on Haiku. Wrong answers rise on Luna |

### 6.5 Results of the Strands runs (2026-12-24)

51 questions × 5 trials each; Haiku 5.5 with `EVAL_THINKING=disabled`. Counts from `uv run python scripts/outcomes.py`. The section above is left as written before the runs.

| Prediction | Result | |
|---|---|---|
| Haiku, `strands`: 0 to 3 of 255 with no answer | 0 of 255 | hit |
| `strands_last`, Haiku: 0 of 255 with no answer | 0 of 255 | hit |
| `strands_last`, Luna: 0 of 255 with no answer | 1 of 255 | miss |
| `strands_last`, Luna: model calls and tokens within 10% of `strands` | calls 4.22 against 4.14 (+2.0%); tokens 11.2k against 11.1k (+1.7%) | hit |
| Accuracy over all runs, `strands_last` ≥ `strands` on Luna | 0.867 against 0.847 | hit |
| Within 2 runs either way on Haiku | 238 right against 239 | hit |
| Wrong answers rise on Luna | 33 against 29 | hit |

The Luna miss is not a run that ran out of turns: `qa-045`, trial 1, replied with text and no tool call on its 7th model call (`stop_reason=end_turn`), so the run ended before the last turn, where the rule acts. tether and `langgraph_last` end such a run the same way. All ten Luna runs and both Haiku runs that reached the 10th call answered there; the saved `strands` run had ten runs end at the turn limit.

**The three policies in Strands** (right / wrong / no answer, of 255):

| Policy, in Strands | Luna | Haiku 5.5 |
|---|---|---|
| Tool choice left to the model (`strands`) | 216 / 29 / 10 | 239 / 16 / 0 |
| Left to the model; answer tool named on the last call (`strands_last`) | 221 / 33 / 1 | 238 / 17 / 0 |

Strands has no "tool required on every turn" configuration in this harness. The Luna `strands` row is the saved run of 2026-11-26; every other cell is new. Tokens per run, same order: Luna 11.1k, 11.2k; Haiku 18.4k, 19.8k.

How `strands_last` is built: an `InvokeModelStage.Input` middleware (`strands.middleware`, public API) leaves calls 1 to 9 as Strands builds them (no tool choice sent) and, on the 10th, appends tether's notice as a user message to that call's copy of the messages and names `submit_answer`. Strands' turn limit stops the run before an 11th call. Requests on the wire: `docs/request_capture_strands_last_2026-12-24.json` (10 requests at the limit; tools, settings and calls 1 to 9 identical to `strands`; the notice word for word as tether's; after an invalid answer, unchanged from `strands`). On Anthropic the notice is a second user message after the tool results, where tether merges the two; a two-call check on Haiku accepted it.

### 6.6 Prediction for tether on Haiku, 5 trials (written 2026-12-24, before the run, by Claude Code)

The saved tether run on Haiku 5.5 is one trial; the LangGraph and Strands runs above are five. Written after seeing 6.3 and 6.5.

| Run | Prediction |
|---|---|
| Haiku, `agent` (tether), 5 trials | 0 to 2 of 255 end with no answer (the single trial had 0 of 51); accuracy over all runs within 3 points of `strands_last` and `langgraph_last` on Haiku (0.933 and 0.922) |

### 6.7 Result for tether on Haiku, 5 trials (2026-12-24)

| Prediction | Result | |
|---|---|---|
| 0 to 2 of 255 with no answer | 0 of 255 | hit |
| Accuracy over all runs within 3 points of `strands_last` and `langgraph_last` | 0.941 against 0.933 and 0.922 | hit |

No run reached the last turn (the most was 9 model calls), so on Haiku tether's last-turn rule was never applied.

**The three runtimes on Haiku 5.5, 5 trials each** (right / wrong / no answer, of 255; `EVAL_THINKING=disabled`):

| Runtime and policy | Right / wrong / no answer | Calls per run | Tokens per run |
|---|---|---|---|
| tether (`agent`): left to the model; answer tool named on the last call | 240 / 15 / 0 | 3.49 | 21.6k |
| Strands, left to the model (`strands`) | 239 / 16 / 0 | 3.52 | 18.4k |
| Strands, answer tool named on the last call (`strands_last`) | 238 / 17 / 0 | 3.58 | 19.8k |
| LangGraph, a tool required on every turn (`langgraph`) | 196 / 27 / 32 | 4.67 | 36.1k |
| LangGraph, left to the model (`langgraph_auto`) | 234 / 21 / 0 | 3.83 | 22.0k |
| LangGraph, answer tool named on the last call (`langgraph_last`) | 235 / 20 / 0 | 3.87 | 21.9k |

With the tool choice left to the model, the three runtimes are within 6 right answers of each other on Haiku; the policy of requiring a tool on every turn is the one that differs.

## 7. Validation before a case is admitted

- Every typed value is read back from its evidence section in the rendered fixture by the corpus validator's reader.
- Every `negative` topic appears in no fixture; every `no_such_contract` party pair names no document.
- Every name used in a question identifies exactly one document, or exactly the cluster plus a date.
