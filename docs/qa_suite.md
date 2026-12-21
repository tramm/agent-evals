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

## 6. First run (2026-11-10)

51 questions (25 dev, 26 test). `gpt-5.6`, 3 trials for `gold`, `rag` and `agent`; `full` once on dev only (about 250k input tokens per question). Rate-limited runs (HTTP 429) were retried one at a time; `--report` merges run files and lets a retry fill only an incomplete slot of the same system (before 1 Dec the slot was keyed on question and trial only, so files from different systems in one report overwrote each other; every published number was computed per system and is unaffected). 0 incomplete in the end.

| System | Accuracy, all | Accuracy, dev | Retrieval recall |
|---|---|---|---|
| `gold` | 0.935 | 0.907 | 1.000 (given) |
| `full` | – | 0.920 | 1.000 (given) |
| `agent` | 0.889 | 0.893 | 0.951 |
| `rag` | 0.667 | 0.600 | 0.625 |

- **RAG is limited by search:** 42 of its 51 failures are questions where BM25 never returned the gold section; it then said `not_found` (30) or took a near-miss value (12). List questions score 0 (8 chunks cannot cover 13 documents) and the Annexure-prevails question scores 0.
- **The agent ignores precedence:** it answers the body value (15) instead of Annexure I's 90 on all trials and never opens Annexure I.
- **Every system repeats the corpus trap:** asked for a cure period where only a breach notice exists, `gold`, `rag`, `agent` and `full` all answer with the notice period.
- **Silence read as "no":** asked whether a silent contract renews automatically, `gold` and `agent` answer `false`.
- `gold`'s list score (0.75) is below `full`'s (1.00 on 2 questions): it sees only the listed documents, and still misreads the notice-only contracts.

Re-score without model calls, e.g. `uv run python -m evals.qa.run --report src/evals/runs/qa_agent/*.jsonl`.

### Frameworks (2026-11-10)

Same model, prompt, tools, turn cap, terminal tool and request settings (`reasoning_effort=none`, per-call output cap), 3 trials.

| Suite | `agent` (runtime) | `strands` | `langgraph` |
|---|---|---|---|
| Question set, 51 questions | 0.889 | 0.895 | 0.873 |
| Question set, retrieval recall | 0.951 | 0.959 | 0.941 |
| Question set, incomplete runs | 0 | 1 (turn cap) | 3 (2 recursion limit, 1 no response) |
| Extraction, 25 synthetic contracts | 0.987 | 0.985 | 0.985 |

On extraction, all three agents scored 0.889 on one real agreement that is not in this repository, missing the same field.

- **The framework barely matters with everything else held equal.** The three agents are within 2 points on the question set and fail the same extraction fields (notice read as cure, computed end date).
- **Shared failures are prompt or tool problems, not framework problems:** all three score 0 on precedence (none opens Annexure I) and fall for notice-vs-cure.
- **Where they differ:** LangGraph answered the renewal's 90 days on a date after the amendment (2 of 3 trials) without reading it, and hit its step limit twice on a list question; Strands ran out of turns once and gave "0%" for a late-interest rate that no contract states.

## 7. Validation before a case is admitted

- Every typed value is read back from its evidence section in the rendered fixture by the corpus validator's reader.
- Every `negative` topic appears in no fixture; every `no_such_contract` party pair names no document.
- Every name used in a question identifies exactly one document, or exactly the cluster plus a date.
