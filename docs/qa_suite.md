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

## 7. Validation before a case is admitted

- Every typed value is read back from its evidence section in the rendered fixture by the corpus validator's reader.
- Every `negative` topic appears in no fixture; every `no_such_contract` party pair names no document.
- Every name used in a question identifies exactly one document, or exactly the cluster plus a date.
