# Eval harness — scalar suite

_The harness as built, on `main` (6371cc3, 2026-11-13). The first version of
this spec was written 2026-10-15 from the build sessions of 7–15 Oct; this
rewrite describes the code. The cross-contract question set has its own spec
(`docs/qa_suite.md`) and shares the pieces in sections 6–8; the synthetic
corpus is specified in `docs/synthetic_corpus.md`. Design decisions are in
`docs/decisions.md`._

## 1. Purpose

Turn "the agent seems to work" into a number with evidence, for one task:
extracting the scalar terms of an Indian facilities management (IFM)
contract. The harness proves itself correct before any model runs (reference
and null calibration, section 9), and every failure it reports is traceable
to a case, a trial, a field, the expected and actual values, and, for systems
on the tether runtime, the run log behind the answer.

Non-goals for this suite: obligations (set extraction), retrieval (the
question set covers it), statistics beyond counts and rates.

## 2. Vocabulary

| Term | Meaning | Where |
|---|---|---|
| Task | One question with one output schema: "extract the scalar terms as `ScalarTerms`" | `evals/scalars/` |
| Case | One fixture, its expected answer, tags and a stable id | a `golden.jsonl` line |
| Fixture | A contract's text. An input only when a case points at it | `evals/fixtures/`, `evals/synthetic/fixtures/` |
| System | Anything that turns a `Case` into a `ScalarTerms` (or nothing). The variable | `evals/systems.py` |
| Trial | One execution of one system on one case | `run()` |
| Run record | What one trial returned, how long it took, what it used. Never a score | `RunRecord` |
| Verdict | One of five outcomes for one field | `scalars/schema.py` |
| Report | The scorer applied to records: counts and accuracy per field, plus the analysis | `run.report`, `analyze.format_report` |

## 3. Invariants

1. A system sees only `case.fixture`; it never sees `case.expected`.
2. The scorer sees only `expected` and `output`; it never opens a fixture or a golden file.
3. The harness is the only component holding both. `run` never scores; `report` never runs.
4. A run record is on disk as soon as its trial ends, before any scoring. Rescoring saved records needs no model calls.
5. Schema and scorer belong to the task: every case in the suite shares them.
6. Programming errors propagate. Only expected failures of a system (provider errors, turn caps, a missing or invalid submission, a run that did not complete) become `output=None`.
7. Absence is a value (`NotStated`), never `None`; `None` as an output means the trial did not complete.

## 4. Layout

```
src/evals/
  scalars/
    schema.py          Cited, NotStated, ScalarTerms, Verdict
    score.py           FieldOutcome, is_same_section, score_field, score
  synthetic/
    golden.jsonl       25 synthetic cases (12 dev, 13 test); the default cases file
    fixtures/          ifm-*.md, the rendered synthetic contracts
    manifest.jsonl     per document: seed, tags, conflict, cluster
    qa.jsonl           the question set (docs/qa_suite.md)
  cases.py             CaseRecord, Case, load_cases, DEFAULT_GOLDEN
  systems.py           System, SystemFactory: reference, null, agent, strands, langgraph
  run_agent.py         the `agent` system: prompt, terminal tool, Trial
  runtime.py           run_agent(): one trial as a named agent run; Measures
  frameworks.py        the `strands` and `langgraph` systems
  framework_support.py canonical tool schema, submission validation
  env.py               load_env (.env), eval_model (EVAL_MODEL), labelled
  run.py               RunRecord, run, report, FieldReport, Report, CLI
  analyze.py           format_report: field, tag, split, case, stability, failures
  costs.py             cost and latency block, shared with the question set
  qa/                  the question set (docs/qa_suite.md)
  runs/<system_id>/<seconds>-<pid>.jsonl    run records (committed)
src/corpus/            the synthetic corpus generator (docs/synthetic_corpus.md)
runs/evals/<agent>/    agents-runtime run logs, one per trial (git-ignored; EVAL_LOGS_DIR moves them)
tests/                 eval_test.py, eval_run_test.py, eval_runtime_test.py,
                       frameworks_test.py, qa_test.py, corpus/
```

## 5. Types

### 5.1 Schema (`scalars/schema.py`)

```python
class Cited[T](BaseModel):           # extra="forbid"
    value: T
    section: str                      # top-level label: "Clause 4", "Article IV", "Annexure I"

class NotStated(BaseModel):          # extra="forbid"
    kind: Literal["not_stated"]       # required, so the union is unambiguous

class ScalarTerms(BaseModel):
    effective_date: Cited[date] | NotStated
    end_date: Cited[date] | NotStated
    term_months: Cited[int] | NotStated
    invoice_day_of_month: Cited[int] | NotStated
    payment_terms_days: Cited[int] | NotStated
    termination_notice_days: Cited[int] | NotStated
    material_breach_cure_days: Cited[int] | NotStated
    auto_renewal: Cited[bool] | NotStated
    service_margin_percent: Cited[Decimal] | NotStated

class Verdict(StrEnum):
    Correct = "correct"
    Wrong = "wrong"
    Missed = "missed"
    Hallucinated = "hallucinated"
    WrongCitation = "wrong_citation"
```

Every field is required. Dates are ISO, decimals strings in JSON. Values are
recorded as stated in the contract; where a value is only derivable (an end
date from a start and a term), the golden case says so with a tag
(`derived`).

### 5.2 Cases (`cases.py`)

```python
class CaseRecord(BaseModel):          # one golden.jsonl line, extra="forbid"
    id: str                           # stable, hand-chosen: "ifm-0003"
    fixture: str                      # relative to the golden file
    tags: list[str]
    expected: ScalarTerms

@dataclass(frozen=True)
class Case:
    id: str
    fixture: Path                     # resolved, absolute
    tags: tuple[str, ...]
    expected: ScalarTerms

def load_cases(golden: Path) -> list[Case]
```

`load_cases` raises `CaseLoadError` on an invalid line, a duplicate id or a
missing fixture. `DEFAULT_GOLDEN` is the synthetic corpus,
`src/evals/synthetic/golden.jsonl`.

Tags carry the case's split (`dev`, `test`), its source (`real`, for a
case from a real contract; none is published) and the traps it contains
(section 8.2).

### 5.3 Scorer (`scalars/score.py`)

```python
@dataclass
class FieldOutcome[T]:
    verdict: Verdict
    expected: Cited[T] | NotStated
    actual: Cited[T] | NotStated

def is_same_section(actual: str, expected: str) -> bool   # casefold, collapse whitespace
def score_field[T](expected, actual) -> Verdict
def score(expected: ScalarTerms, actual: ScalarTerms) -> dict[str, FieldOutcome[Any]]
```

| Expected | Actual | Verdict |
|---|---|---|
| value | same value, same section | `Correct` |
| value | same value, different section | `WrongCitation` |
| value | different value (any section) | `Wrong` |
| value | not stated | `Missed` |
| not stated | value | `Hallucinated` |
| not stated | not stated | `Correct` |

`score_field` is a `match` over the pair with `assert_never` on the
fallthrough. Values compare with `==` on parsed objects, never strings.
`score` iterates `ScalarTerms.model_fields`, never a hand-typed list. Both are
pure. `same_section` is deliberately no looser than casefold and whitespace:
citation labels are fixed by the prompt and the golden (section 9).

## 6. Systems (`systems.py`)

```python
@dataclass(frozen=True)
class System:
    id: str
    describe: dict[str, Any]          # reserved; empty today
    run: Callable[[Case], ScalarTerms | Trial | None]
```

| `--system` | `System.id` | What it does |
|---|---|---|
| `reference` | `ref_system` | returns `case.expected` (calibration: must score 1.0) |
| `null` | `null_system` | every field `NotStated` (calibration: the floor) |
| `agent` | `agent` | this repo's runtime (section 6.1) |
| `strands` | `strands` | Strands Agents, held equal to `agent` (section 6.2) |
| `langgraph` | `langgraph` | LangChain `create_agent` on LangGraph, held equal (section 6.2) |

A system returns `None` when the trial did not complete. Systems on the
tether runtime return a `Trial` instead, which also carries the failure
reason, tokens, the run id and the run's measures.

### 6.1 `agent`: the tether runtime (`run_agent.py`, `runtime.py`)

- **Model:** `CompletionsModel` (Chat Completions) on `eval_model()`.
- **Agent:** `AgentConfig(max_turns=2, input_token_budget=20000,
  output_token_budget=20000, max_output_tokens_per_call=5000)`, no tools,
  and the terminal tool `extract_terms` ("Extract the service provider
  terms") with `ScalarTerms` as its payload. Two turns give one answer and
  one retry after an invalid submission.
- **Prompt:** the system prompt states the task and the citation label rules
  (a heading "4. TITLE" is "Clause 4", "ARTICLE IV – …" is "Article IV",
  "ANNEXURE I – …" is "Annexure I", "AMENDMENT NO. 1" is "Amendment No. 1",
  never a sub-clause). It defines no field. The goal is the fixture's text.
- **Runtime:** `runtime.run_agent(name, …)` builds a named agent
  (`scalars_agent`) on its own repository under `runs/evals/<name>/` and runs
  one trial. The run is filed in `done/` when it finishes. Measures are read
  from the run's log: tokens (input + output), cached tokens, model calls and
  model time (started → finished per call).
- **Result:** a `Trial(output, failure, tokens, agent_run_id, cached_tokens,
  model_calls, model_time_s)`. `output` is the validated payload when the
  outcome is `COMPLETED`, else `None`, with `failure` set to the outcome,
  reason and error details.

### 6.2 `strands` and `langgraph` (`frameworks.py`, `framework_support.py`)

Held equal to `agent`: the model (`eval_model()`, reasoning off, the same
per-call output cap of 5000), the prompt (the system prompt plus the terminal
tool's instruction), the fixture as input, the terminal tool's name,
description and schema, and two turns.

Both frameworks get one canonical schema, `tool_schema(ScalarTerms)`, with
every `$ref` inlined and `discriminator` removed. Their SDKs' own conversion
drops union types (Strands 1.64) and leaves dangling references (both), so
without this the eval would score the SDKs' schema converters instead of the
frameworks. Submissions are validated with pydantic, as tether's
terminal tool does: Strands through a `Submission` that tells the model what
was wrong and stops the agent once a valid one arrives; LangGraph through
`validate_response` on the structured response.

Provider errors, the turn or recursion limit and a missing or invalid
submission return `None`. These systems do not report tokens to the scalar
record.

### 6.3 The model (`env.py`)

`eval_model()` is `EVAL_MODEL`, else `gpt-5.6` (the baselines' model), and is
read at call time, so a value from `.env` applies. `load_env()` reads the
git-ignored `.env` and overrides the shell, since a long-lived shell can hold
a rotated key. `labelled(system_id)` returns the id, or `<id>@<model>` when
the model is not the default, so runs on another model get their own folder
and report label.

## 7. Runner and records (`run.py`)

```python
@dataclass(frozen=True)
class RunRecord:
    case_id: str
    trial: int                        # 1-based
    system_id: str                    # labelled: "agent" or "agent@gpt-5.6-luna"
    output: ScalarTerms | None        # None: the trial did not complete
    elapsed_s: float
    failure: str | None = None        # why it did not complete, where the system says
    tokens: int | None = None         # input + output, where the system reports them
    agent_run_id: str | None = None   # its run log under runs/evals/
    cached_tokens: int | None = None
    model_calls: int | None = None
    model_time_s: float | None = None

def run(system, cases, num_trials, workers=1, out_dir=RUN_PATH) -> tuple[list[RunRecord], Path]
def load_records(path: Path) -> list[RunRecord]
```

`run` executes every (case, trial) pair on a thread pool of `workers` and
appends each record to `src/evals/runs/<system_id>/<seconds>-<pid>.jsonl` as
soon as its trial ends, under a lock, so a crashed or interrupted run keeps
what it finished and two runs started in the same second never share a file.
`load_records` accepts older files without the newer fields (they read as
`None`).

## 8. Reports

### 8.1 Summary (`run.report`)

```python
@dataclass(frozen=True)
class FieldReport:
    field: str
    counts: dict[Verdict, int]        # every verdict present, zeros included
    scored: int
    accuracy: float                   # counts[Correct] / scored

@dataclass(frozen=True)
class Report:
    system_id: str
    cases: int
    trials: int
    records: int
    incomplete: int                   # output None: not scored, in no denominator
    fields: dict[str, FieldReport]
    accuracy: float                   # property: mean of the field accuracies
    accuracy_all_runs: float          # property: as accuracy, an incomplete run wrong on every field
```

### 8.2 The printed report (`analyze.format_report`)

In order:

1. **Header**: system, cases, trials, records, incomplete; strict accuracy
   (value and citation), strict accuracy over all runs (an incomplete run
   counts as wrong on every field) and value-only accuracy (`Correct` or
   `WrongCitation`).
2. **By field**: strict, value-only, and the count of each verdict.
3. **By tag, on the fields it targets**: each trap is scored only on the
   fields it attacks, so a trap's score is not diluted by the other eight.

   | Tag | Fields |
   |---|---|
   | `negation`, `implied_negation` | `auto_renewal` |
   | `modality` | `auto_renewal`, `payment_terms_days` |
   | `notice_vs_cure` | `material_breach_cure_days` |
   | `unit` | `term_months`, `termination_notice_days` |
   | `table`, `in_table` | `service_margin_percent` |
   | `xref`, `in_clause` | `payment_terms_days` |
   | `derived` | `effective_date`, `end_date` |
   | `absence` | fields expected `NotStated` |
   | `conflict` | fields whose golden value comes from an annexure or amendment |
   | any other | all nine |

   `dev`, `test`, `real`, `partial` and `injection` are not
   reported as traps.
4. **By split** (`dev`, `test`) when the cases carry them.
5. **By case**: strict and value-only per case, with its tags.
6. **Answers that changed between trials**: case and field pairs with more
   than one distinct answer.
7. **Incomplete runs**, each with its failure reason.
8. **Failures**: every non-`Correct` field, with case, trial, verdict,
   expected and actual (`value @ 'section'`).
9. **Cost and latency** (`costs.cost_lines`, also printed by the question
   set): per system, runs, mean elapsed and model time, model calls, tokens
   and cached tokens, and total tokens; "–" where records lack the field.

## 9. Calibration and the citation scheme

Before a model run is trusted:

- `--system reference` scores 1.0 on every field with 0 incomplete.
- `--system null` scores the floor: the share of expected `NotStated` fields
  (0.027 on the synthetic corpus).

Citation labels are the top-level section labels as rendered (`Clause 4`,
`Article IV`, `Annexure I`, `Amendment No. 1`). The prompt states
the scheme and the golden uses it, so `is_same_section` stays strict. This
was the open issue of the first real run (15 Oct); the synthetic corpus
writes its labels by construction.

## 10. CLI

```
python -m evals.run scalars --system {reference,null,agent,strands,langgraph}
                            [--trials N] [--workers N] [--golden PATH]
python -m evals.run scalars --report src/evals/runs/<system_id>/<file>.jsonl [--golden PATH]
```

Exactly one of `--system` and `--report`. The first form runs, prints where
the records went, then the report; the second reports saved records without
model calls. `--golden` defaults to the synthetic corpus,
`src/evals/synthetic/golden.jsonl`. Warnings (retries, rate limits, failed
runs) are logged while the run goes. `EVAL_MODEL=<model>` runs every system
on another model, saved under `<system>@<model>`.

## 11. Tests

Deterministic parts get tests; model parts get evals. No test calls a model.

| File | Covers |
|---|---|
| `tests/eval_test.py` | schema round trips (`Cited[date]`, `Cited[Decimal]`, `NotStated`; `Cited` JSON is not `NotStated`); the golden line; one test per verdict row; one changed value gives one `Wrong`; reference scores 1.0, null scores the floor; incomplete records are not scored; `load_cases` resolves fixtures and rejects duplicates, missing fixtures and invalid lines |
| `tests/eval_run_test.py` | `run` writes every trial and rescoring matches; incomplete outputs round trip; finished records survive a crash; tags narrow to their fields; the report lists failures and value-only accuracy |
| `tests/eval_runtime_test.py` | a trial is a named run with its tokens; a failed trial says why; scalar and QA records keep failures, tokens, run ids and measures; older records still load; measures come from the run log; the cost block shows "–" for older records; `EVAL_MODEL` defaults to the baselines' model |
| `tests/frameworks_test.py` | Strands and LangGraph end to end against scripted fake models: search and submit, the canonical schema, reject then accept, no submission is incomplete, extraction on both |
| `tests/qa_test.py`, `tests/corpus/` | the question set and the corpus generator |

## 12. Results so far

- **Synthetic corpus, `agent` on `gpt-5.6`, 3 trials (2026-11-05):** strict
  accuracy 0.985 (dev 0.988, test 0.983); reference 1.000, null 0.027;
  0.889 on one real agreement that is not in this repository. All 10 failures are `hallucinated`: a breach notice
  reported as a cure period, an end date computed from start and term,
  silence read as "no renewal".
  (`docs/synthetic_corpus.md`, "Results".)
- **Frameworks (2026-11-10):** `agent` 0.987, `strands` 0.985, `langgraph`
  0.985 on the corpus; 0.889 each on the real agreement; the same fields fail.
  (`docs/qa_suite.md` §6.)
- **State machine regression on `gpt-5.6-luna` (2026-11-11):** 0.980 on the
  old loop, 0.981 on the state machine, with the old loop's 2 incomplete runs
  recovered. (Records: the `*@gpt-5.6-luna-e72f529/` folders, old loop;
  `agent@gpt-5.6-luna/1794398026-synthetic.jsonl` and `qa_*@gpt-5.6-luna/1794398312.jsonl`, new.)
