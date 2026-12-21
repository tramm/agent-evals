# Adding a runtime

A runtime joins the harness as an adapter: one function for a scalar case, one for a
question, and optionally a fault script. The Strands adapter is the worked example
throughout: `src/evals/frameworks.py` (`run_strands`), `src/evals/qa/frameworks.py`
(`strands_system`) and `scripts/faults/st_smoke.py`.

## The rule: hold the request equal

The harness compares runtimes, so everything a runtime does not decide must be the
same as for the others. An adapter takes these from the harness and changes none of them:

| What | Where |
|---|---|
| The system prompt and the answer-tool instruction | `PROMPT` in each `frameworks.py` (built from `SYSTEM_PROMPT` and the terminal tool's `instruction`) |
| The contract tools, with the same code and parameter descriptions | `ContractTools(index).functions()` (`src/evals/qa/tools.py`) |
| The answer schema, one inlined schema with no titles | `tool_schema(QAResponse)` / `tool_schema(ScalarTerms)` (`src/evals/framework_support.py`) |
| Validating the answer: the first valid submission is kept, an invalid one gets the validation error back (retries are bounded by the turn limit) | `Submission` (`framework_support.py`); the adapter's answer tool calls it |
| The model, output cap, timeout and retries | `src/evals/providers.py`: add one function that builds your runtime's model client from `eval_model()` and the provider |
| Turn and token limits | `AGENT_TURNS`, `AGENT_TOKENS`, `MAX_CALL_TOKENS` |

The request differences found so far came from SDK schema converters, property titles,
a forced tool choice and an example date in a field description (`docs/evals_calls_2026-11-26.md`,
`docs/qa_suite.md`). Read one raw request from your adapter before trusting a
comparison.

## 1. A scalar case

A function from a `Case` to a `Trial` (`src/evals/run_agent.py`):

| `Trial` field | What it is |
|---|---|
| `output` | the validated `ScalarTerms`, or `None` if the run did not complete |
| `failure` | why it did not complete, in words, if it did not |
| `tokens`, `cached_tokens` | input + output tokens, and input served from a cache, as the runtime reports them |
| `model_calls`, `model_time_s` | calls made and time spent in them |
| `agent_run_id` | the runtime's own run id, if it has one, so a surprising answer can be traced |

Register it in `SystemFactory` (`src/evals/systems.py`) with an import inside the
function, as `run_strands` does, so the harness imports without your SDK installed.
Then `python -m evals.run scalars --system <name>`.

## 2. A question

A factory from the corpus to a `QASystem` whose `run` takes a `QARecord` and returns a
`QAResult` (`src/evals/qa/systems.py`). `QAResult` carries what `Trial` does, plus:
- `retrieved`, the sections the agent's tools returned (`ContractTools.seen`), for retrieval recall;
- `tool_calls`, counts per contract tool;
- `cache_write_tokens`, where the provider reports cache writes.

`result(...)` in `src/evals/qa/frameworks.py` builds one from a response, the tools and
a `Measures`.

Register the factory in `SYSTEMS` (`src/evals/qa/systems.py`). Then:

```sh
uv run python -m evals.qa.run --system <name> --trials 5
```

Catch only the errors that mean "this run did not complete" (rate limits after their
retries, the runtime's step limit, an unparseable answer) and return them as
`failure`. Anything else is a bug in the adapter and should raise.

## 3. Rescoring

Every trial is written to `src/evals/runs/<system>[@model]/<seconds>-<pid>.jsonl`
before it is scored. Rescore without model calls, and compare with the other systems
in one report:

```sh
uv run python -m evals.qa.run --report src/evals/runs/qa_<name>@<model>/*.jsonl src/evals/runs/qa_agent@<model>/<file>.jsonl
```

A retry of an incomplete run fills only that run's slot, for the same system.

## 4. Fault cases (optional)

One script per runtime in `scripts/faults/`, driving the same scripted trajectory:
look up a term, send a notice that needs approval and is not idempotent, finish.
Each phase is a separate process, and a kill is `SIGKILL`:

| Phase | What the script does |
|---|---|
| `start` | run until the approval request (or the end) |
| `approve` / `reject` | answer the open request |
| `resume` | continue the run from a new process, as the runtime's docs say to |
| `summary` | print what the run holds, changing nothing |

Take the scripted model, the kill points and the effect log from `faults_common.py`:
- `next_step` decides from the messages it is sent;
- `maybe_kill` kills at the named points;
- `effect` records each send with `fsync`, which is what the counts come from.

Configure the runtime as its documentation recommends for durability. Add the script
to `RUNTIMES` in `run_cases.py`, then run `scripts/faults/run_smoke.sh`. The table it
prints gains a row per case for your runtime. `docs/fault_injection.md` explains what
each case tests.
