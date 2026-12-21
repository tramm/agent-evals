# Why the agents differ in model calls (2026-11-26)

**Question.** On the same questions, with the same model, prompt and tools, LangGraph used
about half the tokens of our agent and Strands. Per-call input is the same in all three
(within about 5%), so the difference is the number of calls. Is that systematic or noise,
and where does it come from?

**Method.** `gpt-5.6-luna`, the 25 dev questions, 3 trials, on this branch: the new
`not_found` prompt and, for our agent, the answer tool offering only `completed`. Every
system now records model calls, model time, tokens and calls per contract tool. Four
systems:

- `agent`: our runtime;
- `strands`;
- `langgraph`: LangChain's structured output, which binds `tool_choice="any"`, so the
  model must call a tool on every turn;
- `langgraph_auto`: the same with `tool_choice="auto"`, as our runtime and Strands use.

## Results (per run)

| System | Calls | Elapsed | Tokens | Searches | Reads | Lists | Correct (all runs) | Incomplete |
|---|---|---|---|---|---|---|---|---|
| `agent` | 5.31 | 7.6 s | 16.0k | 1.81 | 0.68 | 0.93 | 63 / 75 | 3 |
| `strands` | 4.31 | 5.9 s | 12.5k | 1.79 | 0.81 | 0.93 | 61 / 75 | 5 |
| `langgraph` | 3.32 | 4.5 s | 7.3k | 1.61 | 0.55 | 0.19 | 65 / 75 | 0 |
| `langgraph_auto` | 4.09 | 5.4 s | 11.2k | 1.88 | 0.71 | 0.63 | 63 / 75 | 5 |

On all 51 questions at 5 trials (1 Dec, `qa_langgraph_auto@gpt-5.6-luna/1796116662-45914.jsonl`), `langgraph_auto` used 4.2 calls, 6.2 s and 11.3k tokens per run, with 10 of 255 runs incomplete (9 at the recursion limit, 1 with no valid structured response). The final runs of the other three, also 255 each: `agent` 4.0 calls and 10.4k tokens, 0 incomplete; `strands` 4.1 and 11.1k, 10 incomplete; `langgraph` 3.1 and 6.5k, 0 incomplete.

**Not noise.** One system's 3 trials of the same question differ by about 0.4 calls. The
gaps between systems are 1 to 2 calls, in the same direction on almost every question:

| Paired by question | Mean difference | 95% CI | Same direction on | Sign test |
|---|---|---|---|---|
| `agent` − `strands` | +1.00 | [+0.75, +1.21] | 22 of 25 | p < 0.001 |
| `strands` − `langgraph` | +0.99 | [+0.59, +1.43] | 20 of 25 | p < 0.001 |
| `langgraph_auto` − `langgraph` | +0.77 | [+0.36, +1.24] | 18 of 25 | p < 0.001 |
| `strands` − `langgraph_auto` | +0.21 | [−0.12, +0.53] | 15 of 25 | p = 0.08 |

On a question that needs one search, our agent takes exactly 4 calls, Strands 3 and
LangGraph 2, run after run.

## Where the calls go

1. **Our agent, one extra call per run: its first answer is always rejected.** In all 75
   runs, Luna's first `submit_answer` names the payload fields `Answer`/`Evidence` (their
   schema titles), the runtime rejects it, and the next call sends `answer`/`evidence`.
   The frameworks receive the bare `QAResponse` at the top level and do not do this.
   It grew with this branch's changes: first answers rejected in 53 of 153 baseline runs
   (35%), 46 of 75 with the prompt change (61%), and 75 of 75 once the envelope offered
   only `completed`. Only the `outcome` enum differs between those schemas (checked);
   everything else is identical, nesting and titles included.
2. **LangGraph against Strands: `tool_choice`.** With `"any"`, LangGraph rarely lists the
   contracts first (0.19 lists per run, against 0.93) and goes straight to a search.
   With `"auto"` it lists more (0.63), uses 0.77 more calls, and is no longer
   distinguishable from Strands (+0.21, p = 0.08). `"auto"` also ended 5 runs with a
   text reply and no answer, which `"any"` cannot do.
3. **Elapsed time follows calls:** about 1.4 s per call in every framework.

So the order agent > Strands > LangGraph in calls is the rejected first answer (agent) plus
the forced tool choice (LangGraph). Accuracy is about the same in all four (61 to 65 of 75).

## Fix: the answer tool in strict mode

(After this experiment, strict mode was briefly QA's default and `qa_agent_strict`
became plain `qa_agent`. It is off again: dropping the schema titles fixes the cause
without it ([evals_work_2026-11-26.md](evals_work_2026-11-26.md), section 13). The
result files keep the old name.)

`qa_agent_strict` sends the same answer tool in OpenAI strict mode
(`TerminalToolConfig(strict=True)`), so the model cannot produce arguments that fail
the schema. Same questions, 3 trials:

| System | Calls | Elapsed | Tokens | First answer rejected | Correct (all runs) | Incomplete |
|---|---|---|---|---|---|---|
| `agent` | 5.31 | 7.6 s | 16.0k | 75 of 75 | 63 / 75 | 3 |
| **`agent_strict`** | **4.17** | **5.8 s** | **11.2k** | **0 of 75** | **65 / 75** | **0** |
| `strands` | 4.31 | 5.9 s | 12.5k | – | 61 / 75 | 5 |
| `langgraph` | 3.32 | 4.5 s | 7.3k | – | 65 / 75 | 0 |

- **The extra call is gone:** 1.13 fewer calls than `agent` (fewer on 23 of 25 questions),
  and now level with Strands (−0.13, 95% CI [−0.47, +0.17], p = 0.80).
- **No more lost last-turn answers:** 0 incomplete, against 3. A correct answer on the
  forced last turn can no longer be rejected for its key names.
- **Accuracy is unchanged or slightly better:** 65 of 75, the same as LangGraph.
- **What is left against LangGraph (+0.85 calls)** is `tool_choice`: our agent still
  lists the contracts first in most runs (0.88 lists per run, against 0.19).

Strict mode needed one schema change: OpenAI rejects regex lookarounds, which pydantic's
`Decimal` pattern has, so `strict_schema` drops such patterns (pydantic still validates).

## What follows

- **The rejected first answer is the cheapest fix:** one wasted call per run, 25 to 35% of
  the agent's calls on easy questions. It is also what loses correct answers on the forced
  last turn (qa-041, qa-046), where there is no call left to resend. Options, to measure:
  - send the answer tool flat (`outcome`, `answer`, `evidence`, `reason` at the top level)
    instead of under `payload`;
  - drop the property titles from the tool schema, which Luna copies as key names;
  - a retry after a rejected forced last answer.
- **`tool_choice="any"` is worth trying in our runtime**, and in Strands, for agents that
  always end with the answer tool: it removes a list call and text replies. It needs the
  runtime to accept that the model can never answer in plain text.
- **Strands' model time** was recorded as 0 in this run (its OpenAI provider reports no
  latency). It now falls back to the sum of its cycle durations, which also include
  millisecond tool calls.

## Files

`src/evals/runs/`:
`qa_agent@gpt-5.6-luna/1795698474-51560.jsonl`,
`qa_strands@gpt-5.6-luna/1795698618-51867.jsonl`,
`qa_langgraph@gpt-5.6-luna/1795698732-52075.jsonl`,
`qa_langgraph_auto@gpt-5.6-luna/1795698819-52230.jsonl`,
`qa_agent_strict@gpt-5.6-luna/1795708164-68599.jsonl`.
