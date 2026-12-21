# The three agents on Claude, 30 Nov 2026

**Question.** Does the adapter work end to end, and do the three agents behave
alike on a second model family? Not a new accuracy ranking: this is one trial,
and at one trial a difference of a few questions is noise.

**Setup** (work plan Part 3; design in [tether](https://github.com/tramm/tether), `docs/anthropic_adapter.md`):
- **Model:** `claude-haiku-5-5`, thinking disabled for all three systems, the counterpart of the `gpt-5.6-luna` runs.
- **Requests held equal across the three:** the same prompt, tools (one canonical schema), turn limit (10), per-call cap (6,000), and the same top-level automatic prompt caching.
- **Run:** 51 questions, 1 trial, the three systems one after another in about four minutes.
- **Records:** `src/evals/runs/<system>@claude-haiku-5-5/`; rebuild any report with `--report`.

    EVAL_PROVIDER=anthropic EVAL_MODEL=claude-haiku-5-5 EVAL_THINKING=disabled \
      uv run python -m evals.qa.run --system {agent,strands,langgraph} --trials 1

## Results

| System | Correct / accuracy, completed runs | Accuracy, all runs | Incomplete | Model calls per run | Tokens per run (cached) | Cost, 51 runs |
|---|---|---|---|---|---|---|
| This runtime | 46 / 0.902 | 0.902 | 0 | 3.5 | 21.8k (13.8k) | $0.070 |
| Strands | 48 / 0.941 | 0.941 | 0 | 3.5 | 19.9k (12.3k) | $0.05 to $0.07 |
| LangGraph | 39 / 0.886 | 0.765 | 7 | 4.8 | 38.0k (28.7k) | $0.06 to $0.25 |

- **Cost** is at Haiku 5.5's prices (per million tokens: input $0.10, output $0.50, cache read $0.01, cache write $0.125).
  - This runtime's figure is exact, from the per-call usage in its run logs.
  - The framework records do not separate input from output tokens, so their cost is a range: the rest priced all as input, or all as output.
  - LangGraph's range is wider because its cache writes were not recorded in this run (a meter bug, fixed after the run: LangChain reports writes per cache lifetime and zeroes the generic field). Its token totals are right.
  - The whole run cost well under half a dollar.
- **Tokens** do not compare one-to-one with the Luna runs: the tokenisers differ. Compare model calls, and cost in money.
- **Cached tokens** depend on run order. The three systems send the same system prompt and tools, so a system that runs later can read a prefix an earlier one wrote.

**The same questions fail on all three, as on Luna:**
- `qa-008` (precedence; the answer is in an annexure none of them opens) is wrong for all three. It was 0 of 5 for all three on Luna.
- `qa-014` (a trap question) fails for all three.
- The other misses differ by system: this runtime `qa-016, 029, 043`; Strands `qa-042`; LangGraph `qa-001, 016, 023, 029` and its incomplete runs.

**LangGraph's 7 incomplete runs** all hit its recursion limit (`GraphRecursionError`, 10 turns): the three list questions (`qa-041, 042, 043`), three negative ones (`qa-046, 048, 049`) and `qa-014`.
- LangChain's structured output in its tool form (`ToolStrategy`, which we pass so the answer is a tool call) sends `tool_choice="any"` on every call (`langchain/agents/factory.py`, LangChain 1.3.14). Some tool must be called, so the model cannot stop by answering in text, but it need not be the answer tool. On Claude it kept calling contract tools instead. Given a bare schema, LangChain would use the provider's native structured output where the model supports it, and that does not force a tool.
- On Luna the same forcing gave LangGraph *fewer* calls than the other two (3.08 against 4.0); here it gives more (4.8 against 3.5) and the only incomplete runs.

## LangGraph without the forced tool (1 Dec)

The same run for LangGraph as its `langgraph_auto` variant (`tool_choice="auto"`
in place of the `"any"` that `ToolStrategy` sends, as the other two systems
send), on 1 Dec, same model and settings:

| LangGraph | Accuracy, completed runs | Incomplete | Model calls per run | Tokens per run (cached, written) |
|---|---|---|---|---|
| Forced tool (30 Nov) | 0.886 | 7 | 4.8 | 38.0k (28.7k, not recorded) |
| `auto` (1 Dec) | 0.941 | 0 | 3.7 | 20.4k (12.7k, 7.1k) |

- **The forcing caused all of LangGraph's difference.** Without it, LangGraph matches the other two in calls (3.5 to 3.7) and tokens (about 20k), has no runs stopped at the step limit, and misses the two shared questions (`qa-008`, `qa-014`) plus one list question (`qa-041`).
- **The cache-write column is recorded again,** with the meter fix.
- **Same day, not the same window:** this run is a day after the other three; the requests are otherwise identical.

Record: `src/evals/runs/qa_langgraph_auto@claude-haiku-5-5/1796109368-42340.jsonl`.

## Token counts, checked by hand (1 Dec)
My runtime used 21.8k tokens per run on Claude against 10.4k on Luna, with fewer calls
(3.5 against 4.0). To check the meter, I took one run, `qa-002` trial 1 (run
`1.0_a9f46502…`, 2 calls), and compared the log with the raw API usage:

| Call | `input_tokens` | cache read | cache write | Recorded input (sum) | Output |
|---|---|---|---|---|---|
| 1 | 4 | 0 | 2,465 | 2,469 | 105 |
| 2 | 2 | 2,465 | 1,490 | 3,957 | 169 |

The run total, 2,469 + 105 + 3,957 + 169 = 6,700, matches the run record. Recorded input
is uncached + cache read + cache write, so it is comparable with OpenAI's `input_tokens`,
which also includes cached tokens.

The counting is right; Claude simply counts more tokens for the same request. I
captured the first request each adapter builds for `qa-002`. Both carry the same system
prompt, question and four tools: within 3% in characters (Claude 5,525, Luna 5,630).
Anthropic's `count_tokens` gives 2,469 for the Claude request, exactly what the log
recorded. A fresh Luna run of the same question
(`qa_agent@gpt-5.6-luna/1796117276-47181.jsonl`) used 829 input tokens on its first
call. That is three times fewer for the same content.

Where Claude's 2,469 go, by `count_tokens` with and without each part:

| Part | Tokens |
|---|---|
| System prompt and question | 548 |
| Tool use, added once when any tool is sent | about 290 |
| `submit_answer` schema | about 1,270 |
| `list_contracts`, `search_contracts`, `read_section` | about 80, 115, 165 |

- **The answer schema dominates.** It is about half of every Claude request before any
  contract text is added, and it is resent on every call.
- **Caching makes the cost gap smaller than the token gap.** After the first call it is
  mostly cache reads, which Anthropic bills at a tenth of the input price. This is why
  the cost line above shows $0.07 for 51 runs.
- **Luna's 829 can't be split the same way.** OpenAI offers no per-part count, so I don't
  know how it counts the same schema. I only know the total is lower.
- **Output is longer on Claude too:** 105 and 169 tokens against Luna's 14 to 51. Claude
  writes a sentence before each tool call.

## The request-level findings from the Luna work, on Claude

Two small runs put the old conditions back, this runtime's agent only, behind eval-only switches that default to the final configuration (`src/evals/env.py`, `SWITCHES`):

| Finding on Luna | The run on Claude | Result on Claude |
|---|---|---|
| With property titles in the tool schemas, Luna sent titles as keys: 35% of first answers rejected (53 of 153) | `EVAL_SCHEMA_TITLES=on` (retired 17 Dec; records in `qa_agent@claude-haiku-5-5+titles/`), the 25 dev questions, 1 trial. The schema hash differs from the main run's, so the titles were sent. | 0 of 25 first answers rejected (main run: 0 of 51) |
| With "e.g. 2025-02-16" in the date description, `qa-004` (an amendment in force from April 2025) was wrong in 4 of 6 trials | `EVAL_DATE_EXAMPLE=on`, `qa-004`, 5 trials | 5 of 5 correct |
| Forced tool choice (this runtime's last turn; LangGraph every turn) | step 11 below; the main run | Haiku 5.5 accepts it; Sonnet 5.5 and Opus 5.5 reject it (400). LangGraph's forcing gave the 7 incomplete runs above. |
| Text where the answer tool was expected (Nova; a `derive` bug, fixed) | the main run and the probe ([tether](https://github.com/tramm/tether), `docs/anthropic_probe_2026-11-30.md`) | none: 0 text-only replies in 40 probe runs and none in the main run |

Records: `src/evals/runs/qa_agent@claude-haiku-5-5+titles/`, `…+date-example/`.

So the two schema findings were properties of Luna, not of requests in general.
The fixes (no titles, no example date) cost nothing on Claude.

## The forcing downgrade, exercised

For a model that rejects a forced tool choice, the adapter sends `auto` on the
last turn and the last-turn notice still asks for the answer tool
([tether](https://github.com/tramm/tether), `docs/anthropic_adapter.md` and `docs/state_machine.md` 6.1). To reach the last
turn on purpose, this runtime's agent ran with Haiku 5.5 treated as rejecting
forcing (`EVAL_FORCED_TOOL=off`) and a turn limit of 3 (`EVAL_AGENT_TURNS=3`),
on 10 dev questions:

| Runs | Reached the last turn | Sent | The last reply | Final state |
|---|---|---|---|---|
| 10 | 8 | `auto` (recorded as `tool_choice_sent` in each run's log) | `submit_answer` in all 8; no text, no other tool | completed, all 10 |

Records: `src/evals/runs/qa_agent@claude-haiku-5-5+no-forcing+turns3/`. With
the notice alone, Haiku called the answer tool every time. In the probe, Sonnet
5.5 (where the downgrade is real) did the same once.

## What this does not show

- One trial. Accuracy differences between the systems are within noise.
- One Claude model for the main run. Sonnet 5.5 and Opus 5.5 would need thinking support in the adapter and LangGraph on its `auto` variant: parked (`docs/parked.md`).
- The spend-cap 429 was not seen. Since 1 Dec the adapters treat it as permanent, from the shape the API reference gives (`docs/decisions.md`, model API errors), and the runners stop on it; that shape is not confirmed live.
