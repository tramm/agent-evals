# Eval work, 2026-11-26: from a baseline to a faster, more accurate QA agent

One day of work on the cross-contract question set (QA suite) and the scalar extraction
suite, comparing this runtime's agent with Strands and LangGraph. Every number below is
`gpt-5.6-luna`, 3 trials, unless marked otherwise. The whole day cost about $9 in model
calls.

**Bottom line.** Against the morning's baseline, the final state on `main`, run at 5
trials on all 51 questions (section 14), gives our agent:

| | Baseline | Final |
|---|---|---|
| Accuracy (incomplete counted wrong) | 0.830 | **0.863** |
| Held-out test half | 0.821 | **0.885** |
| Incomplete runs | 5 | **0** |
| First answers rejected | 35% | **0%** |
| Calls and time per run | 3.8 calls, 5.3 s | 4.0 calls, 5.7 s (no significant change) |

Every system on this runtime improved or held, and the three agents now end under the
same rules. The changes, each measured on its own:

1. the prompt says how to answer about a contract missing from the collection;
2. the answer tool offers no way to give up;
3. its first answer is no longer rejected for misnamed keys. Strict mode fixed that
   first (section 10). The final setup fixes the cause instead (section 13): tool
   schemas carry no property titles, which Luna was copying as keys, and date fields
   state their format. Strict mode is off again.

Detailed docs: [baseline](evals_baseline_2026-11-26.md),
[`not_found` fixes](evals_not_found_2026-11-26.md),
[model calls and strict mode](evals_calls_2026-11-26.md).

## Contents

1. [Reporting: accuracy over all runs, and logs that survive](#1-reporting-accuracy-over-all-runs-and-logs-that-survive)
2. [The baseline](#2-the-baseline)
3. [`cannot_complete`: who can give up, and how it is scored](#3-cannot_complete-who-can-give-up-and-how-it-is-scored)
4. [The `not_found` fixes, measured as a 2×2](#4-the-not_found-fixes-measured-as-a-22)
5. [Why some runs take 10 turns](#5-why-some-runs-take-10-turns)
6. [Do the frameworks fail the same questions?](#6-do-the-frameworks-fail-the-same-questions)
7. [Parallel tool calls](#7-parallel-tool-calls)
8. [Input tokens per call](#8-input-tokens-per-call)
9. [Calls and time for every framework; LangGraph's `tool_choice`](#9-calls-and-time-for-every-framework-langgraphs-tool_choice)
10. [Strict mode for the answer tool](#10-strict-mode-for-the-answer-tool)
11. [Confirmation on the test questions](#11-confirmation-on-the-test-questions)
12. [Strict mode as the QA default](#12-strict-mode-as-the-qa-default)
13. [No schema titles, ISO dates, and strict mode off](#13-no-schema-titles-iso-dates-and-strict-mode-off)
14. [Final results: 5 trials on all 51 questions](#14-final-results-5-trials-on-all-51-questions)
15. [What is left](#15-what-is-left)
16. [Where everything is](#16-where-everything-is)

## Background

The QA suite asks 51 plain-language questions (25 dev, 26 test) over a 25-contract
synthetic corpus. The system has to find the right contract and section, then answer
with a typed value and citations. Systems:

| System | What it sees |
|---|---|
| `gold` | only the right contracts (perfect retrieval) |
| `rag` | the top 8 BM25 passages, one answering call |
| `agent` | this runtime; tools `list_contracts`, `search_contracts`, `read_section`; 10 turns |
| `strands`, `langgraph` | the same agent on Strands 1.64 and LangGraph (LangChain 1.3) |

Answers are scored `correct`, `wrong`, `missed` (said `not_found` when there was an
answer) or `hallucinated` (gave a value when the answer was `not_found`).

## 1. Reporting: accuracy over all runs, and logs that survive

**Why.** Accuracy counted completed runs only. A run that gave up (`cannot_complete`) left
the denominator, so a system that gives up on hard questions looks more accurate.
Separately, the run logs of the 2026-11-11 regression were lost: their path was
`./runs/evals`, relative to where the eval started, which was a worktree since deleted.

**What we did** (PR #10, merged):

- an `all runs` accuracy in both suites that counts an incomplete run as wrong (the old
  figure stays, so earlier results remain comparable);
- the QA report also shows accuracy by trial, an `incomplete` column and a per-question
  histogram;
- eval logs go to the repo's `runs/evals`, wherever the eval starts; `EVAL_LOGS_DIR`
  moves them.

**Results** (rescored, no model calls):

| | Accuracy | All runs |
|---|---|---|
| `gpt-5.6` agent / Strands / LangGraph | 0.889 / 0.895 / 0.873 | 0.889 / 0.889 / 0.856 |
| Luna gold / rag / agent (2026-11-11) | 0.898 / 0.617 / 0.878 | 0.863 / 0.569 / 0.843 |

Counting incomplete runs, our agent and Strands tie on `gpt-5.6`. A two-question smoke
test confirmed the logs now land in `runs/evals/` and match each record's run id.

## 2. The baseline

**Why.** No run existed on the current runtime (the event-sourced state machine, with
compare-and-append and per-run leases) at more than one trial. The baseline fixes a
reference before any prompt or tool change.

**What we did** (PR #11, merged). Every system, 3 trials, prompt and tools unchanged:
QA `gold`, `rag`, `agent`, `strands`, `langgraph` on all 51 questions; scalars `agent`,
`strands`, `langgraph` on the 25 synthetic contracts and on one real agreement (not in this repository). About 19 minutes
and $2. QA `full` (all 25 contracts in one prompt) was skipped: it costs the most and
says the least about the runtime.

**Results.**

| QA system | Accuracy | All runs | Retrieval | Incomplete |
|---|---|---|---|---|
| `gold` | 0.867 | 0.850 | 1.000 | 3 |
| `rag` | 0.600 | 0.569 | 0.625 | 8 |
| `agent` | 0.858 | 0.830 | 0.930 | 5 |
| `strands` | 0.885 | 0.856 | 0.944 | 5 |
| `langgraph` | 0.821 | 0.810 | 0.916 | 2 |

Scalars: agent 0.981, Strands 0.982, LangGraph 0.979 on the synthetic contracts; all
0.889 on the real agreement. The scalar agent repeats the 2026-11-11 scores exactly.

## 3. `cannot_complete`: who can give up, and how it is scored

**What we found.**

- `cannot_complete` is the runtime's way for a model to give up: an outcome of the
  terminal tool's envelope (`outcome`, `payload`, `reason`). It is not part of the
  question set or its answer schema.
- Only our agent has it. Strands and LangGraph get the bare `QAResponse` as their answer
  tool, so they must answer, and say `not_found` when they cannot find something.
- Our agent used it mostly on exactly the questions whose answer is `not_found`:
  - qa-050 (a contract not in the collection): 0 of 3 correct, against Strands 3 of 3;
  - qa-051: 0 of 3, against Strands 2 of 3.

  The give-up reasons read like "the collection contains an agreement with Amrutdhara
  Healthcare… but not with [the named provider]": the right conclusion, through the
  wrong channel.
- Strands' QA lead in the baseline (4 more correct answers) is entirely these two
  questions. On the other 49, our agent had one more correct answer.
- The scalar suite has the same scoring rule but is not affected: its runs on this
  runtime never give up (`not_stated` is always available).

**The last-turn forcing** (the last turn must call the answer tool) fired on 16 of 78
scalar runs, the retry after a rejected first answer, all of which completed, and on 1 of
51 QA agent runs. It does not prevent giving up: `cannot_complete` is an outcome *inside*
the forced tool.

## 4. The `not_found` fixes, measured as a 2×2

**Two changes**, each measured on the 25 dev questions:

1. **Prompt.** `SYSTEM_PROMPT` said only "`not_found` when the contracts do not state the
   answer". It now says that a contract missing from the collection is also `not_found`,
   that a contract matches only if both its Client and its Service Provider match, and
   that `not_found` is submitted as an answer. Shared by all five systems.
2. **No give-up.** New runtime settings on `TerminalToolConfig`:
   - `allow_cannot_complete=False` leaves `cannot_complete` out of the envelope and the
     last-turn notice;
   - `allow_needs_input=False` leaves `needs_input` out too.

   QA's answer tool sets both, so it offers only `completed`. This makes our agent end
   under the same rules as Strands and LangGraph.

**A first attempt that did not work.** Removing only `cannot_complete` left `needs_input`,
which the runtime offers to any agent without an ask-the-user tool. Luna gave up through it
instead: 12 of 225 runs ended `INPUT_NEEDED`. The QA test had registered the tool
differently from the agent and missed it. Fixed with `allow_needs_input`; the test now
registers the tool as the agent does. The flawed runs were discarded.

**Step 1: the prompt alone, on all five systems.** Not a clear win: correct answers 325 to
331 of 375, hallucinated answers 45 to 44. qa-050 improved for `rag` and LangGraph;
qa-026 (an effective date that depends on an undefined deployment date) got worse in
three systems. LangGraph's 0.893 looked like a lead, but 4 of its 6 extra correct answers
came from flaky structured-output failures in its baseline and one swinging list question.

**The 2×2** (`gold`, `rag`, `agent`; correct of 75 per system, incomplete counted wrong):

| System | Baseline | Prompt only | No give-up only | Both |
|---|---|---|---|---|
| `gold` | 60 | 59 | 61 | **64** |
| `rag` | 37 | 40 | 44 | **44** |
| `agent` | 63 | 61 | 61 | 63 |
| **Total of 225** | 160 | 160 | 166 | **171** |

- No give-up does most of the work for `gold` and `rag`: their incomplete runs drop to 0.
- The prompt adds 5 more, but only once giving up is gone.
- Our agent did not improve. Its remaining errors were two other things, found next:
  wrong-contract matches on qa-050, and correct answers lost on the forced last turn.

## 5. Why some runs take 10 turns

**What we found.** Our agent's incomplete runs with both changes were not give-ups. On
qa-041 and qa-046 the forced last answer was **correct** but sent as `Answer` instead of
`answer`; the runtime rejected it, and with no turn left the run ended "turn budget
exceeded".

Why those runs got to turn 10:

- **qa-041** ("Which agreements give no period to cure a material breach?") must check all
  25 contracts. It made 8 searches and no reads. Each search returns 5 passages, with heavy
  repetition (ifm-0006, ifm-0300 and ifm-0101 came back 4 times each).
- **qa-046** (a bank guarantee that no contract states) must prove absence. It found the
  contract on turn 2, then searched for "bank guarantee" in it 4 times, read 2 sections,
  and tried `"guarantee" OR "security"` (BM25 has no OR).

**Cause:** the tools, the same for every framework. There is no way to read a whole
contract, page through search results or skip contracts already seen.

## 6. Do the frameworks fail the same questions?

**Mostly yes.** In the baseline each agent fails 11 to 12 questions, and every pair shares
8 of them (about 70%). The shared failures are model, prompt or tool problems:

- notice-vs-cure traps (qa-001, qa-014, qa-029: all HHH);
- precedence (qa-008, Annexure I never opened: all WWW);
- list coverage (qa-042, qa-043).

The differences each have a framework-specific cause:

| Question | Agent / Strands / LangGraph | Cause |
|---|---|---|
| qa-050, qa-051 | III, HHI / CCC, CHC / CHH, HHH | our agent gives up; LangGraph mismatches the contract |
| qa-035 | CCC / CCC / CII | LangGraph structured-output failures |
| qa-041, qa-042 | – / CIC, IIW / – | Strands hits the turn cap (no forced last turn) |

Under the same rules on dev (new prompt, no agent can give up), Strands and LangGraph fail
mostly a subset of our agent's questions.

## 7. Parallel tool calls

**Question.** LangGraph used about half the tokens of our agent on list and absence
questions. Is it making several tool calls per turn?

**Settings:** none of the three sets `parallel_tool_calls`, so all get OpenAI's default
(allowed). One real difference: LangChain's structured output binds `tool_choice="any"`,
so LangGraph's model must call a tool on every turn.

**Behaviour:** Luna almost never makes parallel calls.

| | Responses with more than one tool call |
|---|---|
| Our runtime (1,988 responses) | 0.9% (up to 18 calls in one, all run) |
| Strands (31 responses) | 3 |
| LangGraph (26 responses) | none |

So parallel calls do not explain LangGraph's savings.

## 8. Input tokens per call

**Method.** We patched the OpenAI SDK's `create` (sync and async, with streaming) to record
each request's size and the response's usage, identically for all three frameworks, on
qa-046 and qa-041.

**Result: per call, the three are the same within about 5%.**

| | Call 1 input | Call 2 input | Tool definitions |
|---|---|---|---|
| Our runtime | 898 | 1,866 | 4,464 chars |
| Strands | 862 | 1,806 | 3,449 chars |
| LangGraph | 820 | 1,605 | 3,158 chars |

Our runtime pays two small extras:

- about 40 to 80 tokens per call for the answer tool's envelope;
- about 25 tokens per tool result, sent as a JSON-quoted string where the others send
  plain text.

LangGraph's token count was checked against the client (43,622 recorded against 43,313
input measured, plus output). The totals differ because of **the number of calls**.

## 9. Calls and time for every framework; LangGraph's `tool_choice`

**What we built.**

- Strands and LangGraph, in both suites, record tokens, cached tokens, model calls and
  model time, as this runtime does, also for runs that did not finish:
  - Strands from its event-loop metrics (model time falls back to its cycle durations,
    since its OpenAI provider reports no latency);
  - LangGraph from a callback that counts and times each chat-model call.
- The scalar framework systems now record why a run did not complete (they recorded
  nothing before).
- Every agentic system records calls per contract tool; the QA report shows them.
- `langgraph_auto`: LangGraph with `tool_choice="auto"`.

**Result** (dev, 3 trials, per run):

| System | Calls | Elapsed | Tokens | Lists | Correct (of 75) | Incomplete |
|---|---|---|---|---|---|---|
| `agent` | 5.31 | 7.6 s | 16.0k | 0.93 | 63 | 3 |
| `strands` | 4.31 | 5.9 s | 12.5k | 0.93 | 61 | 5 |
| `langgraph` (`any`) | 3.32 | 4.5 s | 7.3k | 0.19 | 65 | 0 |
| `langgraph_auto` | 4.09 | 5.4 s | 11.2k | 0.63 | 63 | 5 |

**Not noise.** The same system asked the same question 3 times varies by about 0.4 calls.
The gaps are 1 to 2 calls in the same direction on most questions:

- agent > Strands on 22 of 25 questions (p < 0.001);
- Strands > LangGraph on 20 of 25 (p < 0.001);
- LangGraph `auto` > `any` on 18 of 25 (p < 0.001);
- LangGraph `auto` and Strands are level (p = 0.08).

**Causes.**

- **Our agent's extra call: its first answer was rejected in all 75 runs.** Luna sent
  `Answer`/`Evidence`, the schema's property titles, as the keys. This grew with the day's
  changes: 35% of baseline runs, 61% with the new prompt, 100% once the envelope offered
  only `completed`. The two schemas differ only in that `outcome` enum (checked).
- **LangGraph's saving: `tool_choice="any"`.** Forced to call a tool, it rarely lists the
  contracts first and goes straight to a search. With `auto` it matches Strands, and 5 runs
  ended with a text reply and no answer.
- **Elapsed time follows calls:** about 1.4 s per model call in every framework. Our
  runtime's own overhead is about 0.1 s per run (7.6 s elapsed, 7.5 s in model calls).

**Why Luna changes the case** (not measured directly): the conversation primes "Answer"
(every goal starts `Question:` and the prompt has an `Answer format:` heading), which fits
`Answer` being capitalised far more often than `Evidence`. The nested `payload` also pins
the key down less than top-level fields do, and without strict mode the schema guides
the model but does not constrain it.

## 10. Strict mode for the answer tool

**What we built.**

- `TerminalToolConfig.strict`, off by default: both OpenAI adapters (Chat Completions,
  Responses) send the terminal tool in strict mode, where the model can only produce
  arguments that match the schema.
- `strict_schema` rewrites the schema for strict mode's rules:
  - every object closed, with every property required (the optional ones were already
    nullable);
  - no defaults;
  - `oneOf` turned into `anyOf`, with no `discriminator`;
  - `const` turned into a one-value `enum`;
  - regex lookarounds dropped. OpenAI rejected the first live call because pydantic's
    `Decimal` pattern has one; pydantic still checks the value.

**Result** (dev, 3 trials):

| | Calls | Elapsed | Tokens | First answer rejected | Correct (of 75) | Incomplete |
|---|---|---|---|---|---|---|
| `agent` | 5.31 | 7.6 s | 16.0k | 75 of 75 | 63 | 3 |
| **`agent`, strict** | **4.17** | **5.8 s** | **11.2k** | **0 of 75** | **65** | **0** |
| `strands` | 4.31 | 5.9 s | 12.5k | – | 61 | 5 |
| `langgraph` | 3.32 | 4.5 s | 7.3k | – | 65 | 0 |

- 1.13 fewer calls (fewer on 23 of 25 questions), now level with Strands (p = 0.80).
- 24% faster, 30% fewer tokens.
- No answers lost on the forced last turn.

## 11. Confirmation on the test questions

**Why.** Every change was chosen on dev. The 26 test questions were never tuned against,
and they contain question types dev lacks: precedence, temporal, and the second
missing-contract question.

**Result** (correct of 78 per system, incomplete counted wrong):

| System | Baseline | Now | Incomplete (baseline → now) |
|---|---|---|---|
| `gold` | 70 | 70 | 2 → 0 |
| `rag` | 50 | 52 | 1 → 0 |
| `agent` (strict) | 64 | **69** | 2 → 0 |
| `strands` | 67 | 67 | 3 → 2 |
| `langgraph` | 63 | 66 | 0 → 0 |
| **Total of 390** | 314 | **324** | 8 → 2 |

- **qa-051 (held-out missing-contract question)** is correct in all 15 runs (5 systems × 3
  trials), where the baseline had ICI, HHC, HHI, CHC and HHH.
- **No question type got worse.** Temporal, the one the both-parties rule could hurt:
  agent CWC → CCC (qa-040), LangGraph WCC → CCC (qa-038), Strands one trial lost.
  No `missed` answers on temporal questions.
- **Small, known losses:** `gold` qa-042 (list) CCC → WCW, `rag` qa-013 CCC → MMC
  (search), Strands out of turns twice.
- **Strict answer tool:** 0 of 78 first answers rejected; 3.99 calls and 5.5 s per run
  (Strands 4.09 and 5.3 s; LangGraph 3.03 and 4.6 s).

## 12. Strict mode as the QA default

QA's answer tool is now strict for every system on this runtime (`gold`, `full`, `rag`,
`agent`), and the separate `qa_agent_strict` system is gone (its result files still
rescore). A smoke test of `gold`, `rag` and `agent` with the new default on 3 questions:
all accepted, none incomplete. Strict mode is OpenAI-only; on Bedrock the tool is sent as
before. (Reverted in section 13: the cause of the rejections turned out to be the schema
titles, and removing them works without strict mode, on any provider.)

## 13. No schema titles, ISO dates, and strict mode off

**Why.** A parked item (`docs/parked.md`) noted that tool schemas still carry a `title`
on every property, which costs tokens on every call. Pydantic derives the title from the
key (`answer` becomes `"Answer"`), and Luna's misnamed keys were exactly those titles.
The scalar baseline shows it most clearly: its 4 rejected answers used `Effective Date`,
`End Date`, `Term Months` and `Invoice Day Of Month`, words nothing in that prompt primes.

**What we did.**

- No `title` keyword in any tool schema, for all three frameworks:
  - in the runtime's tool schemas (`Tool.normalize`, via `drop_titles`);
  - in `tool_schema`, which feeds Strands and LangGraph. It keeps the root title,
    which LangChain uses as the structured-output tool's name.

  A property *named* `title` is kept.
- Date answer fields state their format: `IsoDate` (`src/evals/types.py`), "ISO date,
  YYYY-MM-DD", used by QA's `OnDate.value` and by the scalars' `effective_date` and
  `end_date`. All three frameworks get it, since each builds its schema from the same
  models.
- QA's answer tool is no longer strict. `TerminalToolConfig.strict` stays available.

**Step 1: titles, with and without strict mode** (QA agent, dev, 3 trials):

| Setup | First answer rejected | Calls | Tokens | Odd dates | Correct (of 75) |
|---|---|---|---|---|---|
| Titles, not strict (before section 10) | 75 of 75 (misnamed keys) | 5.31 | 16.0k | 0 | 63 |
| Titles, strict | 0 | 4.17 | 11.2k | 0 of 11 | 65 |
| **No titles, not strict** | **2** (prose dates) | **4.17** | 11.6k | 0 of 12 | 64 |
| No titles, strict | 0 | 4.04 | 10.1k | **4 of 12** | 63 |

Scalar agent (25 contracts × 3): titles 4 of 75 rejected (all title names), 1.05 calls;
no titles **0 of 75**, 1.00 calls.

- **Titles were the cause.** Without them, misnamed keys disappear even without strict
  mode, on any provider.
- **That exposed a second weakness: date format.**
  - Not strict: the 2 remaining rejections were dates written as the contract writes
    them ("15 September 2024"), then resent correctly.
  - Strict: 4 of 12 dates had garbled years: 1509-09-15, 1623-02-16 and 1650-02-16.
    The year starts with the day (15, 16). Luna starts a day-first date and strict
    mode forces those digits into the year. No other run today had an odd date
    (0 of 39).

**Step 2: a date description with an example.** "ISO date, YYYY-MM-DD, e.g. 2025-02-16"
lowered the QA agent to 59 and then 62 of 75 (two runs). On qa-004 it answered the
original 15 days in 4 of 6 trials, after 60 in all 28 earlier trials. qa-004's
Amendment No. 1 takes effect on 23 April 2025, after the example date. The agent saw
the amendment in its search results but answered as if the example were today. Strands
was already 2 of 3 on qa-004 before; LangGraph was 3 of 3 both times. The example was
removed.

**Step 3: the final setup** (no titles, "ISO date, YYYY-MM-DD", not strict; dev, 3
trials):

| QA | Correct (of 75) | Incomplete | First answer rejected | Calls | Odd dates |
|---|---|---|---|---|---|
| **`agent`** | **67** | 0 | **0 of 75** | 4.28 | 0 of 10 |
| `strands` | 60 | 5 (turn cap, as before) | – | – | 0 of 11 |
| `langgraph` | 64 | 1 | – | – | 0 of 10 |

| Scalars (25 × 3) | Accuracy | Incomplete | First answer rejected |
|---|---|---|---|
| `agent` | 0.984 | 0 | 0 of 75 (was 4) |
| `strands` | 0.982 | 0 | – |
| `langgraph` | 0.979 | 0 (2 in the baseline) | – |

- **The agent's 67 is its best dev score of the day** (the earlier runs: 63 to 65). qa-004
  is back to 60 in all 3 trials.
- **Strands' 60** is its usual turn-cap failures (it has no forced last turn). LangGraph's
  64 is within its range (63 to 67).
- **Not yet confirmed on the test questions** in this final setup: test was last run
  with strict mode and titles (section 11).
- **Resuming:** dropping titles changes every tool schema, so the registry hash in run
  logs changes. A run waiting for an approval or an answer when this ships cannot be
  resumed after it, as with any tool change.

Files (`src/evals/runs/`):

| Step | Files |
|---|---|
| 1 | `qa_agent@gpt-5.6-luna/1795709579-71713` (no titles, strict), `qa_agent@gpt-5.6-luna/1795709859-72254` (no titles, not strict), `agent@gpt-5.6-luna/1795709681-71922` (scalars) |
| 2 | QA: `qa_agent@…/1795710854-74211`, `qa_agent@…/1795711352-75255`, `qa_strands@…/1795710960-74403`, `qa_langgraph@…/1795711073-74609`. Scalars: `agent@…/1795711162-74769`, `strands@…/1795711328-75141`, `langgraph@…/1795711476-75540` |
| 3 | QA: `qa_agent@…/1795711652-75939`, `qa_strands@…/1795711769-76149`, `qa_langgraph@…/1795711868-76966`. Scalars: `agent@…/1795711958-77138`, `strands@…/1795712128-77459`, `langgraph@…/1795712269-77701` |

## 14. Final results: 5 trials on all 51 questions

**Why.** Everything above was measured at 3 trials, mostly on one half of the questions.
This is the final state on `main` (`3aa3436`: the new prompt, no give-up, no schema
titles, ISO dates, strict off), on all 51 questions at 5 trials, against the morning's
baseline (3 trials, section 2). 1,275 runs, about 18 minutes and $3.

**Accuracy** (incomplete runs counted wrong):

| System | All 51: baseline | All 51: final | Dev: baseline → final | Test: baseline → final | Incomplete (final) |
|---|---|---|---|---|---|
| `gold` | 0.850 | 0.847 | 0.800 → 0.808 | 0.897 → 0.885 | 0 |
| `rag` | 0.569 | **0.608** | 0.493 → 0.560 | 0.641 → 0.654 | 0 |
| **`agent`** | 0.830 | **0.863** | 0.840 → 0.840 | 0.821 → **0.885** | **0** (was 5) |
| `strands` | 0.856 | 0.847 | 0.853 → 0.808 | 0.859 → 0.885 | 10 |
| `langgraph` | 0.810 | **0.871** | 0.813 → 0.896 | 0.808 → 0.846 | 0 |

**Our agent by question type** (baseline 3 trials → final 5 trials):

| Type | Baseline | Final | Note |
|---|---|---|---|
| no_such_contract | 0.000 (4 of 6 gave up) | **0.700** | the `not_found` fixes |
| temporal | 0.889 | **1.000** | no regression from the both-parties rule |
| negative | 0.933 | **1.000** | |
| definition | 0.952 | **1.000** | |
| trap | 0.870 | 0.852 | the notice-vs-cure traps, unchanged |
| list | 0.583 | 0.600 | tool coverage, unchanged |
| precedence | 0.000 | 0.000 | Annexure I never opened, unchanged |
| amendment | 1.000 | **0.600** | qa-004, see below |

**Rejections, dates, cost:**

- **First answers rejected:** our agent 0 of 255, against 53 of 153 (35%) in the baseline.
- **Odd dates:** 0 in all five systems (110 date answers).
- **Per run:**

  | System | Calls | Elapsed | Tokens |
  |---|---|---|---|
  | Our agent, baseline | 3.84 | 5.3 s | 9.6k |
  | **Our agent, final** | **4.02** | **5.7 s** | **10.4k** |
  | Strands | 4.14 | 4.7 s | 11.1k |
  | LangGraph | 3.08 | 4.1 s | 6.5k |

  Against the baseline, our agent's cost has not changed significantly (+0.18 calls,
  p = 0.15). It is level with Strands (−0.12 calls, p = 1.0). The baseline was cheap
  partly because 5 runs gave up early. The 5.31 calls of section 9 was an intermediate
  state, when every first answer was rejected.

**Findings.**

1. **Our agent gained 3.3 points overall and 6.4 on the held-out test half,** with no
   incomplete runs and no rejected answers, at the same cost. The gain is where the
   fixes aimed: questions about contracts not in the collection, negative, definition.
2. **LangGraph gained the most (+6.1 points).** It benefits from the prompt fix and its
   structured output failed less (0 incomplete, was 2).
3. **Strands held** (0.856 → 0.847). Its 10 incomplete runs are its turn cap: it has no
   forced last turn.
4. **The three agents are close:** 0.847 to 0.871. The order varies by half (on test our
   agent and Strands tie at 0.885). The shared failures (traps, precedence, lists) are
   the same as in the morning.
5. **qa-004 (amendment) is still unreliable:** 3 of 5 here. Both wrong trials listed
   the contracts, searched, and answered from Article 1 without reading the amendment,
   although it was in the search results. The example date of section 13 explains at
   most part of it.

Files (`src/evals/runs/`): `qa_gold@gpt-5.6-luna/1795713219-79590.jsonl`,
`qa_rag@gpt-5.6-luna/1795713315-79764.jsonl`, `qa_agent@gpt-5.6-luna/1795713399-79919.jsonl`,
`qa_strands@gpt-5.6-luna/1795713765-80594.jsonl`,
`qa_langgraph@gpt-5.6-luna/1795714067-81112.jsonl`.

## 15. What is left

In rough order of value for effort:

1. **`tool_choice="any"` in our runtime** for agents that always end with the answer tool:
   LangGraph's remaining advantage of about 1 call per run (it skips the contract listing).
2. **Better tools, for every framework** (the cause of the 10-turn runs and most list
   failures):
   - read a whole contract, or list its sections;
   - search that skips contracts already seen, or returns more passages.
3. **Amendments:** qa-004 answers from the body when the amendment is in its search
   results (2 of 5). A prompt line on supersession, or a tool that shows a contract's
   amendments, could fix it; measure on dev.
4. **A retry for a rejected forced last answer.** No titles and stated date formats make
   this rare; it would still help when a value fails validation.
5. **The shared hard questions:**
   - notice-vs-cure traps (qa-001, qa-014, qa-029);
   - precedence (qa-008, Annexure I);
   - wrong-contract matches by party name (qa-050).
6. **A `gpt-5.6` run** of the final state, to compare with the 2026-11-10 baselines.
7. **Small harness items:**
   - the QA report groups splits by a question's last tag;
   - LangGraph's structured output still fails now and then (qa-035);
   - Strands has no forced last turn (its 10 incomplete runs).

## 16. Where everything is

| What | Where |
|---|---|
| Reporting changes, log path | PR #10 (merged) |
| Baseline results and doc | PR #11 (merged), [evals_baseline_2026-11-26.md](evals_baseline_2026-11-26.md) |
| Prompt fix, no give-up, metrics, strict mode, no titles, ISO dates, all later results | PR #12 (merged) |
| Final 5-trial results (section 14) | PR #13 |
| `not_found` 2×2 and test confirmation | [evals_not_found_2026-11-26.md](evals_not_found_2026-11-26.md) |
| Calls, tokens, `tool_choice`, strict mode | [evals_calls_2026-11-26.md](evals_calls_2026-11-26.md) |
| Run records | `src/evals/runs/<system>@gpt-5.6-luna/` (file names in each doc) |
| Run logs | the main checkout's `runs/evals/` (git-ignored) |

Rescore any file without model calls, e.g.
`uv run python -m evals.qa.run --split test --report src/evals/runs/qa_agent_strict@gpt-5.6-luna/1795708585-69544.jsonl`.
