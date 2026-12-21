# Regression: state machine vs the old loop (2026-11-11)

**Question.** Does the new agent runtime (the event-sourced state machine,
PR #3) answer as well as the loop it replaced?

**Method.** Same model, same harness, old and new code side by side.

- **Model:** `gpt-5.6-luna` for both sides. It's cheap, it's the same family as the
  `gpt-5.6` baselines, and it uses the same OpenAI Chat Completions path.
- **Old code:** commit `e72f529`, the eval code before the state machine, with its
  hard-coded model set to Luna.
- **New code:** `main` plus `EVAL_MODEL=gpt-5.6-luna`.
- **Scope:** scalars at 3 trials; QA gold, rag and agent at 1 trial. QA `full`
  (the whole corpus per question) was skipped: it costs the most and says the least
  about the runtime.
- **Cost:** roughly $1 for everything.

Results are in `src/evals/runs/<system>@gpt-5.6-luna/` (new code) and
`src/evals/runs/<system>@gpt-5.6-luna-e72f529/` (old code). Re-report any file with
`--report`.

## Scalars

| Suite | Measure | Old code | New code |
|---|---|---|---|
| Synthetic (25 contracts × 3) | accuracy (value and citation) | 0.980 | 0.981 |
| | incomplete runs | 2 | 0 |
| | elapsed mean / median | 2.47 s / 2.09 s | 2.54 s / 2.08 s |
| One real agreement, not published (1 × 3) | accuracy | 0.889 | 0.889 |
| | elapsed mean | 2.71 s | 2.83 s |

Both versions make the same mistakes on the same fields:
- 3 invented effective and end dates;
- 6 invented material-breach cure periods;
- 1 wrong payment term;
- on the real agreement, the breach-cure clause missed in every trial.

New code only, from its measures: 1.2 model calls and about 11k tokens per run, 87% of the input cached.

## QA (51 questions, 1 trial)

| System | Old: correct / accuracy | New: correct / accuracy | Retrieval (old → new) | Cited (old → new) | Incomplete (old / new) |
|---|---|---|---|---|---|
| gold | 43 / 0.896 | 44 / 0.898 | 1.000 → 1.000 | 0.974 → 0.923 | 3 / 2 |
| rag | 27 / 0.600 | 29 / 0.617 | 0.625 → 0.625 | 0.611 → 0.622 | 6 / 4 |
| agent | 41 / 0.820 | 43 / 0.878 | 0.914 → 0.955 | 0.923 → 0.974 | 1 / 2 |

New code only: gold uses 1.0 model calls and 12.3k tokens per run, rag 1.0 calls and 2.2k
tokens, and the agent 3.8 calls, 9.3k tokens and 5.2 s per run.

## Findings

1. **No regression.** Accuracy is equal or slightly better on every suite. With one
   trial, differences of 1–2 questions are noise.
2. **Recovery from schema errors.** Luna sometimes names answer fields by their display
   label (`"Effective Date"`, `"Answer"`), and the answer tool rejects the call. Both
   runtimes return that error to the model:
   - new code: 15 such errors in the scalars and 14 in the QA agent, all corrected on
     the next call and logged as warnings;
   - old code: the same errors printed as tracebacks, with 2 scalar runs left
     incomplete.
3. **Incomplete runs give their reason now.** In both versions, an "incomplete" QA run
   is the model giving up through the answer tool (`cannot_complete`), mostly on trap
   questions (a missing deployment date, an agreement not in the collection). The new
   records say why; the old ones say only `FAILED`.
4. **Speed is the same.** The event log adds no visible latency.
5. **Earlier cost estimates for the agent were too high.** On Luna the QA agent used
   about 9k tokens per question, not the 40–150k estimated for `gpt-5.6`.

## Harness issue found and fixed

Result files were named by the second they started, so two runs started in the same
second wrote one shared file. Files are now named `<seconds>-<pid>.jsonl`. The mixed
scalar files from this run were split by suite (`-synthetic`, and one for the real agreement, since removed).
