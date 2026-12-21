# Baseline: `gpt-5.6-luna`, 3 trials (2026-11-26)

**Question.** Where does every system stand on the current code, before any
prompt or tool change, so that the next changes can be measured against it?

**Method.**

- **Code:** `main` at `15d92f2` (PR #10: accuracy over all runs, eval logs at the
  repo root). Prompt, tools, answer envelope, turn caps and last-turn forcing are as
  they were for the 2026-11-10 and 2026-11-11 runs.
- **Model:** `EVAL_MODEL=gpt-5.6-luna` for every system.
- **Scope:** QA `gold`, `rag`, `agent`, `strands` and `langgraph` on all 51 questions;
  scalars `agent`, `strands` and `langgraph` on the 25 synthetic contracts and on
  one real agreement that is not in this repository. 3 trials each. QA `full` was skipped (it costs the most and says the
  least about the runtime).
- **Run:** one system at a time, about 19 minutes in all. No rate-limit errors.
- **Cost:** about 6.8M tokens measured (QA and the scalar agent). Strands and
  LangGraph report no tokens on the scalar suite. Scaled from the 2026-11-11 run's
  about $1, this run cost about $2.
- **Smoke test first:** two QA agent questions confirmed that run logs land in the
  repo's `runs/evals/` and that record run ids match the log files. The smoke records
  were deleted.

`accuracy` counts completed runs. `all runs` also counts each incomplete run as
wrong.

## QA (51 questions × 3 trials)

| System | Accuracy | All runs | Retrieval | Cited | Incomplete | Tokens / run | Elapsed / run |
|---|---|---|---|---|---|---|---|
| `gold` | 0.867 | 0.850 | 1.000 | 0.915 | 3 | 12.4k | 1.5 s |
| `rag` | 0.600 | 0.569 | 0.625 | 0.618 | 8 | 2.2k | 1.3 s |
| `agent` | 0.858 | 0.830 | 0.930 | 0.940 | 5 | 9.6k | 5.3 s |
| `strands` | 0.885 | 0.856 | 0.944 | 0.956 | 5 | 9.4k | 4.5 s |
| `langgraph` | 0.821 | 0.810 | 0.916 | 0.930 | 2 | 6.0k | 3.7 s |

## Scalars (3 trials)

| System | Synthetic (25 contracts) | All runs | Incomplete |
|---|---|---|---|
| `agent` | 0.981 | 0.981 | 0 |
| `strands` | 0.982 | 0.982 | 0 |
| `langgraph` | 0.979 | 0.953 | 2 |

On the real agreement, all three agents scored 0.889, missing the same field; its records are not published.

## Findings

1. **The scalar suite is stable.** Our agent repeats the 2026-11-11 scores exactly
   (0.981 on the corpus, 0.889 on the real agreement, 0 incomplete). The three frameworks are within 0.3 points.
2. **Strands' QA lead comes from `cannot_complete`.** Over all runs, Strands has 4
   more correct answers than our agent (131 against 127). The no-such-contract
   questions account for 5 of them:
   - qa-050: our agent 0/3, giving up through `cannot_complete` every time; Strands 3/3.
   - qa-051: our agent 0/3; Strands 2/3.

   On the other 49 questions our agent has one more correct answer than Strands.
   Strands and LangGraph get the bare `QAResponse` schema, so they cannot give up
   and must answer `not_found`. The give-up reasons are like "the collection contains
   an agreement with Amrutdhara Healthcare Private Limited and [another provider]".
3. **Each framework fails to finish in its own way:**
   - our runtime (`gold`, `rag`, `agent`): every incomplete run is a
     `cannot_complete` give-up. Most are on `not_found` questions. `rag`'s also
     include questions its search missed (qa-003, qa-024, qa-027).
   - `strands`: all 5 hit the 10-turn cap, mostly on list questions (qa-041, qa-042).
     It has no forced last turn.
   - `langgraph`: 2 "no valid structured response" on qa-035 in QA. 2 scalar runs
     (ifm-0025, ifm-0301) with no reason recorded: the scalar framework systems
     do not save one.
4. **Against 2026-11-11 (1 trial):** `gold` 0.898 → 0.867, `rag` 0.617 → 0.600,
   `agent` 0.878 → 0.858. One trial against three, so within noise.

## Next

Judge these against this baseline, on dev first:

- the prompt says that a contract missing from the collection is answered `not_found`;
- the three agents get the same answer envelope;
- the scalar framework systems record why a run did not complete.

## Files

Run records (`src/evals/runs/`):

| System | File |
|---|---|
| QA `gold` | `qa_gold@gpt-5.6-luna/1795692966-39290.jsonl` |
| QA `rag` | `qa_rag@gpt-5.6-luna/1795693026-39415.jsonl` |
| QA `agent` | `qa_agent@gpt-5.6-luna/1795693078-39507.jsonl` |
| QA `strands` | `qa_strands@gpt-5.6-luna/1795693283-39889.jsonl` |
| QA `langgraph` | `qa_langgraph@gpt-5.6-luna/1795693459-40228.jsonl` |
| Scalars `agent`, synthetic | `agent@gpt-5.6-luna/1795693602-40485.jsonl` |
| Scalars `strands`, synthetic | `strands@gpt-5.6-luna/1795693788-40921.jsonl` |
| Scalars `langgraph`, synthetic | `langgraph@gpt-5.6-luna/1795693945-41267.jsonl` |

The same folders hold the 2026-11-11 one-trial files. Rescore a baseline by naming its
file, not with a wildcard over the folder, for example:
`uv run python -m evals.qa.run --report src/evals/runs/qa_agent@gpt-5.6-luna/1795693078-39507.jsonl`.
The run logs for this baseline are in the main checkout's `runs/evals/` (git-ignored).
