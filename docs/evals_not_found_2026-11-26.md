# `not_found` fixes, measured against the baseline (2026-11-26)

Baseline: [evals_baseline_2026-11-26.md](evals_baseline_2026-11-26.md)
(`gpt-5.6-luna`, 3 trials). Each change is run on the dev questions (25) first.

| Change | Commit | What it does |
|---|---|---|
| 1. Prompt | `dc34a5b` | `SYSTEM_PROMPT`: a contract missing from the collection is `not_found`; a contract matches only if both parties match; `not_found` is submitted as an answer |
| 2. No give-up | `a1cdc79`, `af67972` | QA's `TERMINAL` sets `allow_cannot_complete=False` and `allow_needs_input=False`; the answer tool offers only `completed` (new `TerminalToolConfig` settings in the runtime) |

## Result: the 2×2 (dev, 3 trials, `gold`, `rag`, `agent`)

Correct answers out of 75 runs per system; an incomplete run counts as wrong
(`all runs`). Strands and LangGraph do not use the runtime's answer tool, so change 2
does not apply to them (their prompt-only results are under step 1).

| System | Baseline | Prompt only | No give-up only | Both |
|---|---|---|---|---|
| `gold` | 60 (0.800) | 59 (0.787) | 61 (0.813) | **64 (0.853)** |
| `rag` | 37 (0.493) | 40 (0.533) | 44 (0.587) | **44 (0.587)** |
| `agent` | 63 (0.840) | 61 (0.813) | 61 (0.813) | 63 (0.840) |
| Total of 225 | 160 | 160 | 166 | **171** |

- **No give-up does the work for `gold` and `rag`:** incomplete runs drop to 0. `rag`'s
  give-ups mostly become correct answers on traps (qa-024, qa-025, qa-026) or `missed`
  where search never found the section (qa-003, qa-024), which is a retrieval problem.
- **The prompt only helps once giving up is gone:** on its own it is neutral (160 → 160).
  With no give-up it adds 5 (166 → 171), mostly on `gold`, which now gets qa-050 right
  in 2 of 3 trials, where before it hallucinated or gave up.
- **Our agent does not improve (63 in both cells).** Its remaining problem is
  matching: on qa-050, without the give-up, it answers for "Navkar Housekeeping
  Services LLP" (HHH with the old prompt, HHC with the new one). Its other incompletes
  are the 10-turn cap on list and negative questions (qa-041, qa-046).
- **The four cells against the frameworks on dev, all runs:** `agent` with both changes
  63, `strands` 64 and `langgraph` 67 (prompt only, the same rules).
- Five points over 225 runs on one dev split is modest. Confirm on the 26 test questions
  before treating it as settled.

### Confirmed on the test questions (26, 3 trials)

The branch as it stands: the new prompt, no give-up, and for our agent the answer tool in
strict mode (`qa_agent_strict`, see [evals_calls_2026-11-26.md](evals_calls_2026-11-26.md)).
Against the baseline's test half, correct of 78 runs, incomplete counted as wrong:

| System | Baseline | Now | Incomplete (baseline → now) |
|---|---|---|---|
| `gold` | 70 | 70 | 2 → 0 |
| `rag` | 50 | 52 | 1 → 0 |
| `agent` → `agent_strict` | 64 | **69** | 2 → 0 |
| `strands` | 67 | 67 | 3 → 2 |
| `langgraph` | 63 | 66 | 0 → 0 |
| Total of 390 | 314 | **324** | 8 → 2 |

- **qa-051 (the held-out missing-contract question) is fixed in every system:** CCC in all
  five, where the baseline had ICI, HHC, HHI, CHC and HHH.
- **No question type got worse.** Temporal, the one the both-parties rule could hurt: our
  agent CWC → CCC on qa-040, LangGraph WCC → CCC on qa-038, Strands one trial lost
  (qa-040 CCC → WCC). No `missed` answers on temporal questions.
- **Losses are small and of known kinds:** `gold` qa-042 (list) CCC → WCW, `rag` qa-013
  CCC → MMC (search), Strands out of turns twice (qa-042, qa-045).
- **Strict answer tool:** first answer rejected in 0 of 78 runs; 3.99 calls and 5.5 s per
  run, against Strands 4.09 and 5.3 s and LangGraph 3.03 and 4.6 s.

Files (`src/evals/runs/`): `qa_gold@gpt-5.6-luna/1795708526-69367.jsonl`,
`qa_rag@gpt-5.6-luna/1795708557-69485.jsonl`,
`qa_agent_strict@gpt-5.6-luna/1795708585-69544.jsonl`,
`qa_strands@gpt-5.6-luna/1795708694-69750.jsonl`,
`qa_langgraph@gpt-5.6-luna/1795708799-69925.jsonl`.

### A first attempt that did not test the change

The first cell runs used `a1cdc79`, which removed `cannot_complete` but left
`needs_input`. That is offered to any agent without an input tool, and Luna gave up
through it instead (12 of 225 runs ended `INPUT_NEEDED`). `af67972` closes it. Those
runs were discarded; the table uses the reruns.

Files (`src/evals/runs/`):

| Cell | `gold` | `rag` | `agent` |
|---|---|---|---|
| No give-up only | `qa_gold@gpt-5.6-luna/1795695830-45807.jsonl` | `qa_rag@gpt-5.6-luna/1795695856-45876.jsonl` | `qa_agent@gpt-5.6-luna/1795695883-45934.jsonl` |
| Both | `qa_gold@gpt-5.6-luna/1795696013-46201.jsonl` | `qa_rag@gpt-5.6-luna/1795696041-46286.jsonl` | `qa_agent@gpt-5.6-luna/1795696066-46340.jsonl` |

The "no give-up only" cell ran `af67972` with the step 1 prompt line reverted in the
working tree (not committed).

## Step 1: prompt only (dev, 3 trials)

75 runs per system. `all runs` counts an incomplete run as wrong.

| System | All runs: baseline → step 1 | Correct | Hallucinated | Missed | Incomplete |
|---|---|---|---|---|---|
| `gold` | 0.800 → 0.787 | 60 → 59 | 11 → 9 | 0 → 0 | 1 → 4 |
| `rag` | 0.493 → 0.533 | 37 → 40 | 12 → 9 | 9 → 12 | 7 → 5 |
| `agent` | 0.840 → 0.813 | 63 → 61 | 7 → 10 | 0 → 0 | 3 → 3 |
| `strands` | 0.853 → 0.853 | 64 → 64 | 7 → 10 | 0 → 0 | 2 → 1 |
| `langgraph` | 0.813 → 0.893 | 61 → 67 | 8 → 6 | 0 → 0 | 2 → 0 |

**Not a clear win.** Correct answers went from 325 to 331 of 375, mostly LangGraph,
which is within noise on 25 questions. Hallucinations barely moved (45 → 44).

- **qa-050 (contract not in the collection)** improved:
  - `rag` HHH → CCC; `langgraph` CHH → CCC;
  - `agent` III → CHH: it no longer gives up, but still takes "Navkar Housekeeping
    Services LLP" for "Navkar Facility Services";
  - `gold` HHH → III: on such questions it sees only the directory of parties, says
    the text "was not provided" and gives up.
- **qa-026 (effective date that depends on an undefined deployment date)** got worse
  in three systems: `agent` CCC → CHH, `strands` HCC → HHH, `gold` CHH → HHH. Each
  answered a distractor date (2024-09-15).
- **Give-ups remain on our runtime:** `gold` 4, `rag` 5, `agent` 3. Change 2 targets these.
- **The forced last turn gets no retry:** the agent's two qa-041 incompletes are
  rejected answers on turn 10 (Luna named the fields `Answer`/`Evidence`), so the
  run ended "turn budget exceeded".

Letters: C correct, W wrong, M missed, H hallucinated, I incomplete; one per trial.

Files (`src/evals/runs/`):
- `qa_gold@gpt-5.6-luna/1795694708-43066.jsonl`
- `qa_rag@gpt-5.6-luna/1795694738-43178.jsonl`
- `qa_agent@gpt-5.6-luna/1795694765-43243.jsonl`
- `qa_strands@gpt-5.6-luna/1795694901-43540.jsonl`
- `qa_langgraph@gpt-5.6-luna/1795695013-43790.jsonl`

To rescore on dev: `uv run python -m evals.qa.run --split dev --report <file>`.

## Step 2: no give-up

Results are in the 2×2 above. Before it, a smoke test (agent, qa-025 and qa-050, 2
trials) confirmed that OpenAI accepts the narrowed answer tool: qa-025 was correct
twice, and qa-050 was answered with a wrong value (15 days) twice instead of giving up.
