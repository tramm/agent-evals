# Parking: the eval harness

Open items for the harness, the corpus and the evals. Not commitments; evaluate before
doing. The runtime's are in the tether repository ([tether](https://github.com/tramm/tether), `docs/parked.md`).

## Next up
- [ ] Regression extras, if wanted: QA `full` and a second QA trial on
      `gpt-5.6-luna`, or a `gpt-5.6` run comparable with the 2026-11-10
      baselines (docs/evals_regression_2026-11-11.md).
- [ ] Evals: definition dependency covers 2 of 8 documents
      (docs/synthetic_corpus.md, "Decisions"); deferred to a decision.

## Evals cleanup
Carried over from docs/evals_todo.md (2026-10-15 gap list, removed 2026-11-11):
the rest of it is done (case records and `load_cases`, run.py fixes, 1-based
trials, `--trials`/`--golden`/`--report`, rescoring from records, clause-number
citations, reference and null calibration).
- [ ] Systems record what produced a result: `describe` is empty for every
      system (no model, budgets, `max_turns`, prompt or schema hash on the
      records; the `@model` label covers only the model). `SystemFactory` can
      be a plain `dict[str, System]`.
- [ ] `run_agent.py` has ~70 lines of commented-out code.
- [ ] `scalars/score.py`: `FieldOutcome` is not frozen; `is_same_section` →
      `same_section`; `Verdict` members are CamelCase (`Correct`, `Wrong`) where
      the first spec had `CORRECT`, `WRONG_VALUE` — part of the naming pass.
- [ ] Stray empty `src/evals/scalars/scorer/` folder (only `__pycache__`).

## Models
- [ ] Claude Sonnet 5.5 and Opus 5.5 in the evals. The runtime's last turn works
      there through the forcing downgrade, but thinking cannot be turned off on
      Opus 5.5 (and only as `between_tools` on Sonnet 5.5), so the adapter's
      thinking setting and replayed thinking blocks are exercised; a probe ran
      both ([tether](https://github.com/tramm/tether), `docs/anthropic_probe_2026-11-30.md`). Trigger: a run is wanted on
      either model.
- [ ] The comparison on those models is a different experiment: LangGraph would
      run as its `langgraph_auto` variant (forced tool choice is rejected), so
      the three requests are no longer equal. Report it separately if run.
