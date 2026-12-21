# Decisions: the eval harness

Each decision with its reasons and what would make us revisit it. The runtime's own
decisions are in the tether repository ([tether](https://github.com/tramm/tether), `docs/decisions.md`).

## Eval trials run as named agents on the tether runtime, each with its own log
Each eval trial on this runtime is one named agent run (the system id is the
agent's name), logged under `runs/evals/<system>/` and filed in `done/` like
any run. The run record keeps the run's id, tokens, cached tokens, model
calls and model time, and why an incomplete run stopped. A surprising score
can then be traced to the exact model calls behind it, with the same tools
(`run_status`, `messages_sent`) used for any other run.
Revisit when: eval runs are too many to keep every log — keep logs for
incomplete and wrong answers only.

## The eval model is a setting, and a run on another model is labelled with it
`EVAL_MODEL` picks the model for every system (this runtime, Strands,
LangGraph), defaulting to the baselines' model (`gpt-5.6`). A run on any
other model is saved and reported as `<system>@<model>`, in its own folder,
so it can never be mixed into a baseline by accident. Result files are named
`<seconds>-<pid>.jsonl`, so two runs started in the same second do not
share a file.
Revisit when: a run varies more than the model (prompt, settings) — then the
label needs those too, or a run manifest.

## Every eval report ends with cost and latency
Both reports print, per system, runs, elapsed and model time, model calls,
tokens and cached tokens. A change is judged on what it costs as well as on
accuracy (the state machine regression compared both). Fields a record does
not have (older files, systems that do not report them) show as "–".
Revisit when: prices differ enough between models that tokens alone mislead
— add a price table.
