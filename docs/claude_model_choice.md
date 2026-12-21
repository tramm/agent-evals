# Which Claude model the eval run used

_Written 30 Nov 2026 for the run on Claude (`docs/evals_claude_2026-11-30.md`). The
adapter itself is described in the tether repository
([tether](https://github.com/tramm/tether), `docs/anthropic_adapter.md`), and what the models accept, checked live, in
[tether](https://github.com/tramm/tether), `docs/anthropic_probe_2026-11-30.md`._


| Model | Price per MTok (in / out) | Forced `tool_choice` (`any` / `tool`) | Thinking |
|---|---|---|---|
| `claude-haiku-5-5` | $0.10 / $0.50 (prompts up to 100K tokens) | accepted | on by default; `{"type": "disabled"}` accepted at effort `high` or below |
| `claude-sonnet-5-5` | $2 / $10 | **400** | cannot be disabled (`between_tools` only) |
| `claude-opus-5-5` | $4 / $20 | **400** | cannot be disabled |

**Decided (30 Nov, work plan Part 3 revised): `claude-haiku-5-5`, thinking disabled.** This is a constraint, not a free choice: it is the only current Claude model that accepts both a forced tool choice and thinking off.
- It is the small model, the counterpart of `gpt-5.6-luna`.
- With thinking disabled, the request matches the Luna runs (`reasoning_effort=none`).
- Forced tool choice still works. This runtime forces the terminal tool on the last turn, and LangChain's structured output forces a tool on every turn.

**Why not the other current models:**
- **Sonnet 5.5 and Opus 5.5 reject forced tool choice** with a 400. This runtime's last turn works there only through the downgrade (step 5 of the plan), and LangGraph would have to run as its `langgraph_auto` variant. The three requests would then no longer be equal, so it is a different experiment, parked with a trigger.
- **Thinking:**
  - Opus 5.5 cannot run with thinking off at any effort level.
  - Sonnet 5.5 can turn thinking off, but only as `thinking: {type: "between_tools"}` at effort `high` or below. The plan's first wording ("Sonnet 5.5 rejects both") is corrected here: the blocker on Sonnet 5.5 is forced tool choice and the unequal LangGraph setup, not thinking.
- **Previous-generation models** (`claude-sonnet-5`, `claude-opus-5`) accept forcing, but the run is meant to be on a current model; they add nothing that Haiku 5.5 does not test, at 20 to 50 times the price.
- **The downgrade is still exercised:** step 11 marks Haiku 5.5 as rejecting forcing and runs about 10 questions with a turn limit of 3, so the last turn is reached on purpose. On the full run no question reaches it (0 of 51 on Luna).

**Follow-up for steps 3 to 8:** the code committed so far (`f0b8320`, `8d83725`) sends no `thinking` setting from any of the three systems, so Sonnet 5.5's default would apply. Step 7 adds `thinking: {type: "disabled"}` for all three (the adapter, Strands' `params`, `ChatAnthropic(thinking=...)`).
- **Confirmed live (step 4, [tether](https://github.com/tramm/tether), `docs/anthropic_probe_2026-11-30.md`):**
  - Haiku 5.5 accepts a forced tool with thinking disabled **and** with thinking on; the "rejected with thinking on" expectation was wrong for this model.
  - Sonnet 5.5 rejects forced tool choice and `thinking: disabled` (400s quoted in the note), and accepts `between_tools`.
  - Stored assistant turns, thinking blocks included, replay unchanged.
  - The Nova failure mode (text or markup instead of a tool call) did not appear in 40 runs.
  - A spend-cap 429 is told from a rate-limit 429 by `error.details.error_code == "enforced_spend_limit_reached"` in the body (the API reference; built 1 Dec, §4). Not observed live.

**A finding for the write-up, not for this part:** the newest Claude models reject forced tool choice. A runtime that ends a run by forcing a tool (this one on its last turn, LangGraph on every turn) needs another way there: `auto`, an instruction, and a check that the call was made.
