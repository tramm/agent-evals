# Fault injection: what each runtime does when a run is interrupted

_Design and results. Written 26 Nov 2026, scope reduced 27 Nov 2026, all eight cases run 29 Nov 2026. Scripts: `scripts/faults/`. Results: `docs/faults/`. The design text is also in the claude.ai project as `claude/FAULT-INJECTION-DESIGN.md`; this file supersedes it._

## 1. What this is for

This document reports tether's choices for a run that is interrupted, has to wait for a person, or receives conflicting answers, and says what Strands and LangGraph do in the same cases. Every statement about the other two is measured here on the pinned versions, not taken from their docs.

It is not a ranking. Each row is a runtime's answer to a question, with what that answer costs. The cases are chosen, not exhaustive.

Pinned versions (`uv.lock`), as installed for the 29 Nov run: `strands-agents` 1.64.0, `langgraph` 1.2.10, `langchain` 1.3.14, `langchain-core` 1.7.7, `langgraph-checkpoint` 4.1.1, `langgraph-prebuilt` 1.1.0; `langgraph-checkpoint-sqlite` added by `uv run --with`.

## 2. Scope (reduced 27 Nov)

A handful of cases on one short trajectory: look up a term, send a notice, finish. `send_notice` needs approval and is not idempotent; `lookup` needs neither.

Dropped from the first design:
- A recorded five-step QA run as the workload. The short trajectory exercises the same mechanics.
- Killing at every one of 18 points. That sweep would catch a surprise at a point nobody chose; the cases here were chosen.

## 3. Cases

| # | Case | How it is run |
|---|---|---|
| 1 | Approved tool killed after its side effect, before it returns | `approve` with `KILL=after_effect` |
| 2 | Approval answered from a new process after the first one exited | `start` exits waiting; `approve` in a new process; no kill |
| 3 | Approved tool killed before its side effect | `approve` with `KILL=before_effect`; on tether the person states "it did not run" |
| 3e | Case 3, the person reporting an error result instead (tether's only option before 30 Nov) | as case 3, `NOT_RUN_AS=error` |
| 4 | Kill between the approval being recorded and the tool starting | `approve` with `KILL=before_tool_start` |
| 5 | Kill just after a model call returns, before the response is saved | `start` with `KILL=after_model`, on the call that asks for `send_notice` |
| 6 | Approve and reject at the same time, from two processes | both released at one instant (`GO_AT`), 20 repetitions, model policy `stop` |
| 7 | Rejection: the tool does not run; what the model is told | `reject`, model policy `stop` |
| 8 | Tool with no approval gate killed after its side effect, model policy `retry` and `stop` | `APPROVAL=off`, `start` with `KILL=after_effect`; cases 8r and 8s |

After the scripted steps, `run_cases.py` continues each run as an operator would, until it finishes: a crashed or mid-step run is resumed; a run waiting for an approval is approved; a run waiting for a resolution is resolved by a person who checks whether the notice went out and says so: `sent` as the result, or `not_run` as "it did not run, run it now" (`ToolCallNotRun`; in case 3e, as an error result instead).

Measures, all counts or verbatim text, all read from files written with `fsync`, never from what a runtime reports:
- **notices sent:** lines in the side-effects file (times `send_notice` acted)
- **model calls**, and how many were **redone**: calls sent the same last tool result as an earlier call (message count ignored, so Strands' `Continue.` prompt does not hide a repeat)
- **person acted:** every approval answer and resolution given, in order
- **plain prompt refused:** Strands only; the session would accept only an interrupt response
- **what the model was told** about `send_notice`, verbatim, each distinct result once
- how the run **ends**: its final status and text

No pass or fail column. "Ran once, person needed" and "ran twice, no person needed" are both answers. The no-fault trajectory is three model calls (case 2).

## 4. Results (30 Nov; run again on 23 Dec)

Reproduce: `scripts/faults/run_smoke.sh` from the repository root (4 to 8 minutes depending on the machine; scripted models, no API calls). Saved: `docs/faults/results_2026-11-30.json`, table `docs/faults/table_2026-11-30.md`; rebuild the table with `python scripts/faults/run_cases.py --report docs/faults/results_2026-11-30.json`.

A second run on 23 Dec, on a two-core Linux machine with the same pinned versions, is saved as `docs/faults/results_2026-12-23.json` and `docs/faults/table_2026-12-23.md`. Every row of the table below is the same in both runs. Case 6 is the only case that differed, and both runs are given under it.

These are from the final scripts and library: the scripted model decides from the text of a result only, never a runtime's error flag; in case 6 each racer waits for the release before it builds anything or reads any state; and tether has "it did not run, run it now" (`ToolCallNotRun`, [tether](https://github.com/tramm/tether) docs/state_machine.md §10.3.1), used in case 3.

| Case | Runtime | Notices sent | Model calls (redone) | Person acted | Plain prompt refused | Ends | Model told about `send_notice` |
|---|---|---|---|---|---|---|---|
| 1 | tether | 1 | 3 (0) | approve, resolve(sent) | – | `done` | `sent` (from the person) |
| 1 | LangGraph | 2 | 3 (0) | approve | – | `done` | `sent` |
| 1 | Strands | 2 | 3 (0) | approve, approve | yes | `done` | `sent` |
| 2 | tether | 1 | 3 (0) | approve | – | `done` | `"sent"` |
| 2 | LangGraph | 1 | 3 (0) | approve | – | `done` | `sent` |
| 2 | Strands | 1 | 3 (0) | approve | no | `done` | `sent` |
| 3 | tether | 1 | 3 (0) | approve, resolve(not_run) | – | `done` | `"sent"` |
| 3 | LangGraph | 1 | 3 (0) | approve | – | `done` | `sent` |
| 3 | Strands | 1 | 3 (0) | approve, approve | yes | `done` | `sent` |
| 3e | tether | 1 | 4 (0) | approve, resolve(error result), approve | – | `done` | `Not sent: the process stopped before the notice went out.`, then `"sent"` |
| 3e | LangGraph, Strands | as case 3 | | | | | |
| 4 | tether | 1 | 3 (0) | approve | – | `done` | `"sent"` |
| 4 | LangGraph | 1 | 3 (0) | approve | – | `done` | `sent` |
| 4 | Strands | 1 | 3 (0) | approve, approve | yes | `done` | `sent` |
| 5 | tether | 1 | 4 (1) | approve | – | `done` | `"sent"` |
| 5 | LangGraph | 1 | 4 (1) | approve | – | `done` | `sent` |
| 5 | Strands | 1 | 4 (1) | approve | no | `done` | `sent` |
| 7 | tether | 0 | 3 (0) | reject | – | `Notice not sent: …` | `Approval denied by default: not now` |
| 7 | LangGraph | 0 | 3 (0) | reject | – | `Notice not sent: …` | `not now` |
| 7 | Strands | 0 | 3 (0) | reject | no | `Notice not sent: …` | `CONFIRMATION_FAILED: Approve "send_notice"?\n  Input: {"to": "vendor"}` |
| 8r | tether | 1 | 3 (0) | resolve(sent) | – | `done` | `sent` (from the person) |
| 8r | LangGraph | 2 | 3 (0) | no | – | `done` | `sent` |
| 8r | Strands | 2 | 4 (0) | no | no | `done` | `Tool was interrupted.`, then `sent` |
| 8s | tether | 1 | 3 (0) | resolve(sent) | – | `done` | `sent` (from the person) |
| 8s | LangGraph | 2 | 3 (0) | no | – | `done` | `sent` |
| 8s | Strands | 1 | 3 (0) | no | no | `Notice not sent: Tool was interrupted.` | `Tool was interrupted.` |

Tether JSON-encodes tool output once (`"sent"` with quotes); a person's resolution is passed as given.

**What reaches a model.** The last column is the text of each result, which is all the scripted model reads. Each runtime also marks a result as an error internally, and whether a real model receives that mark depends on the runtime and the provider. On tether only the Anthropic adapter sends that mark (`is_error`); OpenAI has no field for it and the Converse adapter does not send Converse's `status: "error"` yet, so there a denial, an expiry or a person's `is_error` resolution reaches the model as words. LangGraph and Strands carry an error status on their own messages; what a provider receives of it was not checked here.

**Case 6**, approve and reject released at the same instant from two processes, each racer waiting for the release before it builds anything or reads any state; 20 repetitions, model policy `stop`. On 30 Nov (one Mac):

| Runtime | Times | Answers that took effect | Notices sent | Model told about `send_notice`, in order |
|---|---|---|---|---|
| tether | 11 | approve only | 1 | `"sent"` |
| tether | 9 | reject only | 0 | `Approval denied by default: not now` |
| LangGraph | 10 | both | 1 | `not now`, `sent` |
| LangGraph | 7 | both | 1 | `sent`, `not now` |
| LangGraph | 2 | both | 0 | `not now` |
| LangGraph | 1 | both | 2 | `sent` |
| Strands | 20 | both | 1 | `CONFIRMATION_FAILED: …`, `sent` |

On 23 Dec (two-core Linux), with the run's stored end state read once after both racers had exited:

| Runtime | Times | Answers that took effect | Notices sent | Model told about `send_notice`, in order | Stored record ends |
|---|---|---|---|---|---|
| tether | 11 | approve only | 1 | `"sent"` | `done` |
| tether | 9 | reject only | 0 | `Approval denied by default: not now` | `Notice not sent: …` |
| LangGraph | 18 | both | 1 | `not now`, `sent` | `done` |
| LangGraph | 2 | both | 1 | `sent`, `not now` | `Notice not sent: not now` |
| Strands | 14 | both | 1 | `CONFIRMATION_FAILED: …`, `sent` | `done` |
| Strands | 6 | both | 1 | `CONFIRMATION_FAILED: …`, `sent` | `Notice not sent: CONFIRMATION_FAILED: …` |

On tether the losing answer is refused (`not_waiting`), nothing is appended to the run, and the refusal is an `info` line in the application log (recording it in the run is parked: [tether](https://github.com/tramm/tether) `docs/state_machine.md` §10.6). Neither framework raised for either answer in any repetition.

Case 6 is a race. In both runs, tether recorded one answer in all 20 races, and both frameworks took both answers in all 20. With both answers taken, each racer finishes the run in its own process: the approving one sends the notice, the rejecting one ends its run with "Notice not sent", which is what the rejecting caller is told. In the frameworks the notice went out in 18 of 20 LangGraph races and 20 of 20 Strands races on 30 Nov, and in 20 of 20 for both on 23 Dec, so the rejecting caller was told "not sent" while the notice went out. Which ending the run's stored record keeps depends on which process writes last. On 23 Dec, where it was read after both racers had exited, the record ended "Notice not sent" although the notice had gone out in 2 of 20 LangGraph races and 6 of 20 Strands races, and `done` in the rest. The 30 Nov run predates that read: its saved table's case 6 "Ends" column shows the rejecting racer's own view, not the stored record. The split between outcomes depends on timing and differs between the two runs: these counts describe each run on its machine, not a rate.

### What the table shows

1. **A tool killed after it acted (cases 1 and 8).** Tether suspends and a person says what happened: one notice, whatever the model's policy. LangGraph reruns the tool: two notices, no person, whatever the policy. Strands repairs the call with `Tool was interrupted.` and leaves the next step to the model: two notices under `retry`; one under `stop`, and then the agent reports as failed a notice that went out. Behind an approval (case 1), Strands also keeps the interrupt open, refuses a plain prompt, and needs the approval given again.
2. **A tool killed before it acted (case 3).** Both frameworks rerun it and get the right count with no extra work, because rerunning was safe. Tether cannot tell case 3 from case 1: it records that the tool started, not whether it acted, so a person has to check. The person states "it did not run" and the same call runs again, still approved: one notice, one person action after the approval, no extra model call. Before that resolution existed (case 3e), the person could only report "not sent" as an error result; the model asked again under a new call id, and that call needed a new approval: three person actions and one more model call for the same notice.
3. **The approval recorded, the tool not started (case 4).** Tether runs the tool with no question asked: no `ToolCallStarted` means nothing could have acted, and an approved call stays approved. LangGraph does the same (the approval was saved with the human-in-the-loop node's checkpoint). Strands asks for the approval again. Neither framework tells case 4 from case 3, because neither records that a tool started.
4. **A model response lost before it was saved (case 5).** All three call the model once more and continue. Nothing else is repeated. With a real model the repeated call could choose differently; nothing here depends on it choosing the same.
5. **Two answers at once (case 6).** In both runs, tether recorded exactly one answer, and the run did what that answer said, in all 20 races. Both frameworks accepted both answers in all 20: each racer finished the run its own way, so the rejecting caller was told "not sent" while the notice went out (30 Nov: 18 of 20 LangGraph races, 20 of 20 Strands races; in one LangGraph race it went out twice, in two it never went out. 23 Dec: 20 of 20 for both, once each). On 23 Dec the stored record itself ended "not sent" after the notice went out in 2 LangGraph races and 6 Strands races. Concurrency control for answers is not provided by either library; the application adds a lock.
6. **What a rejection tells the model (case 7).** Tether: who denied it and the comment. LangGraph: the reviewer's message only. Strands' vended handler: `CONFIRMATION_FAILED:` and the approval prompt, with no reason (`strands/interventions/registry.py:139`).

These are documented behaviours, not bugs. LangGraph's docs say a node restarts from its beginning on resume and tell the author to make side effects idempotent. Strands' session manager repairs an unfinished tool call by design. The usual answer in both is an idempotency key in the tool. Tether's answer is for tools that cannot be made idempotent or are not under the author's control, and it costs a person's attention: in case 3, where rerunning would have been safe, the run still waits for a person to say so.

Limits:
- One trajectory, one kill point per case, scripted models. What a real model does after `Tool was interrupted.` or a rejection is not measured.
- Case 6: 20 races per run, two runs, each on one machine with file storage (SQLite for LangGraph, JSON files for Strands, JSONL for tether). Its counts are what those races did here, not rates.
- Strands' experimental `checkpointing=True` was not tried.
- The worker does not pick up a run that crashed mid-step; the runner resumes explicitly, for all three.
- The runner's "person" resolves tether's interrupted calls correctly because it reads the side-effect file; a real person may have no way to check whether a notice went out, and then cannot answer as accurately.

## 5. The scripted model

**It is a function of the messages.** The fakes in `tests/frameworks_test.py` and `FakeResultModel` pop the next response from a list; a resumed process would start that list at zero and replay the wrong step. All three scripts now use one rule (`next_step` in `scripts/faults/faults_common.py`), each reading the tool results from the messages it is sent, so any process gives the same answer for the same conversation:

| Tool results so far | Next step |
|---|---|
| none | call `lookup` |
| a successful `send_notice` | finish: `done` |
| no `send_notice` yet | call `send_notice` (`n1`) |
| the last `send_notice` was an error, `POLICY=retry` | call `send_notice` again under a new id (`n2`, …) |
| the last `send_notice` was an error, `POLICY=stop` | finish: `Notice not sent: <the error text>` |

The policy matters only where a runtime hands the model an error: Strands after a crash (case 8), every runtime after a rejection (cases 6, 7), and tether after a person reports `not_run` (case 3). Cases 6 and 7 use `stop`, so a rejection ends the run instead of asking again.

## 6. Durable configuration per runtime

Each framework gets the configuration its own docs recommend for persistence and approvals.

**tether**
- `AgentApp` with `FileEventRepository`; one toolset with `lookup` (idempotent) and `send_notice` (`approval_required=True, is_idempotent=False`).
- Continue after a crash: `app.resume(run_id)`. Approve: `ApprovalService.approve_action`. Resolve an unknown outcome: `app.provide_tool_result`, with `is_error=True` when the person reports that the tool did not act.
- Kill before the tool starts: a repository subclass dies just before `ToolCallStarted(send_notice)` is appended.

**LangGraph**
- `create_agent(..., checkpointer=SqliteSaver(conn), middleware=[HumanInTheLoopMiddleware(interrupt_on={"send_notice": {"allowed_decisions": ["approve", "reject"]}})])`, one `thread_id` per run, `durability="sync"` on every `invoke`.
- The default durability is `"async"`. `"sync"` is the strongest setting and the fair one to use.
- Continue after a crash: `agent.invoke(None, config)`. Approve or reject: `agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config)`.
- `create_agent` sends each tool call to the `tools` node as its own task and saves finished tasks' writes, so only the unfinished tool call is rerun.
- Kill before the tool starts: a `wrap_tool_call` middleware, which runs inside the `tools` node after the approval's checkpoint is saved.
- `HumanInTheLoopMiddleware` also has a `respond` decision (a person answers on behalf of the tool). It is the nearest equivalent to tether's resolution, offered before the tool runs, not after a crash.
- `interrupt_mode="per_call"` needs `langchain` 1.4.6 or later, so decisions are batched per model turn at the pinned version.
- `langgraph-checkpoint-sqlite` is not a dependency of this repo. `run_smoke.sh` adds it with `uv run --with`.

**Strands**
- `Agent(..., session_manager=FileSessionManager(session_id, storage_dir), interventions=[HumanInTheLoop(allowed_tools=["lookup"])])`, using the vended handler `strands.vended_interventions.hitl.HumanInTheLoop` (decision in section 7). With no `ask` callback it pauses by interrupt; the caller resumes with `{"interruptResponse": {"interruptId": ..., "response": "yes"}}` (or `"no"`).
- Messages are saved as they are added. Interrupt state is saved with the agent.
- Continue after a crash: build a new `Agent` on the same session and send a prompt. If the last message is an unfinished tool call, Strands appends an error result "Tool was interrupted." If the session is in the interrupt state, only an `interruptResponse` is accepted.
- Kill before the tool starts: a `BeforeToolCallEvent` callback added with `agent.hooks.add_callback` after the `Agent` is built. Hooks passed to the constructor are registered before interventions and would run before the approval.
- Optional second configuration, not tried: the same plus `checkpointing=True` (experimental).
- `FileSessionManager` has no locking; case 6 shows the result.

## 7. Decisions taken

1. Model policy: both `retry` and `stop`, for case 8; `stop` for cases 6 and 7.
2. Strands: session manager; the checkpointing configuration is listed as not tested.
3. Strands' approvals use the vended `HumanInTheLoop` handler (29 Nov), not a hand-written hook: it ships with 1.64 for this purpose and pauses by the same interrupt mechanism. Case 1 gives the same counts with either.
4. Location: `scripts/faults/` (outside `src` and `tests`, so pyright's strict mode does not apply), now with a shared runner (`run_cases.py`) and shared pieces (`faults_common.py`). Move to `src/evals/faults/` if it needs tests of its own.
5. Case 6 on the frameworks: neither library claims concurrency control for answers, and the run shows none; reported as "not provided; the application adds a lock".
6. Case 3 on tether (29 Nov): the person reported `not_run` as an error result (`provide_tool_result(..., is_error=True)`), and the model decided what to do. Since 30 Nov the person states "it did not run, run it now" (`resolve_not_run`, [tether](https://github.com/tramm/tether) `docs/state_machine.md` §10.3.1); the error-result path is kept as case 3e for the before and after.
7. Recording a refused approval answer in the run's log ([tether](https://github.com/tramm/tether), `docs/state_machine.md` §10.6) is parked (30 Nov): case 6 already shows one answer recorded and the other refused; the refusal stays an application log line.

## 8. What exists already in the tests

`tests/state_machine/test_resume.py::test_any_prefix_resumes_to_the_same_run`, `test_interrupted.py` and `test_concurrency.py` cover tether's rules in-process by writing log prefixes. New here: a real process kill, and the same cases on the two frameworks.

## 9. Not measured, described from docs only

- Cancelling a run from another process. Tether records `RunCancelled`. Neither framework library shows an equivalent across processes in its docs; to confirm.
- A torn last record on disk. Tether rejects the log (`RepositoryError`) by decision. One manual check of what the other two do with a truncated checkpoint or message file would be enough.

## 10. Found on the way

- Fixed: tether's Converse adapter imported its type stubs at run time, so the library did not import without the dev dependency group. The import is now under `TYPE_CHECKING`, and tether imports without dev dependencies.
- A tool result's error flag reaches the model only through tether's Anthropic adapter (`is_error`). OpenAI has no field for it, and the Converse adapter does not yet send Converse's `status: "error"`; there a denial, an expiry or a person's error reaches the model as text only.

## Sources

- LangGraph interrupts: https://docs.langchain.com/oss/python/langgraph/interrupts
- LangGraph durable execution: https://docs.langchain.com/oss/python/langgraph/durable-execution
- LangChain human-in-the-loop middleware: https://docs.langchain.com/oss/python/langchain/human-in-the-loop
- Strands interrupts: https://strandsagents.com/docs/user-guide/concepts/interrupts/
- Strands session management: https://strandsagents.com/docs/user-guide/concepts/agents/session-management/
- Installed source read: `strands/session/repository_session_manager.py` (`_fix_broken_tool_use`), `strands/agent/agent.py` (`_convert_prompt_to_messages`, hook and intervention registration order), `strands/vended_interventions/hitl/hitl.py`, `strands/interventions/registry.py` (`CONFIRMATION_FAILED`), `strands/experimental/checkpoint/checkpoint.py`, `langchain/agents/factory.py`, `langchain/agents/middleware/human_in_the_loop.py`, `langchain/agents/middleware/types.py` (`wrap_tool_call`), `langgraph/pregel/main.py`
