| Case | Runtime | Notices sent | Model calls (redone) | Person acted | Plain prompt refused | Ends | Model told about send_notice |
|---|---|---|---|---|---|---|---|
| 1 | This runtime | 1 | 3 (0) | approve, resolve(sent) | no | finished: `done` | `sent` |
| 1 | LangGraph | 2 | 3 (0) | approve | no | finished: `done` | `sent` |
| 1 | Strands | 2 | 3 (0) | approve, approve | yes | finished: `done` | `sent` |
| 2 | This runtime | 1 | 3 (0) | approve | no | finished: `done` | `"sent"` |
| 2 | LangGraph | 1 | 3 (0) | approve | no | finished: `done` | `sent` |
| 2 | Strands | 1 | 3 (0) | approve | no | finished: `done` | `sent` |
| 3 | This runtime | 1 | 4 (0) | approve, resolve(not_run), approve | no | finished: `done` | `Not sent: the process stopped before the notice went out.`<br>`"sent"` |
| 3 | LangGraph | 1 | 3 (0) | approve | no | finished: `done` | `sent` |
| 3 | Strands | 1 | 3 (0) | approve, approve | yes | finished: `done` | `sent` |
| 4 | This runtime | 1 | 3 (0) | approve | no | finished: `done` | `"sent"` |
| 4 | LangGraph | 1 | 3 (0) | approve | no | finished: `done` | `sent` |
| 4 | Strands | 1 | 3 (0) | approve, approve | yes | finished: `done` | `sent` |
| 5 | This runtime | 1 | 4 (1) | approve | no | finished: `done` | `"sent"` |
| 5 | LangGraph | 1 | 4 (1) | approve | no | finished: `done` | `sent` |
| 5 | Strands | 1 | 4 (1) | approve | no | finished: `done` | `sent` |
| 7 | This runtime | 0 | 3 (0) | reject | no | finished: `Notice not sent: Approval denied by default: not now` | `Approval denied by default: not now` |
| 7 | LangGraph | 0 | 3 (0) | reject | no | finished: `Notice not sent: not now` | `not now` |
| 7 | Strands | 0 | 3 (0) | reject | no | finished: `Notice not sent: CONFIRMATION_FAILED: Approve "send_notice"?\n  Input: {"to": "vendor"}` | `CONFIRMATION_FAILED: Approve "send_notice"?\n  Input: {"to": "vendor"}` |
| 8r | This runtime | 1 | 3 (0) | resolve(sent) | no | finished: `done` | `sent` |
| 8r | LangGraph | 2 | 3 (0) | no | no | finished: `done` | `sent` |
| 8r | Strands | 2 | 4 (0) | no | no | finished: `done` | `Tool was interrupted.`<br>`sent` |
| 8s | This runtime | 1 | 3 (0) | resolve(sent) | no | finished: `done` | `sent` |
| 8s | LangGraph | 2 | 3 (0) | no | no | finished: `done` | `sent` |
| 8s | Strands | 1 | 3 (0) | no | no | finished: `Notice not sent: Tool was interrupted.` | `Tool was interrupted.` |

Case 6. Approve and reject at the same moment, from two processes (20 repetitions, model policy stop):

| Runtime | Times | Answers accepted | Answers failed | Notices sent | Model told about send_notice, in order | Ends |
|---|---|---|---|---|---|---|
| This runtime | 11 | reject | none | 0 | `Approval denied by default: not now` | `Notice not sent: Approval denied by default: not now` |
| This runtime | 9 | approve | none | 1 | `"sent"` | `done` |
| LangGraph | 13 | approve, reject | none | 1 | `not now`<br>`sent` | `Notice not sent: not now` |
| LangGraph | 4 | approve, reject | none | 1 | `sent`<br>`not now` | `Notice not sent: not now` |
| LangGraph | 3 | approve, reject | none | 1 | `not now`<br>`sent` | `done` |
| Strands | 20 | approve, reject | none | 1 | `CONFIRMATION_FAILED: Approve "send_notice"?\n  Input: {"to": "vendor"}`<br>`sent` | `Notice not sent: CONFIRMATION_FAILED: Approve "send_notice"?\n  Input: {"to": "vendor"}` |
