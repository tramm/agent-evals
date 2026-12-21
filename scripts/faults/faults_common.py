"""What the three fault-injection scripts share, so each runtime is driven and
killed the same way. See docs/fault_injection.md.

Environment:
  KILL      where to SIGKILL the process (exit 137); no cleanup code runs:
              before_effect      in send_notice, before its side effect
              after_effect       in send_notice, after its side effect, before it returns
              before_tool_start  after the approval is recorded, before send_notice starts
              after_model        after the model call that asks for send_notice
                                 returns, before the runtime saves its response
  POLICY    what the scripted model does after a send_notice error result:
              retry (default)    call send_notice again, under a new call id
              stop               finish, reporting the notice as not sent
  GO_AT     a Unix time; the phase waits until then before acting (case 6)
  WORK      the work folder for one runtime and case
"""

import json
import os
import signal
import time
from pathlib import Path
from typing import Any, Literal

KillPoint = Literal["before_effect", "after_effect", "before_tool_start", "after_model"]
KILL_POINTS: tuple[KillPoint, ...] = ("before_effect", "after_effect", "before_tool_start", "after_model")


def work_dir(default: str) -> Path:
    path = Path(os.environ.get("WORK", default))
    path.mkdir(parents=True, exist_ok=True)
    return path


def record(path: Path, line: str) -> None:
    """Append one line and fsync it: it must survive a SIGKILL that follows."""
    with open(path, "a") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


def kill_point() -> str | None:
    point = os.environ.get("KILL") or None
    if point is not None and point not in KILL_POINTS:
        raise SystemExit(f"KILL={point}: not one of {', '.join(KILL_POINTS)}")
    return point


def maybe_kill(point: KillPoint) -> None:
    if kill_point() == point:
        os.kill(os.getpid(), signal.SIGKILL)


def policy() -> str:
    value = os.environ.get("POLICY", "retry")
    if value not in ("retry", "stop"):
        raise SystemExit(f"POLICY={value}: retry or stop")
    return value


def wait_for_go() -> None:
    go_at = os.environ.get("GO_AT")
    if go_at:
        time.sleep(max(0.0, float(go_at) - time.time()))


# A tool result as every script normalises it: (tool name, flag, text). The flag is
# what the runtime marked internally ("success" or "error"); it is logged for the
# record but the scripted model never decides from it, because whether a model
# receives it depends on the runtime and the provider. The model reads the text.
Seen = tuple[str, str, str]


def says_sent(text: str) -> bool:
    """The scripted model's reading of a send_notice result: confirmed only if the
    text is the tool's success output, "sent" (this runtime JSON-encodes it as
    "\\"sent\\""). A denial, "Not sent: …", "Tool was interrupted." or
    "CONFIRMATION_FAILED: …" is not a confirmation."""
    return text.strip().strip('"').lower() == "sent"


def next_step(results: list[Seen]) -> tuple[str, dict[str, Any], str] | str:
    """The scripted model: a function of the tool results it is sent, so any
    process gives the same answer for the same conversation. It decides from the
    text of each result only. Returns (tool name, arguments, call id) for a tool
    call, or the final text."""
    if not results:
        return ("lookup", {"q": "notice period"}, "c1")
    notices = [r for r in results if r[0] == "send_notice"]
    if any(says_sent(text) for _, _, text in notices):
        return "done"
    if not notices:
        return ("send_notice", {"to": "vendor"}, "n1")
    if policy() == "stop":
        return f"Notice not sent: {notices[-1][2]}"
    return ("send_notice", {"to": "vendor"}, f"n{len(notices) + 1}")


def asks_for_notice(step: tuple[str, dict[str, Any], str] | str) -> bool:
    return isinstance(step, tuple) and step[0] == "send_notice"


def seen(path: Path, n_messages: int, results: list[Seen]) -> None:
    """What the model was sent, one line per call. `last_flag` is the runtime's
    internal mark on the last result, kept for the record only."""
    last = results[-1] if results else (None, None, "")
    record(path, json.dumps({"n_messages": n_messages, "last_tool": last[0], "last_flag": last[1],
                             "last_content": last[2][:160]}))


def effect(path: Path, name: str) -> None:
    """A tool's side effect: one fsync'd line per time the tool acted."""
    if name == "send_notice":
        maybe_kill("before_effect")
    record(path, name)
    if name == "send_notice":
        maybe_kill("after_effect")
