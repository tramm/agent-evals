"""Record the requests each runtime sends for one question. No model call.

The harness gives every runtime the same prompt, tools, model and limits. This script
shows what still differs on the wire. It starts a local stand-in for the OpenAI Chat
Completions API that replies from a script, points every system at it, runs one
question through two scripted paths, and records every request:

  limit    the "model" calls the first contract tool on every turn, so the run goes
           to its turn limit
  invalid  two contract-tool calls, then an invalid answer, then a valid one

    uv run python scripts/request_capture.py             # the table
    uv run python scripts/request_capture.py --json F    # also write a digest to F

The stand-in is not a model: this shows how requests are built, not how a model
reacts to them.
"""

import argparse
import json
import os
import tempfile
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, cast

QUESTION = "qa-034"
SYSTEMS = ("agent", "strands", "strands_last", "langgraph", "langgraph_auto", "langgraph_last")
VALID_ANSWER: dict[str, Any] = {
    "answer": {"kind": "date", "value": "2025-02-16"},
    "evidence": [{"doc_id": "ifm-0103", "section": "Preamble"}],
}
INVALID_ANSWER: dict[str, Any] = {"answer": {"kind": "days"}, "evidence": []}  # days without a value

Json = dict[str, Any]


class Stub:
    """The scripted stand-in. `scenario` and `requests` are reset for each run."""

    def __init__(self) -> None:
        self.scenario = "limit"
        self.requests: list[Json] = []
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stub.requests.append(body)
                stub.reply(self, body, len(stub.requests))

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def decide(self, body: Json) -> tuple[str, Json]:
        tools = [cast(Json, tool["function"]) for tool in cast(list[Json], body.get("tools") or [])]
        contract = [t for t in tools if not is_answer_tool(t)]
        answer = next(t for t in tools if is_answer_tool(t))
        forced = body.get("tool_choice")
        if isinstance(forced, dict):  # a named tool is forced: the model has to call it
            return answer["name"], wrap(answer, VALID_ANSWER)
        turn = sum(1 for m in body["messages"] if m.get("role") == "assistant")
        if self.scenario == "limit":
            return contract[0]["name"], fill(contract[0])
        if turn < 2:
            tool = contract[min(turn + 1, len(contract) - 1)]  # search, then read
            return tool["name"], fill(tool)
        return answer["name"], wrap(answer, INVALID_ANSWER if turn == 2 else VALID_ANSWER)

    def reply(self, handler: BaseHTTPRequestHandler, body: Json, number: int) -> None:
        name, arguments = self.decide(body)
        call = {"id": f"call_{number:03d}", "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)}}
        base = {"id": f"chatcmpl-{number}", "created": int(time.time()), "model": body.get("model", "stub")}
        usage = {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}
        if body.get("stream"):
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream")
            handler.end_headers()
            delta = {"role": "assistant", "content": None, "tool_calls": [dict(call, index=0)]}
            chunks: list[Json] = [
                {**base, "object": "chat.completion.chunk",
                 "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                {**base, "object": "chat.completion.chunk",
                 "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
                {**base, "object": "chat.completion.chunk", "choices": [], "usage": usage},
            ]
            for chunk in chunks:
                handler.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            handler.wfile.write(b"data: [DONE]\n\n")
            return
        message = {"role": "assistant", "content": None, "tool_calls": [call]}
        data = json.dumps({**base, "object": "chat.completion", "usage": usage,
                           "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}]}).encode()
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(data)))
        handler.end_headers()
        handler.wfile.write(data)


def properties_of(tool: Json) -> Json:
    parameters = cast(Json, tool.get("parameters") or {})
    return cast(Json, parameters.get("properties") or {})


def is_answer_tool(tool: Json) -> bool:
    properties = properties_of(tool)
    return "answer" in properties or "outcome" in properties


def wrap(tool: Json, payload: Json) -> Json:
    """The payload as this runtime's answer tool takes it: bare, or in an outcome envelope."""
    return {"outcome": "completed", "payload": payload} if "outcome" in properties_of(tool) else payload


def fill(tool: Json) -> Json:
    """Arguments for a contract tool: every required property, by type."""
    parameters = cast(Json, tool.get("parameters") or {})
    properties = cast(Json, parameters.get("properties") or {})
    return {
        name: "ifm-0103" if name == "doc_id" else "Preamble" if name == "section" else "effective date"
        for name in parameters.get("required") or list(properties)
    }


def choice(body: Json) -> str:
    value = body.get("tool_choice", "(not sent)")
    return f"named: {value['function']['name']}" if isinstance(value, dict) else str(value)


def text(message: Json) -> str:
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(str(part.get("text", "")) for part in cast(list[Json], content))
    return "" if content is None else str(content)


def digest(requests: list[Json]) -> Json:
    """What one run sent, small enough to keep: settings, tools, and each request's
    tool choice and newest message."""
    first = requests[0]
    return {
        "requests": len(requests),
        "settings": {k: v for k, v in first.items() if k not in ("messages", "tools", "tool_choice")},
        "tool_choice": [choice(r) for r in requests],
        "tools": first.get("tools"),
        "first_roles": [m["role"] for m in first["messages"]],
        "newest_message": [
            {"role": r["messages"][-1]["role"], "content": text(r["messages"][-1])[:400]} for r in requests
        ],
    }


def run_all(stub: Stub) -> dict[str, dict[str, Json]]:
    from evals.qa.retrieval import load_corpus
    from evals.qa.run import CORPUS_GOLDEN, QA_PATH
    from evals.qa.score import load_questions
    from evals.qa.systems import SYSTEMS as FACTORIES

    case = next(c for c in load_questions(QA_PATH) if c.id == QUESTION)
    corpus = load_corpus(CORPUS_GOLDEN)
    captured: dict[str, dict[str, Json]] = {}
    for scenario in ("limit", "invalid"):
        captured[scenario] = {}
        for name in SYSTEMS:
            stub.scenario, stub.requests = scenario, []
            result = FACTORIES[name](corpus).run(case)
            captured[scenario][name] = digest(stub.requests) | {
                "answered": result.response is not None, "failure": result.failure,
            }
    return captured


def table(captured: dict[str, dict[str, Json]]) -> str:
    limit, invalid = captured["limit"], captured["invalid"]

    def summary(choices: list[str]) -> str:
        return choices[0] if len(set(choices)) == 1 else f"{choices[0]}, then {choices[-1]} on the last"

    def result_form(run: Json) -> str:
        content = run["newest_message"][1]["content"]
        return "a JSON string (quoted, newlines escaped)" if content.startswith('"') else "plain text"

    def after_invalid(run: Json) -> str:
        if run["requests"] < 4:
            return f"the run ends ({run['failure']})"
        return "error returned to the model: " + run["newest_message"][3]["content"].splitlines()[0][:60]

    def answer_fields(run: Json) -> str:
        functions = [cast(Json, tool["function"]) for tool in cast(list[Json], run["tools"])]
        return ", ".join(properties_of(next(f for f in functions if is_answer_tool(f))))

    def settings(run: Json) -> str:
        shown = {k: v for k, v in cast(Json, run["settings"]).items() if k not in ("model", "stream_options")}
        return ", ".join(f"{k}={v}" for k, v in sorted(shown.items()))

    rows: list[tuple[str, Callable[[str], str]]] = [
        ("Tool choice, by turn", lambda n: summary(limit[n]["tool_choice"])),
        ("Model calls at the limit", lambda n: str(limit[n]["requests"])),
        ("Newest message on the last call", lambda n: str(limit[n]["newest_message"][-1]["role"])),
        ("A tool's text result is sent as", lambda n: result_form(limit[n])),
        ("After an invalid answer", lambda n: after_invalid(invalid[n])),
        ("Answer tool's top-level fields", lambda n: answer_fields(limit[n])),
        ("Other request settings", lambda n: settings(limit[n])),
    ]
    lines = ["| | " + " | ".join(f"`{n}`" for n in SYSTEMS) + " |", "|---" * (len(SYSTEMS) + 1) + "|"]
    for label, cell in rows:
        lines.append(f"| {label} | " + " | ".join(cell(n) for n in SYSTEMS) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", metavar="FILE", help="write the digest of every run to FILE")
    args = parser.parse_args()

    stub = Stub()
    with tempfile.TemporaryDirectory() as logs:
        os.environ.update({
            "OPENAI_BASE_URL": stub.url, "OPENAI_API_KEY": "stub", "EVAL_PROVIDER": "openai",
            "EVAL_MODEL": "gpt-5.6-luna", "EVAL_LOGS_DIR": logs,
            "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost",
        })
        captured = run_all(stub)
    print(f"question {QUESTION}, scripted replies, no model\n")
    print(table(captured))
    if args.json:
        with open(args.json, "w") as out:
            json.dump(captured, out, indent=1, sort_keys=True)
            out.write("\n")
        print(f"\ndigest written to {args.json}")


if __name__ == "__main__":
    main()
