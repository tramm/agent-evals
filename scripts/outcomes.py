"""Outcome counts and tool-call profiles from saved question records. No model call.

Accuracy alone hides two things this prints:

- the three outcomes of a run: right, wrong, or ended with no answer;
- what the runs spent their turns on: model calls, and calls to each contract tool.
  A model call can carry several tool calls, so tool calls can exceed model calls.

    uv run python scripts/outcomes.py                 # the runs the README cites
    uv run python scripts/outcomes.py FILE [FILE...]  # any question records
"""

import sys
from collections import Counter
from pathlib import Path

from evals.qa.run import QA_PATH, RUN_PATH, QARunRecord, load_records
from evals.qa.score import QAVerdict, load_questions, verdict

CITED = [
    "qa_agent@gpt-5.6-luna/1795713399-79919.jsonl",
    "qa_strands@gpt-5.6-luna/1795713765-80594.jsonl",
    "qa_langgraph@gpt-5.6-luna/1795714067-81112.jsonl",
    "qa_langgraph_auto@gpt-5.6-luna/1796116662-45914.jsonl",
    "qa_agent@claude-haiku-5-5/1796042835-40199.jsonl",
    "qa_strands@claude-haiku-5-5/1796042898-40350.jsonl",
    "qa_langgraph@claude-haiku-5-5/1796042963-40467.jsonl",
    "qa_langgraph_auto@claude-haiku-5-5/1796109368-42340.jsonl",
    # tool-choice policies in the LangChain agent, 5 trials (docs/qa_suite.md, 6.2 and 6.3)
    "qa_langgraph@claude-haiku-5-5/1798038260-42071.jsonl",
    "qa_langgraph_auto@claude-haiku-5-5/1798038578-42444.jsonl",
    "qa_langgraph_last@claude-haiku-5-5/1798115046-67648.jsonl",
    "qa_langgraph_last@gpt-5.6-luna/1798115581-67995.jsonl",
    # the same in Strands, 5 trials (docs/qa_suite.md, 6.4 and 6.5)
    "qa_strands@claude-haiku-5-5/1798116706-69185.jsonl",
    "qa_strands_last@claude-haiku-5-5/1798116981-69287.jsonl",
    "qa_strands_last@gpt-5.6-luna/1798117266-69493.jsonl",
    # tether on Haiku, 5 trials (docs/qa_suite.md, 6.6 and 6.7)
    "qa_agent@claude-haiku-5-5/1798134681-76384.jsonl",
]
TOOLS = ("list_contracts", "search_contracts", "read_section")


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def profile(records: list[QARunRecord]) -> str:
    """Per run: model calls, then calls to each contract tool."""
    cells = [f"{mean([float(r.model_calls) for r in records if r.model_calls is not None]):.2f}"]
    for tool in TOOLS:
        cells.append(f"{mean([float((r.tool_calls or {}).get(tool, 0)) for r in records]):.2f}")
    return " | ".join(cells)


def main() -> None:
    paths = [Path(p) for p in sys.argv[1:]] or [RUN_PATH / p for p in CITED]
    expected = {c.id: c.expected for c in load_questions(QA_PATH)}

    print("| Records | Runs | Right | Wrong | No answer | Tokens per run | Of which not cached |")
    print("|---|---|---|---|---|---|---|")
    loaded: list[tuple[str, list[QARunRecord]]] = []
    for path in paths:
        records = [r for r in load_records(path) if r.case_id in expected]
        loaded.append((path.parent.name, records))
        counts: Counter[str] = Counter()
        for r in records:
            if r.response is None:
                counts["none"] += 1
            elif verdict(expected[r.case_id], r.response.answer) == QAVerdict.Correct:
                counts["right"] += 1
            else:
                counts["wrong"] += 1
        tokens = sum(r.tokens or 0 for r in records) / max(len(records), 1)
        known = any(r.cached_tokens is not None for r in records)
        fresh = tokens - sum(r.cached_tokens or 0 for r in records) / max(len(records), 1)
        print(f"| `{path.parent.name}` | {len(records)} | {counts['right']} | {counts['wrong']} "
              f"| {counts['none']} | {tokens / 1000:.1f}k | {f'{fresh / 1000:.1f}k' if known else '–'} |")

    print()
    print("Mean per run. One model call can carry several tool calls.")
    print()
    print("| Records | Runs | Model calls | " + " | ".join(f"`{t}`" for t in TOOLS) + " |")
    print("|---|---|---|---|---|---|")
    for name, records in loaded:
        print(f"| `{name}`, all | {len(records)} | {profile(records)} |")
        ended = [r for r in records if r.response is None]
        if ended:
            print(f"| `{name}`, no answer | {len(ended)} | {profile(ended)} |")


if __name__ == "__main__":
    main()
