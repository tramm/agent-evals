"""Cost and latency per system, printed under both reports, so a regression
run compares more than accuracy. Fields a record lacks (older run files,
systems that do not report them) show as "–"."""

from collections import defaultdict
from collections.abc import Sequence
from typing import Protocol


class Measured(Protocol):
    """Any run record with these fields (read-only, as on frozen dataclasses)."""

    @property
    def system_id(self) -> str: ...
    @property
    def elapsed_s(self) -> float: ...
    @property
    def tokens(self) -> int | None: ...
    @property
    def cached_tokens(self) -> int | None: ...
    @property
    def model_calls(self) -> int | None: ...
    @property
    def model_time_s(self) -> float | None: ...


def _mean(values: list[float], digits: int = 1) -> str:
    return f"{sum(values) / len(values):.{digits}f}" if values else "–"


def _total(values: list[float]) -> str:
    return f"{int(sum(values)):,}" if values else "–"


def _present(group: Sequence[Measured], field: str) -> list[float]:
    """The field's values in the group, where records have them. getattr with a
    default: cache_write_tokens is on QA records only."""
    return [float(v) for r in group if (v := getattr(r, field, None)) is not None]


def cost_lines(records: Sequence[Measured]) -> list[str]:
    by_system: dict[str, list[Measured]] = defaultdict(list)
    for record in records:
        by_system[record.system_id].append(record)
    # The first column is as wide as the longest system id ("@<model>" ids are long),
    # so every value sits under its header.
    width = max([24, *(len(s) for s in by_system)])
    label = "cost and latency (per run)"
    lines = [
        f"\n{label:<{width + 2}}  runs  elapsed_s  model_s  calls   tokens   cached  cache wr   tokens total"
    ]
    for system_id in sorted(by_system):
        group = by_system[system_id]
        tokens = _present(group, "tokens")
        lines.append(
            f"  {system_id:<{width}} {len(group):>5}  {_mean([r.elapsed_s for r in group]):>9}"
            f"  {_mean(_present(group, 'model_time_s')):>7}  {_mean(_present(group, 'model_calls')):>5}"
            f"  {_mean(tokens, 0):>7}  {_mean(_present(group, 'cached_tokens'), 0):>7}"
            f"  {_mean(_present(group, 'cache_write_tokens'), 0):>8}  {_total(tokens):>13}"
        )
    return lines
