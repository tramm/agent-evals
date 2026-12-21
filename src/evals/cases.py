from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from .scalars.schema import ScalarTerms

DEFAULT_GOLDEN = Path(__file__).parent / "synthetic" / "golden.jsonl"


class CaseRecord(BaseModel):
    """One golden.jsonl line."""

    model_config = ConfigDict(extra="forbid")
    id: str
    fixture: str  # relative to the golden file
    tags: list[str]
    expected: ScalarTerms


@dataclass(frozen=True)
class Case:
    id: str
    fixture: Path  # resolved absolute
    tags: tuple[str, ...]
    expected: ScalarTerms


class CaseLoadError(ValueError):
    pass


def load_cases(golden: Path) -> list[Case]:
    """Fails on an invalid line, a duplicate id or a missing fixture file."""
    base = golden.resolve().parent
    cases: list[Case] = []
    seen: set[str] = set()
    for lineno, line in enumerate(golden.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = CaseRecord.model_validate_json(line)
        except ValueError as e:
            raise CaseLoadError(f"{golden}:{lineno}: invalid case: {e}") from e
        if record.id in seen:
            raise CaseLoadError(f"{golden}:{lineno}: duplicate id {record.id!r}")
        seen.add(record.id)
        fixture = (base / record.fixture).resolve()
        if not fixture.is_file():
            raise CaseLoadError(f"{golden}:{lineno}: missing fixture {fixture}")
        cases.append(
            Case(
                id=record.id,
                fixture=fixture,
                tags=tuple(record.tags),
                expected=record.expected,
            )
        )
    return cases
