from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .cases import Case
from .run_agent import Trial
from .run_agent import run as run_agent
from .scalars.schema import NotStated, ScalarTerms


@dataclass(frozen=True)
class System:
    id: str
    describe: dict[str, Any]
    # Agent systems (this runtime, Strands, LangGraph) return a Trial: output, failure,
    # tokens, cached tokens, model calls, model time (and the run id on this runtime).
    run: Callable[[Case], ScalarTerms | Trial | None]


def run_strands(case: Case) -> Trial:
    from .frameworks import run_strands as run

    return run(case)


def run_langgraph(case: Case) -> Trial:
    from .frameworks import run_langgraph as run

    return run(case)


def run_null(case: Case) -> ScalarTerms:
    result = {}
    for field in ScalarTerms.model_fields:
        result[field] = NotStated(kind="not_stated")
    return ScalarTerms.model_validate(result)


class SystemFactory:
    systems: dict[str, System]

    def __init__(
        self,
    ) -> None:
        self.systems = {
            "reference": System(
                id="ref_system", describe={}, run=lambda case: case.expected
            ),
            "null": System(id="null_system", describe={}, run=run_null),
            "agent": System(id="agent", describe={}, run=run_agent),
            "strands": System(id="strands", describe={}, run=run_strands),
            "langgraph": System(id="langgraph", describe={}, run=run_langgraph),
        }

    def get_system_by_name(self, name: str) -> System | None:
        if name in self.systems:
            return self.systems[name]
