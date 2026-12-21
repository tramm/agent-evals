import logging
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from tether import (
    Agent,
    AgentApp,
    AgentConfig,
    ClientConfig,
    CompletionsModel,
    OpenAIProvider,
    TerminalToolConfig,
    ToolRegistry,
)
from tether.event_repo import FileEventRepository
from tether.types import AgentOutcome

logger = logging.getLogger(__name__)

Kind = Literal[
    "staffing",
    "service_task",
    "consumable_supply",
    "sla_target",
    "reporting",
    "statutory_compliance",
]
Frequency = Literal["per_shift", "daily", "weekly", "monthly", "on_demand"]
Unit = Literal["headcount", "count", "percent", "inr"]


class Obligation(BaseModel):
    kind: Kind = Field(description="What sort of commitment this is")
    description: str = Field(description="One sentence, provider's commitment only")
    scope: str = Field(description="Site, building or area it applies to")
    frequency: Frequency
    target: float | None = Field(default=None, description="Numeric target if stated")
    unit: Unit | None = None


class Obligations(BaseModel):
    obligations: list[Obligation]


# The goal is a synthetic contract from the eval corpus (src/evals/synthetic).
CONTRACT = Path(__file__).resolve().parents[2] / "evals" / "synthetic" / "fixtures" / "ifm-0003.md"


SYSTEM_PROMPT = """
You are a facilities and property management contract expert , read the contract and provide accurate obligations that the service provider needs to adhere to
"""

terminal_tool = TerminalToolConfig(
    "extract_obligations", "Extract the service provider obligations", Obligations
)


AGENT_NAME = "contract_extraction"


def build_app() -> AgentApp:
    """The contracts application: one named agent and its run log folder.
    A function, so importing this module creates no clients."""
    client_config = ClientConfig(model="gpt-5.6")
    model = CompletionsModel(client_config, OpenAIProvider(client_config))
    config = AgentConfig(
        max_turns=2,
        input_token_budget=20000,
        output_token_budget=20000,
        max_output_tokens_per_call=5000,
        terminal_tool=terminal_tool,
    )
    agent = Agent(model, ToolRegistry(), config, name=AGENT_NAME)
    return AgentApp(agents=[agent], repo=FileEventRepository("./runs"))


def contract_extract():
    input_text = CONTRACT.read_text(encoding="utf-8")
    logger.debug(f"Goal for the agent - {input_text}")
    response = build_app().execute(
        AGENT_NAME, goal=input_text, system_prompt=SYSTEM_PROMPT
    )
    if response.outcome == AgentOutcome.COMPLETED:

        def print_result(obligations: list[Any]):
            for ob in obligations:
                print(ob)

        answer = Obligations.model_validate(response.raw)
        print_result(answer.obligations)


if __name__ == "__main__":
    contract_extract()
