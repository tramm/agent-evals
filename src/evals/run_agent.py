from dataclasses import dataclass
from pathlib import Path

from tether import (
    AgentConfig,
    ToolRegistry,
)
from tether.tool_registry import TerminalToolConfig

from .cases import Case
from .providers import runtime_model
from .runtime import run_agent
from .scalars.schema import ScalarTerms

AGENT_NAME = "scalars_agent"


@dataclass(frozen=True)
class Trial:
    """A trial's output with what the runtime reports about it."""

    output: ScalarTerms | None
    failure: str | None = None
    tokens: int | None = None
    agent_run_id: str | None = None
    cached_tokens: int | None = None
    model_calls: int | None = None
    model_time_s: float | None = None

"""
Case , Trials , Run , Run Record
"""

terminal_tool = TerminalToolConfig(
    "extract_terms", "Extract the service provider terms", ScalarTerms
)
SYSTEM_PROMPT = """
You are a facilities and property management contract expert , read the contract and provide accurate scalar values that the service provideer needs

For each `section`, give the top-level label of the section that states the value:
- a heading "4. TITLE" is "Clause 4"
- a heading "ARTICLE 4 – TITLE" is "Article 4", and "ARTICLE IV – TITLE" is "Article IV"
- a heading "ANNEXURE - I" or "ANNEXURE I – TITLE" is "Annexure I"
- a heading "AMENDMENT NO. 1" is "Amendment No. 1"
Never cite a sub-clause.
"""


# @dataclass
# class Case[T: type[BaseModel]]:
#     prompt: str
#     system_prompt: str
#     terminal: T
#     scorer: Scorer[T]

#     @property
#     def terminal_config(self):
#         return TerminalToolConfig("", "", self.terminal)


# class RunContext[T: type[BaseModel]]:
#     case: Case[T]
#     num_trials: int
#     model: Model
#     model_config: ClientConfig
#     registry: ToolRegistry
#     agent_config: AgentConfig

#     def __init__(
#         self,
#         case: Case[T],
#         model: Model | None,
#         model_config: ClientConfig | None,
#         registry: ToolRegistry | None,
#         agent_config: AgentConfig | None,
#         num_trials: int = 1,
#     ) -> None:

#         self.registry = registry or ToolRegistry()
#         self.model_config = model_config or ClientConfig(model="gpt-5.6")
#         self.model = model or CompletionsModel(
#             self.model_config, OpenAIProvider(self.model_config)
#         )

#         self.agent_config = agent_config or AgentConfig(
#             max_turns=2,
#             input_token_budget=20000,
#             output_token_budget=20000,
#             max_output_tokens_per_call=5000,
#             terminal_tool=self.case.terminal_config,
#         )
#         self.case = case
#         self.num_trials = num_trials

#     def run_trial(
#         self,
#         agent: Agent,
#     ) -> T | None:
#         response = agent.execute(self.case.prompt, self.case.system_prompt)
#         if response.outcome == AgentOutcome.COMPLETED:
#             answer = self.case.terminal.model_validate(response.raw)
#             return answer

#     def run(self):
#         num_trials = self.num_trials
#         agent = Agent(self.model, self.registry, self.agent_config)
#         while True:
#             self.run_trial(agent)
#             num_trials -= 1
#             if num_trials == 0:
#                 break


def get_prompt_text(path: Path) -> str:
    with open(path) as fixture:
        prompt = fixture.read()
    return prompt


def run(case: Case) -> Trial:
    input_text = get_prompt_text(case.fixture)
    registry = ToolRegistry()
    model = runtime_model(timeout_s=30)  # ClientConfig's default, as before
    config = AgentConfig(
        max_turns=2,
        input_token_budget=20000,
        output_token_budget=20000,
        max_output_tokens_per_call=5000,
        terminal_tool=terminal_tool,
    )
    trial = run_agent(AGENT_NAME, model, registry, config, input_text, SYSTEM_PROMPT)
    output = ScalarTerms.model_validate(trial.response.raw) if trial.completed else None
    m = trial.measures
    return Trial(
        output, trial.failure, m.tokens, trial.run_id,
        m.cached_tokens, m.model_calls, m.model_time_s,
    )


# def run():
#     input_text = get_prompt_text()
#     registry = ToolRegistry()
#     client_config = ClientConfig(model="gpt-5.6")
#     model = CompletionsModel(client_config, OpenAIProvider(client_config))
#     config = AgentConfig(
#         max_turns=2,
#         input_token_budget=20000,
#         output_token_budget=20000,
#         max_output_tokens_per_call=5000,
#         terminal_tool=terminal_tool,
#     )
#     agent = Agent(model, registry, config)
#     response = agent.execute(input_text, SYSTEM_PROMPT)
#     print(response)
#     if response.outcome == AgentOutcome.COMPLETED:
#         answer = score(ScalarTerms.model_validate(response.raw))
#         print(f"Score for the run {answer}%")
