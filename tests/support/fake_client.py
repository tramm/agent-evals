"""A scripted tether model for the harness's tests and fault scripts. Copied from the
runtime's tests/fake_client.py (FakeResultModel only), which is not part of the
tether package."""

from typing import Any

from tether import AUTO, Model, Result, ToolChoice
from tether.errors import AgentError
from tether.tool_registry import Tool
from tether.types import Context


class FakeResultModel(Model[Any]):
    """Scripted Result objects. Drives the loop with no Model or SDK."""

    context: Context
    results: list[Result]
    calls: int

    def __init__(self, results: list[Result]):
        self.results = results
        self.tool_choices: list[ToolChoice] = []
        self.calls = 0

    def render(
        self,
        context: Context,
        tools: list[Tool],
        max_call_tokens: int,
        tool_choice: ToolChoice,
    ) -> dict[str, Any]:
        raise NotImplementedError("scripted results only")

    def send(self, request: dict[str, Any]) -> Any:
        raise NotImplementedError("scripted results only")

    def parse(self, response: Any) -> Result:
        raise NotImplementedError("scripted results only")

    def call(
        self,
        context: Context,
        tools: list[Tool],
        max_call_tokens: int,
        tool_choice: ToolChoice = AUTO,
    ) -> Result:
        self.context = context
        self.tools = tools
        self.tool_choices.append(tool_choice)
        if self.calls >= len(self.results):
            raise AgentError("Fake client ran out of scripted results")
        result = self.results[self.calls]
        self.calls += 1
        return result
