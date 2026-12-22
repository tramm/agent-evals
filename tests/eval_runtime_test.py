"""Eval trials on the tether runtime: a named run log per system, tokens and
the run id carried into the result, failures with their reason."""

import json
from pathlib import Path
from typing import Any

import pytest
from builders import make_done_result, make_result, make_result_only_client, make_usage
from tether import AgentConfig, StopReason, ToolRegistry
from tether.event_repo import FileEventRepository

from evals import runtime
from evals.qa.run import QARunRecord, load_records
from evals.qa.schema import NotFound, QAResponse


@pytest.fixture
def eval_logs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    logs = tmp_path / "runs" / "evals"
    monkeypatch.setattr(runtime, "EVAL_LOGS", logs)
    monkeypatch.delenv("EVAL_LOGS_DIR", raising=False)
    return logs


def config() -> AgentConfig:
    return AgentConfig(terminal_tool=None, max_turns=3, input_token_budget=10_000)


def test_a_trial_is_a_named_run_with_its_tokens(eval_logs: Path):
    client = make_result_only_client([make_done_result("ok", usage=make_usage(120, 30))])
    trial = runtime.run_agent("qa_gold", client, ToolRegistry(), config(), "Goal", "Prompt")
    assert trial.completed and trial.failure is None
    assert trial.tokens == 150
    # The run is filed under the system's own folder, named after it.
    logged = FileEventRepository(str(eval_logs / "qa_gold")).restore(trial.run_id)
    assert logged[0].agent_name == "qa_gold"  # type: ignore[union-attr]
    assert (eval_logs / "qa_gold" / "done" / f"{trial.run_id}.jsonl").exists()


def test_a_failed_trial_says_why(eval_logs: Path):
    refused = make_result(text="cannot help", status=StopReason.REFUSAL, raw={})
    trial = runtime.run_agent(
        "qa_rag", make_result_only_client([refused]), ToolRegistry(), config(), "Goal", ""
    )
    assert not trial.completed
    assert trial.failure == "REFUSED: cannot help"


def test_qa_records_keep_tokens_and_run_id(tmp_path: Path):
    record = QARunRecord(
        "q1", 1, "qa_agent", QAResponse(answer=NotFound(kind="not_found"), evidence=[]),
        [], 1.5, None, 4200, "1.0_abc",
    )
    path = tmp_path / "run.jsonl"
    path.write_text(record.line() + "\n")
    [loaded] = load_records(path)
    assert (loaded.tokens, loaded.agent_run_id) == (4200, "1.0_abc")


def test_older_qa_records_still_load(tmp_path: Path):
    path = tmp_path / "old.jsonl"
    path.write_text(
        '{"case_id": "q1", "trial": 1, "system_id": "qa_gold", "response": null, '
        '"retrieved": [], "elapsed_s": 2.0, "failure": "FAILED"}\n'
    )
    [loaded] = load_records(path)
    assert (loaded.tokens, loaded.agent_run_id) == (None, None)


def test_scalar_records_keep_why_a_trial_did_not_complete(tmp_path: Path):
    from evals.cases import load_cases
    from evals.run import load_records, run
    from evals.run_agent import Trial
    from evals.systems import System

    [case] = load_cases(Path("tests/fixtures/scalars/golden.jsonl"))[:1]
    failing = System("fake", {}, lambda _: Trial(None, "FAILED: model call failed (429)", 900, "1.0_x"))
    _, path = run(failing, [case], 1, out_dir=tmp_path)
    [record] = load_records(path)
    assert (record.output, record.failure, record.tokens, record.agent_run_id) == (
        None, "FAILED: model call failed (429)", 900, "1.0_x"
    )


def test_spend_capped_reads_the_codes_in_a_failure():
    from evals.runtime import spend_capped

    assert spend_capped("FAILED: monthly spend cap reached (enforced_spend_limit_reached): ...")
    assert spend_capped("RateLimitError: Error code: 429 - {'error': {'code': 'insufficient_quota'}}")
    assert not spend_capped("FAILED: model call failed (429)")
    assert not spend_capped(None)


CAP = "FAILED: monthly spend cap reached (enforced_spend_limit_reached)"


def test_qa_run_stops_starting_trials_after_a_spend_cap(tmp_path: Path):
    from evals.qa.run import QA_PATH, run
    from evals.qa.score import load_questions
    from evals.qa.systems import QAResult, QASystem

    cases = load_questions(QA_PATH)[:5]
    seen: list[str] = []

    def answer(case: Any) -> QAResult:
        seen.append(case.id)
        return QAResult(None, failure=CAP if case.id == cases[1].id else "FAILED: wrong")

    records, path = run(QASystem("capped", answer), cases, 1, workers=1, out_dir=tmp_path)
    assert seen == [cases[0].id, cases[1].id]  # nothing started after the cap
    assert [r.case_id for r in records] == seen and len(load_records(path)) == 2


def test_scalar_run_stops_starting_trials_after_a_spend_cap(tmp_path: Path):
    from evals.cases import load_cases
    from evals.run import run
    from evals.run_agent import Trial
    from evals.systems import System

    cases = load_cases(Path("tests/fixtures/scalars/golden.jsonl"))[:1]
    calls: list[int] = []

    def answer(_case: Any) -> Trial:
        calls.append(1)
        return Trial(None, CAP if len(calls) == 2 else "FAILED: other", 0, None)

    records, _ = run(System("capped", {}, answer), cases, 5, out_dir=tmp_path)
    assert len(calls) == 2 and len(records) == 2


def test_measures_come_from_the_run_log(eval_logs: Path):
    usage = make_usage(1000, 50) | {"cached_tokens": 800}
    client = make_result_only_client([make_done_result("ok", usage=usage)])
    trial = runtime.run_agent("qa_full", client, ToolRegistry(), config(), "Goal", "")
    m = trial.measures
    assert (m.tokens, m.cached_tokens, m.model_calls) == (1050, 800, 1)
    assert m.model_time_s is not None and 0 <= m.model_time_s < 5


def test_qa_records_keep_measures(tmp_path: Path):
    record = QARunRecord(
        "q1", 1, "qa_agent", None, [], 3.0, "FAILED", 5000, "1.0_abc", 4000, 3, 2.5,
    )
    path = tmp_path / "run.jsonl"
    path.write_text(record.line() + "\n")
    [loaded] = load_records(path)
    assert (loaded.cached_tokens, loaded.model_calls, loaded.model_time_s) == (4000, 3, 2.5)


def test_merging_files_keeps_systems_apart_and_fills_only_a_systems_own_gap(tmp_path: Path):
    def line(system: str, failure: str | None) -> str:
        response: dict[str, Any] | None = None if failure else {"answer": {"kind": "not_found"}, "evidence": []}
        return json.dumps({"case_id": "q1", "trial": 1, "system_id": system, "response": response,
                           "retrieved": [], "elapsed_s": 1.0, "failure": failure})

    first = tmp_path / "first.jsonl"
    first.write_text(line("qa_langgraph", "GraphRecursionError") + "\n")
    other = tmp_path / "other.jsonl"
    other.write_text(line("qa_agent", None) + "\n")
    retry = tmp_path / "retry.jsonl"
    retry.write_text(line("qa_langgraph", None) + "\n")

    both = load_records(first, other)
    assert sorted((r.system_id, r.failure) for r in both) == [
        ("qa_agent", None), ("qa_langgraph", "GraphRecursionError")]  # not replaced by the agent's run
    [filled] = load_records(first, retry)
    assert (filled.system_id, filled.failure) == ("qa_langgraph", None)  # the same system's retry fills it


def test_report_columns_line_up_for_long_system_ids():
    from evals.costs import cost_lines

    long_id = "qa_langgraph_auto@claude-haiku-5-5"
    record = QARunRecord("q1", 1, long_id, None, [], 4.0, None, 1200, None, 1000, 1, 3.0)
    header, row = (line.strip("\n") for line in cost_lines([record]))
    # "runs" ends where the run count ends, and "tokens total" where the total ends
    assert header.index("runs") + len("runs") == row.index(" 1 ") + 2
    assert header.rstrip().endswith("tokens total") and len(header.rstrip()) == len(row.rstrip())


def test_cost_block_shows_dashes_for_older_records():
    from evals.costs import cost_lines

    new = QARunRecord("q1", 1, "qa_gold", None, [], 4.0, None, 1200, "1.0_a", 1000, 1, 3.0,
                      cache_write_tokens=150)
    old = QARunRecord("q1", 1, "qa_rag", None, [], 2.0)
    header, gold, rag = cost_lines([new, old])
    assert "elapsed_s" in header and "cache wr" in header
    assert gold.split() == ["qa_gold", "1", "4.0", "3.0", "1.0", "1200", "1000", "150", "1,200"]
    assert rag.split() == ["qa_rag", "1", "2.0", "–", "–", "–", "–", "–", "–"]


def test_eval_provider_defaults_to_openai_and_builds_matching_models(monkeypatch: pytest.MonkeyPatch):
    from tether import AnthropicModel, CompletionsModel

    from evals.providers import eval_provider, runtime_model

    monkeypatch.delenv("EVAL_PROVIDER", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-used")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    assert eval_provider() == "openai"
    assert isinstance(runtime_model(), CompletionsModel)
    monkeypatch.setenv("EVAL_PROVIDER", "anthropic")
    monkeypatch.setenv("EVAL_MODEL", "claude-sonnet-5-5")
    model = runtime_model()
    assert isinstance(model, AnthropicModel) and model.config.model == "claude-sonnet-5-5"
    monkeypatch.setenv("EVAL_PROVIDER", "gemini")
    with pytest.raises(SystemExit):
        eval_provider()


def test_switches_label_the_run_and_default_off(monkeypatch: pytest.MonkeyPatch):
    from evals.env import labelled

    for name in ("EVAL_DATE_EXAMPLE", "EVAL_FORCED_TOOL", "EVAL_AGENT_TURNS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("EVAL_MODEL", "claude-haiku-5-5")
    assert labelled("qa_agent") == "qa_agent@claude-haiku-5-5"
    monkeypatch.setenv("EVAL_FORCED_TOOL", "off")
    monkeypatch.setenv("EVAL_AGENT_TURNS", "3")
    assert labelled("qa_agent") == "qa_agent@claude-haiku-5-5+no-forcing+turns3"


def test_eval_thinking_switch(monkeypatch: pytest.MonkeyPatch):
    from evals.providers import eval_thinking

    monkeypatch.delenv("EVAL_THINKING", raising=False)
    assert eval_thinking() is None
    monkeypatch.setenv("EVAL_THINKING", "between_tools")
    assert eval_thinking() == {"type": "between_tools"}
    monkeypatch.setenv("EVAL_THINKING", "off")
    with pytest.raises(SystemExit):
        eval_thinking()


def test_retired_titles_switch_stops_the_run(monkeypatch: pytest.MonkeyPatch):
    from evals.env import check_retired

    monkeypatch.delenv("EVAL_SCHEMA_TITLES", raising=False)
    check_retired()
    monkeypatch.setenv("EVAL_SCHEMA_TITLES", "on")
    with pytest.raises(SystemExit, match="retired"):
        check_retired()


def test_langgraph_meter_counts_cache_writes_by_ttl():
    from types import SimpleNamespace

    from evals.framework_support import langgraph_meter

    meter = langgraph_meter()
    usage = {"total_tokens": 100, "input_token_details": {"cache_read": 40, "cache_creation": 0,
                                                          "ephemeral_5m_input_tokens": 30}}
    generation = SimpleNamespace(message=SimpleNamespace(usage_metadata=usage))
    meter.on_llm_end(SimpleNamespace(generations=[[generation]]), run_id="r1")
    assert meter.measures().cache_write_tokens == 30 and meter.measures().cached_tokens == 40


def test_frameworks_get_the_same_anthropic_settings(monkeypatch: pytest.MonkeyPatch):
    from evals.providers import ANTHROPIC_CACHE, langchain_model, strands_model

    monkeypatch.setenv("EVAL_PROVIDER", "anthropic")
    monkeypatch.setenv("EVAL_MODEL", "claude-sonnet-5-5")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    strands = strands_model(6000)
    config = strands.get_config()
    assert (config["model_id"], config["max_tokens"]) == ("claude-sonnet-5-5", 6000)
    assert config["params"] == {"cache_control": ANTHROPIC_CACHE}
    chat = langchain_model(6000)
    assert (chat.model, chat.max_tokens) == ("claude-sonnet-5-5", 6000)
    assert chat.model_kwargs == {"cache_control": ANTHROPIC_CACHE}
    assert chat.temperature is None and chat.thinking is None  # the model's defaults, as ours

    monkeypatch.setenv("EVAL_THINKING", "disabled")
    assert strands_model(6000).get_config()["params"]["thinking"] == {"type": "disabled"}
    assert langchain_model(6000).thinking == {"type": "disabled"}


def test_eval_model_defaults_to_the_baselines_model(monkeypatch: pytest.MonkeyPatch):
    from evals.env import eval_model, labelled

    monkeypatch.delenv("EVAL_MODEL", raising=False)
    assert (eval_model(), labelled("agent")) == ("gpt-5.6", "agent")
    monkeypatch.setenv("EVAL_MODEL", "gpt-5.6-luna")
    assert (eval_model(), labelled("qa_gold")) == ("gpt-5.6-luna", "qa_gold@gpt-5.6-luna")


def test_logs_go_to_the_repo_unless_eval_logs_dir_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("EVAL_LOGS_DIR", raising=False)
    repo = Path(runtime.__file__).resolve().parents[2]
    assert runtime.eval_logs() == repo / "runs" / "evals"  # not the current directory
    monkeypatch.setenv("EVAL_LOGS_DIR", str(tmp_path / "kept"))
    assert runtime.agent_repository("qa_gold") is not None
    assert (tmp_path / "kept" / "qa_gold").is_dir()
