"""Pytest benchmark suite comparing Baseline vs. Harness across all 4 environments."""

from __future__ import annotations

import importlib
import inspect
import os
from typing import Any, Callable

import pytest

from core.baseline_runner import run_baseline
from envs.base import FaultConfig
from eval.logger import TrialLogger, TrialResult

ENV_NAMES = [
    "event_coordinator",
    "order_refund",
    "ticket_triage",
    "unseen_vendor_check",
    "web_research",
]

SEED = 42
CONFIG_PATH = "config.yaml"
LIVE_OLOSTEP = os.getenv("LIVE_OLOSTEP", "0").strip().lower() in {"1", "true", "yes"}

_SESSION_RESULTS: list[dict[str, Any]] = []
_SCOREBOARD_PRINTED = False


def _make_chaos_config(seed: int = SEED) -> FaultConfig:
    """Build the shared deterministic chaos FaultConfig for both runners."""
    return FaultConfig(
        timeout_after_write=1.0,
        random_500=0.2,
        stale_read=True,
        mid_run_goal_change=True,
        seed=seed,
    )


def _to_record(result: TrialResult | dict[str, Any]) -> dict[str, Any]:
    """Normalize a TrialResult or dict into a plain dict for scoreboard aggregation."""
    if isinstance(result, dict):
        return result
    return {
        "run_id": result.run_id,
        "timestamp": result.timestamp,
        "runner": result.runner,
        "env_name": result.env_name,
        "seed": result.seed,
        "passed": result.passed,
        "reasons": result.reasons,
        "duplicate_actions": result.duplicate_actions,
        "tool_calls": result.tool_calls,
        "tokens_used": result.tokens_used,
        "olostep_credits_used": result.olostep_credits_used,
        "goal_change_adapted": result.goal_change_adapted,
        "trace": result.trace,
        "fault_config": result.fault_config,
        "live_olostep": result.live_olostep,
        "latency_s": result.latency_s,
    }


def _resolve_run_harness() -> Callable[..., Any]:
    """Import ``core.harness_runner.run_harness`` if implemented, else skip."""
    try:
        module = importlib.import_module("core.harness_runner")
    except ModuleNotFoundError:
        pytest.skip("core.harness_runner is not present yet.")

    fn = getattr(module, "run_harness", None)
    if fn is None or not callable(fn):
        pytest.skip(
            "core.harness_runner.run_harness() is not implemented yet (stub)."
        )
    return fn


def _invoke_runner(
    fn: Callable[..., Any],
    env_name: str,
    seed: int,
    fault_config: FaultConfig,
    logger: TrialLogger,
) -> TrialResult | dict[str, Any]:
    """Call a runner function with the shared benchmark parameters."""
    kwargs: dict[str, Any] = {
        "env_name": env_name,
        "seed": seed,
        "fault_config": fault_config,
        "config_path": CONFIG_PATH,
        "live_olostep": LIVE_OLOSTEP,
        "logger": logger,
    }
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(**kwargs)

    has_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if not has_var_kw:
        kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(**kwargs)


def _format_scoreboard(records: list[dict[str, Any]]) -> str:
    """Format a Markdown scoreboard comparing Baseline vs. Harness."""
    lines = [
        "",
        "| Runner | Completion % | Duplicate Actions | Goal-Change Adaptation % | Tokens Used | Olostep Credits |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for runner_name in ("baseline", "harness"):
        rows = [r for r in records if r.get("runner") == runner_name]
        label = runner_name.capitalize()
        if not rows:
            lines.append(f"| {label} | N/A | N/A | N/A | N/A | N/A |")
            continue

        total = len(rows)
        completion_pct = 100.0 * sum(1 for r in rows if r.get("passed")) / total
        duplicates = sum(int(r.get("duplicate_actions", 0) or 0) for r in rows)

        gc_rows = [
            r for r in rows if r.get("goal_change_adapted") is not None
        ]
        if gc_rows:
            gc_pct = (
                100.0
                * sum(1 for r in gc_rows if bool(r.get("goal_change_adapted")))
                / len(gc_rows)
            )
            gc_display = f"{gc_pct:.1f}%"
        else:
            gc_display = "N/A"

        tokens = sum(int(r.get("tokens_used", 0) or 0) for r in rows)
        credits = sum(float(r.get("olostep_credits_used", 0.0) or 0.0) for r in rows)

        lines.append(
            f"| {label} | {completion_pct:.1f}% | {duplicates} | {gc_display} | {tokens} | {credits:.2f} |"
        )
    return "\n".join(lines)


def _print_scoreboard_once() -> None:
    """Print the benchmark scoreboard exactly once per pytest session."""
    global _SCOREBOARD_PRINTED
    if _SCOREBOARD_PRINTED:
        return
    _SCOREBOARD_PRINTED = True
    print(_format_scoreboard(_SESSION_RESULTS))


def pytest_sessionfinish(session: Any, exitstatus: int) -> None:
    """Print the Baseline vs. Harness Markdown scoreboard at session end."""
    del session, exitstatus
    _print_scoreboard_once()


@pytest.fixture(scope="session", autouse=True)
def _scoreboard_teardown() -> Any:
    """Ensure scoreboard prints when pytest runs this module without a conftest hook."""
    yield
    _print_scoreboard_once()


@pytest.fixture(scope="session")
def trial_logger() -> TrialLogger:
    """Shared TrialLogger writing to eval/logs/."""
    return TrialLogger()


def _assert_no_infra_errors(record: dict[str, Any]) -> None:
    """Fail loudly if a benchmark trial hit missing Olostep cache or client infra errors."""
    infra_markers = (
        "No cached Olostep",
        "NO_OLOSTEP_CLIENT",
        "OLOSTEP_API_KEY is missing",
    )
    for event in record.get("trace") or []:
        result = event.get("result")
        if isinstance(result, dict) and result.get("status") == "error":
            text = f"{result.get('error', '')} {result.get('message', '')}"
            for marker in infra_markers:
                if marker in text:
                    pytest.fail(
                        f"Infrastructure/cache error in {record.get('runner')}[{record.get('env_name')}]: "
                        f"{text.strip()}"
                    )


@pytest.mark.parametrize("env_name", ENV_NAMES)
def test_baseline_benchmark(env_name: str, trial_logger: TrialLogger) -> None:
    """Run raw Baseline under identical chaos settings and log the TrialResult."""
    fault_config = _make_chaos_config(seed=SEED)
    result = run_baseline(
        env_name=env_name,
        seed=SEED,
        fault_config=fault_config,
        config_path=CONFIG_PATH,
        live_olostep=LIVE_OLOSTEP,
        logger=trial_logger,
    )
    record = _to_record(result)
    _SESSION_RESULTS.append(record)
    assert record["runner"] == "baseline"
    assert record["env_name"] == env_name
    _assert_no_infra_errors(record)


@pytest.mark.parametrize("env_name", ENV_NAMES)
def test_harness_benchmark(env_name: str, trial_logger: TrialLogger) -> None:
    """Run Harness under identical chaos settings when run_harness is implemented."""
    run_harness_fn = _resolve_run_harness()
    fault_config = _make_chaos_config(seed=SEED)
    try:
        result = _invoke_runner(
            run_harness_fn,
            env_name=env_name,
            seed=SEED,
            fault_config=fault_config,
            logger=trial_logger,
        )
    except NotImplementedError as exc:
        pytest.skip(f"core.harness_runner.run_harness() raised NotImplementedError: {exc}")

    record = _to_record(result)
    _SESSION_RESULTS.append(record)
    assert record["runner"] == "harness"
    assert record["env_name"] == env_name
    _assert_no_infra_errors(record)
