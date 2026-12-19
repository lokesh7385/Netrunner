"""CLI runner for Baseline vs. Harness on unseen JSON scenarios.

Scenarios live in ``eval/unseen_data/*.json`` and seed the corresponding
environment via ``scenario_data``. Results are appended to
``eval/logs/unseen_trials.jsonl`` (never ``trials.jsonl``), so the locked
benchmark scoreboard is untouched.

Examples (from the repository root):

    python eval/run_unseen.py --file eval/unseen_data/unseen_vendor.json --dry-run
    python eval/run_unseen.py --file eval/unseen_data/unseen_vendor.json
    python eval/run_unseen.py --all
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
import time
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
UNSEEN_DATA_DIR = Path(__file__).resolve().parent / "unseen_data"
UNSEEN_LOG_PATH = REPO_ROOT / "eval" / "logs" / "unseen_trials.jsonl"
SEED = 42


def _chaos_config(seed: int = SEED):
    """Exact locked chaos config shared with eval/test_benchmark.py."""
    from envs.base import FaultConfig

    return FaultConfig(
        timeout_after_write=1.0,
        random_500=0.2,
        stale_read=True,
        mid_run_goal_change=True,
        seed=seed,
    )


def _env_class(env_name: str):
    from envs.event_coordinator import EventCoordinatorEnv
    from envs.order_refund import OrderRefundEnv
    from envs.unseen_vendor_check import UnseenVendorCheckEnv

    return {
        "event_coordinator": EventCoordinatorEnv,
        "order_refund": OrderRefundEnv,
        "unseen_vendor_check": UnseenVendorCheckEnv,
    }[env_name]


def _resolve_path(raw: str) -> Path:
    path = Path(raw)
    if path.exists():
        return path
    candidate = REPO_ROOT / path
    if candidate.exists():
        return candidate
    return path


def load_scenario(path: Path) -> dict[str, Any]:
    """Load and minimally validate an unseen scenario JSON file."""
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: scenario must be a JSON object.")
    env_name = data.get("env_name")
    try:
        _env_class(str(env_name))
    except KeyError:
        raise ValueError(
            f"{path}: unknown env_name {env_name!r}. "
            "Expected one of: event_coordinator, order_refund, unseen_vendor_check."
        ) from None
    return data


def _build_env(scenario: dict[str, Any], fault_config):
    """Instantiate a fresh scenario-seeded env wrapped in FaultInjector."""
    from envs.fault_injector import FaultInjector

    raw_env = _env_class(str(scenario["env_name"]))(
        fault_config=fault_config,
        scenario_data=scenario,
    )
    return FaultInjector(raw_env, fault_config=fault_config)


def _close_env(env: Any) -> None:
    raw_env = getattr(env, "env", None)
    for candidate in (env, raw_env):
        if candidate is not None and getattr(candidate, "_owns_conn", False):
            try:
                candidate.conn.close()
            except Exception:
                pass


def _run_baseline(scenario: dict[str, Any], settings, llm, seed: int):
    from core.baseline_runner import BaselineRunner

    env = _build_env(scenario, _chaos_config(seed))
    try:
        return BaselineRunner(settings=settings, llm=llm).run(
            env, seed=seed, live_olostep=False
        )
    finally:
        _close_env(env)


def _run_harness(scenario: dict[str, Any], settings, llm, seed: int):
    from core.harness_runner import HarnessRunner
    from eval.logger import TrialResult

    env = _build_env(scenario, _chaos_config(seed))
    start_time = time.perf_counter()
    timestamp = datetime.now(timezone.utc).isoformat()
    run_id = f"harness-unseen-{seed}-{uuid.uuid4().hex[:8]}"
    try:
        result = HarnessRunner(settings=settings, llm=llm).run(env, run_id=run_id)
        latency_s = round(time.perf_counter() - start_time, 4)
        raw_gca = result.get("goal_change_adapted")
        return TrialResult(
            run_id=result["run_id"],
            timestamp=timestamp,
            runner="harness",
            env_name=env.name,
            seed=seed,
            passed=bool(result["passed"]),
            reasons=[str(r) for r in result.get("reasons", [])],
            duplicate_actions=int(result.get("duplicate_actions", 0)),
            tool_calls=int(result.get("tool_calls", 0)),
            tokens_used=int(result.get("tokens_used", 0)),
            olostep_credits_used=float(result.get("olostep_credits_used", 0.0)),
            goal_change_adapted=None if raw_gca is None else bool(raw_gca),
            trace=list(result.get("trace", [])),
            fault_config=env.fault_config.model_dump(),
            latency_s=latency_s,
            live_olostep=False,
            config_hash=settings.config_hash,
        )
    finally:
        _close_env(env)


def _append_unseen_log(result, scenario_path: Path, scenario: dict[str, Any]) -> dict[str, Any]:
    from eval.logger import redact_secrets

    record = redact_secrets(asdict(result))
    record["scenario_file"] = scenario_path.name
    record["scenario_name"] = scenario.get("scenario_name", scenario_path.stem)
    UNSEEN_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    is_new = not UNSEEN_LOG_PATH.exists()
    with UNSEEN_LOG_PATH.open("a", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            fh.flush()
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    if is_new:
        try:
            os.chmod(UNSEEN_LOG_PATH, 0o600)
        except OSError:
            pass
    return record


def _format_tables(records: list[dict[str, Any]]) -> str:
    lines = [
        "",
        "| Scenario | Runner | Passed | Duplicate Actions | Goal-Change Adapted | Tokens Used | Olostep Credits | Reasons |",
        "| --- | --- | --- | ---: | --- | ---: | ---: | --- |",
    ]
    for r in records:
        reasons = "; ".join(r.get("reasons") or []) or "-"
        lines.append(
            f"| {r.get('scenario_name')} | {r.get('runner')} | {r.get('passed')} "
            f"| {r.get('duplicate_actions')} | {r.get('goal_change_adapted')} "
            f"| {r.get('tokens_used')} | {float(r.get('olostep_credits_used', 0.0) or 0.0):.2f} | {reasons} |"
        )
    lines += [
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
        completion = 100.0 * sum(1 for r in rows if r.get("passed")) / len(rows)
        duplicates = sum(int(r.get("duplicate_actions", 0) or 0) for r in rows)
        gc_rows = [r for r in rows if r.get("goal_change_adapted") is not None]
        gc_display = (
            f"{100.0 * sum(1 for r in gc_rows if r.get('goal_change_adapted')) / len(gc_rows):.1f}%"
            if gc_rows
            else "N/A"
        )
        tokens = sum(int(r.get("tokens_used", 0) or 0) for r in rows)
        credits = sum(float(r.get("olostep_credits_used", 0.0) or 0.0) for r in rows)
        lines.append(
            f"| {label} | {completion:.1f}% | {duplicates} | {gc_display} | {tokens} | {credits:.2f} |"
        )
    return "\n".join(lines)


def _dry_run(scenarios: list[tuple[Path, dict[str, Any]]]) -> int:
    """Validate JSON + env seeding/goal-update offline. No LLM/API calls."""
    fault_config = _chaos_config()
    for path, scenario in scenarios:
        env = _build_env(scenario, fault_config)
        try:
            initial_goal = env.get_initial_goal()
            update = env.get_goal_update(fault_config.goal_change_after_step)
            final_goal = (update or {}).get("goal", initial_goal)
            tools = [t.name for t in env.get_tools()]
            print(
                f"DRY-RUN OK {path.name}: env={env.name} tools={len(tools)} "
                f"initial_goal_version={initial_goal.get('goal_version')} "
                f"goal_update={'yes' if update else 'no'} "
                f"final_goal_keys={sorted(final_goal.keys())}"
            )
            print(f"  task: {str(initial_goal.get('task', ''))[:160]}")
            if update:
                print(f"  update: {str(update.get('message', ''))[:200]}")
            print(f"  tools: {', '.join(tools)}")
        finally:
            _close_env(env)
    print("Dry-run complete: JSON loading and env seeding OK (no API calls made).")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Baseline vs. Harness on unseen scenarios.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--file", help="Scenario JSON file, e.g. eval/unseen_data/unseen_vendor.json")
    group.add_argument("--all", action="store_true", help="Run every scenario in eval/unseen_data/")
    parser.add_argument("--dry-run", action="store_true", help="Validate scenarios offline; no LLM calls.")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args(argv)

    if args.all:
        paths = sorted(UNSEEN_DATA_DIR.glob("*.json"))
        if not paths:
            parser.error(f"No scenario JSON files found in {UNSEEN_DATA_DIR}")
    else:
        paths = [_resolve_path(args.file)]
        if not paths[0].exists():
            parser.error(f"Scenario file not found: {args.file}")

    scenarios: list[tuple[Path, dict[str, Any]]] = []
    for path in paths:
        try:
            scenarios.append((path, load_scenario(path)))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"error: failed to load scenario {path}: {exc}", file=sys.stderr)
            return 2

    if args.dry_run:
        return _dry_run(scenarios)

    from core.config import load_settings
    from core.llm_client import LLMClient

    settings = load_settings(config_path=args.config)
    print(
        f"Unseen benchmark: model={settings.model} temperature={settings.temperature} "
        f"seed={args.seed} chaos=timeout_after_write=1.0,random_500=0.2,"
        f"stale_read=True,mid_run_goal_change=True log={UNSEEN_LOG_PATH}"
    )
    llm = LLMClient(settings=settings)
    records: list[dict[str, Any]] = []
    for path, scenario in scenarios:
        for runner_name, runner_fn in (("baseline", _run_baseline), ("harness", _run_harness)):
            result = runner_fn(scenario, settings, llm, seed=args.seed)
            records.append(_append_unseen_log(result, path, scenario))
            print(
                f"{scenario.get('scenario_name', path.stem)} [{runner_name}]: "
                f"passed={result.passed} duplicates={result.duplicate_actions} "
                f"tokens={result.tokens_used} credits={result.olostep_credits_used:.2f}"
            )
    print(_format_tables(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
