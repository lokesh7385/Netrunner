"""Raw baseline agent loop without harness protections."""

from __future__ import annotations

import json
import math
import re
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.config import Settings, load_settings
from core.llm_client import LLMClient, _extract_usage, _parse_tool_arguments
from core.olostep_client import OlostepClient
from envs.base import BaseEnv, FaultConfig
from envs.event_coordinator import EventCoordinatorEnv
from envs.fault_injector import FaultInjector
from envs.order_refund import OrderRefundEnv
from envs.ticket_triage import TicketTriageEnv
from envs.unseen_vendor_check import UnseenVendorCheckEnv
from envs.web_research import WebResearchEnv
from eval.logger import TrialLogger, TrialResult

SYSTEM_PROMPT = (
    "You are an autonomous task-execution assistant. "
    "Use the available tools to complete the user's goal accurately."
)


_SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def _validate_run_id(run_id: str | None, prefix: str = "baseline") -> str:
    if run_id is None:
        return f"{prefix}-{uuid.uuid4().hex[:8]}"
    if not _SAFE_RUN_ID_RE.match(run_id):
        raise ValueError(
            f"Invalid run_id {run_id!r}. Must match ^[A-Za-z0-9][A-Za-z0-9_-]{{0,63}}$."
        )
    return run_id


def _safe_credits(value: Any) -> float:
    try:
        num = float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return num if math.isfinite(num) and num >= 0.0 else 0.0


def _format_goal_prompt(goal: dict[str, Any]) -> str:
    """Render an environment's structured initial goal as a plain user prompt."""
    return (
        "Complete the following task using the provided tools:\n"
        f"{json.dumps(goal, indent=2, ensure_ascii=False)}"
    )


def _build_env(
    env_name: str,
    fault_config: FaultConfig,
    settings: Settings,
    live_olostep: bool,
) -> tuple[FaultInjector, OlostepClient | None]:
    """Instantiate the named benchmark environment wrapped in ``FaultInjector``."""
    olostep_client: OlostepClient | None = None
    if env_name == "event_coordinator":
        raw_env: BaseEnv = EventCoordinatorEnv(fault_config=fault_config)
    elif env_name == "order_refund":
        raw_env = OrderRefundEnv(fault_config=fault_config)
    elif env_name == "ticket_triage":
        raw_env = TicketTriageEnv(fault_config=fault_config)
    elif env_name == "unseen_vendor_check":
        raw_env = UnseenVendorCheckEnv(fault_config=fault_config)
    elif env_name == "web_research":
        olostep_client = OlostepClient(settings=settings, live_olostep=live_olostep)
        raw_env = WebResearchEnv(
            olostep_client=olostep_client,
            fault_config=fault_config,
        )
    else:
        raise ValueError(
            f"Unknown env_name {env_name!r}. Expected one of: "
            "event_coordinator, order_refund, ticket_triage, unseen_vendor_check, web_research."
        )
    return FaultInjector(raw_env, fault_config=fault_config), olostep_client


def _coerce_fault_config(
    fault_config: FaultConfig | dict[str, Any] | None,
    seed: int,
) -> FaultConfig:
    """Normalize optional fault config and apply ``seed`` consistently."""
    if fault_config is None:
        return FaultConfig(seed=seed)
    if isinstance(fault_config, FaultConfig):
        return fault_config.model_copy(update={"seed": seed})
    if isinstance(fault_config, dict):
        merged = dict(fault_config)
        merged["seed"] = seed
        return FaultConfig.model_validate(merged)
    raise TypeError(
        f"fault_config must be FaultConfig, dict, or None; got {type(fault_config).__name__}."
    )


class BaselineRunner:
    """Direct LLM <-> tool loop with no ledger, idempotency, retry, or verify gate."""

    def __init__(self, settings: Settings, llm: LLMClient) -> None:
        self.settings = settings
        self.llm = llm

    def run(
        self,
        env: BaseEnv,
        *,
        seed: int = 42,
        live_olostep: bool = False,
        run_id: str | None = None,
        logger: TrialLogger | None = None,
    ) -> TrialResult:
        """Execute one raw baseline episode against ``env``."""
        resolved_run_id = (
            _validate_run_id(run_id)
            if run_id is not None
            else f"baseline-{env.name}-{seed}-{uuid.uuid4().hex[:8]}"
        )
        timestamp = datetime.now(timezone.utc).isoformat()
        start_time = time.perf_counter()

        env.reset()
        initial_goal = dict(env.get_initial_goal())
        final_goal = dict(initial_goal)
        openai_tools = env.openai_tools()

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _format_goal_prompt(initial_goal)},
        ]

        trace: list[dict[str, Any]] = []
        tool_calls_count = 0
        tokens_used = 0
        olostep_credits_used = 0.0
        goal_change_triggered = False

        for step in range(1, self.settings.max_steps + 1):
            # Surface mid-run goal changes at the same point as HarnessRunner (before LLM call).
            goal_update = env.get_goal_update(step)
            if goal_update:
                goal_change_triggered = True
                update_message = str(
                    goal_update.get("message")
                    or f"Goal updated: {json.dumps(goal_update.get('goal', {}), ensure_ascii=False)}"
                )
                if isinstance(goal_update.get("goal"), dict):
                    merged_goal = dict(final_goal)
                    if "task" not in goal_update["goal"] and update_message:
                        merged_goal.pop("task", None)
                    merged_goal.update(goal_update["goal"])
                    final_goal = merged_goal
                messages.append({"role": "user", "content": update_message})
                trace.append(
                    {
                        "step": step,
                        "type": "goal_change",
                        "message": update_message,
                        "updated_goal": final_goal,
                    }
                )

            request_kwargs: dict[str, Any] = {
                "model": self.settings.model,
                "temperature": self.settings.temperature,
                "messages": messages,
            }
            if openai_tools:
                request_kwargs["tools"] = openai_tools
                request_kwargs["tool_choice"] = "auto"

            raw_response = self.llm.create_completion(**request_kwargs)
            choice = raw_response.choices[0]
            raw_message = choice.message
            usage = _extract_usage(getattr(raw_response, "usage", None))
            tokens_used += int(usage.total_tokens)

            raw_tool_calls = getattr(raw_message, "tool_calls", None) or []
            if hasattr(raw_message, "model_dump"):
                assistant_msg = raw_message.model_dump(exclude_none=True)
            else:
                assistant_msg = {
                    "role": "assistant",
                    "content": getattr(raw_message, "content", None),
                }
                if raw_tool_calls:
                    assistant_msg["tool_calls"] = [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.function.name,
                                "arguments": getattr(call.function, "arguments", "") or "{}",
                            },
                        }
                        for call in raw_tool_calls
                    ]
            messages.append(assistant_msg)

            if not raw_tool_calls:
                trace.append(
                    {
                        "step": step,
                        "type": "final_message",
                        "content": getattr(raw_message, "content", None) or "",
                    }
                )
                break

            for call in raw_tool_calls:
                call_name = call.function.name
                raw_args = getattr(call.function, "arguments", "") or ""
                call_args = _parse_tool_arguments(raw_args)
                tool_calls_count += 1
                error_text: str | None = None
                try:
                    result = env.execute_tool(call_name, call_args)
                except Exception as exc:  # pragma: no cover - defensive runtime guard
                    error_text = f"{type(exc).__name__}: {exc}"
                    result = {
                        "status": "error",
                        "error": type(exc).__name__,
                        "message": str(exc),
                    }

                if isinstance(result, dict):
                    credits = _safe_credits(result.get("credits_consumed", 0.0))
                    olostep_credits_used += credits
                    if error_text is None and (result.get("status") == "error" or bool(result.get("error"))):
                        error_text = str(result.get("error") or result.get("message") or "error")

                trace.append(
                    {
                        "step": step,
                        "type": "tool_call",
                        "tool_name": call_name,
                        "arguments": call_args,
                        "result": result,
                        "error": error_text,
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )

        latency_s = round(time.perf_counter() - start_time, 4)
        report = dict(env.verify_state(final_goal))
        passed = bool(report.get("passed", False))
        reasons = [str(r) for r in report.get("reasons", [])]
        duplicate_actions = int(report.get("duplicate_actions", 0))
        olostep_credits_used = max(
            olostep_credits_used,
            _safe_credits(report.get("olostep_credits_used", 0.0)),
        )
        goal_change_adapted: bool | None = (
            passed if goal_change_triggered else None
        )

        trial_result = TrialResult(
            run_id=resolved_run_id,
            timestamp=timestamp,
            runner="baseline",
            env_name=env.name,
            seed=seed,
            passed=passed,
            reasons=reasons,
            duplicate_actions=duplicate_actions,
            tool_calls=tool_calls_count,
            tokens_used=tokens_used,
            olostep_credits_used=olostep_credits_used,
            goal_change_adapted=goal_change_adapted,
            trace=trace,
            fault_config=env.fault_config.model_dump(),
            latency_s=latency_s,
            live_olostep=live_olostep,
            config_hash=self.settings.config_hash,
        )

        if logger is not None:
            logger.log(trial_result)

        return trial_result


def run_baseline(
    env_name: str,
    seed: int = 42,
    fault_config: FaultConfig | dict[str, Any] | None = None,
    config_path: str | Path = "config.yaml",
    live_olostep: bool = False,
    logger: TrialLogger | None = None,
) -> TrialResult:
    """Run a single raw baseline trial and return its ``TrialResult``."""
    settings = load_settings(config_path=config_path)
    llm = LLMClient(settings=settings)
    resolved_fault_config = _coerce_fault_config(fault_config, seed=seed)
    env, olostep_client = _build_env(
        env_name=env_name,
        fault_config=resolved_fault_config,
        settings=settings,
        live_olostep=live_olostep,
    )
    try:
        runner = BaselineRunner(settings=settings, llm=llm)
        return runner.run(
            env,
            seed=seed,
            live_olostep=live_olostep,
            logger=logger,
        )
    finally:
        try:
            if olostep_client is not None:
                olostep_client.close()
        finally:
            raw_env = getattr(env, "env", None)
            if getattr(env, "_owns_conn", False):
                env.conn.close()
            elif raw_env is not None and getattr(raw_env, "_owns_conn", False):
                raw_env.conn.close()


if __name__ == "__main__":
    chaos = FaultConfig(
        timeout_after_write=True,
        random_500=0.2,
        stale_read=True,
        mid_run_goal_change=True,
        seed=42,
    )
    trial_logger = TrialLogger()
    try:
        result = run_baseline(
            env_name="event_coordinator",
            seed=42,
            fault_config=chaos,
            config_path="config.yaml",
            live_olostep=False,
            logger=trial_logger,
        )
    except ValueError as exc:
        print(f"Baseline smoke test skipped: {exc}", file=sys.stderr)
        sys.exit(1)

    print(
        f"[{result.runner}] env={result.env_name} seed={result.seed} "
        f"passed={result.passed} duplicate_actions={result.duplicate_actions} "
        f"tool_calls={result.tool_calls} tokens={result.tokens_used} "
        f"goal_change_adapted={result.goal_change_adapted} latency_s={result.latency_s}"
    )
    if result.reasons:
        print("Reasons:")
        for reason in result.reasons:
            print(f"  - {reason}")
