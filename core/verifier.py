"""Verify-before-done gate and hard step/retry/token/credit budget guards."""

from __future__ import annotations

import math
from typing import Any, Callable

DEFAULT_MAX_TOKENS = 150_000
DEFAULT_MAX_CREDITS = 200.0
DEFAULT_MAX_TOTAL_FAILURES = 12


class Verifier:
    """Enforces execution budgets and live state verification before stopping."""

    def __init__(
        self,
        max_steps: int,
        retry_limit: int = 3,
        max_tokens: int | None = DEFAULT_MAX_TOKENS,
        max_credits: float | None = DEFAULT_MAX_CREDITS,
        max_total_failures: int = DEFAULT_MAX_TOTAL_FAILURES,
    ) -> None:
        self.max_steps = int(max_steps)
        self.retry_limit = int(retry_limit)
        self.max_tokens = int(max_tokens) if max_tokens is not None else None
        self.max_credits = float(max_credits) if max_credits is not None else None
        self.max_total_failures = int(max_total_failures)
        self._retry_counts: dict[str, int] = {}
        self._total_failures: int = 0

    def check_budget(
        self,
        step: int,
        total_tokens: int,
        total_credits: float = 0.0,
    ) -> tuple[bool, str | None]:
        """Return ``(within_budget, reason)`` for step, token, and credit counts."""
        safe_tokens = max(0, int(total_tokens))
        safe_credits = (
            max(0.0, float(total_credits))
            if isinstance(total_credits, (int, float))
            and not isinstance(total_credits, bool)
            and math.isfinite(float(total_credits))
            else 0.0
        )
        if step > self.max_steps:
            return False, f"Exceeded max_steps limit ({self.max_steps})."
        if self.max_tokens is not None and safe_tokens > self.max_tokens:
            return (
                False,
                f"Exceeded max_tokens budget ({safe_tokens} > {self.max_tokens}).",
            )
        if self.max_credits is not None and safe_credits > self.max_credits:
            return (
                False,
                f"Exceeded max_credits budget ({safe_credits:.2f} > {self.max_credits:.2f}).",
            )
        return True, None

    def record_retry(
        self, key: str, *, count_towards_tool_retry: bool = True
    ) -> tuple[bool, str | None]:
        """Increment failure counters and enforce per-tool and episode failure caps."""
        self._total_failures += 1
        if count_towards_tool_retry:
            count = self._retry_counts.get(key, 0) + 1
            self._retry_counts[key] = count
            if count > self.retry_limit:
                return (
                    False,
                    f"Retry limit ({self.retry_limit}) exceeded for {key}.",
                )
        if self._total_failures > self.max_total_failures:
            return (
                False,
                f"Total failure cap ({self.max_total_failures}) exceeded for episode.",
            )
        return True, None

    def record_success(self, key: str) -> None:
        """Reset the consecutive per-tool retry counter (episode total cap stays intact)."""
        self._retry_counts.pop(key, None)

    def verify_before_done(
        self,
        verify_fn: Callable[[], dict[str, Any] | tuple[bool, dict[str, Any]]],
        unresolved_ambiguities: list[str] | None = None,
    ) -> tuple[bool, dict[str, Any]]:
        """Block completion unless ambiguities are resolved and live state passes."""
        if unresolved_ambiguities:
            report = {
                "passed": False,
                "reasons": [
                    f"Unresolved UNKNOWN_OUTCOME action(s): {unresolved_ambiguities}. "
                    "Reconcile with read-only tools before finishing."
                ],
                "duplicate_actions": 0,
            }
            return False, report

        raw = verify_fn()
        if isinstance(raw, tuple):
            report = dict(raw[1])
            passed = bool(raw[0]) and bool(report.get("passed", True))
            report["passed"] = passed
            report.setdefault("reasons", [])
            report.setdefault("duplicate_actions", 0)
            return passed, report

        report = dict(raw)
        passed = bool(report.get("passed", False))
        report["passed"] = passed
        report.setdefault("reasons", [])
        report.setdefault("duplicate_actions", 0)
        return passed, report
