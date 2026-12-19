"""Verify-before-done gate and hard step/retry/token budget guards."""

from __future__ import annotations

from typing import Any, Callable


class Verifier:
    """Enforces execution budgets and live state verification before stopping."""

    def __init__(
        self,
        max_steps: int,
        retry_limit: int = 3,
        max_tokens: int | None = None,
    ) -> None:
        self.max_steps = int(max_steps)
        self.retry_limit = int(retry_limit)
        self.max_tokens = int(max_tokens) if max_tokens is not None else None
        self._retry_counts: dict[str, int] = {}

    def check_budget(self, step: int, total_tokens: int) -> tuple[bool, str | None]:
        """Return ``(within_budget, reason)`` for the current step and token counts."""
        if step > self.max_steps:
            return False, f"Exceeded max_steps limit ({self.max_steps})."
        if self.max_tokens is not None and total_tokens > self.max_tokens:
            return (
                False,
                f"Exceeded max_tokens budget ({total_tokens} > {self.max_tokens}).",
            )
        return True, None

    def record_retry(self, key: str) -> tuple[bool, str | None]:
        """Increment retry count for ``key`` and enforce ``retry_limit``."""
        count = self._retry_counts.get(key, 0) + 1
        self._retry_counts[key] = count
        if count > self.retry_limit:
            return (
                False,
                f"Retry limit ({self.retry_limit}) exceeded for {key}.",
            )
        return True, None

    def record_success(self, key: str) -> None:
        """Reset the retry counter for ``key`` after a successful tool call."""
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
            passed, report = bool(raw[0]), dict(raw[1])
            report.setdefault("passed", passed)
            report.setdefault("reasons", [])
            report.setdefault("duplicate_actions", 0)
            return passed, report

        report = dict(raw)
        passed = bool(report.get("passed", False))
        report.setdefault("reasons", [])
        report.setdefault("duplicate_actions", 0)
        return passed, report
