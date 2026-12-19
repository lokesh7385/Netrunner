"""Verify-before-done gate and step/token budget guard (Step 4 stub)."""

from __future__ import annotations

from typing import Any, Callable


class Verifier:
    """Enforces completion verification and execution budgets before stopping.

    TODO (Step 4):
        - Guard step count (``max_steps``) and optional token budget per run.
        - Intercept final-answer attempts and run ``verify_fn`` before accepting completion.
        - Feed structured failure reasons back to the agent so it can repair missing work.
    """

    def __init__(self, max_steps: int, max_tokens: int | None = None) -> None:
        self.max_steps = max_steps
        self.max_tokens = max_tokens

    def check_budget(self, step: int, total_tokens: int) -> tuple[bool, str | None]:
        """Return ``(within_budget, reason)`` for the current run totals."""
        raise NotImplementedError("TODO (Step 4): implement Verifier.check_budget().")

    def verify_before_done(
        self,
        verify_fn: Callable[[], tuple[bool, dict[str, Any]]],
    ) -> tuple[bool, dict[str, Any]]:
        """Run the environment completion check before allowing the agent to finish."""
        raise NotImplementedError("TODO (Step 4): implement Verifier.verify_before_done().")
