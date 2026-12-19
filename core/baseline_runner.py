"""Raw baseline agent loop without harness protections (Step 5 stub)."""

from __future__ import annotations

from typing import Any

from core.config import Settings
from core.llm_client import LLMClient
from envs.base import BaseEnv


class BaselineRunner:
    """Direct LLM <-> tool loop with no ledger, idempotency, or verifier.

    TODO (Step 5):
        - Loop up to ``settings.max_steps`` forwarding tool calls straight to ``env``.
        - Record calls, duplicates, errors, token usage, and final ``verify_goal()`` result.
    """

    def __init__(self, settings: Settings, llm: LLMClient) -> None:
        self.settings = settings
        self.llm = llm

    def run(self, env: BaseEnv, run_id: str | None = None) -> dict[str, Any]:
        """Execute one raw baseline episode against ``env``."""
        raise NotImplementedError("TODO (Step 5): implement BaselineRunner.run().")
