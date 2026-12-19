"""Harness-protected agent execution loop (Step 5 stub)."""

from __future__ import annotations

from typing import Any

from core.config import Settings
from core.llm_client import LLMClient
from envs.base import BaseEnv


class HarnessRunner:
    """Task-agnostic LLM <-> harness <-> tool loop using locked experiment settings.

    TODO (Step 5):
        - Pin initial task goal and constraints in ``Ledger``.
        - Inject pinned ledger state and handle mid-run ``GoalChangeEvent`` updates.
        - Route tool calls through ``ToolMiddleware`` (idempotency + reconciliation).
        - Gate completion with ``Verifier.verify_before_done()`` and budget checks.
        - Log full structured traces to SQLite and JSONL.
    """

    def __init__(self, settings: Settings, llm: LLMClient) -> None:
        self.settings = settings
        self.llm = llm

    def run(self, env: BaseEnv, run_id: str | None = None) -> dict[str, Any]:
        """Execute one harness-wrapped episode against ``env``."""
        raise NotImplementedError("TODO (Step 5): implement HarnessRunner.run().")
