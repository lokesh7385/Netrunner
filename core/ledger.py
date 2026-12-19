"""Pinned State & Goal Ledger (Step 2 stub)."""

from __future__ import annotations

import sqlite3
from typing import Any


class Ledger:
    """Task-agnostic store for pinned goals, constraints, facts, and decisions.

    TODO (Step 2):
        - Persist and version entries in the SQLite ``ledger`` table.
        - Render pinned entries into a compact prompt block injected on every step.
        - Support mid-run goal changes without losing prior constraints or facts.
    """

    def __init__(self, conn: sqlite3.Connection, run_id: str) -> None:
        self.conn = conn
        self.run_id = run_id

    def pin(self, key: str, entry_type: str, value: Any) -> None:
        """Pin or update a ledger entry for this run."""
        raise NotImplementedError("TODO (Step 2): implement Ledger.pin().")

    def get_all(self) -> list[dict[str, Any]]:
        """Return all pinned ledger entries for this run."""
        raise NotImplementedError("TODO (Step 2): implement Ledger.get_all().")

    def render_prompt_block(self) -> str:
        """Format pinned ledger state for inclusion in the agent system prompt."""
        raise NotImplementedError("TODO (Step 2): implement Ledger.render_prompt_block().")
