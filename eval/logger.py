"""JSONL + SQLite trace logger for calls, duplicates, tokens, credits, and pass/fail (Step 5 stub)."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

RUN_SUMMARY_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS run_summaries (
    run_id TEXT PRIMARY KEY,
    mode TEXT NOT NULL,
    env_name TEXT NOT NULL,
    total_calls INTEGER NOT NULL DEFAULT 0,
    duplicate_actions INTEGER NOT NULL DEFAULT 0,
    tokens_used INTEGER NOT NULL DEFAULT 0,
    olostep_credits_used REAL NOT NULL DEFAULT 0.0,
    passed INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


class TraceLogger:
    """Writes structured run events to both JSONL and SQLite trace/scoreboard tables.

    Tracked scoreboard columns in ``run_summaries``:
        - ``tokens_used``
        - ``duplicate_actions``
        - ``olostep_credits_used``
        - ``total_calls``
        - ``passed``

    TODO (Step 5):
        - Append step-level tool call records (args, result, error, duplicate flag,
          ``olostep_credits_used``, latency) to ``action_log`` and JSONL.
        - Record run-level summary metrics in ``run_summaries`` for Baseline vs.
          Harness comparison (including exact Olostep credit savings).
    """

    def __init__(
        self,
        conn: sqlite3.Connection,
        jsonl_path: str | Path,
        run_id: str,
        mode: str,
    ) -> None:
        self.conn = conn
        self.jsonl_path = Path(jsonl_path)
        self.run_id = run_id
        self.mode = mode
        self.conn.executescript(RUN_SUMMARY_SCHEMA_SQL)
        self.conn.commit()

    def log_action(self, record: dict[str, Any]) -> None:
        """Persist a single tool call event to SQLite and JSONL."""
        raise NotImplementedError("TODO (Step 5): implement TraceLogger.log_action().")

    def log_summary(self, summary: dict[str, Any]) -> None:
        """Persist final episode metrics (calls, duplicate_actions, tokens_used, olostep_credits_used, pass/fail)."""
        raise NotImplementedError("TODO (Step 5): implement TraceLogger.log_summary().")
