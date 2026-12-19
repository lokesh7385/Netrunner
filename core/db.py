"""SQLite persistence layer for idempotency keys, action logs, and ledger state."""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS idempotency_keys (
    idempotency_key TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    args_hash TEXT NOT NULL,
    args_json TEXT,
    status TEXT NOT NULL,
    response_json TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS action_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    mode TEXT NOT NULL,
    step INTEGER NOT NULL,
    tool_name TEXT NOT NULL,
    args_json TEXT NOT NULL,
    idempotency_key TEXT,
    result_json TEXT,
    error TEXT,
    is_duplicate INTEGER NOT NULL DEFAULT 0,
    olostep_credits_used REAL NOT NULL DEFAULT 0.0,
    latency_ms REAL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_action_log_run_step
    ON action_log (run_id, step);

CREATE TABLE IF NOT EXISTS ledger (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    entry_key TEXT NOT NULL,
    entry_type TEXT NOT NULL,
    value_json TEXT NOT NULL,
    pinned INTEGER NOT NULL DEFAULT 1,
    version INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (run_id, entry_key)
);

CREATE INDEX IF NOT EXISTS idx_ledger_run_pinned
    ON ledger (run_id, pinned);
"""


def get_connection(db_path: str | Path) -> sqlite3.Connection:
    """Open a SQLite connection configured with row dict access and WAL mode."""
    target = str(db_path)
    if target != ":memory:":
        path = Path(target)
        path.parent.mkdir(parents=True, exist_ok=True)
        target = str(path)

    conn = sqlite3.connect(target, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 30000;")
    if target != ":memory:":
        conn.execute("PRAGMA journal_mode = WAL;")
    return conn


def init_db(db_path: str | Path) -> sqlite3.Connection:
    """Initialize required harness tables and return an open SQLite connection."""
    conn = get_connection(db_path)
    conn.executescript(SCHEMA_SQL)
    cols = {
        row["name"]
        for row in conn.execute("PRAGMA table_info(idempotency_keys)").fetchall()
    }
    if "args_json" not in cols:
        conn.execute("ALTER TABLE idempotency_keys ADD COLUMN args_json TEXT")
    conn.commit()
    return conn
