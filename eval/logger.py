"""Trial logging utilities for Netrunner evaluations."""

from __future__ import annotations

import fcntl
import json
import math
import os
import re
import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

_SECRET_PATTERN = re.compile(
    r"(?:"
    r"AIza[0-9A-Za-z_-]{16,}"
    r"|AQ\.[0-9A-Za-z_-]{16,}"
    r"|sk-[0-9A-Za-z_-]{16,}"
    r"|nvapi-[0-9A-Za-z_-]{16,}"
    r"|olostep_[0-9A-Za-z_-]{12,}"
    r"|ghp_[0-9A-Za-z]{20,}"
    r"|glpat-[0-9A-Za-z_-]{16,}"
    r"|AKIA[0-9A-Z]{16}"
    r")"
)
_AUTH_HEADER_PATTERN = re.compile(
    r"(?i)(Authorization\s*:\s*)(?:Bearer\s+)?[^\s\"',;]+"
)
_BEARER_PATTERN = re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}")
_QUERY_KEY_PATTERN = re.compile(
    r"(?i)([?&](?:api_?key|access_?token|token|key)=)[^&\s\"']+"
)
_SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_SQLITE_INT64_MIN = -(2**63)
_SQLITE_INT64_MAX = 2**63 - 1


def _clamp_int64(value: Any, default: int = 0) -> int:
    try:
        num = int(value)
    except (TypeError, ValueError):
        return default
    if num < _SQLITE_INT64_MIN:
        return _SQLITE_INT64_MIN
    if num > _SQLITE_INT64_MAX:
        return _SQLITE_INT64_MAX
    return num


def _chmod_private(path: Path) -> None:
    """Best-effort chmod 0o600 for newly created log/DB files."""
    try:
        if path.exists():
            os.chmod(path, 0o600)
    except OSError:
        pass


def redact_secrets(value: Any) -> Any:
    """Recursively redact API keys, Bearer/Authorization headers, and key query params."""
    if isinstance(value, str):
        out = _SECRET_PATTERN.sub("[REDACTED_KEY]", value)
        out = _AUTH_HEADER_PATTERN.sub(r"\1[REDACTED_KEY]", out)
        out = _BEARER_PATTERN.sub(r"\1[REDACTED_KEY]", out)
        out = _QUERY_KEY_PATTERN.sub(r"\1[REDACTED_KEY]", out)
        return out
    if isinstance(value, dict):
        return {k: redact_secrets(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_secrets(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_secrets(item) for item in value)
    return value

RunnerType = Literal["baseline", "harness"]

DEFAULT_LOG_DIR = Path(__file__).resolve().parent / "logs"

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS trials (
    run_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    runner TEXT NOT NULL CHECK (runner IN ('baseline', 'harness')),
    env_name TEXT NOT NULL,
    seed INTEGER NOT NULL,
    passed INTEGER NOT NULL,
    reasons TEXT NOT NULL,
    duplicate_actions INTEGER NOT NULL,
    tool_calls INTEGER NOT NULL,
    tokens_used INTEGER NOT NULL,
    olostep_credits_used REAL NOT NULL,
    goal_change_adapted INTEGER,
    trace TEXT NOT NULL,
    fault_config TEXT NOT NULL,
    live_olostep INTEGER NOT NULL DEFAULT 0,
    config_hash TEXT NOT NULL DEFAULT '',
    latency_s REAL NOT NULL
)
"""

_UPSERT_SQL = """
INSERT OR REPLACE INTO trials (
    run_id,
    timestamp,
    runner,
    env_name,
    seed,
    passed,
    reasons,
    duplicate_actions,
    tool_calls,
    tokens_used,
    olostep_credits_used,
    goal_change_adapted,
    trace,
    fault_config,
    live_olostep,
    config_hash,
    latency_s
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


@dataclass
class TrialResult:
    """Structured outcome for a single evaluation trial."""

    run_id: str
    timestamp: str
    runner: RunnerType
    env_name: str
    seed: int
    passed: bool
    reasons: list[str]
    duplicate_actions: int
    tool_calls: int
    tokens_used: int
    olostep_credits_used: float
    goal_change_adapted: bool | None
    trace: list[dict[str, Any]]
    fault_config: dict[str, Any]
    latency_s: float
    live_olostep: bool = False
    config_hash: str = ""


class TrialLogger:
    """Persists evaluation trials to both JSONL and SQLite."""

    def __init__(self, log_dir: str | Path = DEFAULT_LOG_DIR) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.log_dir / "trials.jsonl"
        self.db_path = self.log_dir / "trials.db"
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 30000;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def _init_db(self) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(_CREATE_TABLE_SQL)
                cols = {
                    row["name"]
                    for row in conn.execute("PRAGMA table_info(trials)").fetchall()
                }
                if "live_olostep" not in cols:
                    conn.execute(
                        "ALTER TABLE trials ADD COLUMN live_olostep INTEGER NOT NULL DEFAULT 0"
                    )
                if "config_hash" not in cols:
                    conn.execute(
                        "ALTER TABLE trials ADD COLUMN config_hash TEXT NOT NULL DEFAULT ''"
                    )
        finally:
            conn.close()
        _chmod_private(self.db_path)

    def log(self, result: TrialResult) -> None:
        """Upsert a trial into trials.db first, then append validated redacted JSON to trials.jsonl."""
        if result.runner not in ("baseline", "harness"):
            raise ValueError(
                f"Invalid runner {result.runner!r}; expected 'baseline' or 'harness'."
            )
        if not result.run_id or not _SAFE_RUN_ID_RE.match(result.run_id) or ".." in result.run_id:
            raise ValueError(f"Unsafe run_id {result.run_id!r}.")

        credits = float(result.olostep_credits_used)
        if not math.isfinite(credits) or credits < 0.0:
            credits = 0.0
        latency = float(result.latency_s)
        if not math.isfinite(latency) or latency < 0.0:
            latency = 0.0

        seed_val = _clamp_int64(result.seed)
        dup_val = _clamp_int64(result.duplicate_actions)
        calls_val = _clamp_int64(result.tool_calls)
        tokens_val = _clamp_int64(result.tokens_used)

        goal_change_adapted = (
            None
            if result.goal_change_adapted is None
            else int(bool(result.goal_change_adapted))
        )

        safe_reasons = redact_secrets(result.reasons)
        safe_trace = redact_secrets(result.trace)
        safe_fault_config = redact_secrets(result.fault_config)

        record = asdict(result)
        record["seed"] = seed_val
        record["duplicate_actions"] = dup_val
        record["tool_calls"] = calls_val
        record["tokens_used"] = tokens_val
        record["reasons"] = safe_reasons
        record["trace"] = safe_trace
        record["fault_config"] = safe_fault_config
        record["olostep_credits_used"] = credits
        record["latency_s"] = latency
        serialized_line = json.dumps(record, ensure_ascii=False, allow_nan=False)

        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    _UPSERT_SQL,
                    (
                        result.run_id,
                        result.timestamp,
                        result.runner,
                        result.env_name,
                        seed_val,
                        int(bool(result.passed)),
                        json.dumps(safe_reasons, ensure_ascii=False, allow_nan=False),
                        dup_val,
                        calls_val,
                        tokens_val,
                        credits,
                        goal_change_adapted,
                        json.dumps(safe_trace, ensure_ascii=False, allow_nan=False),
                        json.dumps(safe_fault_config, ensure_ascii=False, allow_nan=False),
                        int(bool(result.live_olostep)),
                        str(result.config_hash or ""),
                        latency,
                    ),
                )
        finally:
            conn.close()

        is_new_jsonl = not self.jsonl_path.exists()
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                fh.write(serialized_line + "\n")
                fh.flush()
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        if is_new_jsonl:
            _chmod_private(self.jsonl_path)

    def load_all(
        self,
        runner: str | None = None,
        env_name: str | None = None,
    ) -> list[dict[str, Any]]:
        """Load trials as parsed dicts ordered newest first."""
        clauses: list[str] = []
        params: list[Any] = []

        if runner is not None:
            clauses.append("runner = ?")
            params.append(runner)
        if env_name is not None:
            clauses.append("env_name = ?")
            params.append(env_name)

        query = "SELECT * FROM trials"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY timestamp DESC, rowid DESC"

        conn = self._connect()
        try:
            rows = conn.execute(query, params).fetchall()
        finally:
            conn.close()

        return [self._row_to_dict(row) for row in rows]

    @staticmethod
    def _safe_json_loads(raw: Any, default: Any) -> Any:
        try:
            return json.loads(raw)
        except (TypeError, ValueError):
            return default

    @classmethod
    def _row_to_dict(cls, row: sqlite3.Row) -> dict[str, Any]:
        goal_change = row["goal_change_adapted"]
        return {
            "run_id": row["run_id"],
            "timestamp": row["timestamp"],
            "runner": row["runner"],
            "env_name": row["env_name"],
            "seed": row["seed"],
            "passed": bool(row["passed"]),
            "reasons": cls._safe_json_loads(row["reasons"], []),
            "duplicate_actions": row["duplicate_actions"],
            "tool_calls": row["tool_calls"],
            "tokens_used": row["tokens_used"],
            "olostep_credits_used": row["olostep_credits_used"],
            "goal_change_adapted": None if goal_change is None else bool(goal_change),
            "trace": cls._safe_json_loads(row["trace"], []),
            "fault_config": cls._safe_json_loads(row["fault_config"], {}),
            "live_olostep": bool(row["live_olostep"]),
            "config_hash": str(row["config_hash"]) if "config_hash" in row.keys() else "",
            "latency_s": row["latency_s"],
        }


if __name__ == "__main__":
    logger = TrialLogger()
    dummy = TrialResult(
        run_id="smoke-test-001",
        timestamp=datetime.now(timezone.utc).isoformat(),
        runner="harness",
        env_name="smoke_env",
        seed=42,
        passed=True,
        reasons=["smoke test passed"],
        duplicate_actions=0,
        tool_calls=2,
        tokens_used=128,
        olostep_credits_used=0.0,
        goal_change_adapted=True,
        trace=[
            {"step": 1, "action": "observe", "ok": True},
            {"step": 2, "action": "finish", "ok": True},
        ],
        fault_config={},
        latency_s=0.123,
    )
    logger.log(dummy)
    rows = logger.load_all(runner="harness", env_name="smoke_env")
    assert rows and rows[0]["run_id"] == dummy.run_id, "Smoke test readback failed"
    print(f"Logged and loaded {len(rows)} trial(s). Latest: {rows[0]['run_id']}")
