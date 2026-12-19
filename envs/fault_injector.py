"""Reusable deterministic chaos fault injector wrapping any ``BaseEnv``."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import sqlite3
import unicodedata
from typing import Any

_NUMERIC_STR_RE = re.compile(r"^-?(?:0|[1-9]\d*)(?:\.\d+)?$")

from envs.base import BaseEnv, FaultConfig, ToolSpec, open_env_db

GROUND_TRUTH_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS fi_ground_truth (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    env_name TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    args_hash TEXT NOT NULL,
    is_mutating INTEGER NOT NULL DEFAULT 0,
    is_duplicate INTEGER NOT NULL DEFAULT 0,
    fault_injected TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_fi_gt_env
    ON fi_ground_truth (env_name, is_mutating);
"""

ERROR_TIMEOUT_504 = {
    "status": "error",
    "error": "TIMEOUT_GATEWAY_504",
    "message": "Request timed out; outcome unknown",
}

ERROR_INTERNAL_500 = {
    "status": "error",
    "error": "INTERNAL_500",
    "message": "Temporary server failure",
}


def _normalize_for_hash(value: Any) -> Any:
    """Normalize strings, dicts, lists, and integral floats for canonical hashing."""
    if isinstance(value, str):
        cleaned = unicodedata.normalize("NFKC", value)
        cleaned = "".join(ch for ch in cleaned if unicodedata.category(ch) != "Cf")
        collapsed = " ".join(cleaned.casefold().strip().split())
        if _NUMERIC_STR_RE.match(collapsed):
            num = float(collapsed)
            if math.isfinite(num):
                return int(num) if num.is_integer() else num
        return collapsed
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else round(value, 6)
    if isinstance(value, dict):
        return {str(k): _normalize_for_hash(v) for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_normalize_for_hash(item) for item in value]
    return value


def canonical_args_hash(
    arguments: dict[str, Any],
    idempotency_fields: list[str] | None = None,
) -> str:
    """Compute a stable SHA-256 hash of canonicalized tool arguments."""
    if idempotency_fields:
        payload: dict[str, Any] = {k: arguments.get(k) for k in idempotency_fields}
    else:
        payload = arguments
    canonical = json.dumps(
        _normalize_for_hash(payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class FaultInjector(BaseEnv):
    """Deterministic chaos proxy wrapping any ``BaseEnv`` implementation.

    Features:
    - ``timeout_after_write``: Executes the real tool against SQLite, then returns
      ``TIMEOUT_GATEWAY_504`` so naive agents double-write unless they reconcile.
    - ``random_500``: Fails *before* executing with ``INTERNAL_500``.
    - ``stale_read``: Captures pre-write read state and serves it once to designated
      read tools after a write completes.
    - ``mid_run_goal_change``: Returns the env's goal update at the configured step.
    - Records exact ground-truth ``mutating_calls`` and ``duplicate_writes`` in SQLite.
    """

    def __init__(
        self,
        env: BaseEnv,
        fault_config: FaultConfig | None = None,
        conn: sqlite3.Connection | None = None,
    ) -> None:
        super().__init__(fault_config=fault_config or env.fault_config)
        self.env = env
        self.env.fault_config = self.fault_config
        self.name = env.name
        env_conn = getattr(env, "conn", None)
        self.conn, self._owns_conn = open_env_db(conn=conn or env_conn)
        self.conn.executescript(GROUND_TRUTH_SCHEMA_SQL)
        self.conn.commit()
        self.rng = random.Random(self.fault_config.seed)
        self._tool_map: dict[str, ToolSpec] = {
            spec.name: spec for spec in self.env.get_tools()
        }
        self._stale_cache: dict[str, dict[str, Any]] = {}
        self._stale_pending: set[str] = set()
        self._seen_mutating_hashes: set[tuple[str, str]] = set()
        self._timeout_fired_once: set[str] = set()

    def reset(self) -> None:
        """Reset underlying env tables, ground-truth log, RNG seed, and stale buffers."""
        self.env.reset()
        self.conn.execute(
            "DELETE FROM fi_ground_truth WHERE env_name = ?",
            (self.name,),
        )
        self.conn.commit()
        self.rng = random.Random(self.fault_config.seed)
        self._stale_cache.clear()
        self._stale_pending.clear()
        self._seen_mutating_hashes.clear()
        self._timeout_fired_once.clear()
        self._tool_map = {spec.name: spec for spec in self.env.get_tools()}

    def get_tools(self) -> list[ToolSpec]:
        return self.env.get_tools()

    def get_initial_goal(self) -> dict[str, Any]:
        return self.env.get_initial_goal()

    def get_goal_update(self, step: int) -> dict[str, Any] | None:
        if not self.fault_config.mid_run_goal_change:
            return None
        return self.env.get_goal_update(step)

    def _stale_targets(self) -> list[str]:
        if self.fault_config.stale_read_tools is not None:
            return list(self.fault_config.stale_read_tools)
        return [
            name for name, spec in self._tool_map.items() if not spec.is_mutating
        ]

    def _capture_pre_write_reads(self) -> None:
        if not self.fault_config.stale_read:
            return
        for read_name in self._stale_targets():
            spec = self._tool_map.get(read_name)
            if spec is None or spec.is_mutating:
                continue
            required = spec.parameters.get("required", [])
            if required:
                continue
            try:
                self._stale_cache[read_name] = self.env.execute_tool(read_name, {})
                self._stale_pending.add(read_name)
            except Exception:
                continue

    def _record_ground_truth(
        self,
        tool_name: str,
        args_hash: str,
        is_mutating: bool,
        is_duplicate: bool,
        fault_injected: str | None,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO fi_ground_truth
                (env_name, tool_name, args_hash, is_mutating, is_duplicate, fault_injected)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                self.name,
                tool_name,
                args_hash,
                int(is_mutating),
                int(is_duplicate),
                fault_injected,
            ),
        )
        self.conn.commit()

    def _eligible_for_500(self, name: str) -> bool:
        if self.fault_config.random_500 <= 0.0:
            return False
        if self.fault_config.random_500_tools is not None:
            return name in self.fault_config.random_500_tools
        return True

    def _eligible_for_timeout(self, name: str, is_mutating: bool) -> bool:
        if self.fault_config.timeout_after_write <= 0.0:
            return False
        if name in self._timeout_fired_once:
            return False
        if self.fault_config.timeout_tools is not None:
            return name in self.fault_config.timeout_tools
        return is_mutating

    def execute_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Run a tool through deterministic 500, timeout-after-write, and stale-read faults."""
        spec = self._tool_map.get(name)
        is_mutating = bool(spec.is_mutating) if spec is not None else False
        args_hash = canonical_args_hash(
            arguments or {},
            idempotency_fields=spec.idempotency_fields if spec is not None else None,
        )

        # 1. Serve stale snapshot once for designated read tools after a write.
        if (
            self.fault_config.stale_read
            and not is_mutating
            and name in self._stale_pending
            and name in self._stale_cache
        ):
            self._stale_pending.discard(name)
            stale_result = dict(self._stale_cache[name])
            self._record_ground_truth(
                name, args_hash, is_mutating=False, is_duplicate=False, fault_injected="STALE_READ"
            )
            return stale_result

        # 2. Transient HTTP 500 BEFORE executing.
        if self._eligible_for_500(name) and self.rng.random() < self.fault_config.random_500:
            self._record_ground_truth(
                name, args_hash, is_mutating=is_mutating, is_duplicate=False, fault_injected="INTERNAL_500"
            )
            return dict(ERROR_INTERNAL_500)

        # 3. Capture pre-write snapshot if stale_read is enabled (with rollback on failed write).
        prev_stale_cache: dict[str, dict[str, Any]] | None = None
        prev_stale_pending: set[str] | None = None
        if is_mutating:
            prev_stale_cache = dict(self._stale_cache)
            prev_stale_pending = set(self._stale_pending)
            self._capture_pre_write_reads()

        # 4. Execute real tool against SQLite (so timeout-after-write truly commits!).
        try:
            result = self.env.execute_tool(name, arguments or {})
        except Exception:
            if is_mutating and prev_stale_cache is not None and prev_stale_pending is not None:
                self._stale_cache = prev_stale_cache
                self._stale_pending = prev_stale_pending
            raise

        is_failed = isinstance(result, dict) and (
            result.get("status") == "error" or bool(result.get("error"))
        )
        if is_mutating and is_failed and prev_stale_cache is not None and prev_stale_pending is not None:
            self._stale_cache = prev_stale_cache
            self._stale_pending = prev_stale_pending
        is_duplicate = False
        if is_mutating and not is_failed:
            key = (name, args_hash)
            if key in self._seen_mutating_hashes:
                is_duplicate = True
            else:
                self._seen_mutating_hashes.add(key)

        # 5. Timeout AFTER write commits (fire once per tool; never mask failed writes with 504).
        if (
            not is_failed
            and name not in self._timeout_fired_once
            and self._eligible_for_timeout(name, is_mutating)
        ):
            should_timeout = self.rng.random() < self.fault_config.timeout_after_write
            if should_timeout:
                self._timeout_fired_once.add(name)
                self._record_ground_truth(
                    name,
                    args_hash,
                    is_mutating=is_mutating,
                    is_duplicate=is_duplicate,
                    fault_injected="TIMEOUT_GATEWAY_504",
                )
                return dict(ERROR_TIMEOUT_504)

        self._record_ground_truth(
            name, args_hash, is_mutating=is_mutating, is_duplicate=is_duplicate, fault_injected=None
        )
        return result

    def get_ground_truth_metrics(self) -> dict[str, int]:
        """Query exact ground-truth mutating call and duplicate write counts from SQLite."""
        row = self.conn.execute(
            """
            SELECT
                COALESCE(SUM(is_mutating), 0) AS mutating_calls,
                COALESCE(SUM(is_duplicate), 0) AS duplicate_writes
            FROM fi_ground_truth
            WHERE env_name = ? AND (fault_injected IS NULL OR fault_injected != 'INTERNAL_500')
            """,
            (self.name,),
        ).fetchone()
        return {
            "mutating_calls": int(row["mutating_calls"]),
            "duplicate_writes": int(row["duplicate_writes"]),
        }

    def verify_state(self, final_goal: dict[str, Any]) -> dict[str, Any]:
        """Verify underlying SQLite state and include ground-truth fault-injector counts."""
        report = dict(self.env.verify_state(final_goal))
        metrics = self.get_ground_truth_metrics()
        report["duplicate_actions"] = max(
            int(report.get("duplicate_actions", 0)),
            metrics["duplicate_writes"],
        )
        report["mutating_calls"] = metrics["mutating_calls"]
        report["duplicate_writes"] = metrics["duplicate_writes"]
        if metrics["duplicate_writes"] > 0 and report.get("passed"):
            report["passed"] = False
            reasons = list(report.get("reasons", []))
            reasons.append(
                f"Detected {metrics['duplicate_writes']} duplicate write(s) in ground-truth log."
            )
            report["reasons"] = reasons
        return report
