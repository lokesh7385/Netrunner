"""Deterministic idempotency & reconcile-on-ambiguity middleware (Step 3 stub)."""

from __future__ import annotations

import sqlite3
from typing import Any, Callable


class ToolMiddleware:
    """Wraps environment tool execution with idempotency and ambiguity reconciliation.

    TODO (Step 3):
        - Compute deterministic idempotency keys from ``(run_id, tool_name, canonical_args)``.
        - Persist pending/succeeded/ambiguous status in ``idempotency_keys``.
        - Short-circuit duplicate mutating calls by returning the cached response.
        - Trigger a read-only reconciliation hook after ``timeout_after_write`` ambiguity.
        - Retry transient 500 errors up to ``retry_limit`` with bounded backoff.
    """

    def __init__(
        self,
        conn: sqlite3.Connection,
        run_id: str,
        retry_limit: int,
    ) -> None:
        self.conn = conn
        self.run_id = run_id
        self.retry_limit = retry_limit

    def make_idempotency_key(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """Generate a deterministic idempotency key for a tool call."""
        raise NotImplementedError("TODO (Step 3): implement make_idempotency_key().")

    def reconcile_on_ambiguity(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        read_fn: Callable[[str, dict[str, Any]], dict[str, Any]],
    ) -> dict[str, Any]:
        """Determine whether an ambiguous mutating call actually committed."""
        raise NotImplementedError("TODO (Step 3): implement reconcile_on_ambiguity().")

    def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        call_fn: Callable[[str, dict[str, Any]], dict[str, Any]],
        mutating: bool = False,
    ) -> dict[str, Any]:
        """Execute a tool call through idempotency, retry, and reconciliation guards."""
        raise NotImplementedError("TODO (Step 3): implement ToolMiddleware.execute().")
