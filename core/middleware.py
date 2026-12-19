"""Task-agnostic idempotency and reconcile-on-ambiguity middleware."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import unicodedata
from typing import Any, Callable

_NUMERIC_STR_RE = re.compile(r"^-?(?:0|[1-9]\d*)(?:\.\d+)?$")
_MAX_TOOL_OUTPUT_CHARS = 8000

STATUS_IN_FLIGHT = "IN_FLIGHT"
STATUS_COMMITTED = "COMMITTED"
STATUS_UNKNOWN_OUTCOME = "UNKNOWN_OUTCOME"
STATUS_FAILED = "FAILED"

AMBIGUOUS_ERROR_CODES = frozenset(
    {
        "TIMEOUT_GATEWAY_504",
        "GATEWAY_TIMEOUT",
        "TIMEOUT",
        "UNKNOWN_OUTCOME",
        "CONNECTION_RESET",
    }
)


from core.canonical import (
    canonical_args_hash as _canonical_args_hash,
    canonical_json,
    normalize_for_hash as _normalize_value,
)


def _is_ambiguous_result(result: dict[str, Any]) -> bool:
    """Return True when a tool result represents an ambiguous/timeout outcome."""
    if result.get("status") != "error" and not result.get("error"):
        return False
    err = str(result.get("error", "")).upper()
    if err in AMBIGUOUS_ERROR_CODES or "TIMEOUT" in err or "UNKNOWN_OUTCOME" in err:
        return True
    msg = str(result.get("message", "")).lower()
    return "timed out" in msg or "outcome unknown" in msg


def _is_ambiguous_exception(exc: BaseException) -> bool:
    """Treat timeouts and unexpected execution exceptions as ambiguous outcomes."""
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    return any(
        token in name or token in text
        for token in ("timeout", "connection", "reset", "eof", "brokenpipe", "504")
    )


_RECONCILE_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "team": ("assigned_team",),
}


def _strict_equal(left: Any, right: Any) -> bool:
    """Compare normalized values strictly so bool never equals int (True != 1)."""
    return type(left) is type(right) and left == right


def _record_matches_key_args(
    record: Any,
    key_args: dict[str, Any],
    *,
    expected_statuses: frozenset[str] | None = None,
) -> bool:
    """Return True only on exact typed field match with non-negative record status."""
    if not key_args or not isinstance(record, dict):
        return False

    non_empty_args = {
        str(k): _normalize_value(v)
        for k, v in key_args.items()
        if v is not None and str(_normalize_value(v)).strip() != ""
    }
    if not non_empty_args:
        return False

    norm_record = {str(k): _normalize_value(v) for k, v in record.items()}
    if "status" in norm_record:
        status_val = str(norm_record["status"]).strip().lower()
        if expected_statuses is not None:
            if status_val not in expected_statuses:
                return False
        elif status_val in {"error", "failed", "failure", "rejected", "cancelled", "canceled", "pending", "unknown"}:
            return False

    for k, val in non_empty_args.items():
        if k in norm_record and _strict_equal(norm_record[k], val):
            continue
        aliases = _RECONCILE_FIELD_ALIASES.get(k, ())
        if any(alias in norm_record and _strict_equal(norm_record[alias], val) for alias in aliases):
            continue
        return False
    return True


def _extract_candidate_records(read_result: Any) -> list[dict[str, Any]]:
    """Collect dicts from a read-only tool response for generic reconciliation."""
    candidates: list[dict[str, Any]] = []
    if isinstance(read_result, dict):
        for key, value in read_result.items():
            if key in {"status", "error", "message"}:
                continue
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        candidates.append(item)
            elif isinstance(value, dict):
                candidates.append(value)
    elif isinstance(read_result, list):
        for item in read_result:
            if isinstance(item, dict):
                candidates.append(item)
    return candidates


_DEFAULT_RECONCILIATION_SOURCES: dict[str, list[tuple[str, str]]] = {
    # event_coordinator
    "book_hall": [("get_booking_status", "bookings")],
    "cancel_booking": [("get_booking_status", "bookings")],
    "add_calendar_event": [("get_calendar", "events")],
    "invite_speaker": [("list_speakers", "invites"), ("check_speaker_invites", "invites")],
    # order_refund
    "issue_refund": [("check_refund_ledger", "refunds")],
    "create_replacement_order": [("check_refund_ledger", "replacements")],
    "send_customer_email": [("check_customer_emails", "emails")],
    # ticket_triage
    "assign_team": [("get_ticket", "ticket"), ("list_tickets", "tickets")],
    "escalate_ticket": [("check_escalation_log", "escalations")],
    "post_status_update": [("check_status_updates", "status_updates")],
    # web_research
    "save_shortlist_item": [("get_shortlist", "items")],
    # unseen_vendor_check
    "record_security_review": [("check_approval_log", "security_reviews")],
    "approve_vendor": [("check_approval_log", "approvals")],
    "notify_procurement": [("check_notifications", "notifications")],
}

_KNOWN_MUTATING_TOOLS: frozenset[str] = frozenset(
    {
        "book_hall",
        "cancel_booking",
        "add_calendar_event",
        "invite_speaker",
        "issue_refund",
        "create_replacement_order",
        "send_customer_email",
        "assign_team",
        "escalate_ticket",
        "post_status_update",
        "save_shortlist_item",
        "record_security_review",
        "approve_vendor",
        "notify_procurement",
    }
)

_KNOWN_READ_TOOLS: frozenset[str] = frozenset(
    {
        "list_halls",
        "get_booking_status",
        "check_email_confirmations",
        "get_calendar",
        "check_speaker_invites",
        "list_speakers",
        "get_budget",
        "get_order",
        "check_refund_ledger",
        "list_inventory",
        "check_customer_emails",
        "list_tickets",
        "get_ticket",
        "check_escalation_log",
        "check_status_updates",
        "web_search",
        "web_scrape",
        "get_shortlist",
        "list_vendors",
        "get_vendor",
        "check_approval_log",
        "get_constraints",
        "check_notifications",
    }
)


_EXPECTED_RECONCILE_STATUSES: dict[str, frozenset[str]] = {
    "cancel_booking": frozenset({"cancelled", "canceled"}),
}


def _extract_scoped_candidates(
    read_tool_name: str,
    read_result: dict[str, Any],
    mutating_tool_name: str,
    reconciliation_sources: dict[str, list[tuple[str, str]]],
) -> list[dict[str, Any]]:
    """Return candidate records scoped strictly to explicit (read_tool, key) pairs.

    Fails closed when no explicit non-wildcard mapping exists.
    """
    allowed = reconciliation_sources.get(mutating_tool_name)
    if not allowed:
        return []
    candidates: list[dict[str, Any]] = []
    for src_tool, resp_key in allowed:
        if src_tool != read_tool_name or not resp_key or resp_key == "*":
            continue
        value = read_result.get(resp_key)
        if isinstance(value, list):
            candidates.extend(item for item in value if isinstance(item, dict))
        elif isinstance(value, dict):
            candidates.append(value)
    return candidates


def _scan_bad_values(value: Any, path: str = "arguments") -> str | None:
    """Recursively reject NUL bytes and non-finite floats before invoking any tool."""
    if isinstance(value, str):
        if "\x00" in value:
            return f"Null byte (\\x00) disallowed in {path}."
        return None
    if isinstance(value, bool) or value is None or isinstance(value, int):
        return None
    if isinstance(value, float):
        if not math.isfinite(value):
            return f"Non-finite float {value!r} disallowed in {path}."
        return None
    if isinstance(value, dict):
        for k, v in value.items():
            if isinstance(k, str) and "\x00" in k:
                return f"Null byte (\\x00) disallowed in key {k!r}."
            err = _scan_bad_values(v, f"{path}.{k}")
            if err is not None:
                return err
        return None
    if isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            err = _scan_bad_values(item, f"{path}[{i}]")
            if err is not None:
                return err
        return None
    return None


def _validate_value_against_spec(field: str, val: Any, spec: dict[str, Any]) -> str | None:
    """Validate one value against its schema spec (types, enum, bounds, length, pattern, items, nested object)."""
    expected_type = spec.get("type")
    if expected_type == "integer":
        if isinstance(val, bool) or not isinstance(val, int):
            return f"Field {field!r} must be an integer, got {type(val).__name__}."
    elif expected_type == "number":
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return f"Field {field!r} must be a number, got {type(val).__name__}."
    elif expected_type == "string":
        if not isinstance(val, str):
            return f"Field {field!r} must be a string, got {type(val).__name__}."
    elif expected_type == "boolean":
        if not isinstance(val, bool):
            return f"Field {field!r} must be a boolean, got {type(val).__name__}."
    elif expected_type == "array":
        if not isinstance(val, list):
            return f"Field {field!r} must be an array, got {type(val).__name__}."
    elif expected_type == "object":
        if not isinstance(val, dict):
            return f"Field {field!r} must be an object, got {type(val).__name__}."
    enum_vals = spec.get("enum")
    if isinstance(enum_vals, list) and not any(
        _strict_equal(val, allowed_val) for allowed_val in enum_vals
    ):
        return f"Field {field!r} value {val!r} is not in allowed enum {enum_vals!r}."
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if "minimum" in spec and val < spec["minimum"]:
            return f"Field {field!r} value {val!r} is below minimum {spec['minimum']!r}."
        if "maximum" in spec and val > spec["maximum"]:
            return f"Field {field!r} value {val!r} exceeds maximum {spec['maximum']!r}."
    if isinstance(val, str):
        min_length = spec.get("minLength")
        if isinstance(min_length, int) and not isinstance(min_length, bool) and len(val) < min_length:
            return f"Field {field!r} length {len(val)} is below minLength {min_length!r}."
        pattern = spec.get("pattern")
        if isinstance(pattern, str):
            try:
                matched = re.search(pattern, val) is not None
            except re.error:
                matched = True
            if not matched:
                return f"Field {field!r} value {val!r} does not match pattern {pattern!r}."
    items_spec = spec.get("items")
    if isinstance(val, list) and isinstance(items_spec, dict):
        for index, item in enumerate(val):
            err = _validate_value_against_spec(f"{field}[{index}]", item, items_spec)
            if err is not None:
                return err
    nested_props = spec.get("properties")
    if isinstance(val, dict) and isinstance(nested_props, dict):
        nested_required = spec.get("required")
        if isinstance(nested_required, list):
            missing = [k for k in nested_required if k not in val or val[k] is None]
            if missing:
                return f"Field {field!r} is missing required argument(s): {missing}."
        if spec.get("additionalProperties", False) is False:
            extra = sorted(set(val.keys()) - set(nested_props.keys()))
            if extra:
                return f"Field {field!r} has unexpected argument(s): {extra}."
        for sub_key, sub_val in val.items():
            sub_spec = nested_props.get(sub_key)
            if isinstance(sub_spec, dict):
                err = _validate_value_against_spec(f"{field}.{sub_key}", sub_val, sub_spec)
                if err is not None:
                    return err
    return None


def _validate_against_schema(arguments: dict[str, Any], schema: dict[str, Any] | None) -> str | None:
    """Validate arguments strictly against JSON Schema (required, types, enum, bounds, extras)."""
    if not isinstance(schema, dict):
        return None
    required = schema.get("required")
    if isinstance(required, list):
        missing = [k for k in required if k not in arguments or arguments[k] is None]
        if missing:
            return f"Missing required argument(s): {missing}."
    props = schema.get("properties")
    if isinstance(props, dict) and schema.get("additionalProperties", False) is False:
        extra = sorted(set(arguments.keys()) - set(props.keys()))
        if extra:
            return f"Unexpected argument(s): {extra}."
    if isinstance(props, dict):
        for key, val in arguments.items():
            spec = props.get(key)
            if not isinstance(spec, dict):
                continue
            err = _validate_value_against_spec(key, val, spec)
            if err is not None:
                return err
    return None


def _redact_for_storage(value: Any) -> Any:
    """Apply ``eval.logger.redact_secrets`` before persisting args/responses to SQLite."""
    try:
        from eval.logger import redact_secrets

        return redact_secrets(value)
    except Exception:
        return value


def _truncate_tool_output(result: Any, max_chars: int = _MAX_TOOL_OUTPUT_CHARS) -> Any:
    """Cap oversized tool responses so 100KB+ payloads never crash context limits."""
    if not isinstance(result, dict):
        return result
    try:
        raw = json.dumps(result, ensure_ascii=False)
    except (TypeError, ValueError):
        return result
    if len(raw) <= max_chars:
        return result
    out: dict[str, Any] = {
        "truncated": True,
        "marker": "[TRUNCATED]",
        "original_chars": len(raw),
    }
    for meta_key in ("status", "error", "outcome", "idempotency_key", "url", "cached", "credits_consumed"):
        if meta_key in result:
            out[meta_key] = result[meta_key]
    out["preview"] = raw[: max(200, max_chars - 300)] + "... [TRUNCATED]"
    return out


class ToolMiddleware:
    """Wraps environment tool calls with idempotency and reconcile-on-ambiguity guards."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        run_id: str,
        retry_limit: int,
        allowed_tools: set[str] | frozenset[str] | None = None,
        tool_schemas: dict[str, dict[str, Any]] | None = None,
        reconciliation_sources: dict[str, list[tuple[str, str]]] | None = None,
    ) -> None:
        self.conn = conn
        self.run_id = run_id
        self.retry_limit = int(retry_limit)
        self.allowed_tools = set(allowed_tools) if allowed_tools is not None else None
        self.tool_schemas: dict[str, dict[str, Any]] = dict(tool_schemas or {})
        self.reconciliation_sources: dict[str, list[tuple[str, str]]] = {
            k: list(v) for k, v in _DEFAULT_RECONCILIATION_SOURCES.items()
        }
        if reconciliation_sources:
            for k, v in reconciliation_sources.items():
                self.reconciliation_sources[k] = list(v)
        self._pending_args: dict[str, dict[str, Any]] = {}
        try:
            cols = {
                row["name"]
                for row in self.conn.execute("PRAGMA table_info(idempotency_keys)").fetchall()
            }
            self._has_args_json = "args_json" in cols
        except Exception:
            self._has_args_json = False

    def make_idempotency_key(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        idempotency_fields: list[str] | None = None,
        scope: str = "default",
    ) -> tuple[str, str]:
        """Return ``(idempotency_key, args_hash)`` using NFKC canonical JSON.

        Uses ``idempotency_fields`` when provided and non-empty; otherwise hashes
        the full canonical argument mapping.
        """
        args_hash = _canonical_args_hash(arguments, idempotency_fields=idempotency_fields)
        key = f"{self.run_id}:{scope}:{tool_name}:{args_hash}"
        return key, args_hash

    def _get_row(self, idempotency_key: str) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT * FROM idempotency_keys WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()

    def _set_status(
        self,
        idempotency_key: str,
        tool_name: str,
        args_hash: str,
        status: str,
        response: dict[str, Any] | None = None,
        args_dict: dict[str, Any] | None = None,
    ) -> None:
        response_json = (
            json.dumps(_redact_for_storage(response), ensure_ascii=False)
            if response is not None
            else None
        )
        if self._has_args_json:
            args_json = (
                json.dumps(_redact_for_storage(args_dict), ensure_ascii=False)
                if args_dict is not None
                else None
            )
            with self.conn:
                self.conn.execute(
                    """
                    INSERT INTO idempotency_keys
                        (idempotency_key, run_id, tool_name, args_hash, args_json, status, response_json, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, datetime('now'))
                    ON CONFLICT(idempotency_key) DO UPDATE SET
                        args_json = COALESCE(excluded.args_json, idempotency_keys.args_json),
                        status = excluded.status,
                        response_json = COALESCE(excluded.response_json, idempotency_keys.response_json),
                        updated_at = datetime('now')
                    """,
                    (idempotency_key, self.run_id, tool_name, args_hash, args_json, status, response_json),
                )
        else:
            with self.conn:
                self.conn.execute(
                    """
                    INSERT INTO idempotency_keys
                        (idempotency_key, run_id, tool_name, args_hash, status, response_json, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, datetime('now'))
                    ON CONFLICT(idempotency_key) DO UPDATE SET
                        status = excluded.status,
                        response_json = COALESCE(excluded.response_json, idempotency_keys.response_json),
                        updated_at = datetime('now')
                    """,
                    (idempotency_key, self.run_id, tool_name, args_hash, status, response_json),
                )

    def _claim_in_flight(
        self,
        idempotency_key: str,
        tool_name: str,
        args_hash: str,
        args_json: str,
    ) -> tuple[bool, sqlite3.Row | None]:
        """Atomically claim ``STATUS_IN_FLIGHT`` inside ``BEGIN IMMEDIATE``.

        Returns ``(True, None)`` if this caller won the claim (fresh insert or
        reclaim from ``FAILED``), or ``(False, existing_row)`` if another state
        already holds the key.
        """
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            if self._has_args_json:
                cur = self.conn.execute(
                    """
                    INSERT OR IGNORE INTO idempotency_keys
                        (idempotency_key, run_id, tool_name, args_hash, args_json, status, response_json, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, NULL, datetime('now'))
                    """,
                    (idempotency_key, self.run_id, tool_name, args_hash, args_json, STATUS_IN_FLIGHT),
                )
            else:
                cur = self.conn.execute(
                    """
                    INSERT OR IGNORE INTO idempotency_keys
                        (idempotency_key, run_id, tool_name, args_hash, status, response_json, updated_at)
                    VALUES (?, ?, ?, ?, ?, NULL, datetime('now'))
                    """,
                    (idempotency_key, self.run_id, tool_name, args_hash, STATUS_IN_FLIGHT),
                )
            if cur.rowcount == 1:
                self.conn.commit()
                return True, None

            # Allow retry only if the existing row is explicitly FAILED.
            if self._has_args_json:
                upd = self.conn.execute(
                    """
                    UPDATE idempotency_keys
                    SET status = ?, args_json = ?, updated_at = datetime('now')
                    WHERE idempotency_key = ? AND status = ?
                    """,
                    (STATUS_IN_FLIGHT, args_json, idempotency_key, STATUS_FAILED),
                )
            else:
                upd = self.conn.execute(
                    """
                    UPDATE idempotency_keys
                    SET status = ?, updated_at = datetime('now')
                    WHERE idempotency_key = ? AND status = ?
                    """,
                    (STATUS_IN_FLIGHT, idempotency_key, STATUS_FAILED),
                )
            if upd.rowcount == 1:
                self.conn.commit()
                return True, None

            existing = self.conn.execute(
                "SELECT * FROM idempotency_keys WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            self.conn.commit()
            return False, existing
        except Exception:
            self.conn.rollback()
            raise

    def get_unresolved_keys(self) -> list[dict[str, Any]]:
        """Return all ``UNKNOWN_OUTCOME`` idempotency records for this run."""
        select_cols = (
            "idempotency_key, tool_name, args_hash, args_json, status, updated_at"
            if self._has_args_json
            else "idempotency_key, tool_name, args_hash, status, updated_at"
        )
        rows = self.conn.execute(
            f"""
            SELECT {select_cols}
            FROM idempotency_keys
            WHERE run_id = ? AND status = ?
            ORDER BY updated_at ASC
            """,
            (self.run_id, STATUS_UNKNOWN_OUTCOME),
        ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            key = row["idempotency_key"]
            mem_args = self._pending_args.get(key)
            if mem_args is not None:
                args = dict(mem_args)
            elif self._has_args_json and row["args_json"]:
                try:
                    loaded = json.loads(row["args_json"])
                    args = loaded if isinstance(loaded, dict) else {}
                except (TypeError, ValueError):
                    args = {}
            else:
                args = {}
            results.append(
                {
                    "idempotency_key": key,
                    "tool_name": row["tool_name"],
                    "args_hash": row["args_hash"],
                    "status": row["status"],
                    "arguments": args,
                }
            )
        return results

    def has_unresolved_ambiguities(self) -> bool:
        """Return True if any mutating call has status ``UNKNOWN_OUTCOME``."""
        return len(self.get_unresolved_keys()) > 0

    def resolve_unknown_outcome(
        self,
        idempotency_key: str,
        committed: bool,
        evidence: dict[str, Any] | None = None,
    ) -> None:
        """Transition an ``UNKNOWN_OUTCOME`` row to ``COMMITTED`` or ``FAILED``."""
        row = self._get_row(idempotency_key)
        if row is None or row["status"] != STATUS_UNKNOWN_OUTCOME:
            return
        new_status = STATUS_COMMITTED if committed else STATUS_FAILED
        payload = evidence if evidence is not None else {"reconciled": True, "committed": committed}
        self._set_status(
            idempotency_key=idempotency_key,
            tool_name=row["tool_name"],
            args_hash=row["args_hash"],
            status=new_status,
            response=payload,
        )
        self._pending_args.pop(idempotency_key, None)

    def reconcile_from_read(
        self,
        read_tool_name: str,
        read_result: dict[str, Any],
        reconciliation_sources: dict[str, list[tuple[str, str]]] | None = None,
    ) -> list[dict[str, Any]]:
        """Inspect a read-only tool result to confirm any ``UNKNOWN_OUTCOME`` writes.

        Only transitions a key to ``COMMITTED`` on positive evidence from a scoped
        authoritative read tool so unrelated reads never falsely reconcile writes.
        """
        if not isinstance(read_result, dict) or read_result.get("status") == "error" or bool(read_result.get("error")):
            return []
        unresolved = self.get_unresolved_keys()
        if not unresolved:
            return []

        sources = (
            self.reconciliation_sources
            if reconciliation_sources is None
            else reconciliation_sources
        )
        reconciled: list[dict[str, Any]] = []
        for entry in unresolved:
            key = entry["idempotency_key"]
            key_args = entry["arguments"]
            candidates = _extract_scoped_candidates(
                read_tool_name=read_tool_name,
                read_result=read_result,
                mutating_tool_name=entry["tool_name"],
                reconciliation_sources=sources,
            )
            if not candidates:
                continue
            expected_statuses = _EXPECTED_RECONCILE_STATUSES.get(entry["tool_name"])
            for rec in candidates:
                if _record_matches_key_args(
                    rec, key_args, expected_statuses=expected_statuses
                ):
                    evidence = {
                        "status": "ok",
                        "reconciled": True,
                        "reconciled_by": read_tool_name,
                        "matched_record": rec,
                    }
                    self.resolve_unknown_outcome(key, committed=True, evidence=evidence)
                    reconciled.append(
                        {
                            "idempotency_key": key,
                            "tool_name": entry["tool_name"],
                            "committed": True,
                            "reconciled_by": read_tool_name,
                            "matched_record": rec,
                        }
                    )
                    break
        return reconciled

    def reconcile_on_ambiguity(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        read_fn: Callable[[str, dict[str, Any]], dict[str, Any]],
        idempotency_fields: list[str] | None = None,
        read_tool_name: str | None = None,
    ) -> dict[str, Any]:
        """Run a caller-supplied read-only reconciliation hook for an ambiguous call."""
        key, _ = self.make_idempotency_key(
            tool_name, arguments, idempotency_fields=idempotency_fields
        )
        target_read_tool = read_tool_name or tool_name
        read_result = read_fn(target_read_tool, arguments)
        reconciled = self.reconcile_from_read(target_read_tool, read_result)
        return {
            "idempotency_key": key,
            "reconciled": len(reconciled) > 0,
            "read_result": read_result,
            "matches": reconciled,
        }

    def register_reconciliation_source(
        self,
        mutating_tool: str,
        read_tool: str,
        response_key: str | None = None,
    ) -> None:
        """Register an explicit non-wildcard ToolSpec.reconcile_tool mapping."""
        if not response_key or response_key == "*":
            raise ValueError(
                f"Wildcard or empty reconcile_key rejected for {mutating_tool!r} -> {read_tool!r}."
            )
        if read_tool in _KNOWN_MUTATING_TOOLS:
            raise ValueError(
                f"Mutating tool {read_tool!r} cannot be used as a reconciliation read tool "
                f"for {mutating_tool!r}."
            )
        existing = list(self.reconciliation_sources.get(mutating_tool, []))
        pair = (read_tool, response_key)
        if pair not in existing:
            existing.insert(0, pair)
        self.reconciliation_sources[mutating_tool] = existing

    def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        call_fn: Callable[[str, dict[str, Any]], dict[str, Any]],
        mutating: bool = False,
        idempotency_fields: list[str] | None = None,
        scope: str = "default",
        tool_schema: dict[str, Any] | None = None,
        reconcile_tool: str | None = None,
        reconcile_key: str | None = None,
    ) -> dict[str, Any]:
        """Execute a tool call with allowlist, strict arg checks, idempotency, and truncation."""
        if self.allowed_tools is not None and tool_name not in self.allowed_tools:
            return {
                "status": "error",
                "error": "DISALLOWED_TOOL",
                "message": f"Tool {tool_name!r} is not in the allowed tool list.",
            }

        if reconcile_tool and reconcile_key and reconcile_key != "*":
            self.register_reconciliation_source(tool_name, reconcile_tool, reconcile_key)

        if not isinstance(arguments, dict) or "_parse_error" in arguments:
            return {
                "status": "error",
                "error": "INVALID_ARGS",
                "message": "Tool arguments could not be parsed as valid JSON object.",
            }

        bad_val_err = _scan_bad_values(arguments)
        if bad_val_err is not None:
            return {
                "status": "error",
                "error": "INVALID_ARGS",
                "message": bad_val_err,
            }

        schema = tool_schema if tool_schema is not None else self.tool_schemas.get(tool_name)
        schema_err = _validate_against_schema(arguments, schema)
        if schema_err is not None:
            return {
                "status": "error",
                "error": "INVALID_ARGS",
                "message": schema_err,
            }

        if not mutating:
            try:
                raw_result = call_fn(tool_name, arguments)
            except Exception as exc:
                if _is_ambiguous_exception(exc):
                    return {
                        "status": "error",
                        "error": "TIMEOUT_GATEWAY_504",
                        "message": f"Read call timed out: {exc}",
                    }
                exc_out = _truncate_tool_output(
                    {"status": "error", "error": "TOOL_EXCEPTION", "message": str(exc)}
                )
                return exc_out if isinstance(exc_out, dict) else {
                    "status": "error",
                    "error": "TOOL_EXCEPTION",
                    "message": str(exc)[:_MAX_TOOL_OUTPUT_CHARS],
                }
            if not isinstance(raw_result, dict):
                raw_result = {"status": "ok", "value": raw_result}
            # Reconcile on raw PRE-TRUNCATION read dict before truncating for LLM.
            reconciled = self.reconcile_from_read(tool_name, raw_result)
            out_read = _truncate_tool_output(raw_result)
            if isinstance(out_read, dict):
                out_read = dict(out_read)
                if reconciled:
                    out_read["_reconciled"] = reconciled
            return out_read

        try:
            key, args_hash = self.make_idempotency_key(
                tool_name,
                arguments,
                idempotency_fields=idempotency_fields,
                scope=scope,
            )
        except ValueError as exc:
            return {
                "status": "error",
                "error": "INVALID_ARGS",
                "message": str(exc),
            }

        existing = self._get_row(key)
        if existing is not None:
            status = existing["status"]
            if status == STATUS_COMMITTED:
                cached = json.loads(existing["response_json"] or "{}")
                out = dict(_truncate_tool_output(cached)) if isinstance(cached, dict) else {"value": cached}
                out["skipped_duplicate"] = True
                out["idempotency_key"] = key
                return out
            if status in {STATUS_UNKNOWN_OUTCOME, STATUS_IN_FLIGHT}:
                return {
                    "status": "error",
                    "error": "RECONCILE_REQUIRED",
                    "outcome": status,
                    "blocked_blind_retry": True,
                    "idempotency_key": key,
                    "message": (
                        f"Previous attempt for {tool_name} has status {status}. "
                        "Blind retry blocked — call a read-only reconciliation tool first."
                    ),
                }

        # Track key args (restricted to idempotency_fields when declared) for reconciliation.
        if idempotency_fields:
            key_args = {f: arguments[f] for f in idempotency_fields if f in arguments}
        else:
            key_args = dict(arguments)
        stored_args = key_args or dict(arguments)

        # Atomic IN_FLIGHT claim inside BEGIN IMMEDIATE to close TOCTOU races.
        args_json = json.dumps(_redact_for_storage(stored_args), sort_keys=True, ensure_ascii=False)
        claimed, race_row = self._claim_in_flight(key, tool_name, args_hash, args_json)
        if not claimed:
            r_status = race_row["status"] if race_row is not None else STATUS_IN_FLIGHT
            if r_status == STATUS_COMMITTED:
                cached = json.loads((race_row["response_json"] if race_row else None) or "{}")
                out = dict(_truncate_tool_output(cached)) if isinstance(cached, dict) else {"value": cached}
                out["skipped_duplicate"] = True
                out["idempotency_key"] = key
                return out
            return {
                "status": "error",
                "error": "RECONCILE_REQUIRED",
                "outcome": r_status,
                "blocked_blind_retry": True,
                "idempotency_key": key,
                "message": (
                    f"Previous attempt for {tool_name} has status {r_status}. "
                    "Blind retry blocked — call a read-only reconciliation tool first."
                ),
            }
        self._pending_args[key] = stored_args

        try:
            result = call_fn(tool_name, arguments)
        except Exception as exc:
            if _is_ambiguous_exception(exc):
                self._set_status(key, tool_name, args_hash, STATUS_UNKNOWN_OUTCOME)
                return {
                    "status": "error",
                    "error": "TIMEOUT_GATEWAY_504",
                    "outcome": STATUS_UNKNOWN_OUTCOME,
                    "reconcile_required": True,
                    "idempotency_key": key,
                    "message": f"Mutating tool raised an ambiguous exception; outcome unknown: {exc}",
                }
            exc_out = _truncate_tool_output(
                {
                    "status": "error",
                    "error": "TOOL_EXCEPTION",
                    "idempotency_key": key,
                    "message": str(exc),
                }
            )
            if not isinstance(exc_out, dict):
                exc_out = {
                    "status": "error",
                    "error": "TOOL_EXCEPTION",
                    "idempotency_key": key,
                    "message": str(exc)[:_MAX_TOOL_OUTPUT_CHARS],
                }
            self._set_status(key, tool_name, args_hash, STATUS_FAILED, response=exc_out)
            self._pending_args.pop(key, None)
            return exc_out

        if not isinstance(result, dict):
            self._set_status(key, tool_name, args_hash, STATUS_UNKNOWN_OUTCOME)
            return {
                "status": "error",
                "error": "UNKNOWN_OUTCOME",
                "outcome": STATUS_UNKNOWN_OUTCOME,
                "reconcile_required": True,
                "idempotency_key": key,
                "message": "Mutating tool returned a non-dict response; outcome unknown.",
            }

        if _is_ambiguous_result(result):
            self._set_status(key, tool_name, args_hash, STATUS_UNKNOWN_OUTCOME)
            out = dict(_truncate_tool_output(result))
            out["outcome"] = STATUS_UNKNOWN_OUTCOME
            out["reconcile_required"] = True
            out["idempotency_key"] = key
            return out

        if result.get("status") == "error" or bool(result.get("error")):
            # Never mark INTERNAL_500, OUT_OF_STOCK, NOT_FOUND, etc. as COMMITTED.
            self._set_status(key, tool_name, args_hash, STATUS_FAILED, response=result)
            self._pending_args.pop(key, None)
            out = dict(_truncate_tool_output(result))
            out["idempotency_key"] = key
            return out

        self._set_status(key, tool_name, args_hash, STATUS_COMMITTED, response=result)
        self._pending_args.pop(key, None)
        out = dict(_truncate_tool_output(result))
        out["idempotency_key"] = key
        return out
