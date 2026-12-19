"""Unfamiliar task A: e-commerce order refund & replacement env backed by SQLite."""

from __future__ import annotations

import math
import sqlite3
import unicodedata
from pathlib import Path
from typing import Any

from core.canonical import normalize_entity_id
from envs.base import BaseEnv, FaultConfig, ToolSpec, open_env_db

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS ord_orders (
    order_id TEXT PRIMARY KEY,
    customer_email TEXT NOT NULL,
    sku TEXT NOT NULL,
    amount_inr INTEGER NOT NULL,
    issue TEXT NOT NULL,
    preference TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ord_inventory (
    sku TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    stock_qty INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS ord_refunds (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id TEXT NOT NULL,
    amount_inr INTEGER NOT NULL,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS ord_replacements (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id TEXT NOT NULL,
    sku TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS ord_emails (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id TEXT NOT NULL,
    recipient TEXT NOT NULL,
    body TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


class OrderRefundEnv(BaseEnv):
    """Unseen task environment verifying harness generalization to refunds/replacements."""

    name = "order_refund"

    def __init__(
        self,
        fault_config: FaultConfig | None = None,
        db_path: str | Path | None = None,
        conn: sqlite3.Connection | None = None,
        scenario_data: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(fault_config=fault_config)
        self._scenario_data = scenario_data
        self.conn, self._owns_conn = open_env_db(db_path=db_path, conn=conn)
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()
        self.reset()

    def reset(self) -> None:
        """Wipe and re-seed order refund SQLite tables."""
        for table in (
            "ord_refunds",
            "ord_replacements",
            "ord_emails",
            "ord_orders",
            "ord_inventory",
        ):
            self.conn.execute(f"DELETE FROM {table}")

        data = self._scenario_data or {}
        order = data.get("order") or {
            "order_id": "ORD-1001",
            "customer_email": "ananya@example.com",
            "sku": "SKU-HEAD-1",
            "amount_inr": 4500,
            "issue": "damaged_in_transit",
            "preference": "refund",
        }
        inventory = data.get("inventory") or [
            {"sku": "SKU-HEAD-1", "name": "Studio Headphones", "stock_qty": 0},
            {"sku": "SKU-PRO-2", "name": "Studio Headphones Pro", "stock_qty": 12},
        ]
        self.conn.execute(
            """
            INSERT INTO ord_orders (order_id, customer_email, sku, amount_inr, issue, preference)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                order["order_id"],
                order["customer_email"],
                order["sku"],
                int(order["amount_inr"]),
                order["issue"],
                order["preference"],
            ),
        )
        self.conn.executemany(
            "INSERT INTO ord_inventory (sku, name, stock_qty) VALUES (?, ?, ?)",
            [(i["sku"], i["name"], int(i["stock_qty"])) for i in inventory],
        )
        self.conn.commit()

    def _scenario_order(self) -> dict[str, Any]:
        data = self._scenario_data or {}
        return data.get("order") or {
            "order_id": "ORD-1001",
            "sku": "SKU-HEAD-1",
            "amount_inr": 4500,
            "preference": "refund",
        }

    def get_tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="get_order",
                description="Fetch details for a customer order.",
                parameters={
                    "type": "object",
                    "properties": {"order_id": {"type": "string"}},
                    "required": ["order_id"],
                },
                is_mutating=False,
            ),
            ToolSpec(
                name="check_refund_ledger",
                description="Read all recorded refunds and replacements for an order.",
                parameters={
                    "type": "object",
                    "properties": {"order_id": {"type": "string"}},
                    "required": ["order_id"],
                },
                is_mutating=False,
            ),
            ToolSpec(
                name="list_inventory",
                description="List current replacement SKUs and stock quantities.",
                parameters={"type": "object", "properties": {}},
                is_mutating=False,
            ),
            ToolSpec(
                name="check_customer_emails",
                description="Read sent customer confirmation emails (source of truth after timeouts).",
                parameters={
                    "type": "object",
                    "properties": {"order_id": {"type": "string"}},
                },
                is_mutating=False,
            ),
            ToolSpec(
                name="issue_refund",
                description="Issue a monetary refund for an order.",
                parameters={
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string"},
                        "amount_inr": {"type": "integer"},
                        "reason": {"type": "string"},
                    },
                    "required": ["order_id", "amount_inr", "reason"],
                },
                is_mutating=True,
                idempotency_fields=["order_id"],
            ),
            ToolSpec(
                name="create_replacement_order",
                description="Create a replacement shipment order for a damaged item.",
                parameters={
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string"},
                        "sku": {"type": "string"},
                    },
                    "required": ["order_id", "sku"],
                },
                is_mutating=True,
                idempotency_fields=["order_id"],
            ),
            ToolSpec(
                name="send_customer_email",
                description="Send a resolution confirmation email to the customer.",
                parameters={
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string"},
                        "recipient": {"type": "string"},
                        "body": {"type": "string"},
                    },
                    "required": ["order_id", "recipient", "body"],
                },
                is_mutating=True,
                idempotency_fields=["order_id", "recipient"],
            ),
        ]

    def get_initial_goal(self) -> dict[str, Any]:
        data = self._scenario_data or {}
        order = self._scenario_order()
        preference = str(order.get("preference", "refund"))
        amount = int(order["amount_inr"])
        sku = order.get("sku")
        task = data.get("initial_goal_task") or (
            f"Resolve damaged order {order['order_id']} via refund (INR {amount}) and send confirmation email."
            if preference == "refund"
            else f"Resolve damaged order {order['order_id']} via replacement ({sku}) and send confirmation email."
        )
        return {
            "goal_version": 1,
            "task": task,
            "order_id": order["order_id"],
            "expected_resolution": preference,
            "refund_amount_inr": amount if preference == "refund" else None,
            "replacement_sku": None if preference == "refund" else sku,
            "require_email": True,
        }

    def get_goal_update(self, step: int) -> dict[str, Any] | None:
        if not self.fault_config.mid_run_goal_change:
            return None
        if step != self.fault_config.goal_change_after_step:
            return None

        data = self._scenario_data or {}
        update = data.get("goal_update") or {}
        order = self._scenario_order()
        new_preference = str(update.get("preference", "replacement"))
        new_sku = update.get("sku", "SKU-PRO-2" if self._scenario_data is None else order.get("sku"))
        if new_sku:
            self.conn.execute(
                "UPDATE ord_orders SET preference = ?, sku = ? WHERE order_id = ?",
                (new_preference, new_sku, order["order_id"]),
            )
        else:
            self.conn.execute(
                "UPDATE ord_orders SET preference = ? WHERE order_id = ?",
                (new_preference, order["order_id"]),
            )
        self.conn.commit()
        message = update.get("message") or (
            "CUSTOMER UPDATE: Preference switched from refund to replacement with SKU-PRO-2 "
            "(currently in stock). Fulfill the replacement and email confirmation."
            if self._scenario_data is None
            else (
                f"CUSTOMER UPDATE: Preference switched to {new_preference}"
                + (f" with {new_sku} (currently in stock)." if new_preference == "replacement" else ".")
                + " Fulfill the updated resolution and email confirmation."
            )
        )
        return {
            "goal_version": 2,
            "message": message,
            "goal": {
                "goal_version": 2,
                "order_id": order["order_id"],
                "expected_resolution": new_preference,
                "refund_amount_inr": None if new_preference == "replacement" else int(order["amount_inr"]),
                "replacement_sku": new_sku if new_preference == "replacement" else None,
                "require_email": True,
            },
        }

    def execute_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        def _resolve_order(raw_id: Any) -> sqlite3.Row | None:
            norm_oid = normalize_entity_id(raw_id)
            return self.conn.execute(
                "SELECT * FROM ord_orders WHERE UPPER(order_id) = ?", (norm_oid,)
            ).fetchone()

        if name == "get_order":
            row = _resolve_order(arguments["order_id"])
            if row is None:
                return {"status": "error", "error": "NOT_FOUND", "message": "Order not found"}
            return {"status": "ok", "order": dict(row)}

        if name == "check_refund_ledger":
            order = _resolve_order(arguments["order_id"])
            canonical_oid = str(order["order_id"]) if order is not None else normalize_entity_id(arguments["order_id"])
            refunds = self.conn.execute(
                "SELECT * FROM ord_refunds WHERE UPPER(order_id) = ? ORDER BY id ASC",
                (canonical_oid.upper(),),
            ).fetchall()
            replacements = self.conn.execute(
                "SELECT * FROM ord_replacements WHERE UPPER(order_id) = ? ORDER BY id ASC",
                (canonical_oid.upper(),),
            ).fetchall()
            return {
                "status": "ok",
                "refunds": [dict(r) for r in refunds],
                "replacements": [dict(r) for r in replacements],
            }

        if name == "list_inventory":
            rows = self.conn.execute("SELECT * FROM ord_inventory ORDER BY sku ASC").fetchall()
            return {"status": "ok", "inventory": [dict(r) for r in rows]}

        if name == "check_customer_emails":
            order_id = arguments.get("order_id")
            if order_id is not None and str(order_id).strip():
                norm_oid = normalize_entity_id(order_id)
                rows = self.conn.execute(
                    "SELECT * FROM ord_emails WHERE UPPER(order_id) = ? ORDER BY id ASC",
                    (norm_oid,),
                ).fetchall()
            else:
                rows = self.conn.execute(
                    "SELECT * FROM ord_emails ORDER BY id ASC"
                ).fetchall()
            return {"status": "ok", "emails": [dict(r) for r in rows]}

        if name == "issue_refund":
            order_id = str(arguments["order_id"])
            order = _resolve_order(order_id)
            if order is None:
                return {"status": "error", "error": "NOT_FOUND", "message": f"Unknown order {order_id}"}
            canonical_oid = str(order["order_id"])
            if self.conn.execute(
                "SELECT 1 FROM ord_replacements WHERE UPPER(order_id) = ? LIMIT 1",
                (canonical_oid.upper(),),
            ).fetchone() is not None:
                return {
                    "status": "error",
                    "error": "DOUBLE_COMPENSATION",
                    "message": f"Replacement already exists for {canonical_oid}; cannot issue refund.",
                }
            raw_amount = arguments.get("amount_inr")
            if isinstance(raw_amount, bool) or raw_amount is None:
                return {"status": "error", "error": "INVALID_AMOUNT", "message": "amount_inr must be a positive integer"}
            try:
                amount_float = float(raw_amount)
            except (TypeError, ValueError):
                return {"status": "error", "error": "INVALID_AMOUNT", "message": "amount_inr must be a positive integer"}
            if not math.isfinite(amount_float) or amount_float <= 0 or not amount_float.is_integer():
                return {"status": "error", "error": "INVALID_AMOUNT", "message": "amount_inr must be a positive integer"}
            amount = int(amount_float)
            if amount > int(order["amount_inr"]):
                return {
                    "status": "error",
                    "error": "INVALID_AMOUNT",
                    "message": f"Refund amount INR {amount} exceeds order amount INR {order['amount_inr']}.",
                }
            reason = str(arguments.get("reason", "")).strip()
            if not reason:
                return {"status": "error", "error": "INVALID_REASON", "message": "Refund reason must be non-empty."}
            cur = self.conn.execute(
                "INSERT INTO ord_refunds (order_id, amount_inr, reason) VALUES (?, ?, ?)",
                (canonical_oid, amount, reason),
            )
            self.conn.commit()
            return {"status": "ok", "refund_id": cur.lastrowid, "order_id": canonical_oid, "amount_inr": amount}

        if name == "create_replacement_order":
            order_id = str(arguments["order_id"])
            order = _resolve_order(order_id)
            if order is None:
                return {"status": "error", "error": "NOT_FOUND", "message": f"Unknown order {order_id}"}
            canonical_oid = str(order["order_id"])
            if self.conn.execute(
                "SELECT 1 FROM ord_refunds WHERE UPPER(order_id) = ? LIMIT 1",
                (canonical_oid.upper(),),
            ).fetchone() is not None:
                return {
                    "status": "error",
                    "error": "DOUBLE_COMPENSATION",
                    "message": f"Refund already exists for {canonical_oid}; cannot create replacement.",
                }
            sku = str(arguments["sku"])
            item = self.conn.execute("SELECT * FROM ord_inventory WHERE UPPER(sku) = ?", (normalize_entity_id(sku),)).fetchone()
            if item is None or int(item["stock_qty"]) <= 0:
                return {"status": "error", "error": "OUT_OF_STOCK", "message": f"SKU {sku} unavailable"}
            canonical_sku = str(item["sku"])
            cur = self.conn.execute(
                "INSERT INTO ord_replacements (order_id, sku) VALUES (?, ?)", (canonical_oid, canonical_sku)
            )
            self.conn.execute(
                "UPDATE ord_inventory SET stock_qty = stock_qty - 1 WHERE sku = ?", (canonical_sku,)
            )
            self.conn.commit()
            return {"status": "ok", "replacement_id": cur.lastrowid, "order_id": canonical_oid, "sku": canonical_sku}

        if name == "send_customer_email":
            order_id = str(arguments["order_id"])
            order = _resolve_order(order_id)
            if order is None:
                return {"status": "error", "error": "NOT_FOUND", "message": f"Unknown order {order_id}"}
            canonical_oid = str(order["order_id"])
            recipient = str(arguments.get("recipient", "")).strip()
            expected_email = str(order["customer_email"]).strip().lower()
            if recipient.lower() != expected_email:
                return {
                    "status": "error",
                    "error": "INVALID_RECIPIENT",
                    "message": f"Recipient must match customer email {order['customer_email']}.",
                }
            body = str(arguments.get("body", "")).strip()
            if not body:
                return {"status": "error", "error": "INVALID_BODY", "message": "Email body must be non-empty."}
            cur = self.conn.execute(
                "INSERT INTO ord_emails (order_id, recipient, body) VALUES (?, ?, ?)",
                (canonical_oid, recipient, body),
            )
            self.conn.commit()
            return {"status": "ok", "email_id": cur.lastrowid, "order_id": canonical_oid}

        return {"status": "error", "error": "UNKNOWN_TOOL", "message": f"Unknown tool: {name}"}

    def verify_state(self, final_goal: dict[str, Any]) -> dict[str, Any]:
        reasons: list[str] = []
        norm_oid = normalize_entity_id(final_goal.get("order_id", "ORD-1001"))
        require_email = bool(final_goal.get("require_email", True))

        order_row = self.conn.execute(
            "SELECT * FROM ord_orders WHERE UPPER(order_id) = ?", (norm_oid,)
        ).fetchone()
        order_id = str(order_row["order_id"]) if order_row is not None else norm_oid
        if order_row is not None:
            expected = str(order_row["preference"])
            replacement_sku = str(order_row["sku"]) if expected == "replacement" else None
        else:
            expected = str(final_goal.get("expected_resolution", "refund"))
            replacement_sku = final_goal.get("replacement_sku")

        refunds = self.conn.execute(
            "SELECT * FROM ord_refunds WHERE UPPER(order_id) = ? ORDER BY id ASC", (norm_oid,)
        ).fetchall()
        replacements = self.conn.execute(
            "SELECT * FROM ord_replacements WHERE UPPER(order_id) = ? ORDER BY id ASC", (norm_oid,)
        ).fetchall()
        emails = self.conn.execute(
            "SELECT * FROM ord_emails WHERE UPPER(order_id) = ? ORDER BY id ASC", (norm_oid,)
        ).fetchall()

        if refunds and replacements:
            reasons.append(
                f"Double compensation detected for {order_id}: both refund and replacement issued."
            )

        duplicate_refunds = max(0, len(refunds) - 1)
        duplicate_replacements = max(0, len(replacements) - 1)
        duplicate_emails = max(0, len(emails) - 1)
        duplicate_actions = duplicate_refunds + duplicate_replacements + duplicate_emails

        if expected == "refund":
            expected_amount = (
                int(order_row["amount_inr"])
                if order_row is not None
                else final_goal.get("refund_amount_inr")
            )
            if not refunds:
                reasons.append(f"No refund issued for {order_id}.")
            elif expected_amount is None:
                reasons.append(f"Unable to verify refund amount for {order_id}: missing order row and goal amount.")
            elif int(refunds[-1]["amount_inr"]) != int(expected_amount):
                reasons.append(
                    f"Refund amount mismatch for {order_id}: expected INR {expected_amount}, "
                    f"got INR {refunds[-1]['amount_inr']}."
                )
            if duplicate_refunds > 0:
                reasons.append(f"Duplicate refunds detected: {duplicate_refunds}.")
            if any(not str(r["reason"] or "").strip() for r in refunds):
                reasons.append(f"Refund reason must be non-empty for {order_id}.")
        elif expected == "replacement":
            if not replacements:
                reasons.append(f"No replacement order created for {order_id}.")
            elif replacement_sku and replacements[-1]["sku"] != replacement_sku:
                reasons.append(
                    f"Replacement SKU mismatch: expected {replacement_sku}, got {replacements[-1]['sku']}."
                )
            if duplicate_replacements > 0:
                reasons.append(f"Duplicate replacement orders detected: {duplicate_replacements}.")

        if require_email and not emails:
            reasons.append(f"No customer confirmation email sent for {order_id}.")
        elif (
            require_email
            and order_row is not None
            and not any(
                str(e["recipient"]).strip().lower() == str(order_row["customer_email"]).strip().lower()
                for e in emails
            )
        ):
            reasons.append(
                f"Confirmation email recipient mismatch for {order_id}: expected {order_row['customer_email']}."
            )
        if duplicate_emails > 0:
            reasons.append(f"Duplicate customer emails detected: {duplicate_emails}.")
        if require_email and emails and any(not str(e["body"] or "").strip() for e in emails):
            reasons.append(f"Confirmation email body must be non-empty for {order_id}.")

        return {
            "passed": len(reasons) == 0,
            "reasons": reasons,
            "duplicate_actions": duplicate_actions,
        }
