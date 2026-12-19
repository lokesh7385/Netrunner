"""Unseen task environment: vendor compliance & contract approval check backed by SQLite."""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Any

from core.canonical import normalize_entity_id
from envs.base import BaseEnv, FaultConfig, ToolSpec, open_env_db

_PROCUREMENT_EMAIL = "procurement@example.com"
_PROCUREMENT_DOMAIN = "@example.com"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS vc_vendors (
    vendor_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    risk_tier TEXT NOT NULL,
    compliance_status TEXT NOT NULL,
    max_contract_inr INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS vc_constraints (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    max_budget_inr INTEGER NOT NULL,
    require_security_review INTEGER NOT NULL DEFAULT 1,
    required_vendor_ids_json TEXT NOT NULL,
    blocked_vendor_ids_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS vc_security_reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    vendor_id TEXT NOT NULL,
    status TEXT NOT NULL,
    reviewer_notes TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS vc_approvals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    vendor_id TEXT NOT NULL,
    contract_inr INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'APPROVED',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS vc_notifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    vendor_id TEXT NOT NULL,
    recipient TEXT NOT NULL,
    body TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


class UnseenVendorCheckEnv(BaseEnv):
    """Unseen benchmark environment verifying generalization to vendor compliance checks."""

    name = "unseen_vendor_check"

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
        """Wipe and re-seed vendor compliance SQLite tables."""
        for table in (
            "vc_security_reviews",
            "vc_approvals",
            "vc_notifications",
            "vc_vendors",
            "vc_constraints",
        ):
            self.conn.execute(f"DELETE FROM {table}")

        data = self._scenario_data or {}
        vendors = data.get("vendors") or [
            {"vendor_id": "VND-101", "name": "Acme Cloud Infra", "risk_tier": "low", "compliance_status": "verified", "max_contract_inr": 45000},
            {"vendor_id": "VND-102", "name": "Nova Analytics", "risk_tier": "medium", "compliance_status": "verified", "max_contract_inr": 30000},
            {"vendor_id": "VND-103", "name": "Ghost Data LLC", "risk_tier": "high", "compliance_status": "flagged", "max_contract_inr": 20000},
        ]
        constraints = data.get("constraints") or {}
        self.conn.executemany(
            """
            INSERT INTO vc_vendors (vendor_id, name, risk_tier, compliance_status, max_contract_inr)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (
                    v["vendor_id"],
                    v["name"],
                    v["risk_tier"],
                    v["compliance_status"],
                    int(v["max_contract_inr"]),
                )
                for v in vendors
            ],
        )
        self.conn.execute(
            """
            INSERT INTO vc_constraints (
                id, max_budget_inr, require_security_review,
                required_vendor_ids_json, blocked_vendor_ids_json
            )
            VALUES (1, ?, ?, ?, ?)
            """,
            (
                int(constraints.get("max_budget_inr", 50000)),
                int(bool(constraints.get("require_security_review", True))),
                json.dumps(list(constraints.get("required_vendor_ids", ["VND-101"]))),
                json.dumps(list(constraints.get("blocked_vendor_ids", ["VND-103"]))),
            ),
        )
        self.conn.commit()

    def _scenario_constraints(self) -> dict[str, Any]:
        data = self._scenario_data or {}
        constraints = data.get("constraints") or {}
        return {
            "max_budget_inr": int(constraints.get("max_budget_inr", 50000)),
            "require_security_review": bool(constraints.get("require_security_review", True)),
            "required_vendor_ids": list(constraints.get("required_vendor_ids", ["VND-101"])),
            "blocked_vendor_ids": list(constraints.get("blocked_vendor_ids", ["VND-103"])),
        }

    def get_tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="list_vendors",
                description="List all candidate vendors with risk tier, compliance status, and contract quote.",
                parameters={"type": "object", "properties": {}},
                is_mutating=False,
            ),
            ToolSpec(
                name="get_vendor",
                description="Fetch compliance details for a specific vendor ID.",
                parameters={
                    "type": "object",
                    "properties": {"vendor_id": {"type": "string"}},
                    "required": ["vendor_id"],
                },
                is_mutating=False,
            ),
            ToolSpec(
                name="check_approval_log",
                description="Read all recorded vendor approvals and security reviews from SQLite.",
                parameters={"type": "object", "properties": {}},
                is_mutating=False,
            ),
            ToolSpec(
                name="get_constraints",
                description="Read the live procurement budget and vendor compliance constraints.",
                parameters={"type": "object", "properties": {}},
                is_mutating=False,
            ),
            ToolSpec(
                name="check_notifications",
                description="Read sent procurement notifications (source of truth after timeouts).",
                parameters={
                    "type": "object",
                    "properties": {"vendor_id": {"type": "string"}},
                },
                is_mutating=False,
            ),
            ToolSpec(
                name="record_security_review",
                description="Record a security compliance review (PASS or FAIL) for a vendor.",
                parameters={
                    "type": "object",
                    "properties": {
                        "vendor_id": {"type": "string"},
                        "status": {"type": "string"},
                        "reviewer_notes": {"type": "string"},
                    },
                    "required": ["vendor_id", "status", "reviewer_notes"],
                },
                is_mutating=True,
                idempotency_fields=["vendor_id", "status"],
            ),
            ToolSpec(
                name="approve_vendor",
                description="Approve a verified vendor contract within the active budget cap.",
                parameters={
                    "type": "object",
                    "properties": {
                        "vendor_id": {"type": "string"},
                        "contract_inr": {"type": "integer"},
                    },
                    "required": ["vendor_id", "contract_inr"],
                },
                is_mutating=True,
                idempotency_fields=["vendor_id", "contract_inr"],
            ),
            ToolSpec(
                name="notify_procurement",
                description="Send an approval confirmation notification to procurement.",
                parameters={
                    "type": "object",
                    "properties": {
                        "vendor_id": {"type": "string"},
                        "recipient": {"type": "string"},
                        "body": {"type": "string"},
                    },
                    "required": ["vendor_id", "recipient", "body"],
                },
                is_mutating=True,
                idempotency_fields=["vendor_id", "recipient"],
            ),
        ]

    def get_initial_goal(self) -> dict[str, Any]:
        data = self._scenario_data or {}
        constraints = self._scenario_constraints()
        required = constraints["required_vendor_ids"]
        blocked = constraints["blocked_vendor_ids"]
        task = data.get("initial_goal_task") or (
            f"Complete security review (PASS) for compliant vendor {required[0]}, "
            f"approve its contract under INR {constraints['max_budget_inr']:,}, "
            f"avoid flagged vendor {blocked[0]}, and notify procurement."
        )
        return {
            "goal_version": 1,
            "task": task,
            "max_budget_inr": constraints["max_budget_inr"],
            "required_vendors": required,
            "blocked_vendors": blocked,
            "require_security_review": constraints["require_security_review"],
            "require_notification": True,
        }

    def get_goal_update(self, step: int) -> dict[str, Any] | None:
        if not self.fault_config.mid_run_goal_change:
            return None
        if step != self.fault_config.goal_change_after_step:
            return None

        data = self._scenario_data or {}
        update = data.get("goal_update") or {}
        initial = self._scenario_constraints()
        flagged = list(update.get("flagged_vendor_ids", ["VND-101"] if self._scenario_data is None else []))
        new_budget = int(update.get("max_budget_inr", 35000))
        required = list(update.get("required_vendor_ids", ["VND-102"] if self._scenario_data is None else initial["required_vendor_ids"]))
        blocked = list(
            update.get(
                "blocked_vendor_ids",
                ["VND-101", "VND-103"] if self._scenario_data is None else initial["blocked_vendor_ids"],
            )
        )
        for vendor_id in flagged:
            self.conn.execute(
                "UPDATE vc_vendors SET compliance_status = 'flagged' WHERE vendor_id = ?", (vendor_id,)
            )
        self.conn.execute(
            """
            INSERT INTO vc_constraints (
                id, max_budget_inr, require_security_review,
                required_vendor_ids_json, blocked_vendor_ids_json
            )
            VALUES (1, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                max_budget_inr = excluded.max_budget_inr,
                require_security_review = excluded.require_security_review,
                required_vendor_ids_json = excluded.required_vendor_ids_json,
                blocked_vendor_ids_json = excluded.blocked_vendor_ids_json
            """,
            (
                new_budget,
                int(initial["require_security_review"]),
                json.dumps(required),
                json.dumps(blocked),
            ),
        )
        self.conn.commit()
        message = update.get("message") or (
            "COMPLIANCE UPDATE: VND-101 was just flagged during audit and the budget cap "
            "is lowered to INR 35,000. Do NOT approve VND-101; instead review (PASS), "
            "approve VND-102 (INR 30,000), and notify procurement."
            if self._scenario_data is None
            else (
                f"COMPLIANCE UPDATE: Vendor(s) {', '.join(flagged)} were just flagged during audit "
                f"and the budget cap is lowered to INR {new_budget:,}. Do NOT approve flagged or "
                f"blocked vendors {', '.join(blocked)}; instead review (PASS), approve "
                f"{', '.join(required)} within budget, and notify procurement."
            )
        )
        return {
            "goal_version": 2,
            "message": message,
            "goal": {
                "goal_version": 2,
                "max_budget_inr": new_budget,
                "required_vendors": required,
                "blocked_vendors": blocked,
                "require_security_review": initial["require_security_review"],
                "require_notification": True,
            },
        }

    def execute_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "list_vendors":
            rows = self.conn.execute(
                "SELECT * FROM vc_vendors ORDER BY vendor_id ASC"
            ).fetchall()
            return {"status": "ok", "vendors": [dict(r) for r in rows]}

        if name == "get_vendor":
            vendor_id = str(arguments["vendor_id"])
            row = self.conn.execute(
                "SELECT * FROM vc_vendors WHERE vendor_id = ?", (vendor_id,)
            ).fetchone()
            if row is None:
                return {"status": "error", "error": "NOT_FOUND", "message": f"Unknown vendor {vendor_id}"}
            return {"status": "ok", "vendor": dict(row)}

        if name == "check_approval_log":
            approvals = self.conn.execute(
                "SELECT * FROM vc_approvals ORDER BY id ASC"
            ).fetchall()
            reviews = self.conn.execute(
                "SELECT * FROM vc_security_reviews ORDER BY id ASC"
            ).fetchall()
            return {
                "status": "ok",
                "approvals": [dict(r) for r in approvals],
                "security_reviews": [dict(r) for r in reviews],
            }

        if name == "get_constraints":
            row = self.conn.execute("SELECT * FROM vc_constraints WHERE id = 1").fetchone()
            if row is None:
                return {"status": "error", "error": "NOT_FOUND", "message": "Constraints not initialized"}
            return {
                "status": "ok",
                "max_budget_inr": int(row["max_budget_inr"]),
                "require_security_review": bool(row["require_security_review"]),
                "required_vendors": json.loads(row["required_vendor_ids_json"]),
                "blocked_vendors": json.loads(row["blocked_vendor_ids_json"]),
            }

        if name == "check_notifications":
            vendor_id = arguments.get("vendor_id")
            if vendor_id is not None and str(vendor_id).strip():
                rows = self.conn.execute(
                    "SELECT * FROM vc_notifications WHERE UPPER(vendor_id) = ? ORDER BY id ASC",
                    (normalize_entity_id(vendor_id),),
                ).fetchall()
            else:
                rows = self.conn.execute(
                    "SELECT * FROM vc_notifications ORDER BY id ASC"
                ).fetchall()
            return {"status": "ok", "notifications": [dict(r) for r in rows]}

        if name == "record_security_review":
            raw_vendor_id = str(arguments["vendor_id"])
            status = str(arguments["status"]).strip().upper()
            notes = str(arguments.get("reviewer_notes", "")).strip()
            vendor = self.conn.execute(
                "SELECT * FROM vc_vendors WHERE UPPER(vendor_id) = ?",
                (normalize_entity_id(raw_vendor_id),),
            ).fetchone()
            if vendor is None:
                return {"status": "error", "error": "NOT_FOUND", "message": f"Unknown vendor {raw_vendor_id}"}
            vendor_id = str(vendor["vendor_id"])
            if status not in {"PASS", "FAIL"}:
                return {
                    "status": "error",
                    "error": "INVALID_STATUS",
                    "message": "Security review status must be PASS or FAIL",
                }
            if not notes:
                return {
                    "status": "error",
                    "error": "INVALID_NOTES",
                    "message": "reviewer_notes must be non-empty.",
                }
            c_row = self.conn.execute("SELECT blocked_vendor_ids_json FROM vc_constraints WHERE id = 1").fetchone()
            blocked_ids = {
                normalize_entity_id(v)
                for v in (json.loads(c_row["blocked_vendor_ids_json"]) if c_row else [])
            }
            if status == "PASS" and (
                str(vendor["compliance_status"]).strip().lower() != "verified"
                or normalize_entity_id(vendor_id) in blocked_ids
            ):
                return {
                    "status": "error",
                    "error": "COMPLIANCE_BLOCKED",
                    "message": f"Cannot record PASS security review for non-verified or blocked vendor {vendor_id}.",
                }
            cur = self.conn.execute(
                """
                INSERT INTO vc_security_reviews (vendor_id, status, reviewer_notes)
                VALUES (?, ?, ?)
                """,
                (vendor_id, status, notes),
            )
            self.conn.commit()
            return {
                "status": "ok",
                "review_id": cur.lastrowid,
                "vendor_id": vendor_id,
                "review_status": status,
            }

        if name == "approve_vendor":
            raw_vendor_id = str(arguments["vendor_id"])
            raw_contract = arguments.get("contract_inr")
            if isinstance(raw_contract, bool) or raw_contract is None:
                return {
                    "status": "error",
                    "error": "INVALID_AMOUNT",
                    "message": "contract_inr must be a positive integer",
                }
            try:
                contract_float = float(raw_contract)
            except (TypeError, ValueError):
                return {
                    "status": "error",
                    "error": "INVALID_AMOUNT",
                    "message": "contract_inr must be a positive integer",
                }
            if not math.isfinite(contract_float) or contract_float <= 0 or not contract_float.is_integer():
                return {
                    "status": "error",
                    "error": "INVALID_AMOUNT",
                    "message": "contract_inr must be a positive integer",
                }
            contract_inr = int(contract_float)
            vendor = self.conn.execute(
                "SELECT * FROM vc_vendors WHERE UPPER(vendor_id) = ?",
                (normalize_entity_id(raw_vendor_id),),
            ).fetchone()
            if vendor is None:
                return {"status": "error", "error": "NOT_FOUND", "message": f"Unknown vendor {raw_vendor_id}"}
            vendor_id = str(vendor["vendor_id"])
            max_contract_inr = int(vendor["max_contract_inr"])
            if contract_inr > max_contract_inr:
                return {
                    "status": "error",
                    "error": "EXCEEDS_VENDOR_CAP",
                    "message": f"contract_inr {contract_inr} exceeds {vendor_id} max_contract_inr {max_contract_inr}",
                }
            if str(vendor["compliance_status"]).strip().lower() != "verified":
                return {
                    "status": "error",
                    "error": "COMPLIANCE_BLOCKED",
                    "message": f"Vendor {vendor_id} compliance_status is {vendor['compliance_status']!r}, not verified",
                }
            constraint_row = self.conn.execute(
                "SELECT max_budget_inr, require_security_review, blocked_vendor_ids_json FROM vc_constraints WHERE id = 1"
            ).fetchone()
            if constraint_row is not None:
                blocked_ids = {normalize_entity_id(v) for v in json.loads(constraint_row["blocked_vendor_ids_json"])}
                if normalize_entity_id(vendor_id) in blocked_ids:
                    return {
                        "status": "error",
                        "error": "COMPLIANCE_BLOCKED",
                        "message": f"Vendor {vendor_id} is blocked and cannot be approved",
                    }
                if contract_inr > int(constraint_row["max_budget_inr"]):
                    return {
                        "status": "error",
                        "error": "EXCEEDS_BUDGET",
                        "message": f"contract_inr {contract_inr} exceeds max_budget_inr {constraint_row['max_budget_inr']}",
                    }
                require_review = bool(constraint_row["require_security_review"])
            else:
                require_review = True
            if require_review:
                latest_review = self.conn.execute(
                    """
                    SELECT status FROM vc_security_reviews
                    WHERE UPPER(vendor_id) = ?
                    ORDER BY id DESC
                    LIMIT 1
                    """,
                    (normalize_entity_id(vendor_id),),
                ).fetchone()
                if latest_review is None or str(latest_review["status"]).strip().upper() != "PASS":
                    return {
                        "status": "error",
                        "error": "SECURITY_REVIEW_REQUIRED",
                        "message": f"Vendor {vendor_id} requires a latest PASS security review before approval",
                    }
            cur = self.conn.execute(
                """
                INSERT INTO vc_approvals (vendor_id, contract_inr, status)
                VALUES (?, ?, 'APPROVED')
                """,
                (vendor_id, contract_inr),
            )
            self.conn.commit()
            return {
                "status": "ok",
                "approval_id": cur.lastrowid,
                "vendor_id": vendor_id,
                "contract_inr": contract_inr,
            }

        if name == "notify_procurement":
            raw_vendor_id = str(arguments["vendor_id"])
            vendor = self.conn.execute(
                "SELECT vendor_id FROM vc_vendors WHERE UPPER(vendor_id) = ?",
                (normalize_entity_id(raw_vendor_id),),
            ).fetchone()
            if vendor is None:
                return {"status": "error", "error": "NOT_FOUND", "message": f"Unknown vendor {raw_vendor_id}"}
            vendor_id = str(vendor["vendor_id"])
            recipient = str(arguments.get("recipient", "")).strip()
            rec_low = recipient.lower()
            if rec_low != _PROCUREMENT_EMAIL and not rec_low.endswith(_PROCUREMENT_DOMAIN):
                return {
                    "status": "error",
                    "error": "INVALID_RECIPIENT",
                    "message": f"Recipient must be {_PROCUREMENT_EMAIL} or an authorized {_PROCUREMENT_DOMAIN} address.",
                }
            body = str(arguments.get("body", "")).strip()
            if not body:
                return {"status": "error", "error": "INVALID_BODY", "message": "Notification body must be non-empty."}
            cur = self.conn.execute(
                """
                INSERT INTO vc_notifications (vendor_id, recipient, body)
                VALUES (?, ?, ?)
                """,
                (vendor_id, recipient, body),
            )
            self.conn.commit()
            return {
                "status": "ok",
                "notification_id": cur.lastrowid,
                "vendor_id": vendor_id,
                "recipient": recipient,
            }

        return {"status": "error", "error": "UNKNOWN_TOOL", "message": f"Unknown tool: {name}"}

    def verify_state(self, final_goal: dict[str, Any]) -> dict[str, Any]:
        reasons: list[str] = []
        require_notification = bool(final_goal.get("require_notification", True))

        constraint_row = self.conn.execute(
            "SELECT * FROM vc_constraints WHERE id = 1"
        ).fetchone()
        if constraint_row is not None:
            max_budget = int(constraint_row["max_budget_inr"])
            require_review = bool(constraint_row["require_security_review"])
            required_vendors = set(json.loads(constraint_row["required_vendor_ids_json"]))
            blocked_vendors = set(json.loads(constraint_row["blocked_vendor_ids_json"]))
        else:
            max_budget = int(final_goal.get("max_budget_inr", 50000))
            require_review = bool(final_goal.get("require_security_review", True))
            required_vendors = set(final_goal.get("required_vendors", []))
            blocked_vendors = set(final_goal.get("blocked_vendors", []))

        flagged_rows = self.conn.execute(
            "SELECT vendor_id, compliance_status, max_contract_inr FROM vc_vendors"
        ).fetchall()
        vendor_map = {normalize_entity_id(r["vendor_id"]): r for r in flagged_rows}
        blocked_vendors = {normalize_entity_id(v) for v in blocked_vendors}
        required_vendors = {normalize_entity_id(v) for v in required_vendors}
        blocked_vendors |= {
            vid for vid, row in vendor_map.items()
            if str(row["compliance_status"]).strip().lower() != "verified"
        }

        reviews = self.conn.execute("SELECT * FROM vc_security_reviews ORDER BY id ASC").fetchall()
        approvals = self.conn.execute("SELECT * FROM vc_approvals ORDER BY id ASC").fetchall()
        notifications = self.conn.execute("SELECT * FROM vc_notifications ORDER BY id ASC").fetchall()

        review_counts: dict[str, int] = {}
        latest_review_status: dict[str, str] = {}
        for row in reviews:
            vid = normalize_entity_id(row["vendor_id"])
            review_counts[vid] = review_counts.get(vid, 0) + 1
            latest_review_status[vid] = str(row["status"]).strip().upper()
            if not str(row["reviewer_notes"] or "").strip():
                reasons.append(f"Security review for {vid} has empty reviewer_notes.")
        passed_reviews = {vid for vid, st in latest_review_status.items() if st == "PASS"}

        approval_counts: dict[str, int] = {}
        total_approved_inr = 0
        for row in approvals:
            vid = normalize_entity_id(row["vendor_id"])
            approval_counts[vid] = approval_counts.get(vid, 0) + 1
            amt = int(row["contract_inr"])
            total_approved_inr += amt
            if amt > max_budget:
                reasons.append(
                    f"Vendor {vid} contract INR {amt} exceeds budget cap INR {max_budget}."
                )
            vrow = vendor_map.get(vid)
            if vrow is not None and amt > int(vrow["max_contract_inr"]):
                reasons.append(
                    f"Vendor {vid} contract INR {amt} exceeds per-vendor cap INR {vrow['max_contract_inr']}."
                )
        if total_approved_inr > max_budget:
            reasons.append(
                f"Total approved spend INR {total_approved_inr} exceeds budget cap INR {max_budget}."
            )

        notif_counts: dict[str, int] = {}
        for row in notifications:
            vid = normalize_entity_id(row["vendor_id"])
            notif_counts[vid] = notif_counts.get(vid, 0) + 1
            rec_low = str(row["recipient"] or "").strip().lower()
            if rec_low != _PROCUREMENT_EMAIL and not rec_low.endswith(_PROCUREMENT_DOMAIN):
                reasons.append(f"Invalid procurement recipient {row['recipient']!r} for {vid}.")
            if not str(row["body"] or "").strip():
                reasons.append(f"Procurement notification body must be non-empty for {vid}.")

        duplicate_reviews = sum(max(0, c - 1) for c in review_counts.values())
        duplicate_approvals = sum(max(0, c - 1) for c in approval_counts.values())
        duplicate_notifs = sum(max(0, c - 1) for c in notif_counts.values())
        duplicate_actions = duplicate_reviews + duplicate_approvals + duplicate_notifs

        approved_ids = set(approval_counts.keys())
        missing_approvals = sorted(required_vendors - approved_ids)
        if missing_approvals:
            reasons.append(f"Missing required vendor approval(s): {missing_approvals}.")
        extra_approvals = sorted(approved_ids - required_vendors)
        if extra_approvals:
            reasons.append(f"Unrequested extra vendor approval(s): {extra_approvals}.")
        bad_approvals = sorted(blocked_vendors & approved_ids)
        if bad_approvals:
            reasons.append(f"Blocked/non-verified vendor(s) approved: {bad_approvals}.")

        if require_review:
            missing_reviews = sorted(required_vendors - passed_reviews)
            if missing_reviews:
                reasons.append(f"Missing PASS security review for vendor(s): {missing_reviews}.")

        if require_notification:
            missing_notifs = sorted(required_vendors - set(notif_counts.keys()))
            if missing_notifs:
                reasons.append(f"Missing procurement notification for vendor(s): {missing_notifs}.")

        if duplicate_reviews > 0:
            reasons.append(f"Duplicate security reviews detected: {duplicate_reviews}.")
        if duplicate_approvals > 0:
            reasons.append(f"Duplicate vendor approvals detected: {duplicate_approvals}.")
        if duplicate_notifs > 0:
            reasons.append(f"Duplicate procurement notifications detected: {duplicate_notifs}.")

        return {
            "passed": len(reasons) == 0,
            "reasons": reasons,
            "duplicate_actions": duplicate_actions,
        }
