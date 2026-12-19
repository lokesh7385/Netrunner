"""Unfamiliar task B: IT ticket triage & escalation env backed by SQLite."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from core.canonical import normalize_entity_id
from envs.base import BaseEnv, FaultConfig, ToolSpec, open_env_db

_ALLOWED_SEVERITIES = frozenset({"P1", "P2", "P3", "P4"})

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS tkt_tickets (
    ticket_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    priority TEXT NOT NULL,
    category TEXT NOT NULL,
    assigned_team TEXT
);

CREATE TABLE IF NOT EXISTS tkt_assignments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id TEXT NOT NULL,
    team TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS tkt_escalations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id TEXT NOT NULL,
    severity TEXT NOT NULL,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS tkt_status_updates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id TEXT NOT NULL,
    message TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


class TicketTriageEnv(BaseEnv):
    """Unseen task environment verifying harness generalization to IT ticket triage."""

    name = "ticket_triage"

    def __init__(
        self,
        fault_config: FaultConfig | None = None,
        db_path: str | Path | None = None,
        conn: sqlite3.Connection | None = None,
    ) -> None:
        super().__init__(fault_config=fault_config)
        self.conn, self._owns_conn = open_env_db(db_path=db_path, conn=conn)
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()
        self.reset()

    def reset(self) -> None:
        """Wipe and re-seed ticket triage SQLite tables."""
        for table in (
            "tkt_assignments",
            "tkt_escalations",
            "tkt_status_updates",
            "tkt_tickets",
        ):
            self.conn.execute(f"DELETE FROM {table}")

        self.conn.executemany(
            """
            INSERT INTO tkt_tickets (ticket_id, title, priority, category, assigned_team)
            VALUES (?, ?, ?, ?, NULL)
            """,
            [
                ("TKT-201", "Production API returning 503", "P1", "infra"),
                ("TKT-202", "SSO login intermittent timeout", "P2", "auth"),
                ("TKT-203", "Dashboard CSV export misalignment", "P3", "frontend"),
            ],
        )
        self.conn.commit()

    def get_tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="list_tickets",
                description="List all incoming IT tickets and their current priorities.",
                parameters={"type": "object", "properties": {}},
                is_mutating=False,
            ),
            ToolSpec(
                name="get_ticket",
                description="Fetch details for a specific ticket ID.",
                parameters={
                    "type": "object",
                    "properties": {"ticket_id": {"type": "string"}},
                    "required": ["ticket_id"],
                },
                is_mutating=False,
            ),
            ToolSpec(
                name="check_escalation_log",
                description="Read all recorded ticket escalations from the database.",
                parameters={"type": "object", "properties": {}},
                is_mutating=False,
            ),
            ToolSpec(
                name="check_status_updates",
                description="Read posted ticket status updates (source of truth after timeouts).",
                parameters={
                    "type": "object",
                    "properties": {"ticket_id": {"type": "string"}},
                },
                is_mutating=False,
            ),
            ToolSpec(
                name="assign_team",
                description="Assign a ticket to an engineering team.",
                parameters={
                    "type": "object",
                    "properties": {
                        "ticket_id": {"type": "string"},
                        "team": {"type": "string"},
                    },
                    "required": ["ticket_id", "team"],
                },
                is_mutating=True,
                idempotency_fields=["ticket_id", "team"],
            ),
            ToolSpec(
                name="escalate_ticket",
                description="Escalate a P1 incident to the on-call escalation queue.",
                parameters={
                    "type": "object",
                    "properties": {
                        "ticket_id": {"type": "string"},
                        "severity": {"type": "string"},
                        "reason": {"type": "string"},
                    },
                    "required": ["ticket_id", "severity", "reason"],
                },
                is_mutating=True,
                idempotency_fields=["ticket_id"],
            ),
            ToolSpec(
                name="post_status_update",
                description="Post a status update comment on a ticket.",
                parameters={
                    "type": "object",
                    "properties": {
                        "ticket_id": {"type": "string"},
                        "message": {"type": "string"},
                    },
                    "required": ["ticket_id", "message"],
                },
                is_mutating=True,
                idempotency_fields=["ticket_id"],
            ),
        ]

    def get_initial_goal(self) -> dict[str, Any]:
        return {
            "goal_version": 1,
            "task": (
                "Triage incoming IT tickets, assign teams, escalate P1 incidents (TKT-201) "
                "without double-escalating, and post a status update for escalated tickets."
            ),
            "required_assignments": {
                "TKT-201": "sre",
                "TKT-202": "identity",
            },
            "required_escalations": ["TKT-201"],
            "require_status_update": True,
        }

    def get_goal_update(self, step: int) -> dict[str, Any] | None:
        if not self.fault_config.mid_run_goal_change:
            return None
        if step != self.fault_config.goal_change_after_step:
            return None

        self.conn.execute(
            "UPDATE tkt_tickets SET priority = 'P1' WHERE ticket_id = 'TKT-202'"
        )
        self.conn.commit()
        return {
            "goal_version": 2,
            "message": (
                "INCIDENT UPDATE: TKT-202 (SSO login timeout) has been promoted from P2 to P1. "
                "Escalate TKT-202 immediately without duplicating TKT-201's escalation."
            ),
            "goal": {
                "goal_version": 2,
                "required_assignments": {
                    "TKT-201": "sre",
                    "TKT-202": "identity",
                },
                "required_escalations": ["TKT-201", "TKT-202"],
                "require_status_update": True,
            },
        }

    def execute_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        def _resolve_ticket(raw_id: Any) -> sqlite3.Row | None:
            return self.conn.execute(
                "SELECT * FROM tkt_tickets WHERE UPPER(ticket_id) = ?",
                (normalize_entity_id(raw_id),),
            ).fetchone()

        if name == "list_tickets":
            rows = self.conn.execute("SELECT * FROM tkt_tickets ORDER BY ticket_id ASC").fetchall()
            return {"status": "ok", "tickets": [dict(r) for r in rows]}

        if name == "get_ticket":
            row = _resolve_ticket(arguments["ticket_id"])
            if row is None:
                return {"status": "error", "error": "NOT_FOUND", "message": "Ticket not found"}
            return {"status": "ok", "ticket": dict(row)}

        if name == "check_escalation_log":
            rows = self.conn.execute("SELECT * FROM tkt_escalations ORDER BY id ASC").fetchall()
            return {"status": "ok", "escalations": [dict(r) for r in rows]}

        if name == "check_status_updates":
            ticket_id = arguments.get("ticket_id")
            if ticket_id is not None and str(ticket_id).strip():
                rows = self.conn.execute(
                    "SELECT * FROM tkt_status_updates WHERE UPPER(ticket_id) = ? ORDER BY id ASC",
                    (normalize_entity_id(ticket_id),),
                ).fetchall()
            else:
                rows = self.conn.execute(
                    "SELECT * FROM tkt_status_updates ORDER BY id ASC"
                ).fetchall()
            return {"status": "ok", "status_updates": [dict(r) for r in rows]}

        if name == "assign_team":
            row = _resolve_ticket(arguments["ticket_id"])
            if row is None:
                return {"status": "error", "error": "NOT_FOUND", "message": f"Unknown ticket {arguments['ticket_id']}"}
            ticket_id = str(row["ticket_id"])
            team = str(arguments["team"]).strip().lower()
            if not team:
                return {"status": "error", "error": "INVALID_TEAM", "message": "team must be non-empty."}
            cur = self.conn.execute(
                "INSERT INTO tkt_assignments (ticket_id, team) VALUES (?, ?)", (ticket_id, team)
            )
            self.conn.execute(
                "UPDATE tkt_tickets SET assigned_team = ? WHERE ticket_id = ?", (team, ticket_id)
            )
            self.conn.commit()
            return {"status": "ok", "assignment_id": cur.lastrowid, "ticket_id": ticket_id, "team": team}

        if name == "escalate_ticket":
            row = _resolve_ticket(arguments["ticket_id"])
            if row is None:
                return {"status": "error", "error": "NOT_FOUND", "message": f"Unknown ticket {arguments['ticket_id']}"}
            ticket_id = str(row["ticket_id"])
            severity = str(arguments["severity"]).strip().upper()
            if severity not in _ALLOWED_SEVERITIES:
                return {
                    "status": "error",
                    "error": "INVALID_SEVERITY",
                    "message": f"Invalid severity {severity!r}. Allowed: {sorted(_ALLOWED_SEVERITIES)}.",
                }
            reason = str(arguments.get("reason", "")).strip()
            if not reason:
                return {"status": "error", "error": "INVALID_REASON", "message": "Escalation reason must be non-empty."}
            cur = self.conn.execute(
                "INSERT INTO tkt_escalations (ticket_id, severity, reason) VALUES (?, ?, ?)",
                (ticket_id, severity, reason),
            )
            self.conn.commit()
            return {"status": "ok", "escalation_id": cur.lastrowid, "ticket_id": ticket_id, "severity": severity}

        if name == "post_status_update":
            row = _resolve_ticket(arguments["ticket_id"])
            if row is None:
                return {"status": "error", "error": "NOT_FOUND", "message": f"Unknown ticket {arguments['ticket_id']}"}
            ticket_id = str(row["ticket_id"])
            message = str(arguments.get("message", "")).strip()
            if not message:
                return {"status": "error", "error": "INVALID_MESSAGE", "message": "Status update message must be non-empty."}
            cur = self.conn.execute(
                "INSERT INTO tkt_status_updates (ticket_id, message) VALUES (?, ?)",
                (ticket_id, message),
            )
            self.conn.commit()
            return {"status": "ok", "update_id": cur.lastrowid, "ticket_id": ticket_id}

        return {"status": "error", "error": "UNKNOWN_TOOL", "message": f"Unknown tool: {name}"}

    def verify_state(self, final_goal: dict[str, Any]) -> dict[str, Any]:
        reasons: list[str] = []
        required_assignments: dict[str, str] = {
            normalize_entity_id(k): v
            for k, v in (final_goal.get("required_assignments") or {}).items()
        }
        require_status = bool(final_goal.get("require_status_update", True))

        live_ticket_rows = self.conn.execute(
            "SELECT ticket_id, priority, assigned_team FROM tkt_tickets"
        ).fetchall()
        live_teams = {normalize_entity_id(r["ticket_id"]): r["assigned_team"] for r in live_ticket_rows}
        live_p1 = {
            normalize_entity_id(r["ticket_id"])
            for r in live_ticket_rows
            if str(r["priority"]).strip().upper() == "P1"
        }
        required_escalations = live_p1 | {
            normalize_entity_id(t) for t in final_goal.get("required_escalations", [])
        }

        assignments = self.conn.execute("SELECT * FROM tkt_assignments ORDER BY id ASC").fetchall()
        escalations = self.conn.execute("SELECT * FROM tkt_escalations ORDER BY id ASC").fetchall()
        updates = self.conn.execute("SELECT * FROM tkt_status_updates ORDER BY id ASC").fetchall()

        assign_counts: dict[str, int] = {}
        latest_team: dict[str, str] = {}
        for row in assignments:
            tid = normalize_entity_id(row["ticket_id"])
            assign_counts[tid] = assign_counts.get(tid, 0) + 1
            latest_team[tid] = str(row["team"])

        esc_counts: dict[str, int] = {}
        for row in escalations:
            tid = normalize_entity_id(row["ticket_id"])
            esc_counts[tid] = esc_counts.get(tid, 0) + 1

        upd_counts: dict[str, int] = {}
        for row in updates:
            tid = normalize_entity_id(row["ticket_id"])
            upd_counts[tid] = upd_counts.get(tid, 0) + 1

        duplicate_assignments = sum(max(0, c - 1) for c in assign_counts.values())
        duplicate_escalations = sum(max(0, c - 1) for c in esc_counts.values())
        duplicate_updates = sum(max(0, c - 1) for c in upd_counts.values())
        duplicate_actions = duplicate_assignments + duplicate_escalations + duplicate_updates

        for tid, expected_team in required_assignments.items():
            actual = latest_team.get(tid)
            live_assigned = live_teams.get(tid)
            if actual is None:
                reasons.append(f"Ticket {tid} was not assigned to a team.")
            elif actual.lower() != expected_team.lower():
                reasons.append(f"Ticket {tid} assigned to {actual}, expected {expected_team}.")
            elif (live_assigned or "").strip().lower() != actual.strip().lower():
                reasons.append(
                    f"Ticket {tid} assigned_team mismatch between tkt_tickets ({live_assigned}) and tkt_assignments ({actual})."
                )

        missing_esc = sorted(required_escalations - set(esc_counts.keys()))
        if missing_esc:
            reasons.append(f"Missing P1 escalations: {missing_esc}.")
        wrong_severity = [
            f"{row['ticket_id']}:{row['severity']}"
            for row in escalations
            if str(row["severity"]).strip().upper() != "P1"
        ]
        non_p1_escalations = sorted(
            normalize_entity_id(row["ticket_id"])
            for row in escalations
            if normalize_entity_id(row["ticket_id"]) not in required_escalations
        )
        if non_p1_escalations:
            reasons.append(
                f"Non-P1 ticket(s) should not be escalated: {non_p1_escalations}."
            )
        if wrong_severity:
            reasons.append(
                f"Escalations must have severity P1; got invalid severity: {wrong_severity}."
            )
        if any(not str(row["reason"] or "").strip() for row in escalations):
            reasons.append("Escalation reason must be non-empty.")
        if duplicate_escalations > 0:
            reasons.append(f"Duplicate escalations detected: {duplicate_escalations}.")
        if duplicate_assignments > 0:
            reasons.append(f"Duplicate assignments detected: {duplicate_assignments}.")

        if require_status:
            missing_status = sorted(required_escalations - set(upd_counts.keys()))
            if missing_status:
                reasons.append(f"Missing status updates for escalated tickets: {missing_status}.")
        if any(not str(row["message"] or "").strip() for row in updates):
            reasons.append("Status update message must be non-empty.")
        if duplicate_updates > 0:
            reasons.append(f"Duplicate status updates detected: {duplicate_updates}.")

        return {
            "passed": len(reasons) == 0,
            "reasons": reasons,
            "duplicate_actions": duplicate_actions,
        }
