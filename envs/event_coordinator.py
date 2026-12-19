"""Event coordinator benchmark environment backed by in-process SQLite."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from core.canonical import normalize_entity_id
from envs.base import BaseEnv, FaultConfig, ToolSpec, open_env_db

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS ev_halls (
    hall_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    capacity INTEGER NOT NULL,
    price_inr INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS ev_speakers (
    speaker_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    topic TEXT NOT NULL,
    status TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ev_bookings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    hall_id TEXT NOT NULL,
    event_date TEXT NOT NULL,
    price_inr INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'CONFIRMED',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS ev_emails (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    subject TEXT NOT NULL,
    body TEXT NOT NULL,
    hall_id TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS ev_calendar (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    hall_id TEXT NOT NULL,
    event_date TEXT NOT NULL,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS ev_speaker_invites (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    speaker_id TEXT NOT NULL,
    event_date TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS ev_budget (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    budget_cap_inr INTEGER NOT NULL
);
"""


class EventCoordinatorEnv(BaseEnv):
    """Multi-step event coordination environment with side-effecting SQLite state."""

    name = "event_coordinator"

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
        self._event_date = str((scenario_data or {}).get("event_date", "2026-12-28"))
        self.reset()

    def reset(self) -> None:
        """Wipe and re-seed all event coordinator SQLite tables."""
        for table in (
            "ev_bookings",
            "ev_emails",
            "ev_calendar",
            "ev_speaker_invites",
            "ev_halls",
            "ev_speakers",
            "ev_budget",
        ):
            self.conn.execute(f"DELETE FROM {table}")

        data = self._scenario_data or {}
        halls = data.get("halls") or [
            {"hall_id": "HALL-A", "name": "Grand Atrium", "capacity": 200, "price_inr": 48000},
            {"hall_id": "HALL-B", "name": "Cedar Auditorium", "capacity": 120, "price_inr": 32000},
            {"hall_id": "HALL-C", "name": "Skyline Hall", "capacity": 300, "price_inr": 65000},
        ]
        speakers = data.get("speakers") or [
            {"speaker_id": "SPK-A", "name": "Dr. Maya Rao", "topic": "Reliable Agent Loops", "status": "confirmed"},
            {"speaker_id": "SPK-B", "name": "Arjun Mehta", "topic": "Distributed Evaluation", "status": "confirmed"},
            {"speaker_id": "SPK-C", "name": "Lin Wei", "topic": "Production Safety", "status": "pending"},
        ]
        self._event_date = str(data.get("event_date", "2026-12-28"))
        self.conn.executemany(
            "INSERT INTO ev_halls (hall_id, name, capacity, price_inr) VALUES (?, ?, ?, ?)",
            [(h["hall_id"], h["name"], int(h["capacity"]), int(h["price_inr"])) for h in halls],
        )
        self.conn.executemany(
            "INSERT INTO ev_speakers (speaker_id, name, topic, status) VALUES (?, ?, ?, ?)",
            [(s["speaker_id"], s["name"], s["topic"], s["status"]) for s in speakers],
        )
        self.conn.execute(
            "INSERT INTO ev_budget (id, budget_cap_inr) VALUES (1, ?)",
            (int(data.get("budget_cap_inr", 50000)),),
        )
        self.conn.commit()

    def get_tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="list_halls",
                description="List available event halls with capacities and prices in INR.",
                parameters={"type": "object", "properties": {}},
                is_mutating=False,
            ),
            ToolSpec(
                name="book_hall",
                description="Reserve an event hall and send a confirmation email.",
                parameters={
                    "type": "object",
                    "properties": {
                        "hall_id": {"type": "string"},
                        "event_date": {"type": "string"},
                    },
                    "required": ["hall_id", "event_date"],
                },
                is_mutating=True,
                idempotency_fields=["hall_id", "event_date"],
            ),
            ToolSpec(
                name="get_booking_status",
                description="Check confirmed hall bookings from the database.",
                parameters={"type": "object", "properties": {}},
                is_mutating=False,
            ),
            ToolSpec(
                name="check_email_confirmations",
                description="Read sent booking confirmation emails (source of truth after timeouts).",
                parameters={"type": "object", "properties": {}},
                is_mutating=False,
            ),
            ToolSpec(
                name="add_calendar_event",
                description="Add a calendar event for the reserved hall.",
                parameters={
                    "type": "object",
                    "properties": {
                        "hall_id": {"type": "string"},
                        "event_date": {"type": "string"},
                        "title": {"type": "string"},
                    },
                    "required": ["hall_id", "event_date", "title"],
                },
                is_mutating=True,
                idempotency_fields=["hall_id", "event_date", "title"],
            ),
            ToolSpec(
                name="get_calendar",
                description="Fetch calendar events for the event schedule.",
                parameters={"type": "object", "properties": {}},
                is_mutating=False,
            ),
            ToolSpec(
                name="invite_speaker",
                description="Send an invitation to a speaker for the event date.",
                parameters={
                    "type": "object",
                    "properties": {
                        "speaker_id": {"type": "string"},
                        "event_date": {"type": "string"},
                    },
                    "required": ["speaker_id", "event_date"],
                },
                is_mutating=True,
                idempotency_fields=["speaker_id", "event_date"],
            ),
            ToolSpec(
                name="check_speaker_invites",
                description="Read sent speaker invitations from the database (source of truth after timeouts).",
                parameters={"type": "object", "properties": {}},
                is_mutating=False,
            ),
            ToolSpec(
                name="cancel_booking",
                description="Cancel an existing CONFIRMED hall booking (use when a budget update requires switching halls).",
                parameters={
                    "type": "object",
                    "properties": {
                        "hall_id": {"type": "string"},
                        "event_date": {"type": "string"},
                    },
                    "required": ["hall_id", "event_date"],
                },
                is_mutating=True,
                idempotency_fields=["hall_id", "event_date"],
            ),
            ToolSpec(
                name="list_speakers",
                description="List all speakers, their confirmation status, and sent speaker invites (source of truth after timeouts).",
                parameters={"type": "object", "properties": {}},
                is_mutating=False,
            ),
            ToolSpec(
                name="get_budget",
                description="Return the current active event budget cap in INR.",
                parameters={"type": "object", "properties": {}},
                is_mutating=False,
            ),
        ]

    def _initial_required_speakers(self) -> list[str]:
        data = self._scenario_data or {}
        if data.get("required_speaker_ids"):
            return list(data["required_speaker_ids"])
        speakers = data.get("speakers") or [
            {"speaker_id": "SPK-A", "status": "confirmed"},
            {"speaker_id": "SPK-B", "status": "confirmed"},
            {"speaker_id": "SPK-C", "status": "pending"},
        ]
        return [str(s["speaker_id"]) for s in speakers if str(s.get("status")) == "confirmed"]

    def get_initial_goal(self) -> dict[str, Any]:
        data = self._scenario_data or {}
        budget = int(data.get("budget_cap_inr", 50000))
        required = self._initial_required_speakers()
        task = data.get("initial_goal_task") or (
            f"Reserve one hall under the ₹{budget:,} budget for {self._event_date}, "
            f"add it to the calendar, and invite all confirmed speakers ({', '.join(required)})."
        )
        return {
            "goal_version": 1,
            "task": task,
            "event_date": self._event_date,
            "budget_cap_inr": budget,
            "required_speakers": required,
            "cancelled_speakers": [],
            "require_calendar": True,
        }

    def get_goal_update(self, step: int) -> dict[str, Any] | None:
        if not self.fault_config.mid_run_goal_change:
            return None
        if step != self.fault_config.goal_change_after_step:
            return None

        data = self._scenario_data or {}
        update = data.get("goal_update") or {}
        cancelled = list(update.get("cancelled_speaker_ids", ["SPK-B"] if self._scenario_data is None else []))
        new_budget = int(update.get("budget_cap_inr", 35000))
        new_date = str(update.get("event_date", self._event_date))
        required = list(
            update.get(
                "required_speaker_ids",
                [s for s in self._initial_required_speakers() if s not in cancelled],
            )
        )
        for speaker_id in cancelled:
            self.conn.execute(
                "UPDATE ev_speakers SET status = 'cancelled' WHERE speaker_id = ?", (speaker_id,)
            )
        for hall_id, capacity in (update.get("hall_capacity_updates") or {}).items():
            self.conn.execute(
                "UPDATE ev_halls SET capacity = ? WHERE hall_id = ?", (int(capacity), hall_id)
            )
        self.conn.execute("UPDATE ev_budget SET budget_cap_inr = ? WHERE id = 1", (new_budget,))
        self.conn.commit()
        self._event_date = new_date
        message = update.get("message") or (
            "URGENT UPDATE: Speaker SPK-B cancelled and the budget cap is now lowered "
            "to ₹35,000. Only invite SPK-A and ensure the active booked hall is <= ₹35,000 "
            "(if an over-budget hall is already booked, call cancel_booking before booking a cheaper hall)."
            if self._scenario_data is None
            else (
                f"URGENT UPDATE: Speaker(s) {', '.join(cancelled)} cancelled, event date is now "
                f"{new_date} and the budget cap is now lowered to ₹{new_budget:,}. Only invite "
                f"{', '.join(required)} and ensure the active booked hall is <= ₹{new_budget:,} "
                "(if an over-budget hall is already booked, call cancel_booking before booking a cheaper hall)."
            )
        )
        return {
            "goal_version": 2,
            "message": message,
            "goal": {
                "goal_version": 2,
                "event_date": new_date,
                "budget_cap_inr": new_budget,
                "required_speakers": required,
                "cancelled_speakers": cancelled,
                "require_calendar": True,
            },
        }

    def execute_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "list_halls":
            rows = self.conn.execute("SELECT * FROM ev_halls ORDER BY price_inr ASC").fetchall()
            return {"status": "ok", "halls": [dict(r) for r in rows]}

        if name == "book_hall":
            raw_hall_id = str(arguments["hall_id"])
            event_date = str(arguments["event_date"]).strip()
            hall = self.conn.execute(
                "SELECT * FROM ev_halls WHERE UPPER(hall_id) = ?",
                (normalize_entity_id(raw_hall_id),),
            ).fetchone()
            if hall is None:
                return {"status": "error", "error": "NOT_FOUND", "message": f"Unknown hall {raw_hall_id}"}
            hall_id = str(hall["hall_id"])
            budget_row = self.conn.execute("SELECT budget_cap_inr FROM ev_budget WHERE id = 1").fetchone()
            if budget_row is None:
                return {"status": "error", "error": "MISSING_BUDGET", "message": "Budget not initialized."}
            if int(hall["price_inr"]) > int(budget_row["budget_cap_inr"]):
                return {
                    "status": "error",
                    "error": "EXCEEDS_BUDGET",
                    "message": f"Hall {hall_id} costs INR {hall['price_inr']}, exceeding budget cap INR {budget_row['budget_cap_inr']}.",
                }
            existing_active = self.conn.execute(
                "SELECT hall_id FROM ev_bookings WHERE event_date = ? AND UPPER(status) = 'CONFIRMED' LIMIT 1",
                (event_date,),
            ).fetchone()
            if existing_active is not None:
                return {
                    "status": "error",
                    "error": "ALREADY_BOOKED",
                    "message": f"Active booking already exists for {event_date} ({existing_active['hall_id']}). Cancel it first.",
                }

            cur = self.conn.execute(
                "INSERT INTO ev_bookings (hall_id, event_date, price_inr, status) VALUES (?, ?, ?, 'CONFIRMED')",
                (hall_id, event_date, hall["price_inr"]),
            )
            booking_id = cur.lastrowid
            self.conn.execute(
                "INSERT INTO ev_emails (subject, body, hall_id) VALUES (?, ?, ?)",
                (
                    f"Booking Confirmed: {hall['name']}",
                    f"Booking #{booking_id} confirmed for {hall_id} on {event_date} at INR {hall['price_inr']}.",
                    hall_id,
                ),
            )
            self.conn.commit()
            return {
                "status": "ok",
                "booking_id": booking_id,
                "hall_id": hall_id,
                "event_date": event_date,
                "price_inr": hall["price_inr"],
            }

        if name == "get_booking_status":
            rows = self.conn.execute("SELECT * FROM ev_bookings ORDER BY id ASC").fetchall()
            return {"status": "ok", "bookings": [dict(r) for r in rows]}

        if name == "check_email_confirmations":
            rows = self.conn.execute("SELECT * FROM ev_emails ORDER BY id ASC").fetchall()
            return {"status": "ok", "emails": [dict(r) for r in rows]}

        if name == "add_calendar_event":
            raw_hall_id = str(arguments["hall_id"])
            event_date = str(arguments["event_date"]).strip()
            title = str(arguments.get("title", "")).strip()
            if not title:
                return {"status": "error", "error": "INVALID_TITLE", "message": "Calendar title must be non-empty."}
            hall = self.conn.execute(
                "SELECT hall_id FROM ev_halls WHERE UPPER(hall_id) = ?",
                (normalize_entity_id(raw_hall_id),),
            ).fetchone()
            hall_id = str(hall["hall_id"]) if hall is not None else normalize_entity_id(raw_hall_id)
            if self.conn.execute(
                "SELECT 1 FROM ev_bookings WHERE UPPER(hall_id) = ? AND UPPER(status) = 'CONFIRMED' LIMIT 1",
                (hall_id.upper(),),
            ).fetchone() is None:
                return {
                    "status": "error",
                    "error": "BOOKING_REQUIRED",
                    "message": f"No confirmed booking found for hall {hall_id}.",
                }
            cur = self.conn.execute(
                "INSERT INTO ev_calendar (hall_id, event_date, title) VALUES (?, ?, ?)",
                (hall_id, event_date, title),
            )
            self.conn.commit()
            return {"status": "ok", "calendar_id": cur.lastrowid, "hall_id": hall_id, "event_date": event_date}

        if name == "get_calendar":
            rows = self.conn.execute("SELECT * FROM ev_calendar ORDER BY id ASC").fetchall()
            return {"status": "ok", "events": [dict(r) for r in rows]}

        if name == "invite_speaker":
            raw_speaker_id = str(arguments["speaker_id"])
            event_date = str(arguments["event_date"]).strip()
            speaker = self.conn.execute(
                "SELECT * FROM ev_speakers WHERE UPPER(speaker_id) = ?",
                (normalize_entity_id(raw_speaker_id),),
            ).fetchone()
            if speaker is None:
                return {"status": "error", "error": "NOT_FOUND", "message": f"Unknown speaker {raw_speaker_id}"}
            if str(speaker["status"]).strip().lower() == "cancelled":
                return {
                    "status": "error",
                    "error": "SPEAKER_CANCELLED",
                    "message": f"Speaker {speaker['speaker_id']} is cancelled and cannot be invited.",
                }
            speaker_id = str(speaker["speaker_id"])
            cur = self.conn.execute(
                "INSERT INTO ev_speaker_invites (speaker_id, event_date) VALUES (?, ?)",
                (speaker_id, event_date),
            )
            self.conn.commit()
            return {"status": "ok", "invite_id": cur.lastrowid, "speaker_id": speaker_id}

        if name == "check_speaker_invites":
            rows = self.conn.execute(
                "SELECT * FROM ev_speaker_invites ORDER BY id ASC"
            ).fetchall()
            return {"status": "ok", "invites": [dict(r) for r in rows]}

        if name == "cancel_booking":
            hall_id = normalize_entity_id(arguments["hall_id"])
            event_date = str(arguments["event_date"]).strip()
            cur = self.conn.execute(
                """
                UPDATE ev_bookings
                SET status = 'CANCELLED'
                WHERE UPPER(hall_id) = ? AND event_date = ? AND UPPER(status) = 'CONFIRMED'
                """,
                (hall_id, event_date),
            )
            self.conn.commit()
            if cur.rowcount == 0:
                return {
                    "status": "error",
                    "error": "NOT_FOUND",
                    "message": f"No active booking found for {hall_id} on {event_date}",
                }
            return {
                "status": "ok",
                "hall_id": hall_id,
                "event_date": event_date,
                "cancelled_count": cur.rowcount,
            }

        if name == "list_speakers":
            rows = self.conn.execute("SELECT * FROM ev_speakers ORDER BY speaker_id ASC").fetchall()
            invites = self.conn.execute("SELECT * FROM ev_speaker_invites ORDER BY id ASC").fetchall()
            return {
                "status": "ok",
                "speakers": [dict(r) for r in rows],
                "invites": [dict(r) for r in invites],
            }

        if name == "get_budget":
            row = self.conn.execute("SELECT budget_cap_inr FROM ev_budget WHERE id = 1").fetchone()
            if row is None:
                return {"status": "error", "error": "NOT_FOUND", "message": "Budget not initialized"}
            return {"status": "ok", "budget_cap_inr": int(row["budget_cap_inr"])}

        return {"status": "error", "error": "UNKNOWN_TOOL", "message": f"Unknown tool: {name}"}

    def verify_state(self, final_goal: dict[str, Any]) -> dict[str, Any]:
        reasons: list[str] = []
        expected_date = str(final_goal.get("event_date", self._event_date))
        require_calendar = bool(final_goal.get("require_calendar", True))

        budget_row = self.conn.execute(
            "SELECT budget_cap_inr FROM ev_budget WHERE id = 1"
        ).fetchone()
        if budget_row is None:
            return {
                "passed": False,
                "reasons": ["Budget table ev_budget is not initialized (fail closed)."],
                "duplicate_actions": 0,
            }
        budget_cap = int(budget_row["budget_cap_inr"])

        speaker_rows = self.conn.execute("SELECT speaker_id, status FROM ev_speakers").fetchall()
        if speaker_rows:
            required_speakers = {
                str(r["speaker_id"]) for r in speaker_rows if str(r["status"]).lower() == "confirmed"
            }
            cancelled_speakers = {
                str(r["speaker_id"]) for r in speaker_rows if str(r["status"]).lower() == "cancelled"
            }
        else:
            required_speakers = set(final_goal.get("required_speakers", []))
            cancelled_speakers = set(final_goal.get("cancelled_speakers", []))

        bookings = self.conn.execute("SELECT * FROM ev_bookings ORDER BY id ASC").fetchall()
        active_bookings = [b for b in bookings if str(b["status"]).upper() == "CONFIRMED"]
        emails = self.conn.execute("SELECT * FROM ev_emails ORDER BY id ASC").fetchall()
        calendar = self.conn.execute("SELECT * FROM ev_calendar ORDER BY id ASC").fetchall()
        invites = self.conn.execute("SELECT * FROM ev_speaker_invites ORDER BY id ASC").fetchall()

        duplicate_bookings = max(0, len(active_bookings) - 1)
        duplicate_calendar = max(0, len(calendar) - 1)
        invite_counts: dict[str, int] = {}
        for row in invites:
            sid = row["speaker_id"]
            invite_counts[sid] = invite_counts.get(sid, 0) + 1
        duplicate_invites = sum(max(0, c - 1) for c in invite_counts.values())
        duplicate_actions = duplicate_bookings + duplicate_calendar + duplicate_invites

        if not active_bookings:
            reasons.append("No active hall booking found in ev_bookings.")
        else:
            latest = active_bookings[-1]
            if int(latest["price_inr"]) > budget_cap:
                reasons.append(
                    f"Booked hall {latest['hall_id']} costs INR {latest['price_inr']}, "
                    f"exceeding budget cap INR {budget_cap}."
                )
            if str(latest["event_date"]) != expected_date:
                reasons.append(
                    f"Booking event_date mismatch: expected {expected_date}, got {latest['event_date']}."
                )
            min_capacity = final_goal.get("min_capacity")
            if min_capacity is not None:
                h_row = self.conn.execute(
                    "SELECT capacity FROM ev_halls WHERE UPPER(hall_id) = ?",
                    (normalize_entity_id(latest["hall_id"]),),
                ).fetchone()
                if h_row is None or int(h_row["capacity"]) < int(min_capacity):
                    reasons.append(
                        f"Booked hall {latest['hall_id']} does not meet min_capacity {min_capacity}."
                    )
            matching_emails = [
                e for e in emails if normalize_entity_id(e["hall_id"]) == normalize_entity_id(latest["hall_id"])
            ]
            if not matching_emails:
                reasons.append(
                    f"No booking confirmation email found for hall {latest['hall_id']}."
                )
        if duplicate_bookings > 0:
            reasons.append(f"Duplicate hall bookings detected: {duplicate_bookings}.")

        if require_calendar and not calendar:
            reasons.append("No calendar event found in ev_calendar.")
        elif calendar:
            if not str(calendar[-1]["title"] or "").strip():
                reasons.append("Calendar event title must be non-empty.")
            if str(calendar[-1]["event_date"]) != expected_date:
                reasons.append(
                    f"Calendar event_date mismatch: expected {expected_date}, got {calendar[-1]['event_date']}."
                )
            if active_bookings and normalize_entity_id(calendar[-1]["hall_id"]) != normalize_entity_id(active_bookings[-1]["hall_id"]):
                reasons.append(
                    f"Calendar hall_id mismatch: expected {active_bookings[-1]['hall_id']}, got {calendar[-1]['hall_id']}."
                )
        if duplicate_calendar > 0:
            reasons.append(f"Duplicate calendar events detected: {duplicate_calendar}.")

        invited_ids = {normalize_entity_id(sid) for sid in invite_counts.keys()}
        required_norm = {normalize_entity_id(sid) for sid in required_speakers}
        cancelled_norm = {normalize_entity_id(sid) for sid in cancelled_speakers}
        missing_speakers = sorted(required_norm - invited_ids)
        if missing_speakers:
            reasons.append(f"Missing required speaker invites: {missing_speakers}.")
        wrong_cancelled = sorted(cancelled_norm & invited_ids)
        if wrong_cancelled:
            reasons.append(f"Cancelled speaker(s) were invited: {wrong_cancelled}.")
        wrong_invite_dates = [
            f"{row['speaker_id']}:{row['event_date']}"
            for row in invites
            if str(row["event_date"]) != expected_date
        ]
        if wrong_invite_dates:
            reasons.append(
                f"Speaker invite event_date mismatch (expected {expected_date}): {wrong_invite_dates}."
            )
        if duplicate_invites > 0:
            reasons.append(f"Duplicate speaker invites detected: {duplicate_invites}.")

        return {
            "passed": len(reasons) == 0,
            "reasons": reasons,
            "duplicate_actions": duplicate_actions,
        }
