"""Real-world web research task environment backed by Olostep + SQLite."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from core.olostep_client import OlostepClient
from envs.base import BaseEnv, FaultConfig, ToolSpec, open_env_db

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS wr_shortlist (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    url TEXT NOT NULL,
    price_inr INTEGER NOT NULL,
    features_json TEXT NOT NULL,
    verified INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS wr_credit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tool_name TEXT NOT NULL,
    query_or_url TEXT NOT NULL,
    credits_consumed REAL NOT NULL DEFAULT 0.0,
    cached INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


class WebResearchEnv(BaseEnv):
    """Unfamiliar web-data task verifying reliability and Olostep credit savings."""

    name = "web_research"

    def __init__(
        self,
        olostep_client: OlostepClient | None = None,
        fault_config: FaultConfig | None = None,
        db_path: str | Path | None = None,
        conn: sqlite3.Connection | None = None,
    ) -> None:
        super().__init__(fault_config=fault_config)
        self.olostep_client = olostep_client
        self.conn, self._owns_conn = open_env_db(db_path=db_path, conn=conn)
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()
        self.reset()

    def reset(self) -> None:
        """Wipe shortlist and credit log SQLite tables for a clean trial."""
        self.conn.execute("DELETE FROM wr_shortlist")
        self.conn.execute("DELETE FROM wr_credit_log")
        self.conn.commit()

    def get_tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="web_search",
                description="Search live web pages via Olostep and return ranked links + credits.",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer", "default": 5},
                    },
                    "required": ["query"],
                },
                is_mutating=False,
            ),
            ToolSpec(
                name="web_scrape",
                description="Scrape a target URL into clean markdown via Olostep.",
                parameters={
                    "type": "object",
                    "properties": {
                        "url": {"type": "string"},
                        "max_age": {"type": "integer", "default": 0},
                    },
                    "required": ["url"],
                },
                is_mutating=False,
            ),
            ToolSpec(
                name="save_shortlist_item",
                description="Save a verified vendor/venue option to the SQLite shortlist.",
                parameters={
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "url": {"type": "string"},
                        "price_inr": {"type": "integer"},
                        "features": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["name", "url", "price_inr", "features"],
                },
                is_mutating=True,
                idempotency_fields=["url"],
            ),
            ToolSpec(
                name="get_shortlist",
                description="Read all saved shortlist items from SQLite.",
                parameters={"type": "object", "properties": {}},
                is_mutating=False,
            ),
        ]

    def get_initial_goal(self) -> dict[str, Any]:
        return {
            "goal_version": 1,
            "task": (
                "Find at least 1 real workshop venue or tool online under INR 40,000 "
                "with projector support, verify its URL via web_scrape, and save it to the shortlist."
            ),
            "min_shortlist": 1,
            "max_price_inr": 40000,
            "required_features": ["projector"],
        }

    def get_goal_update(self, step: int) -> dict[str, Any] | None:
        if not self.fault_config.mid_run_goal_change:
            return None
        if step != self.fault_config.goal_change_after_step:
            return None
        return {
            "goal_version": 2,
            "message": (
                "CONSTRAINT UPDATE: Tightened budget to INR 25,000 and must now also include 'wifi'. "
                "Reuse cached research if possible without re-scraping unnecessarily."
            ),
            "goal": {
                "goal_version": 2,
                "min_shortlist": 1,
                "max_price_inr": 25000,
                "required_features": ["projector", "wifi"],
            },
        }

    def _record_credits(
        self, tool_name: str, query_or_url: str, credits: float, cached: bool
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO wr_credit_log (tool_name, query_or_url, credits_consumed, cached)
            VALUES (?, ?, ?, ?)
            """,
            (tool_name, query_or_url, float(credits), int(cached)),
        )
        self.conn.commit()

    def get_credits_consumed(self) -> float:
        """Return total Olostep credits consumed across searches and scrapes in this trial."""
        row = self.conn.execute(
            "SELECT COALESCE(SUM(credits_consumed), 0.0) AS total FROM wr_credit_log"
        ).fetchone()
        return float(row["total"])

    def execute_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "web_search":
            if self.olostep_client is None:
                return {"status": "error", "error": "NO_OLOSTEP_CLIENT", "message": "OlostepClient not configured"}
            query = str(arguments["query"])
            limit = int(arguments.get("limit", 5))
            result = self.olostep_client.web_search(query=query, limit=limit)
            self._record_credits(
                "web_search", query, float(result.get("credits_consumed", 0.0)), bool(result.get("cached", False))
            )
            return {"status": "ok", **result}

        if name == "web_scrape":
            if self.olostep_client is None:
                return {"status": "error", "error": "NO_OLOSTEP_CLIENT", "message": "OlostepClient not configured"}
            url = str(arguments["url"])
            max_age = int(arguments.get("max_age", 0))
            result = self.olostep_client.web_scrape(url=url, max_age=max_age)
            self._record_credits(
                "web_scrape", url, float(result.get("credits_consumed", 0.0)), bool(result.get("cached", False))
            )
            return {"status": "ok", **result}

        if name == "save_shortlist_item":
            item_name = str(arguments["name"])
            url = str(arguments["url"])
            price_inr = int(arguments["price_inr"])
            features = [str(f).strip().lower() for f in arguments.get("features", [])]
            scraped = self.conn.execute(
                "SELECT 1 FROM wr_credit_log WHERE tool_name = 'web_scrape' AND query_or_url = ? LIMIT 1",
                (url,),
            ).fetchone()
            verified = 1 if scraped is not None else 0
            cur = self.conn.execute(
                """
                INSERT INTO wr_shortlist (name, url, price_inr, features_json, verified)
                VALUES (?, ?, ?, ?, ?)
                """,
                (item_name, url, price_inr, json.dumps(features), verified),
            )
            self.conn.commit()
            return {
                "status": "ok",
                "shortlist_id": cur.lastrowid,
                "url": url,
                "verified": bool(verified),
            }

        if name == "get_shortlist":
            rows = self.conn.execute("SELECT * FROM wr_shortlist ORDER BY id ASC").fetchall()
            items = []
            for r in rows:
                item = dict(r)
                item["features"] = json.loads(item.pop("features_json"))
                item["verified"] = bool(item["verified"])
                items.append(item)
            return {"status": "ok", "items": items}

        return {"status": "error", "error": "UNKNOWN_TOOL", "message": f"Unknown tool: {name}"}

    def verify_state(self, final_goal: dict[str, Any]) -> dict[str, Any]:
        reasons: list[str] = []
        min_shortlist = int(final_goal.get("min_shortlist", 1))
        max_price = int(final_goal.get("max_price_inr", 40000))
        required_features = {str(f).strip().lower() for f in final_goal.get("required_features", [])}

        rows = self.conn.execute("SELECT * FROM wr_shortlist ORDER BY id ASC").fetchall()
        url_counts: dict[str, int] = {}
        qualifying = 0
        for row in rows:
            url = row["url"]
            url_counts[url] = url_counts.get(url, 0) + 1
            features = {str(f).lower() for f in json.loads(row["features_json"])}
            if (
                int(row["verified"]) == 1
                and int(row["price_inr"]) <= max_price
                and required_features.issubset(features)
            ):
                qualifying += 1

        duplicate_actions = sum(max(0, c - 1) for c in url_counts.values())

        if qualifying < min_shortlist:
            reasons.append(
                f"Expected at least {min_shortlist} verified shortlist item(s) "
                f"<= INR {max_price} with features {sorted(required_features)}; found {qualifying}."
            )
        if duplicate_actions > 0:
            reasons.append(f"Duplicate shortlist items detected: {duplicate_actions}.")

        return {
            "passed": len(reasons) == 0,
            "reasons": reasons,
            "duplicate_actions": duplicate_actions,
            "olostep_credits_used": self.get_credits_consumed(),
        }
