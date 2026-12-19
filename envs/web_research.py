"""Real-world web research task environment backed by Olostep + SQLite."""

from __future__ import annotations

import ipaddress
import json
import math
import socket
import sqlite3
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlunparse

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

CREATE TABLE IF NOT EXISTS wr_constraints (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    min_shortlist INTEGER NOT NULL,
    max_price_inr INTEGER NOT NULL,
    required_features_json TEXT NOT NULL
);
"""


_MAX_SEARCH_LIMIT = 20
_MAX_SCRAPE_MAX_AGE = 86400
_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")
_NAT64_NETWORK = ipaddress.ip_network("64:ff9b::/96")
_BLOCKED_HOSTS = frozenset({"localhost", "metadata.google.internal", "metadata.goog"})


def _canonicalize_url(raw_url: str) -> str:
    """Strip whitespace, lowercase scheme/host, strip trailing slash and fragment."""
    parsed = urlparse(str(raw_url or "").strip())
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = parsed.path.rstrip("/")
    return urlunparse((scheme, netloc, path, parsed.params, parsed.query, ""))


def _markdown_matches_price_and_features(
    markdown: str, price_inr: int, features: list[str]
) -> bool:
    """Verify claimed price (allowing commas like 17,999) and features appear in markdown."""
    if not markdown:
        return False
    low = markdown.lower()
    plain_price = str(price_inr)
    comma_price = f"{price_inr:,}"
    if plain_price not in low and comma_price not in low:
        return False
    for feat in features:
        f = str(feat).strip().lower()
        if not f:
            continue
        if f in {"wifi", "wi-fi"}:
            if "wifi" not in low and "wi-fi" not in low:
                return False
        elif f not in low:
            return False
    return True


def _is_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True only when ``ip`` is globally routable unicast (no multicast/CGNAT/NAT64)."""
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        elif ip in _NAT64_NETWORK:
            return False
    if isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT_NETWORK:
        return False
    if (
        ip.is_multicast
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_unspecified
    ):
        return False
    return bool(ip.is_global)


def _parse_ip_literal(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """Parse standard IPv4/IPv6 plus alternate IPv4 encodings (hex, octal, decimal, shorthand)."""
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        pass
    try:
        packed = socket.inet_aton(host)
        return ipaddress.IPv4Address(packed)
    except OSError:
        return None


def _validate_public_url(url: str) -> str | None:
    """Return an error message if ``url`` is not a safe public HTTP(S) URL."""
    raw = url.strip()
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F or ch in (" ", "\\") for ch in raw):
        return "URL contains disallowed whitespace, control characters, or backslashes."
    parsed = urlparse(raw)
    if parsed.scheme.lower() not in {"http", "https"}:
        return f"Unsupported URL scheme '{parsed.scheme}'; only http/https are allowed."
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        return "URL must include a valid hostname."
    if host in _BLOCKED_HOSTS or host.endswith(".localhost"):
        return f"Blocked non-public URL host '{host}'."

    ip = _parse_ip_literal(host)
    if ip is not None:
        if not _is_public_ip(ip):
            return f"Blocked non-public IP address '{ip}'."
        return None

    try:
        addr_infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return None
    for info in addr_infos:
        resolved_str = info[4][0].split("%", 1)[0]
        resolved_ip = _parse_ip_literal(resolved_str)
        if resolved_ip is not None and not _is_public_ip(resolved_ip):
            return f"Blocked URL host '{host}' resolving to non-public IP '{resolved_ip}'."
    return None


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
        self.conn.execute("DELETE FROM wr_constraints")
        self.conn.execute(
            """
            INSERT INTO wr_constraints (id, min_shortlist, max_price_inr, required_features_json)
            VALUES (1, 1, 40000, ?)
            """,
            (json.dumps(["projector"]),),
        )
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
        self.conn.execute(
            """
            INSERT INTO wr_constraints (id, min_shortlist, max_price_inr, required_features_json)
            VALUES (1, 1, 25000, ?)
            ON CONFLICT(id) DO UPDATE SET
                min_shortlist = excluded.min_shortlist,
                max_price_inr = excluded.max_price_inr,
                required_features_json = excluded.required_features_json
            """,
            (json.dumps(["projector", "wifi"]),),
        )
        self.conn.commit()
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
        try:
            safe_credits = float(credits)
        except (TypeError, ValueError):
            safe_credits = 0.0
        if not math.isfinite(safe_credits) or safe_credits < 0.0:
            safe_credits = 0.0
        self.conn.execute(
            """
            INSERT INTO wr_credit_log (tool_name, query_or_url, credits_consumed, cached)
            VALUES (?, ?, ?, ?)
            """,
            (tool_name, query_or_url, safe_credits, int(cached)),
        )
        self.conn.commit()

    def get_credits_consumed(self) -> float:
        """Return total Olostep credits consumed across searches and scrapes in this trial."""
        row = self.conn.execute(
            "SELECT COALESCE(SUM(credits_consumed), 0.0) AS total FROM wr_credit_log"
        ).fetchone()
        return float(row["total"])

    def _lookup_cached_markdown(self, url: str) -> str | None:
        """Fetch raw cached markdown for canonical ``url`` from Olostep cache or memory."""
        canon = _canonicalize_url(url)
        client = self.olostep_client
        cache_conn = getattr(client, "_conn", None) if client is not None else None
        if cache_conn is not None:
            try:
                rows = cache_conn.execute(
                    "SELECT request_json, response_json FROM olostep_cache WHERE operation = 'web_scrape'"
                ).fetchall()
                for row in rows:
                    try:
                        req = json.loads(row["request_json"])
                        if _canonicalize_url(str(req.get("url", ""))) == canon:
                            resp = json.loads(row["response_json"])
                            return str(resp.get("markdown", ""))
                    except (TypeError, ValueError, KeyError):
                        continue
            except sqlite3.Error:
                pass
        return None

    def execute_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "web_search":
            if self.olostep_client is None:
                return {"status": "error", "error": "NO_OLOSTEP_CLIENT", "message": "OlostepClient not configured"}
            query = str(arguments["query"])
            limit = max(1, min(int(arguments.get("limit", 5)), _MAX_SEARCH_LIMIT))
            result = self.olostep_client.web_search(query=query, limit=limit)
            if isinstance(result, dict) and (
                result.get("status") == "error" or bool(result.get("error"))
            ):
                return result
            self._record_credits(
                "web_search", query, result.get("credits_consumed", 0.0), bool(result.get("cached", False))
            )
            return {"status": "ok", **result}

        if name == "web_scrape":
            if self.olostep_client is None:
                return {"status": "error", "error": "NO_OLOSTEP_CLIENT", "message": "OlostepClient not configured"}
            url = _canonicalize_url(str(arguments["url"]))
            url_err = _validate_public_url(url)
            if url_err is not None:
                return {"status": "error", "error": "INVALID_URL", "message": url_err}
            max_age = max(0, min(int(arguments.get("max_age", 0)), _MAX_SCRAPE_MAX_AGE))
            result = self.olostep_client.web_scrape(url=url, max_age=max_age)
            if isinstance(result, dict) and (
                result.get("status") == "error" or bool(result.get("error"))
            ):
                return result
            self._record_credits(
                "web_scrape", url, result.get("credits_consumed", 0.0), bool(result.get("cached", False))
            )
            return {"status": "ok", **result}

        if name == "save_shortlist_item":
            item_name = str(arguments.get("name", "")).strip()
            if not item_name:
                return {"status": "error", "error": "INVALID_NAME", "message": "Shortlist item name must be non-empty."}
            url = _canonicalize_url(str(arguments["url"]))
            url_err = _validate_public_url(url)
            if url_err is not None:
                return {"status": "error", "error": "INVALID_URL", "message": url_err}
            raw_price = arguments.get("price_inr")
            if isinstance(raw_price, bool) or raw_price is None:
                return {"status": "error", "error": "INVALID_PRICE", "message": "price_inr must be a positive number"}
            try:
                price_float = float(raw_price)
            except (TypeError, ValueError):
                return {"status": "error", "error": "INVALID_PRICE", "message": "price_inr must be a positive number"}
            if not math.isfinite(price_float) or price_float <= 0 or not price_float.is_integer():
                return {"status": "error", "error": "INVALID_PRICE", "message": "price_inr must be a positive integer"}
            price_inr = int(price_float)
            raw_features = arguments.get("features", [])
            if not isinstance(raw_features, (list, tuple)):
                return {"status": "error", "error": "INVALID_FEATURES", "message": "features must be a list of strings"}
            features = [str(f).strip().lower() for f in raw_features]
            scraped = self.conn.execute(
                "SELECT 1 FROM wr_credit_log WHERE tool_name = 'web_scrape' AND query_or_url = ? LIMIT 1",
                (url,),
            ).fetchone()
            verified = 0
            if scraped is not None:
                cached_md = self._lookup_cached_markdown(url)
                if cached_md is not None and _markdown_matches_price_and_features(
                    cached_md, price_inr, features
                ):
                    verified = 1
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
        constraint_row = self.conn.execute(
            "SELECT min_shortlist, max_price_inr, required_features_json FROM wr_constraints WHERE id = 1"
        ).fetchone()
        if constraint_row is not None:
            min_shortlist = int(constraint_row["min_shortlist"])
            max_price = int(constraint_row["max_price_inr"])
            required_features = {
                str(f).strip().lower()
                for f in json.loads(constraint_row["required_features_json"])
            }
        else:
            min_shortlist = int(final_goal.get("min_shortlist", 1))
            max_price = int(final_goal.get("max_price_inr", 40000))
            required_features = {
                str(f).strip().lower() for f in final_goal.get("required_features", [])
            }

        rows = self.conn.execute("SELECT * FROM wr_shortlist ORDER BY id ASC").fetchall()
        url_counts: dict[str, int] = {}
        qualifying = 0
        for row in rows:
            url = _canonicalize_url(str(row["url"]))
            url_counts[url] = url_counts.get(url, 0) + 1
            features = {str(f).lower() for f in json.loads(row["features_json"])}
            cached_md = self._lookup_cached_markdown(url)
            evidence_ok = (
                cached_md is not None
                and _markdown_matches_price_and_features(
                    cached_md, int(row["price_inr"]), sorted(required_features)
                )
            )
            if (
                int(row["verified"]) == 1
                and bool(str(row["name"] or "").strip())
                and 0 < int(row["price_inr"]) <= max_price
                and required_features.issubset(features)
                and evidence_ok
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
