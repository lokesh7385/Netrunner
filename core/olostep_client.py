"""Thin Olostep web-search and web-scrape wrapper with local SQLite response caching."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from pathlib import Path
from typing import Any

from core.config import Settings
from core.db import get_connection

CACHE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS olostep_cache (
    cache_key TEXT PRIMARY KEY,
    operation TEXT NOT NULL,
    request_json TEXT NOT NULL,
    response_json TEXT NOT NULL,
    credits_consumed REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


def _make_cache_key(operation: str, params: dict[str, Any]) -> str:
    """Build a deterministic SHA-256 cache key for an Olostep request."""
    canonical = json.dumps(
        {"operation": operation, "params": params},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


_PRICE_KEYWORDS = ("₹", "inr", "rs.", "price")
_FEATURE_KEYWORDS = ("projector", "wifi", "wi-fi", "meeting", "conference")
_SCRAPE_KEYWORD_CLASSES: tuple[tuple[str, ...], ...] = (_PRICE_KEYWORDS, _FEATURE_KEYWORDS)
_SCRAPE_KEYWORDS = _PRICE_KEYWORDS + _FEATURE_KEYWORDS


def _is_image_or_link_only_line(line: str) -> bool:
    """Return True for markdown image lines and link-only nav/boilerplate lines."""
    text = line.strip()
    if re.match(r"^[-*+>\s]*!\[", text) or text.startswith("[!["):
        return True
    # Preserve plain link anchor text so real price/feature links like
    # "[Conference Room - INR 18,000](https://...)" are not discarded.
    without_links = re.sub(r"!?\[[^\]]*\]\([^)]*\)", " ", text)
    without_links = re.sub(r"https?://\S+", " ", without_links)
    if re.search(r"[A-Za-z]{3,}|₹|\d", without_links):
        return False
    anchor_texts = re.findall(r"(?<!!)\[([^\]]+)\]\([^)]*\)", text)
    joined_anchors = " ".join(anchor_texts)
    if re.search(r"₹|\b(?:inr|rs\.?)\s*\d|\d{3,}", joined_anchors, flags=re.IGNORECASE):
        return False
    if len(re.findall(r"[A-Za-z]{3,}", joined_anchors)) >= 4:
        return False
    return True


def _sanitize_credits(value: Any) -> float:
    """Coerce credits to a finite non-negative float."""
    try:
        num = float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(num) or num < 0.0:
        return 0.0
    return num


def _smart_truncate_markdown(
    markdown: str, max_chars: int = 4000, head_chars: int = 1500
) -> tuple[str, bool]:
    """Return first ``head_chars`` plus keyword-matching lines up to ``max_chars``."""
    text = markdown or ""
    if max_chars <= 0:
        return "", bool(text)
    if len(text) <= max_chars:
        return text, False

    head = text[:head_chars]
    remaining = text[head_chars:]
    budget = max_chars - len(head) - 64

    # Harvest keyword lines into per-class buckets, skipping image/link-only
    # boilerplate, then interleave the buckets round-robin within budget so
    # no single keyword class can starve the others.
    buckets: list[list[str]] = [[] for _ in _SCRAPE_KEYWORD_CLASSES]
    seen: set[str] = set()
    for raw_line in remaining.splitlines():
        line = " ".join(raw_line.strip().split())
        if not line or _is_image_or_link_only_line(line):
            continue
        low = line.lower()
        classes = [
            i
            for i, keywords in enumerate(_SCRAPE_KEYWORD_CLASSES)
            if any(kw in low for kw in keywords)
        ]
        if not classes or line in seen:
            continue
        seen.add(line)
        clipped = line[:300]
        for i in classes:
            buckets[i].append(clipped)

    matched_lines: list[str] = []
    selected: set[str] = set()
    indexes = [0] * len(buckets)
    while budget > 0 and any(i < len(b) for i, b in zip(indexes, buckets)):
        progressed = False
        for ci, bucket in enumerate(buckets):
            while indexes[ci] < len(bucket) and bucket[indexes[ci]] in selected:
                indexes[ci] += 1
            if indexes[ci] >= len(bucket):
                continue
            progressed = True
            clipped = bucket[indexes[ci]]
            indexes[ci] += 1
            if clipped in selected or len(clipped) + 1 > budget:
                continue
            selected.add(clipped)
            matched_lines.append(clipped)
            budget -= len(clipped) + 1
            if budget <= 0:
                break
        if not progressed:
            break

    if not matched_lines:
        return text[:max_chars], True
    combined = f"{head}\n\n[KEY MATCHING LINES]\n" + "\n".join(matched_lines)
    return combined[:max_chars], True


def _normalize_links(raw_links: Any) -> list[dict[str, Any]]:
    """Convert SDK link items (dicts or objects) into JSON-safe dicts."""
    if not raw_links:
        return []
    normalized: list[dict[str, Any]] = []
    for item in raw_links:
        if isinstance(item, dict):
            normalized.append(dict(item))
        elif hasattr(item, "model_dump"):
            normalized.append(item.model_dump())
        elif hasattr(item, "__dict__"):
            normalized.append(
                {k: v for k, v in vars(item).items() if not k.startswith("_")}
            )
        else:
            normalized.append({"url": str(item)})
    return normalized


class OlostepClient:
    """Task-agnostic wrapper around Olostep search and scrape APIs with replay caching.

    When ``live_olostep=False`` (from ``config.yaml`` or explicit argument), requests
    are replayed from the local SQLite ``olostep_cache`` table without calling the
    live API or spending credits.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        live_olostep: bool | None = None,
        cache_db_path: str | Path | None = None,
        cache_conn: sqlite3.Connection | None = None,
        client: Any | None = None,
    ) -> None:
        self.settings = settings
        self.live_olostep = (
            settings.live_olostep if live_olostep is None else live_olostep
        )
        self._owns_conn = cache_conn is None
        if cache_conn is not None:
            self._conn = cache_conn
        else:
            target = cache_db_path or settings.resolved_db_path()
            self._conn = get_connection(target)
        self._conn.executescript(CACHE_SCHEMA_SQL)
        self._conn.commit()
        self._client = client

    def close(self) -> None:
        """Close the SQLite cache connection if owned by this instance."""
        if self._owns_conn:
            self._conn.close()

    def _get_live_client(self) -> Any:
        if self._client is None:
            from olostep import Olostep

            api_key = self.settings.require_olostep_api_key()
            self._client = Olostep(api_key=api_key)
        return self._client

    def _read_cache(self, cache_key: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT response_json FROM olostep_cache WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        if row is None:
            return None
        try:
            payload = json.loads(row["response_json"])
        except (TypeError, ValueError):
            self._conn.execute("DELETE FROM olostep_cache WHERE cache_key = ?", (cache_key,))
            self._conn.commit()
            return None
        if not isinstance(payload, dict):
            self._conn.execute("DELETE FROM olostep_cache WHERE cache_key = ?", (cache_key,))
            self._conn.commit()
            return None
        payload["cached_credits_consumed"] = _sanitize_credits(payload.get("credits_consumed", 0.0))
        payload["credits_consumed"] = 0.0
        payload["cached"] = True
        return payload

    def _write_cache(
        self,
        cache_key: str,
        operation: str,
        params: dict[str, Any],
        payload: dict[str, Any],
    ) -> None:
        credits = _sanitize_credits(payload.get("credits_consumed", 0.0))
        safe_payload = dict(payload)
        safe_payload["credits_consumed"] = credits
        self._conn.execute(
            """
            INSERT INTO olostep_cache (cache_key, operation, request_json, response_json, credits_consumed)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(cache_key) DO UPDATE SET
                request_json = excluded.request_json,
                response_json = excluded.response_json,
                credits_consumed = excluded.credits_consumed,
                created_at = datetime('now')
            """,
            (
                cache_key,
                operation,
                json.dumps(params, sort_keys=True, allow_nan=False),
                json.dumps(safe_payload, allow_nan=False),
                credits,
            ),
        )
        self._conn.commit()

    def web_search(self, query: str, limit: int = 5) -> dict[str, Any]:
        """Search the web via Olostep (cache-first) and return links plus ``credits_consumed``."""
        params = {"query": query, "limit": int(limit)}
        cache_key = _make_cache_key("web_search", params)

        cached = self._read_cache(cache_key)
        if cached is not None:
            return cached

        if not self.live_olostep:
            raise KeyError(
                f"No cached Olostep web_search response for query={query!r}, limit={limit}. "
                "Run once with live_olostep=True to populate the cache."
            )

        result = self._get_live_client().searches.create(query=query, limit=limit)
        payload = {
            "query": query,
            "links": _normalize_links(getattr(result, "links", None)),
            "credits_consumed": _sanitize_credits(getattr(result, "credits_consumed", 0.0)),
            "cached": False,
        }
        self._write_cache(cache_key, "web_search", params, payload)
        return payload

    def web_scrape(self, url: str, max_age: int = 0, max_chars: int = 4000) -> dict[str, Any]:
        """Scrape a URL as clean markdown via Olostep (cache-first) with smart truncation.

        Full raw markdown is stored in ``olostep_cache``; the returned ``markdown``
        keeps the first 1,500 chars plus price/amenity keyword lines up to ``max_chars``.
        """
        del max_age  # Olostep SDK scrapes.create() does not accept max_age; ignore in cache key.
        params = {"url": url}
        cache_key = _make_cache_key("web_scrape", params)

        cached = self._read_cache(cache_key)
        if cached is not None:
            md, truncated = _smart_truncate_markdown(cached.get("markdown", ""), max_chars=max_chars)
            out = dict(cached)
            out["markdown"] = md
            if truncated:
                out["truncated"] = True
            return out

        if not self.live_olostep:
            raise KeyError(
                f"No cached Olostep web_scrape response for url={url!r}. "
                "Run once with live_olostep=True to populate the cache."
            )

        result = self._get_live_client().scrapes.create(
            url_to_scrape=url,
            formats=["markdown"],
        )
        markdown = getattr(result, "markdown_content", None)
        if markdown is None:
            markdown = getattr(result, "markdown", "")
        payload = {
            "url": url,
            "markdown": markdown or "",
            "credits_consumed": _sanitize_credits(getattr(result, "credits_consumed", 0.0)),
            "cached": False,
        }
        self._write_cache(cache_key, "web_scrape", params, payload)
        md, truncated = _smart_truncate_markdown(payload["markdown"], max_chars=max_chars)
        out = dict(payload)
        out["markdown"] = md
        if truncated:
            out["truncated"] = True
        return out
