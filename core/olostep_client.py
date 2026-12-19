"""Thin Olostep web-search and web-scrape wrapper with local SQLite response caching."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import re
import secrets
import socket
import sqlite3
import unicodedata
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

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


_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")
_NAT64_NETWORK = ipaddress.ip_network("64:ff9b::/96")
_BLOCKED_HOSTS = frozenset({"localhost", "metadata.google.internal", "metadata.goog"})


def _strip_cf_chars(text: str) -> str:
    """Remove Unicode format/bidi/zero-width characters (category Cf)."""
    return "".join(ch for ch in text if unicodedata.category(ch) != "Cf")


def _wrap_untrusted_web_data(text: str) -> str:
    """Wrap scraped external content in per-call untrusted-data boundary markers."""
    cleaned = _strip_cf_chars(text or "")
    nonce = secrets.token_hex(8)
    start = f"<<<UNTRUSTED_WEB_DATA:{nonce}>>>"
    end = f"<<<END_UNTRUSTED_WEB_DATA:{nonce}>>>"
    return f"{start}\n{cleaned}\n{end}"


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


def validate_public_url(url: str, *, fail_closed_dns: bool = True) -> str | None:
    """Return an error message if ``url`` is not a safe public HTTP(S) URL.

    Blocks non-http(s) schemes, embedded ``user:pass@`` userinfo, disallowed
    control/whitespace/backslash chars, loopback/private/link-local/metadata IPs,
    and (when ``fail_closed_dns=True``) hostnames that fail DNS resolution.
    """
    raw = str(url or "").strip()
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F or ch in (" ", "\\") for ch in raw):
        return "URL contains disallowed whitespace, control characters, or backslashes."
    parsed = urlparse(raw)
    if parsed.scheme.lower() not in {"http", "https"}:
        return f"Unsupported URL scheme '{parsed.scheme}'; only http/https are allowed."
    if parsed.username is not None or parsed.password is not None or "@" in (parsed.netloc or ""):
        return "URL userinfo (username:password@) is disallowed."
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
        if fail_closed_dns:
            return f"DNS resolution failed for host '{host}' (failing closed)."
        return None
    for info in addr_infos:
        resolved_str = info[4][0].split("%", 1)[0]
        resolved_ip = _parse_ip_literal(resolved_str)
        if resolved_ip is not None and not _is_public_ip(resolved_ip):
            return f"Blocked URL host '{host}' resolving to non-public IP '{resolved_ip}'."
    return None


_validate_public_url = validate_public_url


def _is_image_or_link_only_line(line: str) -> bool:
    """Return True for markdown image lines and link-only nav/boilerplate lines (linear-time)."""
    text = line.strip()
    stripped_prefix = text.lstrip("-*+> \t")
    if stripped_prefix.startswith("![") or text.startswith("[!["):
        return True

    # Single-pass linear scanner extracting non-link text and markdown link anchor texts.
    outside_parts: list[str] = []
    anchor_parts: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == "[" or (text[i] == "!" and i + 1 < n and text[i + 1] == "["):
            is_img = text[i] == "!"
            label_start = i + 2 if is_img else i + 1
            label_end = text.find("]", label_start)
            if label_end != -1 and label_end + 1 < n and text[label_end + 1] == "(":
                url_end = text.find(")", label_end + 2)
                if url_end != -1:
                    if not is_img:
                        anchor_parts.append(text[label_start:label_end])
                    outside_parts.append(" ")
                    i = url_end + 1
                    continue
        outside_parts.append(text[i])
        i += 1

    without_links = " ".join(
        tok
        for tok in "".join(outside_parts).split()
        if not tok.startswith(("http://", "https://"))
    )
    if "₹" in without_links or any(ch.isdigit() for ch in without_links):
        return False
    alpha_run = 0
    for ch in without_links:
        if ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            alpha_run += 1
            if alpha_run >= 3:
                return False
        else:
            alpha_run = 0

    joined_anchors = " ".join(anchor_parts)
    low_anchors = joined_anchors.lower()
    if "₹" in joined_anchors:
        return False
    if re.search(r"\b(?:inr|rs\.?)\s*\d|\d{3,}", low_anchors):
        return False
    word_count = sum(1 for tok in joined_anchors.split() if sum(ch.isalpha() for ch in tok) >= 3)
    if word_count >= 4:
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


def _sanitize_search_value(key: str, value: Any) -> Any:
    """Strip Cf chars from a search-result value; wrap external text as untrusted."""
    if isinstance(value, str):
        cleaned = _strip_cf_chars(value)
        if key == "url" or not cleaned:
            return cleaned
        return _wrap_untrusted_web_data(cleaned)
    if isinstance(value, dict):
        return {k: _sanitize_search_value(str(k), v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_search_value(key, item) for item in value]
    return value


def _sanitize_search_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a web_search payload with Cf-stripped, untrusted-wrapped link text."""
    out = dict(payload)
    if isinstance(out.get("query"), str):
        out["query"] = _strip_cf_chars(out["query"])
    links = out.get("links")
    if isinstance(links, list):
        out["links"] = [_sanitize_search_value("", link) if isinstance(link, dict) else link for link in links]
    return out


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
        try:
            raw_limit = int(limit)
        except (TypeError, ValueError):
            raw_limit = 5
        clamped_limit = max(1, min(10, raw_limit))
        params = {"query": _strip_cf_chars(str(query)), "limit": clamped_limit}
        cache_key = _make_cache_key("web_search", params)

        cached = self._read_cache(cache_key)
        if cached is not None:
            return _sanitize_search_payload(cached)

        if not self.live_olostep:
            raise KeyError(
                f"No cached Olostep web_search response for query={query!r}, limit={clamped_limit}. "
                "Run once with live_olostep=True to populate the cache."
            )

        result = self._get_live_client().searches.create(query=params["query"], limit=clamped_limit)
        payload = {
            "query": params["query"],
            "links": _normalize_links(getattr(result, "links", None)),
            "credits_consumed": _sanitize_credits(getattr(result, "credits_consumed", 0.0)),
            "cached": False,
        }
        self._write_cache(cache_key, "web_search", params, payload)
        return _sanitize_search_payload(payload)

    def web_scrape(self, url: str, max_age: int = 0, max_chars: int = 4000) -> dict[str, Any]:
        """Scrape a URL as clean markdown via Olostep (cache-first) with smart truncation.

        Full raw markdown is stored in ``olostep_cache``; the returned ``markdown``
        strips Unicode ``Cf`` chars, wraps external content in per-call untrusted-data
        boundaries, and keeps the first 1,500 chars plus keyword lines up to ``max_chars``.
        """
        del max_age  # Olostep SDK scrapes.create() does not accept max_age; ignore in cache key.
        try:
            max_chars = int(max_chars)
        except (TypeError, ValueError):
            max_chars = 4000
        max_chars = max(0, min(20000, max_chars))
        # Static/scheme/userinfo/IP checks always apply; DNS fail-closed applies on live fetches.
        static_err = validate_public_url(url, fail_closed_dns=False)
        if static_err is not None:
            raise ValueError(static_err)
        params = {"url": url}
        cache_key = _make_cache_key("web_scrape", params)

        cached = self._read_cache(cache_key)
        if cached is not None:
            md, truncated = _smart_truncate_markdown(cached.get("markdown", ""), max_chars=max_chars)
            out = dict(cached)
            out["markdown"] = _wrap_untrusted_web_data(md)
            if truncated:
                out["truncated"] = True
            return out

        if not self.live_olostep:
            raise KeyError(
                f"No cached Olostep web_scrape response for url={url!r}. "
                "Run once with live_olostep=True to populate the cache."
            )

        live_err = validate_public_url(url, fail_closed_dns=True)
        if live_err is not None:
            raise ValueError(live_err)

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
        out["markdown"] = _wrap_untrusted_web_data(md)
        if truncated:
            out["truncated"] = True
        return out
