"""Shared canonicalization, hashing, and entity-ID normalization utilities.

Imported by both ``core/middleware.py`` and ``envs/fault_injector.py`` so
idempotency hashes and duplicate-detection hashes never diverge.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from typing import Any

_INT_STR_RE = re.compile(r"^-?(?:0|[1-9]\d*)$")
_FLOAT_STR_RE = re.compile(r"^-?(?:0|[1-9]\d*)\.\d+$")


def normalize_entity_id(value: Any) -> str:
    """Normalize entity IDs (NFKC, strip Cf chars, collapse spaces, uppercase)."""
    cleaned = unicodedata.normalize("NFKC", str(value or ""))
    cleaned = "".join(ch for ch in cleaned if unicodedata.category(ch) != "Cf")
    return " ".join(cleaned.strip().split()).upper()


def normalize_for_hash(value: Any) -> Any:
    """Canonicalize values deterministically for SHA-256 idempotency hashing.

    - Pure integer strings parse via ``int()`` (avoids IEEE-754 2^53 precision loss).
    - Non-integral floats round to 6 decimal places consistently.
    - Non-finite floats raise ``ValueError``.
    - Dict keys are sorted by string representation.
    """
    if isinstance(value, str):
        cleaned = unicodedata.normalize("NFKC", value)
        cleaned = "".join(ch for ch in cleaned if unicodedata.category(ch) != "Cf")
        collapsed = " ".join(cleaned.casefold().strip().split())
        if _INT_STR_RE.match(collapsed):
            return int(collapsed)
        if _FLOAT_STR_RE.match(collapsed):
            num = float(collapsed)
            if not math.isfinite(num):
                raise ValueError(f"Non-finite float not allowed in tool arguments: {value!r}")
            return int(num) if num.is_integer() else round(num, 6)
        return collapsed
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float not allowed in tool arguments: {value!r}")
        return int(value) if value.is_integer() else round(value, 6)
    if isinstance(value, dict):
        return {
            str(k): normalize_for_hash(v)
            for k, v in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [normalize_for_hash(item) for item in value]
    return str(value)


def canonical_json(payload: dict[str, Any]) -> str:
    """Serialize a dict into deterministic canonical JSON."""
    return json.dumps(
        normalize_for_hash(payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def select_idempotency_payload(
    arguments: dict[str, Any],
    idempotency_fields: list[str] | None = None,
) -> dict[str, Any]:
    """Extract declared ``idempotency_fields`` if present; otherwise use full arguments."""
    if idempotency_fields:
        selected = {
            field: arguments[field]
            for field in idempotency_fields
            if field in arguments
        }
        return selected if selected else arguments
    return arguments


def canonical_args_hash(
    arguments: dict[str, Any],
    idempotency_fields: list[str] | None = None,
) -> str:
    """Compute a stable SHA-256 hash of canonicalized tool arguments."""
    payload = select_idempotency_payload(arguments, idempotency_fields=idempotency_fields)
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
