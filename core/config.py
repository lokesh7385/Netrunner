"""Configuration loader merging locked ``config.yaml`` values with ``.env``."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"


class Settings(BaseModel):
    """Locked experiment settings shared by Baseline and Harness runs."""

    model: str = Field(..., min_length=1, description="LLM model identifier.")
    temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="Sampling temperature (locked at 0 for reproducible runs).",
    )
    max_steps: int = Field(..., gt=0, description="Maximum agent steps per run.")
    retry_limit: int = Field(..., ge=0, description="Maximum retries per failed call.")
    db_path: str = Field(..., min_length=1, description="SQLite database file path.")
    live_olostep: bool = Field(
        default=True,
        description="When False, replay cached Olostep responses instead of calling the live API.",
    )
    config_hash: str = Field(
        default="",
        description="SHA-256 hex digest of config.yaml for reproducibility locking.",
    )

    llm_api_key: str = Field(default="", repr=False, description="API key from LLM_API_KEY.")
    llm_api_keys: list[str] = Field(
        default_factory=list,
        repr=False,
        description="Optional round-robin API keys from comma-separated LLM_API_KEYS.",
    )
    llm_base_url: str | None = Field(
        default=None,
        description="Optional OpenAI-compatible base URL (e.g. OpenRouter).",
    )
    olostep_api_key: str = Field(
        default="",
        repr=False,
        description="API key from OLOSTEP_API_KEY for live web search/scrape tools.",
    )

    @field_validator("llm_base_url", mode="before")
    @classmethod
    def _empty_url_to_none(cls, value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        if not text:
            return None
        from urllib.parse import urlparse

        parsed = urlparse(text)
        if not parsed.netloc:
            raise ValueError(f"llm_base_url must include a host (got {text!r}).")
        scheme = (parsed.scheme or "").lower()
        host = (parsed.hostname or "").lower()
        is_loopback = host in {"localhost", "127.0.0.1", "::1"}
        if scheme != "https" and not (scheme == "http" and is_loopback):
            raise ValueError(
                f"llm_base_url must use https:// for non-loopback hosts (got {text!r})."
            )
        return text

    def resolved_db_path(self) -> Path:
        """Return ``db_path`` resolved relative to the repository root if relative."""
        if self.db_path.strip() == ":memory:":
            return Path(":memory:")
        path = Path(self.db_path)
        return path if path.is_absolute() else PROJECT_ROOT / path

    def require_api_keys(self) -> list[str]:
        """Return deduplicated non-empty API keys for round-robin rotation."""
        keys: list[str] = []
        for candidate in [*self.llm_api_keys, self.llm_api_key]:
            cleaned = candidate.strip()
            if cleaned and cleaned not in keys:
                keys.append(cleaned)
        if not keys:
            raise ValueError(
                "LLM_API_KEY is missing. Copy .env.example to .env and set LLM_API_KEY."
            )
        return keys

    def require_api_key(self) -> str:
        """Return the primary configured API key or raise a clear error if missing."""
        return self.require_api_keys()[0]

    def require_olostep_api_key(self) -> str:
        """Return the configured Olostep API key or raise a clear error if missing."""
        key = self.olostep_api_key.strip()
        if not key:
            raise ValueError(
                "OLOSTEP_API_KEY is missing. Copy .env.example to .env and set OLOSTEP_API_KEY."
            )
        return key


def load_settings(
    config_path: str | Path | None = None,
    env_path: str | Path | None = None,
) -> Settings:
    """Load locked settings from ``config.yaml`` and credentials from ``.env``.

    Environment overrides:
    - ``LLM_API_KEY``: required before calling the LLM API.
    - ``LLM_BASE_URL``: optional OpenAI-compatible endpoint (e.g. OpenRouter).
    - ``MODEL_NAME``: when non-empty, overrides ``model`` in ``config.yaml``.
    """
    resolved_env = Path(env_path) if env_path is not None else DEFAULT_ENV_PATH
    if resolved_env.exists():
        load_dotenv(dotenv_path=resolved_env, override=False)
    elif env_path is None:
        load_dotenv(override=False)

    if config_path is not None:
        candidate = Path(config_path)
        resolved_config = candidate if candidate.exists() or candidate.is_absolute() else PROJECT_ROOT / candidate
    else:
        resolved_config = DEFAULT_CONFIG_PATH
    if not resolved_config.exists():
        raise FileNotFoundError(f"Config file not found: {resolved_config}")

    raw_bytes = resolved_config.read_bytes()
    config_hash = hashlib.sha256(raw_bytes).hexdigest()
    raw_config = yaml.safe_load(raw_bytes.decode("utf-8")) or {}

    if not isinstance(raw_config, dict):
        raise ValueError(f"Expected a YAML mapping in {resolved_config}")

    env_model = os.getenv("MODEL_NAME", "").strip()
    env_keys = [
        k.strip()
        for k in os.getenv("LLM_API_KEYS", "").split(",")
        if k.strip()
    ]
    merged: dict[str, Any] = {
        **raw_config,
        "config_hash": config_hash,
        "llm_api_key": os.getenv("LLM_API_KEY", "").strip(),
        "llm_api_keys": env_keys,
        "llm_base_url": os.getenv("LLM_BASE_URL", "").strip() or None,
        "olostep_api_key": os.getenv("OLOSTEP_API_KEY", "").strip(),
    }
    if env_model:
        merged["model"] = env_model

    return Settings.model_validate(merged)
