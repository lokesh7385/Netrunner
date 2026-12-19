"""Thin OpenAI-compatible tool-calling LLM wrapper (works with OpenRouter)."""

from __future__ import annotations

import json
import math
import threading
import time
from typing import Any

from openai import APIConnectionError, APITimeoutError, OpenAI, RateLimitError
from pydantic import BaseModel, Field

from core.config import Settings

_TRANSIENT_BACKOFF_SECONDS = (1.0, 2.0, 4.0)
_RATE_LIMIT_BACKOFF_SECONDS = (15.0, 30.0, 60.0, 60.0)
_DEFAULT_PACE_SECONDS = 2.0
_MAX_RETRY_AFTER_SECONDS = 60.0
_NO_THINKING_EXTRA_BODY = {"chat_template_kwargs": {"enable_thinking": False}}
_KEY_LOCK = threading.Lock()
_SHARED_KEY_INDEX = 0


def _parse_api_keys(settings: Settings) -> list[str]:
    """Return deduplicated API keys from ``settings`` (supports ``LLM_API_KEYS`` + ``LLM_API_KEY``)."""
    return settings.require_api_keys()


def _is_rate_limit_error(exc: BaseException) -> bool:
    """Return True for HTTP 429 / RateLimitError."""
    if isinstance(exc, RateLimitError):
        return True
    if getattr(exc, "status_code", None) == 429:
        return True
    text = str(exc).lower()
    return "error code: 429" in text or "rate limit" in text


def _retry_after_seconds(exc: BaseException) -> float | None:
    """Parse the numeric Retry-After header from an OpenAI API error if present."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    try:
        delay = float(raw)
        if not math.isfinite(delay) or delay < 0:
            return None
        return min(delay, _MAX_RETRY_AFTER_SECONDS)
    except (TypeError, ValueError):
        return None


def _is_auth_error(exc: BaseException) -> bool:
    """Return True for HTTP 401/403 authentication errors eligible for key failover."""
    return getattr(exc, "status_code", None) in (401, 403)


def _is_transient_llm_error(exc: BaseException) -> bool:
    """Return True for transient HTTP 500/502/503/504/429/timeout/connection errors."""
    if isinstance(exc, (APITimeoutError, APIConnectionError)):
        return True
    status_code = getattr(exc, "status_code", None)
    if status_code in (429, 500, 502, 503, 504):
        return True
    if status_code in (400, 401, 403, 404, 422):
        return False
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    return (
        "ratelimit" in name
        or "rate limit" in text
        or "timeout" in name
        or "connection" in name
        or "error code: 429" in text
        or "error code: 500" in text
        or "error code: 502" in text
        or "error code: 503" in text
        or "error code: 504" in text
        or "service unavailable" in text
    )


def _is_unsupported_extra_body_error(exc: BaseException) -> bool:
    """Return True when the provider rejects ``chat_template_kwargs`` / ``extra_body``."""
    return getattr(exc, "status_code", None) in (400, 422)


class ParsedToolCall(BaseModel):
    """Normalized representation of a single LLM tool call."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str = ""


class TokenUsage(BaseModel):
    """Token counts returned by the LLM provider for a single call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class LLMResponse(BaseModel):
    """Normalized response from ``LLMClient.chat_with_tools``."""

    content: str | None = None
    tool_calls: list[ParsedToolCall] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    finish_reason: str | None = None
    model: str
    raw_message_dict: dict[str, Any] | None = None


def _parse_tool_arguments(raw_arguments: str) -> dict[str, Any]:
    """Parse JSON tool arguments without crashing the caller on malformed output."""
    text = (raw_arguments or "").strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        return {"_raw_arguments": raw_arguments, "_parse_error": str(exc)}
    if isinstance(parsed, dict):
        return parsed
    return {"_raw_arguments": raw_arguments, "_parse_error": "Expected JSON object"}


def _extract_usage(usage_obj: Any) -> TokenUsage:
    """Extract prompt, completion, and total token counts safely."""
    if usage_obj is None:
        return TokenUsage()
    prompt_tokens = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage_obj, "completion_tokens", 0) or 0)
    raw_total = getattr(usage_obj, "total_tokens", None)
    computed = prompt_tokens + completion_tokens
    if raw_total is None:
        total_tokens = computed
    else:
        total_tokens = int(raw_total or 0) or computed
    return TokenUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )


class LLMClient:
    """Minimal tool-calling client locked to the settings in ``config.yaml``."""

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self.settings = settings
        self._disable_thinking_supported: bool = "nvidia" in (
            settings.llm_base_url or ""
        ).lower()
        self._pace_seconds: float = _DEFAULT_PACE_SECONDS if client is None else 0.0
        self._last_call_by_client: dict[int, float] = {}
        if client is not None:
            self._clients: list[Any] = [client]
            self._client = client
        else:
            api_keys = _parse_api_keys(settings)
            self._clients = [
                OpenAI(
                    api_key=key,
                    base_url=settings.llm_base_url,
                    timeout=45.0,
                    max_retries=0,
                )
                for key in api_keys
            ]
            self._client = self._clients[0]

    def _next_client(self) -> tuple[int, Any]:
        """Return ``(index, client)`` for the next OpenAI client in round-robin order."""
        global _SHARED_KEY_INDEX
        if len(self._clients) == 1:
            return 0, self._clients[0]
        with _KEY_LOCK:
            idx = _SHARED_KEY_INDEX % len(self._clients)
            _SHARED_KEY_INDEX += 1
        client = self._clients[idx]
        self._client = client
        return idx, client

    def _pace_for_client(self, idx: int) -> None:
        """Sleep only if this specific API key client was called within ``_pace_seconds``."""
        if self._pace_seconds <= 0:
            return
        now = time.monotonic()
        last = self._last_call_by_client.get(idx)
        if last is not None:
            wait = self._pace_seconds - (now - last)
            if wait > 0:
                time.sleep(wait)
        self._last_call_by_client[idx] = time.monotonic()

    def create_completion(self, **request_kwargs: Any) -> Any:
        """Execute a raw chat completion with key rotation, per-key pacing, and 429 handling."""
        rate_limit_attempt = 0
        rate_limit_rotations = 0
        auth_rotations = 0
        transient_attempt = 0
        while True:
            kwargs = dict(request_kwargs)
            if self._disable_thinking_supported and "extra_body" not in kwargs:
                kwargs["extra_body"] = dict(_NO_THINKING_EXTRA_BODY)
            idx, client = self._next_client()
            self._pace_for_client(idx)
            try:
                return client.chat.completions.create(**kwargs)
            except Exception as exc:
                if (
                    self._disable_thinking_supported
                    and "extra_body" in kwargs
                    and _is_unsupported_extra_body_error(exc)
                ):
                    self._disable_thinking_supported = False
                    kwargs.pop("extra_body", None)
                    continue
                if _is_auth_error(exc):
                    if len(self._clients) > 1 and auth_rotations < len(self._clients) - 1:
                        auth_rotations += 1
                        continue
                    raise
                if _is_rate_limit_error(exc):
                    if (
                        len(self._clients) > 1
                        and rate_limit_rotations < len(self._clients) - 1
                    ):
                        rate_limit_rotations += 1
                        continue
                    rate_limit_rotations = 0
                    if rate_limit_attempt < len(_RATE_LIMIT_BACKOFF_SECONDS):
                        delay = _retry_after_seconds(exc)
                        if delay is None:
                            delay = _RATE_LIMIT_BACKOFF_SECONDS[rate_limit_attempt]
                        rate_limit_attempt += 1
                        time.sleep(delay)
                        continue
                    raise
                if _is_transient_llm_error(exc) and transient_attempt < len(_TRANSIENT_BACKOFF_SECONDS):
                    delay = _TRANSIENT_BACKOFF_SECONDS[transient_attempt]
                    transient_attempt += 1
                    time.sleep(delay)
                    continue
                raise

    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] = "auto",
    ) -> LLMResponse:
        """Send chat messages and optional tool schemas, returning parsed calls and usage."""
        request_kwargs: dict[str, Any] = {
            "model": self.settings.model,
            "temperature": self.settings.temperature,
            "messages": messages,
        }
        if tools:
            request_kwargs["tools"] = tools
            request_kwargs["tool_choice"] = tool_choice

        raw_response = self.create_completion(**request_kwargs)
        choices = getattr(raw_response, "choices", None) or []
        if not choices:
            raise RuntimeError("LLM provider returned empty choices.")
        choice = choices[0]
        message = choice.message

        parsed_calls: list[ParsedToolCall] = []
        for call in getattr(message, "tool_calls", None) or []:
            fn = call.function
            raw_args = getattr(fn, "arguments", "") or ""
            parsed_calls.append(
                ParsedToolCall(
                    id=call.id,
                    name=fn.name,
                    arguments=_parse_tool_arguments(raw_args),
                    raw_arguments=raw_args,
                )
            )

        raw_msg_dict = (
            message.model_dump(exclude_none=True)
            if hasattr(message, "model_dump")
            else None
        )
        return LLMResponse(
            content=getattr(message, "content", None),
            tool_calls=parsed_calls,
            usage=_extract_usage(getattr(raw_response, "usage", None)),
            finish_reason=getattr(choice, "finish_reason", None),
            model=getattr(raw_response, "model", None) or self.settings.model,
            raw_message_dict=raw_msg_dict,
        )
