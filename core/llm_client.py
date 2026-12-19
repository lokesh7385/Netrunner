"""Thin OpenAI-compatible tool-calling LLM wrapper (works with OpenRouter)."""

from __future__ import annotations

import json
from typing import Any

from openai import OpenAI
from pydantic import BaseModel, Field

from core.config import Settings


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
    return {"_value": parsed}


def _extract_usage(usage_obj: Any) -> TokenUsage:
    """Extract prompt, completion, and total token counts safely."""
    if usage_obj is None:
        return TokenUsage()
    prompt_tokens = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage_obj, "completion_tokens", 0) or 0)
    total_tokens = int(
        getattr(usage_obj, "total_tokens", prompt_tokens + completion_tokens) or 0
    )
    return TokenUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )


class LLMClient:
    """Minimal tool-calling client locked to the settings in ``config.yaml``."""

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self.settings = settings
        if client is not None:
            self._client = client
        else:
            api_key = settings.require_api_key()
            self._client = OpenAI(
                api_key=api_key,
                base_url=settings.llm_base_url,
            )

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

        raw_response = self._client.chat.completions.create(**request_kwargs)
        choice = raw_response.choices[0]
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

        return LLMResponse(
            content=getattr(message, "content", None),
            tool_calls=parsed_calls,
            usage=_extract_usage(getattr(raw_response, "usage", None)),
            finish_reason=getattr(choice, "finish_reason", None),
            model=getattr(raw_response, "model", None) or self.settings.model,
        )
