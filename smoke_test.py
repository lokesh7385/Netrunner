"""Smoke test for Step 1: calls LLMClient with 1 dummy tool and optionally tests Olostep."""

from __future__ import annotations

import json
import sys

from core.config import load_settings
from core.llm_client import LLMClient
from core.olostep_client import OlostepClient
from envs.base import ToolSpec


def main() -> int:
    settings = load_settings()
    try:
        client = LLMClient(settings)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    dummy_tool = ToolSpec(
        name="ping_service",
        description="Check connectivity to a named service and return its status.",
        parameters={
            "type": "object",
            "properties": {
                "service_name": {
                    "type": "string",
                    "description": "Name of the service to ping.",
                }
            },
            "required": ["service_name"],
            "additionalProperties": False,
        },
        mutating=False,
    )

    messages = [
        {
            "role": "system",
            "content": "You are a concise assistant. Use the provided tool to answer.",
        },
        {
            "role": "user",
            "content": "Please ping the service named 'billing-api' right now.",
        },
    ]

    response = client.chat_with_tools(
        messages=messages,
        tools=[dummy_tool.to_openai_tool()],
        tool_choice="auto",
    )

    payload: dict[str, object] = {
        "model": response.model,
        "finish_reason": response.finish_reason,
        "tool_calls": [call.model_dump() for call in response.tool_calls],
        "content": response.content,
        "usage": response.usage.model_dump(),
    }

    if settings.olostep_api_key:
        olostep = OlostepClient(settings)
        try:
            scrape = olostep.web_scrape("https://example.com")
        finally:
            olostep.close()
        payload["olostep"] = {
            "url": scrape["url"],
            "credits_consumed": scrape["credits_consumed"],
            "cached": scrape["cached"],
            "markdown_preview": scrape["markdown"][:200],
        }
    else:
        payload["olostep"] = "skipped (OLOSTEP_API_KEY not set)"

    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
