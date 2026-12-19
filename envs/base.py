"""Abstract base interface, tool specs, and fault config for task environments."""

from __future__ import annotations

import sqlite3
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


class ToolSpec(BaseModel):
    """Task-agnostic description of a single callable environment tool."""

    name: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    parameters: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )
    is_mutating: bool = Field(
        default=False,
        description="True when the tool modifies external or database state.",
    )
    idempotency_fields: list[str] = Field(
        default_factory=list,
        description="Optional argument keys used to derive deterministic idempotency keys.",
    )
    reconcile_tool: str | None = Field(
        default=None,
        description="Optional authoritative read-only tool name used to reconcile ambiguous writes.",
    )
    reconcile_key: str | None = Field(
        default=None,
        description="Optional response field key inside reconcile_tool's output holding records.",
    )

    @model_validator(mode="before")
    @classmethod
    def _accept_mutating_alias(cls, data: Any) -> Any:
        if isinstance(data, dict) and "mutating" in data and "is_mutating" not in data:
            data = dict(data)
            data["is_mutating"] = bool(data.pop("mutating"))
        return data

    @property
    def mutating(self) -> bool:
        """Backwards-compatible alias for ``is_mutating``."""
        return self.is_mutating

    def to_openai_tool(self) -> dict[str, Any]:
        """Convert this tool specification to OpenAI function-calling schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class FaultConfig(BaseModel):
    """Deterministic fault-injection settings shared across Baseline and Harness runs."""

    timeout_after_write: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Probability (or bool) that a mutating tool commits then returns 504.",
    )
    random_500: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Probability (or bool) that a tool call fails transiently before write.",
    )
    stale_read: bool = Field(
        default=False,
        description="When True, designated read tools omit the newest write once.",
    )
    mid_run_goal_change: bool = Field(
        default=False,
        description="When True, emits a mid-run goal/constraint change at the configured step.",
    )
    goal_change_after_step: int = Field(
        default=3,
        ge=1,
        description="Step number at which a mid-run goal change triggers.",
    )
    seed: int = Field(
        default=42,
        description="Seed for random.Random so chaos fires identically across runs.",
    )
    timeout_tools: list[str] | None = Field(
        default=None,
        description="Optional allowlist of tool names eligible for timeout_after_write.",
    )
    random_500_tools: list[str] | None = Field(
        default=None,
        description="Optional allowlist of tool names eligible for random_500.",
    )
    stale_read_tools: list[str] | None = Field(
        default=None,
        description="Optional allowlist of read tool names eligible for stale_read.",
    )

    @field_validator("timeout_after_write", "random_500", mode="before")
    @classmethod
    def _coerce_bool_probability(cls, value: Any) -> float:
        if isinstance(value, bool):
            return 1.0 if value else 0.0
        return float(value)

    @model_validator(mode="before")
    @classmethod
    def _accept_goal_change_alias(cls, data: Any) -> Any:
        if (
            isinstance(data, dict)
            and "goal_change" in data
            and "mid_run_goal_change" not in data
        ):
            data = dict(data)
            data["mid_run_goal_change"] = bool(data.pop("goal_change"))
        return data

    @property
    def goal_change(self) -> bool:
        """Backwards-compatible alias for ``mid_run_goal_change``."""
        return self.mid_run_goal_change


class GoalChangeEvent(BaseModel):
    """Represents a mid-run requirement or objective update from the environment."""

    trigger_step: int
    goal_version: int = 2
    instruction: str
    updated_goal: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


def open_env_db(
    db_path: str | Path | None = None,
    conn: sqlite3.Connection | None = None,
) -> tuple[sqlite3.Connection, bool]:
    """Open or reuse a SQLite connection configured for deterministic env state."""
    if conn is not None:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 30000;")
        return conn, False

    target = str(db_path) if db_path is not None else ":memory:"
    if target != ":memory:":
        path = Path(target)
        path.parent.mkdir(parents=True, exist_ok=True)
        target = str(path)

    opened = sqlite3.connect(target, timeout=30.0)
    opened.row_factory = sqlite3.Row
    opened.execute("PRAGMA foreign_keys = ON;")
    opened.execute("PRAGMA busy_timeout = 30000;")
    if target != ":memory:":
        opened.execute("PRAGMA journal_mode = WAL;")
    return opened, True


class BaseEnv(ABC):
    """Abstract contract implemented by every benchmark task environment."""

    name: str = "base"

    def __init__(self, fault_config: FaultConfig | None = None) -> None:
        self.fault_config = fault_config or FaultConfig()

    @abstractmethod
    def reset(self) -> None:
        """Wipe and re-seed this environment's SQLite tables for a clean trial."""

    @abstractmethod
    def get_tools(self) -> list[ToolSpec]:
        """Return specifications for all tools exposed by this environment."""

    @abstractmethod
    def get_initial_goal(self) -> dict[str, Any]:
        """Return the initial structured goal and constraints for the trial."""

    @abstractmethod
    def get_goal_update(self, step: int) -> dict[str, Any] | None:
        """Return a mid-run goal/constraint update dict at ``step``, or ``None``."""

    @abstractmethod
    def execute_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Execute the named tool and return a JSON-safe result dict."""

    @abstractmethod
    def verify_state(self, final_goal: dict[str, Any]) -> dict[str, Any]:
        """Verify live SQLite state against ``final_goal``.

        Must return ``{"passed": bool, "reasons": list[str], "duplicate_actions": int}``.
        """

    def tool_specs(self) -> list[ToolSpec]:
        """Alias for ``get_tools()``."""
        return self.get_tools()

    def verify_goal(self, final_goal: dict[str, Any] | None = None) -> tuple[bool, dict[str, Any]]:
        """Convenience wrapper returning ``(passed, full_verification_dict)``."""
        goal = final_goal if final_goal is not None else self.get_initial_goal()
        report = self.verify_state(goal)
        return bool(report["passed"]), report

    def maybe_goal_change(self, step: int) -> GoalChangeEvent | None:
        """Return a ``GoalChangeEvent`` if ``get_goal_update(step)`` triggers."""
        update = self.get_goal_update(step)
        if not update:
            return None
        return GoalChangeEvent(
            trigger_step=step,
            goal_version=int(update.get("goal_version", 2)),
            instruction=str(update.get("message", "")),
            updated_goal=dict(update.get("goal", {})),
            metadata={k: v for k, v in update.items() if k not in {"message", "goal"}},
        )

    def openai_tools(self) -> list[dict[str, Any]]:
        """Return all environment tools formatted for OpenAI tool calling."""
        return [spec.to_openai_tool() for spec in self.get_tools()]
