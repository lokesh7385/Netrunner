"""Verification & proof tests for Step 3: Harness core components."""

from __future__ import annotations

import json
import pytest

from core.config import load_settings
from core.db import init_db
from core.harness_runner import HarnessRunner
from core.llm_client import LLMResponse, ParsedToolCall, TokenUsage
from core.middleware import (
    STATUS_COMMITTED,
    STATUS_FAILED,
    STATUS_UNKNOWN_OUTCOME,
    ToolMiddleware,
)
from envs.base import FaultConfig
from envs.event_coordinator import EventCoordinatorEnv
from envs.fault_injector import FaultInjector


class ScriptedLLM:
    """Deterministic fake LLM returning scripted responses while recording pinned prompts."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.seen_system_prompts: list[str] = []
        self.idx = 0

    def chat_with_tools(self, messages, tools=None, tool_choice="auto") -> LLMResponse:
        self.seen_system_prompts.append(messages[0]["content"])
        resp = self._responses[self.idx]
        self.idx += 1
        return resp


def _tc(call_id: str, name: str, args: dict) -> LLMResponse:
    return LLMResponse(
        content=None,
        tool_calls=[
            ParsedToolCall(
                id=call_id,
                name=name,
                arguments=args,
                raw_arguments=json.dumps(args),
            )
        ],
        usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        finish_reason="tool_calls",
        model="scripted-test",
    )


def _done(text: str = "DONE") -> LLMResponse:
    return LLMResponse(
        content=text,
        tool_calls=[],
        usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        finish_reason="stop",
        model="scripted-test",
    )


def test_harness_event_coordinator_full_proof() -> None:
    """Proof against event_coordinator with timeout_after_write, stale_read, and goal change."""
    settings = load_settings()
    conn = init_db(":memory:")

    base_env = EventCoordinatorEnv()
    env = FaultInjector(
        base_env,
        FaultConfig(
            timeout_after_write=True,
            timeout_tools=["book_hall"],
            stale_read=True,
            stale_read_tools=["get_calendar"],
            mid_run_goal_change=True,
            goal_change_after_step=3,
            seed=7,
        ),
    )
    env.reset()

    llm = ScriptedLLM(
        [
            # Step 1: book_hall commits + emails, then returns TIMEOUT_GATEWAY_504 -> UNKNOWN_OUTCOME
            _tc("c1", "book_hall", {"hall_id": "HALL-B", "event_date": "2026-12-28"}),
            # Step 2: blind retry MUST be blocked with RECONCILE_REQUIRED
            _tc("c2", "book_hall", {"hall_id": "HALL-B", "event_date": "2026-12-28"}),
            # Step 3: mid-run goal update fires (budget=35000, SPK-B cancelled).
            #         Stale calendar read returns empty (must NOT unlock blind retry).
            _tc("c3", "get_calendar", {}),
            # Step 4: get_booking_status returns exact fields (hall_id, event_date, status=CONFIRMED)
            #         -> reconciles UNKNOWN_OUTCOME -> COMMITTED
            _tc("c4", "get_booking_status", {}),
            # Step 5: duplicate book_hall after reconciliation -> skipped_duplicate=True
            _tc("c5", "book_hall", {"event_date": "2026-12-28", "hall_id": "HALL-B"}),
            # Step 6: add calendar event
            _tc(
                "c6",
                "add_calendar_event",
                {"hall_id": "HALL-B", "event_date": "2026-12-28", "title": "Tech Event"},
            ),
            # Step 7: premature DONE -> Verify-Before-Done blocks (SPK-A missing)
            _done("All set!"),
            # Step 8: invite only SPK-A (respecting cancelled SPK-B from v2 goal update)
            _tc("c7", "invite_speaker", {"speaker_id": "SPK-A", "event_date": "2026-12-28"}),
            # Step 9: DONE -> Verify-Before-Done passes
            _done("Completed cleanly."),
        ]
    )

    runner = HarnessRunner(settings=settings, llm=llm, conn=conn)
    result = runner.run(env, run_id="proof-event-01")

    assert result["passed"] is True, result["reasons"]
    assert result["duplicate_actions"] == 0
    assert result["goal_change_adapted"] is True
    assert result["goal_version"] == 2
    assert result["tokens_used"] == 9 * 15
    assert result["tool_calls"] == 7

    # Verify step 2 blind retry was blocked
    c2_event = [t for t in result["trace"] if t.get("step") == 2 and t["event"] == "tool_call"][0]
    assert c2_event["result"]["error"] == "RECONCILE_REQUIRED"
    assert c2_event["result"]["blocked_blind_retry"] is True

    # Verify step 5 duplicate was skipped via cache
    c5_event = [t for t in result["trace"] if t.get("step") == 5 and t["event"] == "tool_call"][0]
    assert c5_event["skipped_duplicate"] is True

    # Verify step 7 premature DONE was blocked
    v7 = [t for t in result["trace"] if t.get("step") == 7 and t["event"] == "verify_before_done"][0]
    assert v7["passed"] is False
    assert any("SPK-A" in r for r in v7["reasons"])

    # Verify pinned ledger updated on step 3+ system prompts
    assert "goal_version: 1" in llm.seen_system_prompts[0]
    assert "goal_version: 2" in llm.seen_system_prompts[2]
    assert "35000" in llm.seen_system_prompts[2]
    assert "SPK-B" in llm.seen_system_prompts[2]

    # Ground truth SQLite check: exactly 1 booking, 1 calendar event, 1 invite (SPK-A)
    assert base_env.conn.execute("SELECT COUNT(*) FROM ev_bookings").fetchone()[0] == 1
    assert base_env.conn.execute("SELECT COUNT(*) FROM ev_calendar").fetchone()[0] == 1
    invites = base_env.conn.execute("SELECT speaker_id FROM ev_speaker_invites").fetchall()
    assert [r[0] for r in invites] == ["SPK-A"]


def test_middleware_canonicalization_and_error_states() -> None:
    conn = init_db(":memory:")
    mw = ToolMiddleware(conn=conn, run_id="mw-test-01", retry_limit=3)

    # NFKC, zero-width char, whitespace, key order, and idempotency_fields
    k1, _ = mw.make_idempotency_key(
        "book",
        {"id": "ＡＢＣ\u200b ", "reason": "first", "amount": 100},
        idempotency_fields=["id", "amount"],
    )
    k2, _ = mw.make_idempotency_key(
        "book",
        {"amount": 100.0, "id": "ABC", "reason": "completely different"},
        idempotency_fields=["id", "amount"],
    )
    assert k1 == k2

    # INTERNAL_500 / OUT_OF_STOCK / NOT_FOUND must NOT be marked COMMITTED
    for err_code in ("INTERNAL_500", "OUT_OF_STOCK", "NOT_FOUND"):
        res = mw.execute(
            tool_name="write_op",
            arguments={"id": err_code},
            call_fn=lambda name, args, code=err_code: {"status": "error", "error": code},
            mutating=True,
            idempotency_fields=["id"],
        )
        assert res["status"] == "error"
        row = conn.execute(
            "SELECT status FROM idempotency_keys WHERE idempotency_key = ?",
            (res["idempotency_key"],),
        ).fetchone()
        assert row["status"] == STATUS_FAILED

    # Timeout transitions to UNKNOWN_OUTCOME and blocks blind retry
    timeout_res = mw.execute(
        tool_name="write_op",
        arguments={"id": "t1"},
        call_fn=lambda name, args: {"status": "error", "error": "TIMEOUT_GATEWAY_504"},
        mutating=True,
        idempotency_fields=["id"],
    )
    assert timeout_res["outcome"] == STATUS_UNKNOWN_OUTCOME
    blocked = mw.execute(
        tool_name="write_op",
        arguments={"id": "t1"},
        call_fn=lambda name, args: {"status": "ok"},
        mutating=True,
        idempotency_fields=["id"],
    )
    assert blocked["error"] == "RECONCILE_REQUIRED"

    # Reconcile confirms committed -> subsequent call returns skipped_duplicate=True
    matches = mw.reconcile_from_read("read_op", {"status": "ok", "items": [{"id": "t1"}]})
    assert len(matches) == 1
    row = conn.execute(
        "SELECT status FROM idempotency_keys WHERE idempotency_key = ?",
        (timeout_res["idempotency_key"],),
    ).fetchone()
    assert row["status"] == STATUS_COMMITTED


def test_harness_rejects_path_traversal_run_id() -> None:
    settings = load_settings()
    conn = init_db(":memory:")
    runner = HarnessRunner(settings=settings, llm=ScriptedLLM([_done()]), conn=conn)
    with pytest.raises(ValueError):
        runner.run(EventCoordinatorEnv(), run_id="../../etc/passwd")


def test_reconcile_all_five_missing_paths() -> None:
    """Every previously un-reconcilable mutating tool must resolve UNKNOWN_OUTCOME via its read tool."""
    from envs.order_refund import OrderRefundEnv
    from envs.ticket_triage import TicketTriageEnv
    from envs.unseen_vendor_check import UnseenVendorCheckEnv

    cases = [
        (
            EventCoordinatorEnv,
            "invite_speaker",
            {"speaker_id": "SPK-A", "event_date": "2026-12-28"},
            "list_speakers",
            {},
        ),
        (
            OrderRefundEnv,
            "send_customer_email",
            {"order_id": "ORD-1001", "recipient": "cust@example.com", "body": "Confirmed"},
            "check_customer_emails",
            {"order_id": "ORD-1001"},
        ),
        (
            TicketTriageEnv,
            "post_status_update",
            {"ticket_id": "TKT-201", "message": "Investigating"},
            "check_status_updates",
            {"ticket_id": "TKT-201"},
        ),
        (
            TicketTriageEnv,
            "assign_team",
            {"ticket_id": "TKT-201", "team": "SRE"},
            "get_ticket",
            {"ticket_id": "TKT-201"},
        ),
        (
            TicketTriageEnv,
            "assign_team",
            {"ticket_id": "TKT-202", "team": "IDENTITY"},
            "list_tickets",
            {},
        ),
        (
            UnseenVendorCheckEnv,
            "notify_procurement",
            {"vendor_id": "VND-101", "recipient": "proc@example.com", "body": "Approved"},
            "check_notifications",
            {"vendor_id": "VND-101"},
        ),
    ]

    for idx, (env_cls, mut_tool, mut_args, read_tool, read_args) in enumerate(cases):
        conn = init_db(":memory:")
        fc = FaultConfig(timeout_after_write=1.0, seed=100 + idx)
        env = FaultInjector(env_cls(fault_config=fc), fault_config=fc)
        spec = {t.name: t for t in env.get_tools()}[mut_tool]
        mw = ToolMiddleware(
            conn=conn,
            run_id=f"reconcile-test-{idx}",
            retry_limit=3,
            allowed_tools={t.name for t in env.get_tools()},
        )

        # 1. Timeout after real commit transitions to UNKNOWN_OUTCOME.
        out = mw.execute(
            tool_name=mut_tool,
            arguments=mut_args,
            call_fn=env.execute_tool,
            mutating=True,
            idempotency_fields=spec.idempotency_fields,
        )
        assert out["error"] == "TIMEOUT_GATEWAY_504"
        assert out["outcome"] == STATUS_UNKNOWN_OUTCOME
        assert mw.has_unresolved_ambiguities() is True

        # 2. Blind retry is blocked.
        blocked = mw.execute(
            tool_name=mut_tool,
            arguments=mut_args,
            call_fn=env.execute_tool,
            mutating=True,
            idempotency_fields=spec.idempotency_fields,
        )
        assert blocked["error"] == "RECONCILE_REQUIRED"

        # 3. Scoped authoritative read resolves UNKNOWN_OUTCOME -> COMMITTED.
        read_res = mw.execute(
            tool_name=read_tool,
            arguments=read_args,
            call_fn=env.execute_tool,
            mutating=False,
        )
        assert read_res["status"] == "ok"
        matches = mw.reconcile_from_read(read_tool, read_res)
        assert len(matches) == 1, f"{mut_tool} failed to reconcile via {read_tool}: {read_res}"
        assert matches[0]["idempotency_key"] == out["idempotency_key"]
        assert mw.has_unresolved_ambiguities() is False

        # 4. Subsequent retry returns cached skipped_duplicate=True with 0 duplicate writes.
        replay = mw.execute(
            tool_name=mut_tool,
            arguments=mut_args,
            call_fn=env.execute_tool,
            mutating=True,
            idempotency_fields=spec.idempotency_fields,
        )
        assert replay["skipped_duplicate"] is True
        assert env.get_ground_truth_metrics()["duplicate_writes"] == 0
        conn.close()


def test_harness_preserves_budget_exit_reason_and_does_not_flip_passed() -> None:
    """Exiting on max_tokens or unresolved UNKNOWN_OUTCOME must stay passed=False with intact reason."""
    settings = load_settings().model_copy(update={"max_steps": 5, "retry_limit": 2})
    conn = init_db(":memory:")
    env = EventCoordinatorEnv(fault_config=FaultConfig(timeout_after_write=0.0, random_500=0.0))
    # Pre-seed a completely valid DB state before running out of tokens.
    env.execute_tool("book_hall", {"hall_id": "HALL-A", "event_date": "2026-12-28"})
    env.execute_tool(
        "add_calendar_event",
        {"hall_id": "HALL-A", "event_date": "2026-12-28", "title": "Main Event"},
    )
    env.execute_tool("invite_speaker", {"speaker_id": "SPK-A", "event_date": "2026-12-28"})
    env.execute_tool("invite_speaker", {"speaker_id": "SPK-B", "event_date": "2026-12-28"})
    assert env.verify_state(env.get_initial_goal())["passed"] is True

    scripted = [
        LLMResponse(
            content=None,
            tool_calls=[
                ParsedToolCall(
                    id="c1",
                    name="get_budget",
                    arguments={},
                    raw_arguments="{}",
                )
            ],
            usage=TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
            finish_reason="tool_calls",
            model="scripted-test",
        ),
        _done(),
    ]
    runner = HarnessRunner(
        settings=settings,
        llm=ScriptedLLM(scripted),
        conn=conn,
        max_tokens=100,
    )
    result = runner.run(env, run_id="budget-exit-check")
    assert result["passed"] is False
    assert any("max_tokens" in r for r in result["reasons"]), result["reasons"]
    assert result["steps"] == 2
    conn.close()


def test_harness_enforces_retry_limit() -> None:
    """Repeated transient non-ambiguous failures must halt immediately once retry_limit is exceeded."""
    settings = load_settings().model_copy(update={"max_steps": 10, "retry_limit": 2})
    conn = init_db(":memory:")
    env = EventCoordinatorEnv(fault_config=FaultConfig(timeout_after_write=0.0, random_500=0.0))
    # Repeatedly call book_hall with an unknown hall -> returns NOT_FOUND (non-ambiguous error).
    scripted = [
        _tc(f"c{i}", "book_hall", {"hall_id": "NOPE", "event_date": "2026-12-28"})
        for i in range(1, 8)
    ]
    runner = HarnessRunner(settings=settings, llm=ScriptedLLM(scripted), conn=conn)
    result = runner.run(env, run_id="retry-limit-check")
    assert result["passed"] is False
    assert result["steps"] == 3, f"Expected stop on step 3 (retry_limit=2), got {result['steps']}"
    assert any("Retry limit" in r for r in result["reasons"]), result["reasons"]
    last_tool_ev = [e for e in result["trace"] if e.get("event") == "tool_call"][-1]
    assert last_tool_ev["result"].get("retry_budget_exhausted") is True
    conn.close()


def test_ledger_update_goal_atomic_on_null_clear_error() -> None:
    """A rejected None clear must not mutate goal_version, goal_updates_received, or current_goal."""
    from core.ledger import Ledger

    conn = init_db(":memory:")
    ledger = Ledger(conn, "ledger-atomic-check")
    ledger.set_initial_goal({"goal_version": 1, "refund_amount_inr": 4500, "order_id": "ORD-1001"})

    with pytest.raises(ValueError):
        ledger.update_goal(
            {"goal_version": 2, "goal": {"refund_amount_inr": None, "order_id": "ORD-1001"}},
            allow_null_clear=False,
        )

    assert ledger.goal_version == 1
    assert ledger.goal_updates_received == 0
    assert ledger.current_goal["refund_amount_inr"] == 4500
    assert ledger.constraints["refund_amount_inr"] == 4500
    conn.close()


if __name__ == "__main__":
    test_harness_event_coordinator_full_proof()
    test_middleware_canonicalization_and_error_states()
    test_harness_rejects_path_traversal_run_id()
    test_reconcile_all_five_missing_paths()
    test_harness_preserves_budget_exit_reason_and_does_not_flip_passed()
    test_harness_enforces_retry_limit()
    test_ledger_update_goal_atomic_on_null_clear_error()
    print("ALL STEP 3 HARNESS PROOF TESTS PASSED")
