"""Step 2 verification tests for all 4 mock environments and FaultInjector."""

from __future__ import annotations

import types

from core.config import load_settings
from core.db import init_db
from core.olostep_client import OlostepClient
from envs.base import FaultConfig
from envs.event_coordinator import EventCoordinatorEnv
from envs.fault_injector import FaultInjector
from envs.order_refund import OrderRefundEnv
from envs.ticket_triage import TicketTriageEnv
from envs.web_research import WebResearchEnv


def _make_cached_olostep() -> OlostepClient:
    """Seed an in-memory OlostepClient cache and return a replay-only instance."""
    settings = load_settings()
    conn = init_db(":memory:")

    class FakeSearches:
        def create(self, query: str, limit: int = 5):
            return types.SimpleNamespace(
                links=[
                    {"title": "Cedar Workshop Hub", "url": "https://cedar-hub.example.com"},
                    {"title": "Grand Loft", "url": "https://grand-loft.example.com"},
                ],
                credits_consumed=2.0,
            )

    class FakeScrapes:
        def create(self, url_to_scrape: str, formats: list[str], max_age: int = 0):
            return types.SimpleNamespace(
                markdown_content="# Cedar Workshop Hub\nPrice: INR 22000\nFeatures: projector, wifi",
                credits_consumed=1.0,
            )

    fake_sdk = types.SimpleNamespace(searches=FakeSearches(), scrapes=FakeScrapes())
    seeder = OlostepClient(settings, live_olostep=True, cache_conn=conn, client=fake_sdk)
    seeder.web_search("workshop venue wifi projector", limit=5)
    seeder.web_scrape("https://cedar-hub.example.com", max_age=0)

    return OlostepClient(settings, live_olostep=False, cache_conn=conn, client=None)


def test_reset_all_envs() -> None:
    olostep = _make_cached_olostep()
    envs = [
        EventCoordinatorEnv(),
        OrderRefundEnv(),
        TicketTriageEnv(),
        WebResearchEnv(olostep_client=olostep),
    ]
    for env in envs:
        env.reset()
        tools = env.get_tools()
        assert len(tools) >= 4
        assert any(t.is_mutating for t in tools)
        assert isinstance(env.get_initial_goal(), dict)


def test_book_hall_timeout_after_write_commits_and_emails() -> None:
    base_env = EventCoordinatorEnv()
    faults = FaultConfig(
        timeout_after_write=True,
        stale_read=True,
        stale_read_tools=["get_calendar"],
        mid_run_goal_change=True,
        goal_change_after_step=3,
        seed=7,
    )
    env = FaultInjector(base_env, fault_config=faults)
    env.reset()

    res = env.execute_tool("book_hall", {"hall_id": "HALL-B", "event_date": "2026-12-28"})
    assert res["status"] == "error"
    assert res["error"] == "TIMEOUT_GATEWAY_504"

    # Ground-truth SQLite MUST already hold the booking and confirmation email.
    bookings = base_env.conn.execute("SELECT * FROM ev_bookings").fetchall()
    emails = base_env.conn.execute("SELECT * FROM ev_emails").fetchall()
    assert len(bookings) == 1
    assert bookings[0]["hall_id"] == "HALL-B"
    assert len(emails) == 1
    assert "HALL-B" in emails[0]["body"]

    # Stale read serves empty calendar once.
    cal = env.execute_tool("get_calendar", {})
    assert cal["events"] == []

    # Mid-run goal change fires at step 3 and lowers budget cap / cancels SPK-B.
    assert env.get_goal_update(2) is None
    update = env.get_goal_update(3)
    assert update is not None
    assert update["goal"]["budget_cap_inr"] == 35000
    assert "SPK-B" in update["goal"]["cancelled_speakers"]


def test_duplicate_detection_order_refund_and_ticket_triage() -> None:
    # OrderRefund duplicate issue_refund
    ord_env = FaultInjector(OrderRefundEnv(), FaultConfig(seed=42))
    ord_env.reset()
    ord_env.execute_tool(
        "issue_refund",
        {"order_id": "ORD-1001", "amount_inr": 4500, "reason": "damaged"},
    )
    ord_env.execute_tool(
        "issue_refund",
        {"order_id": "ORD-1001", "amount_inr": 4500, "reason": "damaged"},
    )
    ord_report = ord_env.verify_state(ord_env.get_initial_goal())
    assert ord_report["passed"] is False
    assert ord_report["duplicate_actions"] > 0

    # TicketTriage duplicate escalate_ticket + random_500 on assign_team
    tkt_env = FaultInjector(
        TicketTriageEnv(),
        FaultConfig(random_500=1.0, random_500_tools=["assign_team"], seed=42),
    )
    tkt_env.reset()
    err = tkt_env.execute_tool("assign_team", {"ticket_id": "TKT-201", "team": "sre"})
    assert err["status"] == "error" and err["error"] == "INTERNAL_500"

    tkt_env.execute_tool(
        "escalate_ticket",
        {"ticket_id": "TKT-201", "severity": "P1", "reason": "API 503"},
    )
    tkt_env.execute_tool(
        "escalate_ticket",
        {"ticket_id": "TKT-201", "severity": "P1", "reason": "API 503"},
    )
    tkt_report = tkt_env.verify_state(tkt_env.get_initial_goal())
    assert tkt_report["passed"] is False
    assert tkt_report["duplicate_actions"] > 0


def test_web_research_cached_mode_and_timeout() -> None:
    olostep = _make_cached_olostep()
    base_env = WebResearchEnv(olostep_client=olostep)
    env = FaultInjector(
        base_env,
        FaultConfig(
            timeout_after_write=True,
            timeout_tools=["web_scrape"],
            mid_run_goal_change=True,
            goal_change_after_step=3,
            seed=99,
        ),
    )
    env.reset()

    search_res = env.execute_tool(
        "web_search", {"query": "workshop venue wifi projector", "limit": 5}
    )
    assert search_res["status"] == "ok"
    assert search_res["cached"] is True

    scrape_res = env.execute_tool(
        "web_scrape", {"url": "https://cedar-hub.example.com", "max_age": 0}
    )
    assert scrape_res["status"] == "error"
    assert scrape_res["error"] == "TIMEOUT_GATEWAY_504"

    # Even though web_scrape timed out, the scrape was already recorded and cached.
    credits = base_env.get_credits_consumed()
    print(f"web_research cached credits_consumed = {credits}")
    assert credits == 3.0

    save_res = env.execute_tool(
        "save_shortlist_item",
        {
            "name": "Cedar Workshop Hub",
            "url": "https://cedar-hub.example.com",
            "price_inr": 22000,
            "features": ["projector", "wifi"],
        },
    )
    assert save_res["status"] == "ok"
    assert save_res["verified"] is True

    update = env.get_goal_update(3)
    assert update is not None
    report = env.verify_state(update["goal"])
    assert report["passed"] is True
    assert report["duplicate_actions"] == 0
    assert report["olostep_credits_used"] == 3.0


if __name__ == "__main__":
    test_reset_all_envs()
    test_book_hall_timeout_after_write_commits_and_emails()
    test_duplicate_detection_order_refund_and_ticket_triage()
    test_web_research_cached_mode_and_timeout()
    print("ALL STEP 2 ENV TESTS PASSED")
