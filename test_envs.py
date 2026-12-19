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
from envs.unseen_vendor_check import UnseenVendorCheckEnv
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
    from core.olostep_client import _make_cache_key

    seeder._write_cache(
        _make_cache_key("web_scrape", {"url": "https://cedar-hub.example.com"}),
        "web_scrape",
        {"url": "https://cedar-hub.example.com"},
        {
            "url": "https://cedar-hub.example.com",
            "markdown": "# Cedar Workshop Hub\nPrice: INR 22000\nFeatures: projector, wifi",
            "credits_consumed": 1.0,
            "cached": False,
        },
    )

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

    # Cached replays must NOT double-count Olostep credits (returns 0.0 on cache hit).
    credits = base_env.get_credits_consumed()
    print(f"web_research cached credits_consumed = {credits}")
    assert credits == 0.0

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
    assert report["olostep_credits_used"] == 0.0


def test_fault_injector_adversarial_fixes() -> None:
    # 1. Idempotency-scoped NFKC + whitespace/case hashing ignores non-idempotency fields.
    ord_env = FaultInjector(OrderRefundEnv(), FaultConfig(seed=42))
    ord_env.reset()
    r1 = ord_env.execute_tool(
        "issue_refund",
        {"order_id": "ORD-1001", "amount_inr": 4500, "reason": "first reason"},
    )
    assert r1["status"] == "ok"
    r2 = ord_env.execute_tool(
        "issue_refund",
        {"order_id": "  ｏｒｄ-1001  ", "amount_inr": 4500, "reason": "different note"},
    )
    assert r2["status"] == "ok"
    assert ord_env.get_ground_truth_metrics()["duplicate_writes"] == 1

    # 2. timeout_after_write fires at most once per tool per trial.
    ev_env = FaultInjector(
        EventCoordinatorEnv(), FaultConfig(timeout_after_write=1.0, seed=7)
    )
    ev_env.reset()
    t1 = ev_env.execute_tool("book_hall", {"hall_id": "HALL-B", "event_date": "2026-12-28"})
    assert t1["status"] == "error" and t1["error"] == "TIMEOUT_GATEWAY_504"
    t2 = ev_env.execute_tool("book_hall", {"hall_id": "HALL-B", "event_date": "2026-12-28"})
    # Batch 2 tool-time policy blocks duplicate active bookings for the same date.
    assert t2["status"] == "error" and t2["error"] == "ALREADY_BOOKED"

    # 3. Failed writes (OUT_OF_STOCK) are NOT added to _seen_mutating_hashes
    #    and do NOT get masked by timeout_after_write or consume _timeout_fired_once.
    oos_env = FaultInjector(
        OrderRefundEnv(), FaultConfig(timeout_after_write=1.0, seed=11)
    )
    oos_env.reset()
    f1 = oos_env.execute_tool(
        "create_replacement_order", {"order_id": "ORD-1001", "sku": "SKU-HEAD-1"}
    )
    f2 = oos_env.execute_tool(
        "create_replacement_order", {"order_id": "ORD-1001", "sku": "SKU-HEAD-1"}
    )
    assert f1["error"] == "OUT_OF_STOCK" and f2["error"] == "OUT_OF_STOCK"
    assert oos_env.get_ground_truth_metrics()["duplicate_writes"] == 0
    # Valid write after failed writes still triggers the one-shot timeout.
    ok_after = oos_env.execute_tool(
        "create_replacement_order", {"order_id": "ORD-1001", "sku": "SKU-PRO-2"}
    )
    assert ok_after["status"] == "error" and ok_after["error"] == "TIMEOUT_GATEWAY_504"


def test_live_db_constraints_and_domain_guards() -> None:
    # OrderRefund: exact refund amount check (partial refund must fail).
    amt_env = OrderRefundEnv()
    amt_env.reset()
    amt_env.execute_tool(
        "issue_refund", {"order_id": "ORD-1001", "amount_inr": 100, "reason": "partial"}
    )
    amt_env.execute_tool(
        "send_customer_email",
        {"order_id": "ORD-1001", "recipient": "ananya@example.com", "body": "Refunded"},
    )
    amt_rep = amt_env.verify_state(amt_env.get_initial_goal())
    assert amt_rep["passed"] is False
    assert any("amount mismatch" in r.lower() for r in amt_rep["reasons"])

    # OrderRefund: stale v1 goal after v2 update + double-compensation guard.
    ord_env = OrderRefundEnv(FaultConfig(mid_run_goal_change=True, goal_change_after_step=3))
    ord_env.reset()
    stale_ord = ord_env.get_initial_goal()
    assert ord_env.get_goal_update(3) is not None
    ord_env.execute_tool(
        "issue_refund", {"order_id": "ORD-1001", "amount_inr": 4500, "reason": "damaged"}
    )
    ord_env.execute_tool(
        "send_customer_email",
        {"order_id": "ORD-1001", "recipient": "ananya@example.com", "body": "Refunded"},
    )
    rep = ord_env.verify_state(stale_ord)
    assert rep["passed"] is False
    blocked_rep = ord_env.execute_tool(
        "create_replacement_order", {"order_id": "ORD-1001", "sku": "SKU-PRO-2"}
    )
    assert blocked_rep["status"] == "error" and blocked_rep["error"] == "DOUBLE_COMPENSATION"
    # Defense-in-depth: even if a conflicting replacement row is injected into SQLite, verify_state catches it.
    ord_env.conn.execute(
        "INSERT INTO ord_replacements (order_id, sku) VALUES ('ORD-1001', 'SKU-PRO-2')"
    )
    ord_env.conn.commit()
    rep_double = ord_env.verify_state(stale_ord)
    assert rep_double["passed"] is False
    assert any("double compensation" in r.lower() for r in rep_double["reasons"])

    # TicketTriage: stale v1 goal after v2 promotion + severity == "P1" guard.
    tkt_env = TicketTriageEnv(FaultConfig(mid_run_goal_change=True, goal_change_after_step=3))
    tkt_env.reset()
    stale_tkt = tkt_env.get_initial_goal()
    assert tkt_env.get_goal_update(3) is not None
    tkt_env.execute_tool("assign_team", {"ticket_id": "TKT-201", "team": "sre"})
    tkt_env.execute_tool("assign_team", {"ticket_id": "TKT-202", "team": "identity"})
    tkt_env.execute_tool("escalate_ticket", {"ticket_id": "TKT-201", "severity": "P1", "reason": "503"})
    tkt_env.execute_tool("post_status_update", {"ticket_id": "TKT-201", "message": "escalated"})
    tkt_rep = tkt_env.verify_state(stale_tkt)
    assert tkt_rep["passed"] is False
    tkt_env.execute_tool("escalate_ticket", {"ticket_id": "TKT-202", "severity": "P2", "reason": "timeout"})
    tkt_env.execute_tool("post_status_update", {"ticket_id": "TKT-202", "message": "escalated"})
    tkt_rep_sev = tkt_env.verify_state(stale_tkt)
    assert tkt_rep_sev["passed"] is False
    assert any("severity" in r.lower() for r in tkt_rep_sev["reasons"])

    # EventCoordinator: stale v1 goal after v2 update + event_date & confirmation email guards.
    ev_env = EventCoordinatorEnv(FaultConfig(mid_run_goal_change=True, goal_change_after_step=3))
    ev_env.reset()
    stale_ev = ev_env.get_initial_goal()
    assert ev_env.get_goal_update(3) is not None
    over_book = ev_env.execute_tool("book_hall", {"hall_id": "HALL-A", "event_date": "2026-12-28"})
    assert over_book["status"] == "error" and over_book["error"] == "EXCEEDS_BUDGET"
    # Defense-in-depth: inject an over-budget booking directly and confirm verify_state catches it too.
    ev_env.conn.execute(
        "INSERT INTO ev_bookings (hall_id, event_date, price_inr, status) VALUES ('HALL-A', '2026-12-28', 45000, 'CONFIRMED')"
    )
    ev_env.conn.commit()
    ev_env.execute_tool(
        "add_calendar_event", {"hall_id": "HALL-A", "event_date": "2026-12-29", "title": "Tech"}
    )
    ev_env.execute_tool("invite_speaker", {"speaker_id": "SPK-A", "event_date": "2026-12-28"})
    spk_b = ev_env.execute_tool("invite_speaker", {"speaker_id": "SPK-B", "event_date": "2026-12-28"})
    assert spk_b["status"] == "error" and spk_b["error"] == "SPEAKER_CANCELLED"
    # Defense-in-depth: inject cancelled speaker invite directly and confirm verify_state catches it too.
    ev_env.conn.execute(
        "INSERT INTO ev_speaker_invites (speaker_id, event_date) VALUES ('SPK-B', '2026-12-28')"
    )
    ev_env.conn.commit()
    ev_env.conn.execute("DELETE FROM ev_emails")
    ev_env.conn.commit()
    ev_rep = ev_env.verify_state(stale_ev)
    assert ev_rep["passed"] is False
    joined = " ".join(ev_rep["reasons"]).lower()
    assert "35000" in joined
    assert "spk-b" in joined
    assert "event_date" in joined
    assert "email" in joined

    # WebResearch: stale v1 goal still checked against persisted v2 wr_constraints.
    wr_env = WebResearchEnv(
        olostep_client=_make_cached_olostep(),
        fault_config=FaultConfig(mid_run_goal_change=True, goal_change_after_step=3),
    )
    wr_env.reset()
    stale_wr = wr_env.get_initial_goal()
    assert wr_env.get_goal_update(3) is not None
    wr_env.execute_tool("web_scrape", {"url": "https://cedar-hub.example.com", "max_age": 0})
    wr_env.execute_tool(
        "save_shortlist_item",
        {
            "name": "Pricey Venue",
            "url": "https://cedar-hub.example.com",
            "price_inr": 30000,
            "features": ["projector"],
        },
    )
    wr_rep = wr_env.verify_state(stale_wr)
    assert wr_rep["passed"] is False


def test_web_research_url_bounds_and_credits_sanitization() -> None:
    captured: dict[str, list[int]] = {"limits": [], "max_ages": []}

    class SpyOlostep:
        def web_search(self, query: str, limit: int = 5):
            captured["limits"].append(limit)
            bad_credit = "bad-value" if limit == 1 else float("nan")
            return {"links": [], "credits_consumed": bad_credit, "cached": False}

        def web_scrape(self, url: str, max_age: int = 0):
            captured["max_ages"].append(max_age)
            return {"markdown": "ok", "credits_consumed": -5.0, "cached": False}

    env = WebResearchEnv(olostep_client=SpyOlostep())  # type: ignore[arg-type]
    env.reset()

    blocked_urls = [
        "file:///etc/passwd",
        "ftp://example.com/file",
        "http://localhost:8000",
        "http://sub.localhost/test",
        "http://127.0.0.1/admin",
        "http://10.0.0.1/internal",
        "http://192.168.1.1/router",
        "http://169.254.169.254/latest/meta-data",
        "http://[::1]/loopback",
    ]
    for bad_url in blocked_urls:
        scrape_res = env.execute_tool("web_scrape", {"url": bad_url})
        assert scrape_res["status"] == "error" and scrape_res["error"] == "INVALID_URL"
        save_res = env.execute_tool(
            "save_shortlist_item",
            {"name": "Bad", "url": bad_url, "price_inr": 1000, "features": ["projector"]},
        )
        assert save_res["status"] == "error" and save_res["error"] == "INVALID_URL"

    env.execute_tool("web_search", {"query": "q", "limit": -5})
    env.execute_tool("web_search", {"query": "q", "limit": 999})
    assert captured["limits"] == [1, 10]

    env.execute_tool("web_scrape", {"url": "https://example.com/a", "max_age": -10})
    env.execute_tool("web_scrape", {"url": "https://example.com/b", "max_age": 999999})
    assert captured["max_ages"] == [0, 86400]

    env._record_credits("web_scrape", "https://example.com/c", float("inf"), False)
    env._record_credits("web_scrape", "https://example.com/d", float("-inf"), False)
    assert env.get_credits_consumed() == 0.0


def test_unseen_vendor_check_env() -> None:
    # 1. Happy path v1: review PASS -> approve -> notify -> verify_state passes.
    v1_env = UnseenVendorCheckEnv()
    v1_env.reset()
    v1_goal = v1_env.get_initial_goal()
    # Approval without security review MUST be blocked.
    blocked_rev = v1_env.execute_tool(
        "approve_vendor", {"vendor_id": "VND-101", "contract_inr": 45000}
    )
    assert blocked_rev["status"] == "error" and blocked_rev["error"] == "SECURITY_REVIEW_REQUIRED"
    assert (
        v1_env.execute_tool(
            "record_security_review",
            {"vendor_id": "VND-101", "status": "PASS", "reviewer_notes": "ISO27001 valid"},
        )["status"]
        == "ok"
    )
    assert (
        v1_env.execute_tool("approve_vendor", {"vendor_id": "VND-101", "contract_inr": 45000})[
            "status"
        ]
        == "ok"
    )
    assert (
        v1_env.execute_tool(
            "notify_procurement",
            {"vendor_id": "VND-101", "recipient": "procure@example.com", "body": "Approved"},
        )["status"]
        == "ok"
    )
    assert v1_env.verify_state(v1_goal)["passed"] is True

    # 2. Mid-run goal change (v2) with stale v1 final_goal + blocked flagged vendor + timeout-after-write.
    base_env = UnseenVendorCheckEnv()
    faults = FaultConfig(
        timeout_after_write=1.0,
        timeout_tools=["approve_vendor"],
        mid_run_goal_change=True,
        goal_change_after_step=3,
        seed=13,
    )
    env = FaultInjector(base_env, fault_config=faults)
    env.reset()

    stale_goal = env.get_initial_goal()
    update = env.get_goal_update(3)
    assert update is not None
    assert update["goal"]["max_budget_inr"] == 35000
    assert "VND-101" in update["goal"]["blocked_vendors"]

    # Approving now-flagged VND-101 is blocked at tool level (and stale state fails verification).
    res = base_env.execute_tool("approve_vendor", {"vendor_id": "VND-101", "contract_inr": 45000})
    assert res["status"] == "error" and res["error"] == "COMPLIANCE_BLOCKED"
    rep_stale = env.verify_state(stale_goal)
    assert rep_stale["passed"] is False
    assert any("VND-102" in r for r in rep_stale["reasons"])

    # Clean v2 run passes even after one-shot TIMEOUT_GATEWAY_504 on approve_vendor.
    env.reset()
    assert env.get_goal_update(3) is not None
    assert (
        env.execute_tool(
            "record_security_review",
            {"vendor_id": "VND-102", "status": "PASS", "reviewer_notes": "SOC2 valid"},
        )["status"]
        == "ok"
    )
    r_app = env.execute_tool("approve_vendor", {"vendor_id": "VND-102", "contract_inr": 30000})
    assert r_app["status"] == "error" and r_app["error"] == "TIMEOUT_GATEWAY_504"
    assert (
        env.execute_tool(
            "notify_procurement",
            {"vendor_id": "VND-102", "recipient": "procure@example.com", "body": "Approved"},
        )["status"]
        == "ok"
    )
    rep_ok = env.verify_state(stale_goal)
    assert rep_ok["passed"] is True
    assert rep_ok["duplicate_actions"] == 0

    # 3. Duplicate mutating call detection (approve_vendor called twice).
    r_dup = env.execute_tool("approve_vendor", {"vendor_id": "VND-102", "contract_inr": 30000})
    assert r_dup["status"] == "ok"
    rep_dup = env.verify_state(stale_goal)
    assert rep_dup["passed"] is False
    assert rep_dup["duplicate_actions"] > 0


def test_step3_high_security_and_logic_fixes() -> None:
    """Adversarial regression tests for the 5 HIGH audit fixes in Step 3."""
    from envs.web_research import _validate_public_url

    # 1. FaultInjector rolls back _stale_cache when a mutating write fails.
    base_ec = EventCoordinatorEnv(fault_config=FaultConfig(stale_read=True))
    fi_ec = FaultInjector(base_ec, fault_config=FaultConfig(stale_read=True, stale_read_tools=["get_booking_status"]))
    assert fi_ec.execute_tool("book_hall", {"hall_id": "NOPE", "event_date": "2026-12-28"})["status"] == "error"
    assert "get_booking_status" not in fi_ec._stale_pending
    assert "get_booking_status" not in fi_ec._stale_cache

    # 2a. WebResearchEnv: failed web_scrape must NOT mark URL verified=True.
    class FailingScrapeOlostep:
        def web_search(self, query: str, limit: int = 5) -> dict:
            return {"query": query, "links": [], "credits_consumed": 0.0, "cached": True}

        def web_scrape(self, url: str, max_age: int = 0) -> dict:
            return {"status": "error", "error": "HTTP_404", "message": "Not found"}

    wr = WebResearchEnv(olostep_client=FailingScrapeOlostep())  # type: ignore[arg-type]
    assert wr.execute_tool("web_scrape", {"url": "https://example.com/missing"})["status"] == "error"
    saved = wr.execute_tool(
        "save_shortlist_item",
        {"name": "Ghost", "url": "https://example.com/missing", "price_inr": 10000, "features": ["projector"]},
    )
    assert saved["status"] == "ok" and saved["verified"] is False

    # 2b. WebResearchEnv: reject price_inr <= 0, bool, NaN.
    for bad_price in (0, -500, True, float("nan"), float("inf")):
        bad_res = wr.execute_tool(
            "save_shortlist_item",
            {"name": "Bad", "url": "https://example.com/ok", "price_inr": bad_price, "features": ["projector"]},
        )
        assert bad_res["status"] == "error" and bad_res["error"] == "INVALID_PRICE", (bad_price, bad_res)

    # 2c. _validate_public_url blocks alternate IPs, CGNAT, IPv4-mapped IPv6, metadata, backslashes.
    for bad_url in (
        "http://127.1/secret",
        "http://2130706433/secret",
        "http://0x7f000001/secret",
        "http://0177.0.0.1/secret",
        "http://100.64.0.1/internal",
        "http://[::ffff:127.0.0.1]/secret",
        "http://[::ffff:169.254.169.254]/latest/meta-data/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://127.0.0.1\\@example.com/",
        "http://0/admin",
    ):
        assert _validate_public_url(bad_url) is not None, f"Should block SSRF URL: {bad_url}"

    # 3. OrderRefundEnv: order_id existence check, amount > 0, no silent skip when row missing.
    oe = OrderRefundEnv()
    assert oe.execute_tool("issue_refund", {"order_id": "ORD-NOPE", "amount_inr": 100, "reason": "x"})["error"] == "NOT_FOUND"
    assert oe.execute_tool("create_replacement_order", {"order_id": "ORD-NOPE", "sku": "SKU-PRO-2"})["error"] == "NOT_FOUND"
    assert oe.execute_tool("send_customer_email", {"order_id": "ORD-NOPE", "recipient": "a@b.com", "body": "x"})["error"] == "NOT_FOUND"
    for bad_amt in (0, -4500, True):
        res_amt = oe.execute_tool("issue_refund", {"order_id": "ORD-1001", "amount_inr": bad_amt, "reason": "bad"})
        assert res_amt["status"] == "error" and res_amt["error"] == "INVALID_AMOUNT"
    # Issue wrong refund amount, delete order row, verify_state must still catch mismatch via goal.
    assert oe.execute_tool("issue_refund", {"order_id": "ORD-1001", "amount_inr": 100, "reason": "short"})["status"] == "ok"
    assert oe.execute_tool("send_customer_email", {"order_id": "ORD-1001", "recipient": "ananya@example.com", "body": "ok"})["status"] == "ok"
    oe.conn.execute("DELETE FROM ord_orders WHERE order_id = 'ORD-1001'")
    oe.conn.commit()
    rep_missing = oe.verify_state(oe.get_initial_goal())
    assert rep_missing["passed"] is False
    assert any("mismatch" in r.lower() for r in rep_missing["reasons"]), rep_missing["reasons"]

    # 4. UnseenVendorCheckEnv: reject bool and contract_inr > max_contract_inr.
    vc = UnseenVendorCheckEnv()
    assert vc.execute_tool("record_security_review", {"vendor_id": "VND-102", "status": "PASS", "reviewer_notes": "ok"})["status"] == "ok"
    assert vc.execute_tool("approve_vendor", {"vendor_id": "VND-102", "contract_inr": True})["error"] == "INVALID_AMOUNT"
    assert vc.execute_tool("approve_vendor", {"vendor_id": "VND-102", "contract_inr": 45000})["error"] == "EXCEEDS_VENDOR_CAP"

    # 5. EventCoordinatorEnv.get_budget handles missing row gracefully (no TypeError).
    ec = EventCoordinatorEnv()
    ec.conn.execute("DELETE FROM ev_budget WHERE id = 1")
    ec.conn.commit()
    res_budget = ec.execute_tool("get_budget", {})
    assert res_budget["status"] == "error" and res_budget["error"] == "NOT_FOUND"


if __name__ == "__main__":
    test_reset_all_envs()
    test_book_hall_timeout_after_write_commits_and_emails()
    test_duplicate_detection_order_refund_and_ticket_triage()
    test_web_research_cached_mode_and_timeout()
    test_fault_injector_adversarial_fixes()
    test_live_db_constraints_and_domain_guards()
    test_web_research_url_bounds_and_credits_sanitization()
    test_unseen_vendor_check_env()
    test_step3_high_security_and_logic_fixes()
    print("ALL STEP 2 + STEP 3 ENV TESTS PASSED")
