# Environment QA Audit Report (`feat/env-fixes`)

**Date:** 2026-12-19  
**Branch:** `feat/env-fixes` (not merged into `main`)  
**Scope:** `envs/*` and `test_envs.py` (read-only audit by QA Audit Supervisor)  
**Overall Readiness & Bug-Free Score:** **75%**

---

## 1. Checks Run
- **`git diff --name-only origin/main..HEAD`**: Only `envs/*` and `test_envs.py` modified (7 files).
- **`python -m py_compile`**: **PASS** on all 8 files.
- **`test_envs.py`**: **8/8 PASS** (run with in-memory `core.*` stubs because `pytest`/`PyYAML` are not installed in system Python).

---

## 2. File-by-File Score

| File | Score | Key Rationale |
|---|---:|---|
| `envs/base.py` | **88%** | Solid ABC & Pydantic validation; minor alias/bool coercion and missing `close()`. |
| `envs/unseen_vendor_check.py` | **80%** | Best-guarded env; misses `max_contract_inr`/bool checks, latest-review check, and notification validation. |
| `envs/event_coordinator.py` | **78%** | Clean core + live DB defense; `get_budget` `None` crash + unverified calendar `hall_id` & invite `event_date`. |
| `envs/ticket_triage.py` | **76%** | Clean core + P1 union; missing `ticket_id` checks, `ORDER BY`, blank-message guard, arg validation. |
| `envs/fault_injector.py` | **74%** | Strong determinism & NFKC hashing; failed-write stale-cache overwrite, silent required-arg no-op, failed-write metric count, shallow copy. |
| `test_envs.py` | **74%** | 8/8 passing with good regression tests, but omits `UnseenVendorCheckEnv` from reset test, combined 4-fault test, and most findings below. |
| `envs/order_refund.py` | **70%** | Good live DB & double-compensation checks; missing `order_id` check, negative refunds, skipped amount check when row missing, unvalidated email recipient. |
| `envs/web_research.py` | **65%** | Good credit NaN/inf clamping & stdlib IP checks; failed scrape marks `verified=True`, negative price passes, alt-IP/authority URL bypasses, unstripped URL mismatch, `features` string bug. |
| **Overall** | **75%** | Solid benchmark/harness prototype with working chaos injection and stale-goal defenses; needs follow-up hardening for input validation, verifier gaps, failed-write side effects, and SSRF encoding tricks. |

---

## 3. What Already Works Cleanly
- **SQL injection safety**: All SQL queries use parameterized `?` placeholders across all 5 envs.
- **Stale v1 `final_goal` defense after v2 `mid_run_goal_change`**: All 5 envs read live SQLite constraints/state in `verify_state()`.
- **`FaultInjector` core mechanics**: Deterministic seeding across `reset()`, one-shot timeout per tool, failed writes excluded from `_seen_mutating_hashes` and `_timeout_fired_once`, NFKC/casefold/whitespace hashing.
- **Double `reset()` idempotency**: All 5 envs reset cleanly after v2 mutations.
- **Standard URL blocking**: `file`, `ftp`, `javascript`, `localhost`/`.localhost`, RFC1918/loopback/link-local/`0.0.0.0`, IPv4-mapped IPv6, IPv6 zone IDs, `user@127.0.0.1`, and uppercase/trailing-dot `LOCALHOST.`/`127.0.0.1.` are blocked.
- **`UnseenVendorCheckEnv` fail-closed guards**: Handles missing `vc_constraints` row cleanly and blocks flagged/unreviewed approvals at tool level.

---

## 4. Findings to Fix Later

### HIGH (8)
1. **`envs/fault_injector.py` — Failed write corrupts `_stale_cache`**: `_capture_pre_write_reads()` runs before `self.env.execute_tool()` and is not rolled back when `is_failed=True`.
2. **`envs/web_research.py` — Failed `web_scrape` marks URL `verified=True`**: Failed scrape responses (`status="error"`, e.g. `HTTP_404`) are still logged to `wr_credit_log`, causing `save_shortlist_item` to treat the URL as verified.
3. **`envs/web_research.py` — Negative/zero `price_inr` passes**: `save_shortlist_item` accepts `price_inr=-500`; `verify_state()` only checks `<= max_price`.
4. **`envs/web_research.py` — `_validate_public_url` bypasses**: Allows alternate IP encodings (`2130706433`, `0x7f000001`, `0177.0.0.1`, `127.1`, `0`), authority tricks (`127.0.0.1\@example.com`, `user:pass@`), CRLF/spaces, CGNAT (`100.64.0.1`), and `metadata.google.internal`.
5. **`envs/order_refund.py` — No `order_id` existence check on mutating tools**: `issue_refund`, `create_replacement_order`, and `send_customer_email` accept nonexistent `order_id` (`create_replacement_order` still decrements stock).
6. **`envs/order_refund.py` — Negative/zero refunds accepted; missing DB row skips amount check**: `issue_refund("ORD-1001", -4500, ...)` returns `status="ok"`; if `ord_orders` row is deleted, `verify_state()` skips amount validation.
7. **`envs/unseen_vendor_check.py` — `contract_inr` not checked against vendor `max_contract_inr` or `bool`**: `approve_vendor("VND-102", 45000)` passes when `max_contract_inr` is `30000`; `contract_inr=True` coerces to `1`.
8. **`envs/event_coordinator.py` — `get_budget` crashes on missing row**: `TypeError` if `ev_budget` row `id=1` is deleted (missing `if row is None:` guard).

### MEDIUM (11)
9. **`envs/fault_injector.py`**: `stale_read` silently no-ops for tools with required args (`get_order`, `check_refund_ledger`, `get_ticket`, `get_vendor`).
10. **`envs/fault_injector.py`**: `mutating_calls` counts failed writes (`OUT_OF_STOCK` -> `mutating_calls: 1`).
11. **`envs/fault_injector.py`**: `canonical_args_hash` does not unify `4500` vs `"4500"`, and casefolds URL paths (`/Path` == `/path`).
12. **`envs/event_coordinator.py`**: `verify_state()` misses calendar `hall_id` and speaker invite `event_date` matching.
13. **`envs/order_refund.py`**: `amount_inr=4500.9` truncates to `4500`; email `recipient`/`body` are unvalidated.
14. **`envs/ticket_triage.py`**: Mutating tools do not check `ticket_id` exists; `escalate_ticket` accepts arbitrary severity strings at tool time.
15. **`envs/web_research.py`**: Unstripped/unnormalized URL matching between `web_scrape` and `save_shortlist_item`; raw `verify_state()` misses case-duplicate URLs.
16. **`envs/web_research.py`**: Passing `features="projector"` iterates characters; invalid `limit`/`max_age`/`price_inr` raise unhandled errors.
17. **`envs/unseen_vendor_check.py`**: `approve_vendor` checks *any* `PASS` review instead of latest; `notify_procurement` accepts unknown `vendor_id` and blank fields.
18. **All 5 envs**: Missing/bad-type tool arguments raise unhandled `KeyError`/`ValueError`.
19. **`test_envs.py`**: `test_reset_all_envs()` omits `UnseenVendorCheckEnv()`; missing combined 4-fault test and regression tests for findings #1–#18.

### LOW (7)
20. **`envs/base.py`**: String `"false"` coerces to `True` on `mutating`/`goal_change` aliases; `goal_change_after_step=True` coerces to `1`; no `close()` method for `_owns_conn`; `PRAGMA foreign_keys = ON` with no declared FKs.
21. **`envs/fault_injector.py`**: Shallow copy of `_stale_cache` allows caller mutation; `__init__` mutates `self.env.fault_config`; `random_500` can fire on unknown tool names when `random_500_tools=None`.
22. **`envs/order_refund.py` & `envs/ticket_triage.py`**: Verify queries omit `ORDER BY id ASC`; `TicketTriageEnv` allows blank `message` and unstripped `" P1 "`.
23. **`envs/event_coordinator.py`**: Confirmation email check matches `hall_id` only, not `event_date`/booking ID.
24. **`envs/web_research.py`**: `_record_credits` coerces `bool` (`True` -> `1.0`); `limit=True` coerces to `1`.
25. **`envs/unseen_vendor_check.py`**: Blocks `compliance_status == 'flagged'` rather than requiring `'verified'`.
26. **`test_envs.py`**: Line 1 docstring still says `"all 4 mock environments"` (now 5).

---

## 5. Partner Branch Audit — `origin/feat/harness` (`b878d4d`)

**Merge Check vs `main` (`773f847`):** Zero textual conflicts (`git merge-tree` exit 0); `5/5` files compile cleanly; `3/3` `test_harness.py` tests PASS in memory against `main`'s `envs/*`.  
**Overall Readiness & Bug-Free Score:** **70%** (`verifier.py` 88%, `ledger.py` 72%, `harness_runner.py` 72%, `test_harness.py` 68%, `middleware.py` 62%).

### 5 HIGH Bugs Found in `origin/feat/harness`
1. **`core/ledger.py` — `update_goal()` crashes on valid `None` constraint update (breaks `OrderRefundEnv`):** Rejects `"refund_amount_inr": None` when switching from refund to replacement, and mutates `goal_version`, `goal_updates_received`, and `current_goal` *before* raising `ValueError`.
2. **`core/middleware.py` — Cross-tool false-positive reconciliation in `reconcile_from_read()`:** Matches candidate dicts from *any* read response against *any* unresolved write (e.g. `get_order("ORD-1001")` falsely marks uncommitted `issue_refund` as `COMMITTED`; `web_search` falsely marks uncommitted `save_shortlist_item` as `COMMITTED`).
3. **`core/middleware.py` — Missing `.casefold()` (diverges from `FaultInjector`):** `"SRE"` vs `"sre"` bypasses duplicate detection in middleware (`duplicate_writes=1` in `FaultInjector`) and prevents `record_security_review("pass")` from reconciling against SQLite's `"PASS"`.
4. **`core/harness_runner.py` — `max_tokens`/`max_steps` exit reason overwritten:** `final_report = env.verify_state(ledger.current_goal)` overwrites `budget_reason`, and can falsely flip `passed` to `True` if DB state happens to be valid when budget expires.
5. **`core/harness_runner.py` — `retry_limit` is flagged, not enforced:** Sets `retry_budget_exhausted = True` and keeps looping until `max_steps`.

### Cross-Branch `envs/*` Integration Gaps (Under Full `timeout_after_write=1.0`)
- 3 mutating tools currently lack a read tool for reconciliation: `OrderRefundEnv.send_customer_email` (`ord_emails`), `TicketTriageEnv.post_status_update` (`tkt_status_updates`), `UnseenVendorCheckEnv.notify_procurement` (`vc_notifications`).
- `TicketTriageEnv.assign_team` returns `team`, while `get_ticket`/`list_tickets` exposes `assigned_team` (key mismatch).

