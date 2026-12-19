# AI-02: Reliable Agentic Harness

A minimal, task-agnostic Python execution harness that lets LLM agents reliably complete unfamiliar multi-step tasks **under faults**: timeouts after write, ambiguous tool responses, random HTTP 500s, and mid-run goal changes.

The same chaos-injected tasks are run through a raw **Baseline** loop and through the **Harness** loop. The harness adds four general mechanisms — nothing task-specific lives in `core/`:

- **Idempotency Middleware + Ambiguity Reconciliation** — mutating calls are deduplicated by idempotency key; a call with an unknown outcome after a timeout is never blindly re-executed, it is reconciled against read-only state first.
- **Pinned Goal Ledger** — the active goal and constraints are pinned outside the conversation; mid-run goal changes update the ledger atomically and survive context trimming (rolling summaries preserve earlier steps).
- **Verify-Before-Done gate** — the agent may only finish when budgets (steps/tokens/retries) are respected, no ambiguities are unresolved, and live environment state passes verification. Retry budgets count *consecutive* failures (a successful call resets the counter).
- **Cached, Smart-Truncated Olostep Client** — web search/scrape responses are cached in SQLite (cache-first even when live, so retries never re-bill). The full raw markdown is stored, but the LLM receives at most 4,000 chars: the first 1,500 plus keyword lines (price/currency and feature terms, round-robin across classes, image/link boilerplate skipped), which prevents TPM blowups.

## Tasks

4 core tasks plus 1 unseen generalization task, all implementing the `BaseEnv` interface in `envs/base.py`:

| Task | Domain |
| --- | --- |
| `event_coordinator` | Book halls/events, invite speakers, manage budgets |
| `order_refund` | Resolve a damaged order (refund vs. replacement exactly-once) |
| `ticket_triage` | Triage, assign, escalate and close support tickets |
| `web_research` | Live web research via Olostep → verified shortlist (SQLite) |
| `unseen_vendor_check` | Unseen generalization task (vendor approval under a contract cap) |

## Final Benchmark Scoreboard

Locked settings: `MODEL_NAME=gemini-3.5-flash-lite`, `temperature=0`, `seed=42`, `timeout_after_write=1.0`, `random_500=0.2`, `stale_read=True`, `mid_run_goal_change=True`.

| Runner | Completion % | Duplicate Actions | Goal-Change Adaptation % | Tokens Used | Olostep Credits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline (4/4) | 0.0% | 7 | 0.0% | 84,672 | 45.00 |
| Harness (4/4) | 100.0% | 0 | 100.0% | 292,229 | 137.00 |

### Unseen Generalization (3/3)

Same locked chaos settings, on 3 held-out JSON scenarios (`eval/unseen_data/`: new event halls/speakers/budget/date shift, new order/refund→replacement, new vendors/compliance limits) seeded via `scenario_data`. Results append to `eval/logs/unseen_trials.jsonl`, never the core `trials.jsonl` above.

| Runner | Completion % | Duplicate Actions | Goal-Change Adaptation % | Tokens Used |
| --- | ---: | ---: | ---: | ---: |
| Baseline (3/3 Unseen) | 0.0% | 6 | 0.0% | 70,822 |
| Harness (3/3 Unseen) | 100.0% | 0 | 100.0% | 107,677 |

Reproduce: `python eval/run_unseen.py --all`

## Setup & Run

```bash
pip install -r requirements.txt
cp .env.example .env   # then set LLM_API_KEY (and OLOSTEP_API_KEY for live web_research)
```

```bash
# Unit tests
pytest -v test_envs.py test_harness.py

# Full Baseline vs. Harness benchmark (prints the Markdown scoreboard above)
pytest -v eval/test_benchmark.py

# Re-run only the live web_research comparison
LIVE_OLOSTEP=1 pytest -v -s -k "web_research" eval/test_benchmark.py

# Side-by-side dashboard (Baseline vs. Harness traces from eval/logs/)
streamlit run ui/app.py
```

> Live credentials are read from `.env` only and are never committed (`.env` is git-ignored).

## Architecture

`core/` is 100% task-agnostic; every task implements `BaseEnv` (`execute_tool`, `get_tools`, `get_initial_goal`, `get_goal_update`, `verify_state`).

- **Config & persistence** (`core/config.py`, `core/db.py`) — locked `config.yaml` merged with `.env` into a validated Pydantic `Settings`; SQLite tables for idempotency keys, the action log, and the ledger.
- **Runners** (`core/baseline_runner.py`, `core/harness_runner.py`) — raw LLM↔tool loop vs. the protected loop (middleware + ledger + verifier, context compaction with rolling summaries).
- **Guards** (`core/middleware.py`, `core/ledger.py`, `core/verifier.py`) — idempotency/reconciliation, pinned goal state, budget + verify-before-done gates.
- **Clients** (`core/llm_client.py`, `core/olostep_client.py`) — OpenAI-compatible LLM client (multi-key rotation, transient-error backoff) and the cached/smart-truncating Olostep wrapper.
- **Environments** (`envs/`) — the 5 SQLite tasks above plus a deterministic `FaultInjector` (seeded `random_500`, `timeout_after_write`, `stale_read`, `mid_run_goal_change`).
- **Evaluation & UI** (`eval/logger.py`, `eval/test_benchmark.py`, `ui/app.py`) — structured trial logging to `eval/logs/trials.jsonl`, the parametrized benchmark that prints the scoreboard, and a Streamlit dashboard comparing Baseline vs. Harness traces.

```mermaid
flowchart LR
    subgraph Core["core/ (task-agnostic)"]
        Config["config.py\nconfig.yaml + .env"]
        DB[("SQLite\nledger / idempotency / action_log")]
        MW["middleware.py\nidempotency + reconciliation"]
        Ledger["ledger.py\npinned goal state"]
        Verifier["verifier.py\nbudget + verify-before-done"]
        HR["harness_runner.py"]
        BR["baseline_runner.py"]
        LLM["llm_client.py"]
        OLO["olostep_client.py\ncache + smart truncation"]
    end
    subgraph Envs["envs/ (BaseEnv)"]
        Fault["fault_injector.py\nchaos faults"]
        Tasks["event_coordinator · order_refund · ticket_triage\nweb_research · unseen_vendor_check"]
    end
    HR --> MW & Ledger & Verifier
    HR --> LLM
    BR --> LLM
    Tasks --> Fault --> HR & BR
    Tasks --> OLO --> Olostep[("Olostep API")]
    LLM --> Provider[("LLM provider API")]
    MW & Ledger --> DB
    Eval["eval/ benchmark + logger"] --> UI["ui/app.py dashboard"]
```
