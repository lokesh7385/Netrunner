# AI-02: Harness

A minimal, task-agnostic Python execution harness designed to help LLM agents reliably complete unfamiliar multi-step tasks under faults (timeouts after write, ambiguous tool responses, random HTTP 500s, and mid-run goal changes).

> **Status: Core Harness, 5 Environments, Benchmark Suite & Streamlit UI Implemented.** Includes `Ledger`, `ToolMiddleware` (idempotency + scoped reconciliation), `Verifier` (budget, retry, and ambiguity gates), `BaselineRunner` vs. `HarnessRunner`, deterministic `FaultInjector`, 5 SQLite environments (`event_coordinator`, `order_refund`, `ticket_triage`, `unseen_vendor_check`, `web_research` with Olostep caching), `eval/test_benchmark.py`, and the 2-column Streamlit dashboard (`ui/app.py`).

![AI-02: Harness Architecture Banner](docs/screenshots/architecture-banner.jpg)

## Quickstart

1. **Create a virtual environment and install dependencies**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure credentials**
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and set `LLM_API_KEY` (plus optional `LLM_BASE_URL` for OpenRouter or another OpenAI-compatible endpoint, optional `MODEL_NAME` to override `model` in `config.yaml`, and optional `OLOSTEP_API_KEY` to enable live Olostep scraping in `smoke_test.py`).

3. **Run the smoke test**
   ```bash
   python3 smoke_test.py
   ```
   Calls `LLMClient` with one dummy tool (`ping_service`) using the locked settings from `config.yaml` and prints the parsed JSON tool call plus token usage.

## Locked Experiment Settings (`config.yaml`)

Baseline and Harness runs share the exact same configuration loaded into a Pydantic `Settings` model (`core/config.py`):

| Key | Value | Purpose |
| --- | --- | --- |
| `model` | `gpt-4o-mini` | Default model (overridden by non-empty `MODEL_NAME` in `.env`) |
| `temperature` | `0` | Locked deterministic sampling |
| `max_steps` | `25` | Hard step limit per episode |
| `retry_limit` | `3` | Retry cap for transient failures |
| `db_path` | `harness.db` | Local SQLite database path |
| `live_olostep` | `true` | Set `false` to replay cached Olostep responses without spending credits |

## Benchmark & UI Commands

- **Exact benchmark run command** (currently skipped placeholder for Step 5):
  ```bash
  pytest eval/test_benchmark.py -v
  ```
- **Side-by-side comparison UI** (placeholder for Step 6):
  ```bash
  streamlit run ui/app.py
  ```

## Architecture / Floorplan

`core/` is **100% task-agnostic** — no domain or event-booking logic lives inside it. Every task implements the abstract `BaseEnv` interface in `envs/base.py`.

### Subsystems & Modules

- **Configuration & Persistence (`core/config.py`, `core/db.py`)**: Merges locked `config.yaml` parameters with `.env` credentials into a validated Pydantic model and initializes three SQLite tables: `idempotency_keys`, `action_log`, and `ledger`.
- **LLM & Web Wrappers (`core/llm_client.py`, `core/olostep_client.py`)**: Thin OpenAI-compatible client (supports OpenRouter via `LLM_BASE_URL`) returning normalized tool calls (`ParsedToolCall`) and `TokenUsage`, plus an Olostep wrapper (`web_search`, `web_scrape`) with SQLite response caching (`olostep_cache`) and `credits_consumed` tracking.
- **Safety & Execution Loops (`core/ledger.py`, `core/middleware.py`, `core/verifier.py`, `core/baseline_runner.py`, `core/harness_runner.py`)**: Stubs for the Pinned State & Goal Ledger, deterministic idempotency and reconcile-on-ambiguity middleware, verify-before-done gate, and Raw Baseline vs. Harness runners.
- **Task Environments (`envs/`)**: Working `BaseEnv`, `ToolSpec`, `FaultConfig`, and `GoalChangeEvent` contract (`envs/base.py`), plus stubs for `FaultInjector`, `EventCoordinatorEnv`, `OrderRefundEnv`, `TicketTriageEnv`, and `WebResearchEnv`.
- **Evaluation (`eval/`)**: `TraceLogger` scoreboard schema (`tokens_used`, `duplicate_actions`, `olostep_credits_used`, `total_calls`, `passed`) and placeholder `pytest` benchmark suite.
- **UI (`ui/app.py`)**: Placeholder 2-column Streamlit app comparing Raw Baseline vs. Harness traces.
- **External Services**: OpenAI-compatible LLM provider API (via `openai` SDK), Olostep web search/scrape API (via `olostep` SDK), and local SQLite file (`harness.db`).

### Architecture Diagram

```mermaid
flowchart LR
    Smoke["smoke_test.py"] --> Config["core/config.py\n(config.yaml + .env)"]
    Smoke --> LLM["core/llm_client.py"]
    Smoke --> EnvBase["envs/base.py\n(ToolSpec / FaultConfig)"]

    subgraph Core["core/ (100% Task-Agnostic)"]
        Config
        DB["core/db.py\n(SQLite: idempotency_keys, action_log, ledger)"]
        LLM
        Ledger["core/ledger.py (stub)"]
        MW["core/middleware.py (stub)"]
        Verifier["core/verifier.py (stub)"]
        Runners["baseline_runner / harness_runner (stubs)"]
    end

    subgraph Envs["envs/"]
        EnvBase
        Fault["fault_injector.py (stub)"]
        Tasks["event_coordinator / order_refund / ticket_triage (stubs)"]
    end

    LLM --> Provider[("LLM Provider API\n(OpenAI / OpenRouter)")]
    DB --> SQLite[("Local SQLite\nharness.db")]
    Eval["eval/\nlogger & test_benchmark (stubs)"] --> SQLite
    UI["ui/app.py\nStreamlit (stub)"] --> Eval
```

### Interactive Floorplan Map

This repository includes an interactive codebase map generated with Floorplan (ignored by git via `floorplan/.gitignore` by default):

- Open `floorplan/index.html` in a browser to explore modules, file descriptions, dependencies, and the guided **Smoke test tool call** flow.
- To rebuild after code changes:
  ```bash
  node ~/.gemini/config/plugins/floorplan/skills/floorplan/scripts/refresh.mjs .
  ```
