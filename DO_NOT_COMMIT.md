# Team Setup & Local-Only Configuration (`AI-02: Harness`)

This guide contains everything teammates need to set up the repo locally without committing secrets or generated files to GitHub.

> **Important:** Actual API keys are intentionally replaced with placeholders below so they can never be committed accidentally. Share real keys separately via a password manager or private channel, and rotate any key that was pasted into chat or logs.

## 1. Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Create `.env` (Never Commit This File)

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Fill in `.env` with your chosen provider:

### Option A: Google Gemini OpenAI-Compatible Endpoint (Current Setup)
```env
LLM_API_KEY=<YOUR_GOOGLE_AI_STUDIO_API_KEY>
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
MODEL_NAME=gemini-3.5-flash-lite
OLOSTEP_API_KEY=<YOUR_OLOSTEP_API_KEY>
```

> Notes:
> - `gemini-2.5-flash` returned `404` (deprecated for new users on this key); `gemini-3.5-flash-lite` worked, though free-tier RPM limits trigger `429` under rapid back-to-back benchmark runs.
> - `gemma-4-26b-a4b-it` and `gemma-4-31b-it` are also available on Google's endpoint (may return intermittent `503`s).

### Option B: NVIDIA NIM (`qwen/qwen4-35b-a3b`)
```env
LLM_API_KEY=<YOUR_NVIDIA_NIM_API_KEY>
LLM_BASE_URL=https://integrate.api.nvidia.com/v1
MODEL_NAME=qwen/qwen4-35b-a3b
OLOSTEP_API_KEY=<YOUR_OLOSTEP_API_KEY>
```

> Note: Works cleanly with tool calling and `enable_thinking=False`, though heavy multi-step runs can occasionally hit 45s read timeouts.

### Option C: OpenRouter or OpenAI
```env
LLM_API_KEY=<YOUR_API_KEY>
LLM_BASE_URL=https://openrouter.ai/api/v1   # Omit for default OpenAI
MODEL_NAME=<MODEL_ID>
OLOSTEP_API_KEY=<YOUR_OLOSTEP_API_KEY>
```

## 3. Where to Get API Keys
- **Google Gemini / Gemma:** Google AI Studio (`aistudio.google.com`)
- **NVIDIA NIM:** NVIDIA Build (`build.nvidia.com`)
- **Olostep (optional, for live `web_research` / `smoke_test.py`):** Olostep dashboard (`olostep.com`)

## 4. Locked Experiment Settings (`config.yaml`)

Keep these identical across teammates so Baseline vs. Harness benchmarks are comparable:

```yaml
model: "gpt-4o-mini"       # Overridden by MODEL_NAME in .env
temperature: 0
max_steps: 25
retry_limit: 3
db_path: "harness.db"
live_olostep: true         # eval/test_benchmark.py forces live_olostep=False for cached replay
```

## 5. Run & Verify

```bash
# 1. Verify LLM tool calling (+ Olostep scrape if OLOSTEP_API_KEY is set)
python3 smoke_test.py

# 2. Run offline environment & harness unit tests
pytest -v test_envs.py test_harness.py

# 3. Run Baseline vs. Harness benchmark scoreboard
pytest -v -s -rs eval/test_benchmark.py

# 4. Launch side-by-side Streamlit dashboard
streamlit run ui/app.py
```

## 6. Files That Must Stay Out of GitHub

Verify before committing:

```bash
git status --ignored -s
```

Ignored / local-only items:
- `.env` — local API keys & endpoint config
- `harness.db`, `*.db`, `*.db-shm`, `*.db-wal` — local SQLite DBs and Olostep cache
- `eval/logs/`, `eval/traces/`, `*.jsonl` — local benchmark trace logs
- `floorplan/` — generated local architecture map (self-ignored via `floorplan/.gitignore`)
- `.venv/`, `.pytest_cache/`, `__pycache__/`, `*.py[cod]`, `*.egg-info/` — Python environments & caches
