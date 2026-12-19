"""Judge-ready Soft UI 2-column Streamlit dashboard for AI-02: Harness."""

from __future__ import annotations

import html
import importlib
import inspect
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import streamlit as st

from core.baseline_runner import run_baseline
from envs.base import FaultConfig
from eval.logger import TrialLogger, TrialResult, redact_secrets

CONFIG_PATH = "config.yaml"
TRIALS_JSONL_PATH = _REPO_ROOT / "eval" / "logs" / "trials.jsonl"

CORE_ENV_NAMES = (
    "event_coordinator",
    "order_refund",
    "ticket_triage",
    "web_research",
)

ENV_CHOICES: list[tuple[str, str]] = [
    ("event_coordinator", "Event Coordinator"),
    ("order_refund", "Order Refund"),
    ("ticket_triage", "Ticket Triage"),
    ("web_research", "Web Research"),
    ("unseen_vendor_check", "Vendor Check [Unseen Task]"),
]

ENV_DISPLAY_NAMES: dict[str, str] = dict(ENV_CHOICES)

_NEUMORPH_CSS = """
<style>
/* Hide default Streamlit chrome/footer for clean demo presentation */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header [data-testid="stDeployButton"] {display: none;}
.stAppDeployButton {display: none;}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2.5rem;
    max-width: 1380px;
}

/* Light raised neumorphic cards */
[data-testid="stMetric"],
[data-testid="stVerticalBlockBorderWrapper"] {
    background: #F0F2F6;
    border: 1px solid rgba(255, 255, 255, 0.6);
    border-radius: 20px;
    box-shadow: -6px -6px 16px #FFFFFF, 6px 6px 16px #D4DAE3;
}
[data-testid="stMetric"] {
    padding: 18px 20px;
}

/* Inset wells for inputs & trace rows */
[data-testid="stSidebar"] {
    border-right: 1px solid rgba(212, 218, 227, 0.7);
}
[data-testid="stSidebar"] .stSelectbox > div > div,
[data-testid="stSidebar"] .stNumberInput > div > div {
    background: #F0F2F6;
    border: 1px solid rgba(255, 255, 255, 0.5);
    border-radius: 14px !important;
    box-shadow: inset -3px -3px 8px #FFFFFF, inset 3px 3px 8px #D4DAE3;
}

/* Pill-shaped primary button with tactile inset press */
.stButton > button {
    border-radius: 9999px !important;
    font-weight: 600 !important;
    padding: 0.6rem 1.2rem !important;
    border: 1px solid rgba(255, 255, 255, 0.65) !important;
    box-shadow: -4px -4px 10px #FFFFFF, 4px 4px 10px #D4DAE3 !important;
    transition: box-shadow 150ms ease, transform 150ms ease !important;
}
.stButton > button:active {
    box-shadow: inset -3px -3px 8px rgba(255, 255, 255, 0.35), inset 3px 3px 8px rgba(63, 63, 70, 0.25) !important;
    transform: translateY(1px);
}
.stButton > button:focus-visible {
    outline: 3px solid #7B68EE !important;
    outline-offset: 2px !important;
}

@media (prefers-reduced-motion: reduce) {
    .stButton > button {
        transition: none !important;
        transform: none !important;
    }
}

/* Pastel chips & high-contrast status pills */
.chip {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 9999px;
    font-size: 0.78rem;
    font-weight: 600;
    margin-right: 8px;
    margin-bottom: 6px;
}
.chip-blue { background: #C8E0F4; color: #1E3A5F; }
.chip-pink { background: #F5E0E8; color: #6B2141; }

.pill {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 9999px;
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.015em;
    margin-right: 6px;
    vertical-align: middle;
}
.pill-pass { background: #D1FAE5; color: #065F46; border: 1px solid #6EE7B7; }
.pill-fail { background: #FEE2E2; color: #991B1B; border: 1px solid #FCA5A5; }
.pill-fault { background: #FEF3C7; color: #92400E; border: 1px solid #FCD34D; }
.pill-reconciled { background: #7B68EE; color: #FFFFFF; border: 1px solid #6A57E0; }
.pill-neutral { background: #E8ECF2; color: #3F3F46; border: 1px solid #CBD5E1; }

.verdict-card {
    background: #F0F2F6;
    border: 1px solid rgba(255, 255, 255, 0.6);
    border-radius: 20px;
    padding: 16px 18px;
    box-shadow: -6px -6px 16px #FFFFFF, 6px 6px 16px #D4DAE3;
    margin-bottom: 12px;
}
.verdict-meta {
    color: #52525B;
    font-size: 0.86rem;
    margin-top: 8px;
}
.step-row {
    background: #F0F2F6;
    border: 1px solid rgba(255, 255, 255, 0.55);
    border-radius: 14px;
    box-shadow: inset -3px -3px 8px #FFFFFF, inset 3px 3px 8px #D4DAE3;
    padding: 10px 14px;
    margin-bottom: 8px;
    font-size: 0.88rem;
    color: #3F3F46;
}
.hero-sub {
    color: #52525B;
    font-size: 0.96rem;
    margin-top: -0.35rem;
    margin-bottom: 0.9rem;
}
</style>
"""


def _pill(label: str, kind: str) -> str:
    """Return a safely escaped pastel HTML pill span."""
    safe_label = html.escape(label)
    safe_kind = kind if kind in {"pass", "fail", "fault", "reconciled", "neutral"} else "neutral"
    return f'<span class="pill pill-{safe_kind}">{safe_label}</span>'


def _to_record(result: TrialResult | dict[str, Any] | None) -> dict[str, Any] | None:
    """Normalize a TrialResult or dict into a plain dict for rendering."""
    if result is None:
        return None
    if isinstance(result, dict):
        return result
    return {
        "run_id": result.run_id,
        "timestamp": result.timestamp,
        "runner": result.runner,
        "env_name": result.env_name,
        "seed": result.seed,
        "passed": result.passed,
        "reasons": result.reasons,
        "duplicate_actions": result.duplicate_actions,
        "tool_calls": result.tool_calls,
        "tokens_used": result.tokens_used,
        "olostep_credits_used": result.olostep_credits_used,
        "goal_change_adapted": result.goal_change_adapted,
        "trace": result.trace,
        "fault_config": result.fault_config,
        "live_olostep": result.live_olostep,
        "latency_s": result.latency_s,
    }


def _trial_chaos_tier(rec: dict[str, Any]) -> int:
    """Rank trial preference: 2 = seed=42 full chaos, 1 = any full chaos, 0 = other."""
    fc = rec.get("fault_config") or {}
    if not isinstance(fc, dict):
        return 0
    is_full_chaos = bool(fc.get("mid_run_goal_change")) and (
        _safe_float(fc.get("timeout_after_write", 0.0)) > 0.0
    )
    if not is_full_chaos:
        return 0
    if _safe_int(rec.get("seed", fc.get("seed", -1)), -1) == 42:
        return 2
    return 1


def _load_latest_jsonl_scoreboard(
    jsonl_path: Path = TRIALS_JSONL_PATH,
) -> tuple[dict[tuple[str, str], dict[str, Any]], int]:
    """Load the best latest record per ``(runner, env_name)`` from ``eval/logs/trials.jsonl``.

    Prefers full-chaos ``seed=42`` runs (``mid_run_goal_change=True`` and
    ``timeout_after_write > 0``), then any full-chaos run, falling back to the
    latest record only when no chaos trial exists.
    """
    best: dict[tuple[str, str], tuple[int, dict[str, Any]]] = {}
    total_lines = 0
    if not jsonl_path.exists():
        return {}, 0
    try:
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and rec.get("runner") and rec.get("env_name"):
                key = (str(rec["runner"]), str(rec["env_name"]))
                tier = _trial_chaos_tier(rec)
                prev = best.get(key)
                if prev is None or tier >= prev[0]:
                    best[key] = (tier, rec)
                total_lines += 1
    except OSError:
        return {}, 0
    return {key: rec for key, (_, rec) in best.items()}, total_lines


def _resolve_run_harness() -> tuple[Callable[..., Any] | None, str | None]:
    """Return ``(run_harness_fn, None)`` if implemented, else ``(None, reason)``."""
    try:
        module = importlib.import_module("core.harness_runner")
    except ModuleNotFoundError:
        return None, "`core/harness_runner.py` is missing on this branch."

    fn = getattr(module, "run_harness", None)
    if fn is None or not callable(fn):
        return (
            None,
            "`core/harness_runner.py` is still a stub (`run_harness` not implemented).",
        )
    return fn, None


def _invoke_harness(
    fn: Callable[..., Any],
    env_name: str,
    seed: int,
    fault_config: FaultConfig,
    live_olostep: bool,
    logger: TrialLogger,
) -> TrialResult | dict[str, Any]:
    """Call ``run_harness`` with kwargs matching its signature."""
    kwargs: dict[str, Any] = {
        "env_name": env_name,
        "seed": seed,
        "fault_config": fault_config,
        "config_path": CONFIG_PATH,
        "live_olostep": live_olostep,
        "logger": logger,
    }
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(**kwargs)

    has_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if not has_var_kw:
        kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(**kwargs)


def _safe_int(value: Any, default: int = 0) -> int:
    """Safely convert numeric values to int, rejecting booleans, NaN, and Infinity."""
    if value is None or isinstance(value, bool):
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    return int(num)


def _safe_float(value: Any, default: float = 0.0) -> float:
    """Safely convert numeric values to float, rejecting booleans, NaN, and Infinity."""
    if value is None or isinstance(value, bool):
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    return num


def _format_goal_change(value: bool | None) -> str:
    """Format goal_change_adapted for display."""
    if value is None:
        return "—"
    return "Yes" if value else "No"


def _aggregate_runner(
    latest: dict[tuple[str, str], dict[str, Any]],
    runner: str,
    env_names: tuple[str, ...] = CORE_ENV_NAMES,
) -> dict[str, Any] | None:
    """Aggregate completion, duplicates, goal-change adaptation, tokens, and credits."""
    rows = [
        latest[(runner, env)]
        for env in env_names
        if (runner, env) in latest
    ]
    if not rows:
        return None
    total = len(rows)
    passed_count = sum(1 for r in rows if r.get("passed"))
    completion_pct = 100.0 * passed_count / total
    duplicates = sum(_safe_int(r.get("duplicate_actions", 0)) for r in rows)
    gc_rows = [r for r in rows if r.get("goal_change_adapted") is not None]
    gc_pct = (
        100.0 * sum(1 for r in gc_rows if bool(r.get("goal_change_adapted"))) / len(gc_rows)
        if gc_rows
        else None
    )
    tokens = sum(_safe_int(r.get("tokens_used", 0)) for r in rows)
    credits = sum(_safe_float(r.get("olostep_credits_used", 0.0)) for r in rows)
    return {
        "count": total,
        "passed_count": passed_count,
        "completion_pct": completion_pct,
        "duplicates": duplicates,
        "gc_pct": gc_pct,
        "tokens": tokens,
        "credits": credits,
    }


def _style_status_cell(val: Any) -> str:
    """Apply high-contrast pastel pill colors to PASS / FAIL table cells."""
    text = str(val).strip().upper()
    if text == "PASS":
        return "background-color: #D1FAE5; color: #065F46; font-weight: 700;"
    if text == "FAIL":
        return "background-color: #FEE2E2; color: #991B1B; font-weight: 700;"
    return ""


def _render_top_scoreboard() -> None:
    """Render instant top 4-card KPI scoreboard from eval/logs/trials.jsonl."""
    latest, _ = _load_latest_jsonl_scoreboard()
    st.subheader("Benchmark Scoreboard")
    st.caption(
        "Reflects the latest logged suite from `eval/logs/trials.jsonl` (zero API calls — independent of the sidebar Live Olostep toggle)."
    )
    if not latest:
        st.info(
            "No logged benchmark runs in `eval/logs/trials.jsonl` yet. "
            "Run `pytest -v -s -rs eval/test_benchmark.py` or click **Run Live Comparison** in the sidebar."
        )
        return

    base = _aggregate_runner(latest, "baseline")
    harn = _aggregate_runner(latest, "harness")
    primary = harn or base
    if primary is None:
        all_envs = tuple(sorted({env for (_, env) in latest.keys()}))
        base = _aggregate_runner(latest, "baseline", env_names=all_envs)
        harn = _aggregate_runner(latest, "harness", env_names=all_envs)
        primary = harn or base
    if primary is None:
        st.info("No recognized baseline or harness runs found in `eval/logs/trials.jsonl` yet.")
        return

    c1, c2, c3, c4 = st.columns(4)

    # 1. Tasks Passed / Completion % (higher = green, 0 = neutral)
    comp_val = primary["completion_pct"]
    comp_delta = None
    comp_color = "off"
    if base and harn:
        diff = harn["completion_pct"] - base["completion_pct"]
        comp_delta = f"{diff:+.1f}% vs Baseline"
        comp_color = "normal" if abs(diff) > 1e-9 else "off"
    c1.metric(
        f"Completion ({primary['passed_count']}/{primary['count']} passed)",
        f"{comp_val:.1f}%",
        delta=comp_delta,
        delta_color=comp_color,
    )

    # 2. Duplicate Actions (lower = green, 0 = neutral)
    dup_val = primary["duplicates"]
    dup_delta = None
    dup_color = "off"
    if base and harn:
        diff = harn["duplicates"] - base["duplicates"]
        dup_delta = f"{diff:+d} vs Baseline"
        dup_color = "inverse" if diff != 0 else "off"
    c2.metric(
        "Duplicate Actions",
        dup_val,
        delta=dup_delta,
        delta_color=dup_color,
    )

    # 3. Goal-Change Adaptation % (higher = green, 0 = neutral)
    gc_val = primary["gc_pct"]
    gc_display = f"{gc_val:.1f}%" if gc_val is not None else "—"
    gc_delta = None
    gc_color = "off"
    if base and harn and base["gc_pct"] is not None and harn["gc_pct"] is not None:
        diff = harn["gc_pct"] - base["gc_pct"]
        gc_delta = f"{diff:+.1f}% vs Baseline"
        gc_color = "normal" if abs(diff) > 1e-9 else "off"
    c3.metric(
        "Goal-Change Adaptation %",
        gc_display,
        delta=gc_delta,
        delta_color=gc_color,
    )

    # 4. Olostep Credits (lower = green, 0 = neutral)
    cr_val = primary["credits"]
    cr_delta = None
    cr_color = "off"
    if base and harn:
        diff = harn["credits"] - base["credits"]
        cr_delta = f"{diff:+.2f} vs Baseline"
        cr_color = "inverse" if abs(diff) > 1e-9 else "off"
    c4.metric(
        "Olostep Credits",
        f"{cr_val:.2f}",
        delta=cr_delta,
        delta_color=cr_color,
    )

    # Compact per-task table
    env_order = list(CORE_ENV_NAMES)
    extra_envs = sorted(
        {env for (_, env) in latest.keys() if env not in CORE_ENV_NAMES}
    )
    table_rows: list[dict[str, Any]] = []
    for env_name in [*env_order, *extra_envs]:
        b = latest.get(("baseline", env_name))
        h = latest.get(("harness", env_name))
        if not b and not h:
            continue
        label = ENV_DISPLAY_NAMES.get(env_name, env_name.replace("_", " ").title())
        table_rows.append(
            {
                "Task": label,
                "Baseline": ("PASS" if b.get("passed") else "FAIL") if b else "—",
                "Base Dups": str(_safe_int(b.get("duplicate_actions", 0))) if b else "—",
                "Base GC": _format_goal_change(b.get("goal_change_adapted")) if b else "—",
                "Harness": ("PASS" if h.get("passed") else "FAIL") if h else "—",
                "Harness Dups": str(_safe_int(h.get("duplicate_actions", 0))) if h else "—",
                "Harness GC": _format_goal_change(h.get("goal_change_adapted")) if h else "—",
                "Credits (B/H)": (
                    f"{_safe_float(b.get('olostep_credits_used', 0.0)):.2f}" if b else "—"
                )
                + " / "
                + (
                    f"{_safe_float(h.get('olostep_credits_used', 0.0)):.2f}" if h else "—"
                ),
            }
        )
    if table_rows:
        try:
            import pandas as pd

            df = pd.DataFrame(table_rows)
            styled = df.style.map(_style_status_cell, subset=["Baseline", "Harness"])
            st.dataframe(styled, width="stretch", hide_index=True)
        except Exception:
            st.dataframe(table_rows, width="stretch", hide_index=True)


def _classify_tool_event(event: dict[str, Any]) -> tuple[str, str]:
    """Return ``(badge_label, pill_kind)`` for a tool call trace entry."""
    result = event.get("result")
    err = event.get("error")
    if not err and isinstance(result, dict) and result.get("status") == "error":
        err = result.get("error") or result.get("message") or "error"
    err_upper = str(err or "").upper()
    skipped_dup = bool(event.get("skipped_duplicate", False))

    if isinstance(result, dict) and result.get("reconciled"):
        return "🔄 RECONCILED", "reconciled"
    if skipped_dup:
        return "⏭️ SKIPPED DUP", "reconciled"
    if err_upper == "RECONCILE_REQUIRED" or (
        isinstance(result, dict) and result.get("blocked_blind_retry")
    ):
        return "🛡️ BLOCKED RETRY", "fault"
    if err_upper in {"TIMEOUT_GATEWAY_504", "INTERNAL_500"} or (
        isinstance(result, dict) and result.get("reconcile_required")
    ):
        return "⚠️ FAULT", "fault"
    if err:
        return "❌ ERROR", "fail"
    return "OK", "pass"


def _render_trace(record: dict[str, Any]) -> None:
    """Render Light Neumorphism verdict card and non-redundant collapsible trace."""
    passed = bool(record.get("passed", False))
    verdict_pill = _pill("PASS" if passed else "FAIL", "pass" if passed else "fail")
    dups = _safe_int(record.get("duplicate_actions", 0))
    dup_pill = _pill(
        f"{dups} DUPLICATE{'S' if dups != 1 else ''}",
        "pass" if dups == 0 else "fail",
    )
    gc_raw = record.get("goal_change_adapted")
    gc_pill = _pill(
        f"GOAL ADAPT: {_format_goal_change(gc_raw)}",
        "pass" if gc_raw is True else ("fail" if gc_raw is False else "neutral"),
    )

    run_id = html.escape(str(record.get("run_id", "—")))
    tokens = _safe_int(record.get("tokens_used", 0))
    calls = _safe_int(record.get("tool_calls", 0))
    latency = _safe_float(record.get("latency_s", 0.0))
    credits = _safe_float(record.get("olostep_credits_used", 0.0))

    st.markdown(
        f'<div class="verdict-card">'
        f'{verdict_pill}{dup_pill}{gc_pill}'
        f'<div class="verdict-meta">'
        f'Run <code>{run_id}</code> · '
        f'Calls: <b>{calls}</b> · '
        f'Tokens: <b>{tokens:,}</b> · '
        f'Credits: <b>{credits:.2f}</b> · '
        f'Latency: <b>{latency:.1f}s</b>'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    reasons = redact_secrets(record.get("reasons") or [])
    if reasons:
        with st.expander(f"Verification Reasons ({len(reasons)})", expanded=not passed):
            for reason in reasons:
                st.text(f"- {reason}")

    trace = redact_secrets(record.get("trace") or [])
    if not trace:
        st.info("No trace events recorded.")
        return

    fault_count = 0
    goal_update_count = 0
    reconcile_count = 0
    for event in trace:
        etype = event.get("type") or event.get("event") or "step"
        if etype in {"goal_change", "goal_update"}:
            goal_update_count += 1
            continue
        if not event.get("tool_name"):
            continue
        badge, _ = _classify_tool_event(event)
        if "FAULT" in badge or "ERROR" in badge or "BLOCKED" in badge:
            fault_count += 1
        if "RECONCILED" in badge or "SKIPPED" in badge:
            reconcile_count += 1

    parts = [f"{calls} tries"]
    if fault_count:
        parts.append(f"{fault_count} fault{'s' if fault_count != 1 else ''}")
    if reconcile_count:
        parts.append(f"{reconcile_count} reconciled")
    if goal_update_count:
        parts.append(f"{goal_update_count} goal update{'s' if goal_update_count != 1 else ''}")

    with st.expander(f"Tries & Details ({' · '.join(parts)})", expanded=False):
        for idx, event in enumerate(trace, start=1):
            event_type = event.get("type") or event.get("event") or "step"
            step_num_raw = event.get("step", idx)
            step_num_html = html.escape(str(step_num_raw))

            if event_type in {"goal_change", "goal_update"}:
                version = event.get("goal_version")
                ver_suffix = f" v{html.escape(str(version))}" if version is not None else ""
                msg = html.escape(str(event.get("message") or "Environment goal updated."))
                st.markdown(
                    f'<div class="step-row">'
                    f'{_pill("🎯 GOAL UPDATE" + ver_suffix, "fault")}'
                    f'<b>Step {step_num_html}</b> — {msg}</div>',
                    unsafe_allow_html=True,
                )
                if event.get("updated_goal"):
                    with st.expander("View JSON", expanded=False):
                        st.json(event["updated_goal"])
                continue

            if event_type == "verify_before_done":
                v_passed = bool(event.get("passed", False))
                v_label = "✅ VERIFY GATE" if v_passed else "⛔ VERIFY GATE"
                v_pill = _pill(v_label, "pass" if v_passed else "fault")
                v_status = "passed" if v_passed else "blocked exit"
                st.markdown(
                    f'<div class="step-row">{v_pill}<b>Step {step_num_html}</b> — Verify-Before-Done {v_status}</div>',
                    unsafe_allow_html=True,
                )
                details = event.get("reasons") or []
                if details or event.get("content"):
                    with st.expander("View details", expanded=False):
                        for r in details:
                            st.text(f"- {r}")
                        if event.get("content"):
                            st.text(str(event["content"]))
                continue

            if event_type == "final_message":
                content = str(event.get("content") or "").strip()
                if content:
                    preview = html.escape(content[:140] + ("…" if len(content) > 140 else ""))
                    st.markdown(
                        f'<div class="step-row">{_pill("FINAL", "neutral")}<b>Step {step_num_html}</b> — {preview}</div>',
                        unsafe_allow_html=True,
                    )
                continue

            tool_name = str(event.get("tool_name") or "").strip()
            if not tool_name:
                continue

            badge_label, pill_kind = _classify_tool_event(event)
            err = event.get("error")
            result = event.get("result")
            if not err and isinstance(result, dict) and result.get("status") == "error":
                err = result.get("error") or result.get("message")
            suffix = f" — <code>{html.escape(str(err))}</code>" if err else ""
            latency_ms = event.get("latency_ms")
            lat_txt = f" · {html.escape(str(latency_ms))} ms" if latency_ms is not None else ""

            st.markdown(
                f'<div class="step-row">'
                f'{_pill(badge_label, pill_kind)}'
                f'<b>Step {step_num_html}</b> · <code>{html.escape(tool_name)}</code>{suffix}'
                f'<span style="color:#475569;font-size:0.8rem;">{lat_txt}</span></div>',
                unsafe_allow_html=True,
            )

            args = event.get("arguments")
            if args or result is not None:
                with st.expander("View JSON", expanded=False):
                    if args:
                        st.markdown("**Arguments**")
                        st.json(args)
                    if result is not None:
                        st.markdown("**Result**")
                        if isinstance(result, (dict, list)):
                            st.json(result)
                        else:
                            st.text(str(result))


def _render_labeled_bar_chart(
    title: str,
    base_val: float,
    harn_val: float,
    colors: tuple[str, str],
    y_domain: tuple[float, float] | None = None,
    fmt: str = ".1f",
) -> None:
    """Render a clean Altair bar chart with distinct colors, horizontal labels, and value text."""
    st.caption(title)
    try:
        import altair as alt
        import pandas as pd

        data = pd.DataFrame(
            [
                {"Runner": "Baseline", "Value": round(base_val, 2), "Label": f"{base_val:{fmt}}"},
                {"Runner": "Harness", "Value": round(harn_val, 2), "Label": f"{harn_val:{fmt}}"},
            ]
        )
        y_enc = (
            alt.Y("Value:Q", title=None, scale=alt.Scale(domain=list(y_domain)))
            if y_domain is not None
            else alt.Y("Value:Q", title=None, scale=alt.Scale(domainMin=0))
        )
        base_chart = alt.Chart(data).encode(
            x=alt.X("Runner:N", title=None, sort=["Baseline", "Harness"], axis=alt.Axis(labelAngle=0)),
            y=y_enc,
        )
        bars = base_chart.mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8, size=68).encode(
            color=alt.Color(
                "Runner:N",
                scale=alt.Scale(domain=["Baseline", "Harness"], range=list(colors)),
                legend=None,
            )
        )
        labels = base_chart.mark_text(dy=-8, fontWeight="bold", color="#3F3F46").encode(
            text="Label:N"
        )
        st.altair_chart(
            (bars + labels).properties(height=230).configure_view(stroke=None),
            width="stretch",
        )
    except Exception:
        st.bar_chart({title: {"Baseline": round(base_val, 2), "Harness": round(harn_val, 2)}})


def _render_history() -> None:
    """Render Benchmark History from eval/logs/trials.db with fixed charts and styled table."""
    try:
        trials = TrialLogger().load_all()
    except Exception:
        return
    if not trials:
        return

    with st.expander(f"Benchmark History ({len(trials)} logged runs)", expanded=False):
        base_rows = [t for t in trials if t.get("runner") == "baseline"]
        harn_rows = [t for t in trials if t.get("runner") == "harness"]

        def _rate(rows: list[dict[str, Any]]) -> float:
            return (sum(1 for r in rows if r.get("passed")) / len(rows) * 100.0) if rows else 0.0

        def _avg_dups(rows: list[dict[str, Any]]) -> float:
            return (sum(_safe_int(r.get("duplicate_actions", 0)) for r in rows) / len(rows)) if rows else 0.0

        if base_rows and harn_rows:
            chart_l, chart_r = st.columns(2)
            with chart_l:
                _render_labeled_bar_chart(
                    "Pass Rate (%) — Baseline vs. Harness",
                    _rate(base_rows),
                    _rate(harn_rows),
                    colors=("#94A3B8", "#7B68EE"),
                    y_domain=(0, 100),
                    fmt=".1f",
                )
            with chart_r:
                _render_labeled_bar_chart(
                    "Avg Duplicate Actions — Lower is Better",
                    _avg_dups(base_rows),
                    _avg_dups(harn_rows),
                    colors=("#E11D48", "#059669"),
                    y_domain=None,
                    fmt=".2f",
                )
        else:
            st.caption("Run both Baseline and Harness to populate the comparison bar charts.")

        table_rows = [
            {
                "Runner": str(t.get("runner", "")).capitalize(),
                "Task": ENV_DISPLAY_NAMES.get(str(t.get("env_name", "")), str(t.get("env_name", "")).replace("_", " ").title()),
                "Seed": _safe_int(t.get("seed", 0)),
                "Status": "PASS" if t.get("passed") else "FAIL",
                "Duplicates": _safe_int(t.get("duplicate_actions", 0)),
                "Tokens": f"{_safe_int(t.get('tokens_used', 0)):,}",
                "Credits": f"{_safe_float(t.get('olostep_credits_used', 0.0)):.2f}",
                "Goal Adapted": _format_goal_change(t.get("goal_change_adapted")),
                "Latency (s)": f"{_safe_float(t.get('latency_s', 0.0)):.1f}",
            }
            for t in trials
        ]
        try:
            import pandas as pd

            df = pd.DataFrame(table_rows)
            styled = df.style.map(_style_status_cell, subset=["Status"])
            st.dataframe(styled, width="stretch", hide_index=True)
        except Exception:
            st.dataframe(table_rows, width="stretch", hide_index=True)


def main() -> None:
    """Render the Light Neumorphism 2-column Streamlit comparison dashboard."""
    st.set_page_config(
        page_title="AI-02: Harness — TECHNEX'26 Agentic Arena",
        layout="wide",
    )
    st.markdown(_NEUMORPH_CSS, unsafe_allow_html=True)

    st.title("AI-02: Harness")
    st.markdown(
        '<div class="hero-sub">Reusable, task-agnostic execution harness under deterministic chaos</div>'
        '<div>'
        '<span class="chip chip-blue">TECHNEX\'26 · Agentic Arena</span>'
        '<span class="chip chip-pink">Locked Config · Seeded Chaos</span>'
        '</div>',
        unsafe_allow_html=True,
    )

    if "baseline_result" not in st.session_state:
        st.session_state["baseline_result"] = None
    if "harness_result" not in st.session_state:
        st.session_state["harness_result"] = None
    if "harness_notice" not in st.session_state:
        st.session_state["harness_notice"] = None

    # --- Sidebar Controls ---
    with st.sidebar:
        st.header("Run Controls")
        labels = [label for _, label in ENV_CHOICES]
        selected_idx = st.selectbox(
            "Task Environment",
            range(len(ENV_CHOICES)),
            format_func=lambda i: labels[i],
            index=0,
        )
        env_name = ENV_CHOICES[selected_idx][0]
        seed = int(st.number_input("Seed", min_value=0, max_value=2147483647, value=42, step=1))

        st.markdown("**Chaos Faults**")
        chaos_mode = st.toggle(
            "Chaos Mode",
            value=True,
            help="Master switch. Turn OFF to run both agents cleanly with zero injected faults.",
        )
        timeout_after_write = st.checkbox(
            "Timeout After Write (504 once)",
            value=True,
            disabled=not chaos_mode,
        )
        random_500 = st.checkbox(
            "Random 500s (20% rate)",
            value=True,
            disabled=not chaos_mode,
        )
        stale_read = st.checkbox(
            "Stale Read",
            value=True,
            disabled=not chaos_mode,
        )
        mid_run_goal_change = st.checkbox(
            "Mid-Run Goal Change",
            value=True,
            disabled=not chaos_mode,
        )

        st.markdown("**Web Data**")
        live_olostep = st.toggle(
            "Live Olostep API",
            value=False,
            help="Off = cached replay (default). On = live Olostep API (cache-first).",
        )

        st.divider()
        run_clicked = st.button(
            "Run Live Comparison",
            type="primary",
            width="stretch",
        )

    # --- Sequential Live Execution (avoids free-tier 429 bursts) ---
    if run_clicked:
        st.session_state["baseline_result"] = None
        st.session_state["harness_result"] = None
        st.session_state["harness_notice"] = None
        base_ok = False
        fault_config = FaultConfig(
            timeout_after_write=1.0 if (chaos_mode and timeout_after_write) else 0.0,
            random_500=0.2 if (chaos_mode and random_500) else 0.0,
            stale_read=chaos_mode and stale_read,
            mid_run_goal_change=chaos_mode and mid_run_goal_change,
            seed=seed,
        )
        logger = TrialLogger()

        with st.status(f"Running comparison on `{env_name}` (seed={seed})...", expanded=True) as status:
            st.write("1/2 Running **Raw Baseline**...")
            try:
                st.session_state["baseline_result"] = run_baseline(
                    env_name=env_name,
                    seed=seed,
                    fault_config=fault_config,
                    config_path=CONFIG_PATH,
                    live_olostep=live_olostep,
                    logger=logger,
                )
                base_ok = True
            except Exception as exc:
                st.error(f"Baseline run failed: {redact_secrets(str(exc))}")

            run_harness_fn, stub_reason = _resolve_run_harness()
            if run_harness_fn is None:
                st.session_state["harness_result"] = None
                st.session_state["harness_notice"] = stub_reason
                status.update(label="Baseline finished; Harness unavailable.", state="error")
            else:
                st.write("2/2 Running **Harness**...")
                try:
                    st.session_state["harness_result"] = _invoke_harness(
                        run_harness_fn,
                        env_name=env_name,
                        seed=seed,
                        fault_config=fault_config,
                        live_olostep=live_olostep,
                        logger=logger,
                    )
                    st.session_state["harness_notice"] = None
                    if base_ok:
                        status.update(label="Comparison complete.", state="complete")
                    else:
                        status.update(label="Harness finished; Baseline failed.", state="error")
                except Exception as exc:
                    st.session_state["harness_notice"] = None
                    st.error(f"Harness run failed: {redact_secrets(str(exc))}")
                    status.update(label="Comparison finished with an error.", state="error")

    # --- Instant Top Scoreboard (Zero API Calls) ---
    _render_top_scoreboard()

    st.divider()

    # --- Side-by-Side Comparison (preload latest logged trace if none run live yet) ---
    st.subheader("Side-by-Side Execution Trace")
    st.caption(
        "⚠️ **FAULT** = intentionally injected chaos (e.g. `TIMEOUT_GATEWAY_504` / `INTERNAL_500`) · "
        "🔄 **RECONCILED** = duplicate blocked or confirmed from DB · "
        "🎯 **GOAL UPDATE** = mid-run constraint change · "
        "✅ **VERIFY GATE** = live DB check before exit"
    )
    baseline_record = _to_record(st.session_state.get("baseline_result"))
    harness_record = _to_record(st.session_state.get("harness_result"))
    preloaded_label: str | None = None
    if baseline_record is None and harness_record is None:
        latest_all, _ = _load_latest_jsonl_scoreboard()
        b_pre = latest_all.get(("baseline", env_name))
        h_pre = latest_all.get(("harness", env_name))
        if b_pre or h_pre:
            baseline_record = b_pre
            harness_record = h_pre
            preloaded_label = ENV_DISPLAY_NAMES.get(env_name, env_name)
    if preloaded_label:
        st.caption(
            f"Showing latest logged trace for **{preloaded_label}** from `eval/logs/trials.jsonl` "
            "(click **Run Live Comparison** in the sidebar to run fresh)."
        )

    left_col, right_col = st.columns(2)
    with left_col:
        st.markdown("#### Raw Baseline")
        if baseline_record is None:
            st.info("Click **Run Live Comparison** in the sidebar to inspect a live Baseline run.")
        else:
            _render_trace(baseline_record)

    with right_col:
        st.markdown("#### Harness")
        harness_notice = st.session_state.get("harness_notice")
        if harness_record is not None:
            _render_trace(harness_record)
        elif harness_notice:
            st.warning(harness_notice)
        else:
            st.info("Click **Run Live Comparison** in the sidebar to inspect a live Harness run.")

    st.divider()
    _render_history()


if __name__ == "__main__":
    main()
