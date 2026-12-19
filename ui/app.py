"""Judge-ready 2-column Streamlit dashboard for AI-02: Harness."""

from __future__ import annotations

import importlib
import inspect
import sys
from pathlib import Path
from typing import Any, Callable

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import streamlit as st

from core.baseline_runner import run_baseline
from envs.base import FaultConfig
from eval.logger import TrialLogger, TrialResult

ENV_OPTIONS = [
    "event_coordinator",
    "order_refund",
    "ticket_triage",
    "unseen_vendor_check",
    "web_research",
    "unseen_vendor_check",
]
CONFIG_PATH = "config.yaml"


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
            "`core/harness_runner.py` is still a stub (`run_harness` is not implemented yet until merge).",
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


def _format_goal_change(value: bool | None) -> str:
    """Format goal_change_adapted for display."""
    if value is None:
        return "—"
    return "Yes" if value else "No"


def _render_scoreboard(
    baseline: dict[str, Any] | None,
    harness: dict[str, Any] | None,
) -> None:
    """Render the top Before / After st.metric scoreboard row."""
    st.subheader("Before / After Scoreboard")
    primary = harness if harness is not None else baseline

    c1, c2, c3, c4, c5 = st.columns(5)

    if primary is None:
        c1.metric("Completion", "—")
        c2.metric("Duplicate Actions", "—")
        c3.metric("Goal-Change Adapted", "—")
        c4.metric("Tokens Used", "—")
        c5.metric("Olostep Credits", "—")
        return

    # 1. Completion
    h_pass = bool(primary.get("passed"))
    comp_val = "PASS" if h_pass else "FAIL"
    comp_delta: str | None = None
    comp_color = "normal"
    if baseline is not None and harness is not None:
        b_pass = bool(baseline.get("passed"))
        base_lbl = "PASS" if b_pass else "FAIL"
        if h_pass == b_pass:
            comp_delta = f"Same as Baseline ({base_lbl})"
            comp_color = "off"
        elif h_pass and not b_pass:
            comp_delta = f"Beat Baseline ({base_lbl} → PASS)"
            comp_color = "normal"
        else:
            comp_delta = f"- Regressed vs Baseline ({base_lbl} → FAIL)"
            comp_color = "normal"
    c1.metric("Completion", comp_val, delta=comp_delta, delta_color=comp_color)

    # 2. Duplicate Actions
    dups_val = int(primary.get("duplicate_actions", 0) or 0)
    dups_delta: int | None = None
    if baseline is not None and harness is not None:
        dups_delta = dups_val - int(baseline.get("duplicate_actions", 0) or 0)
    c2.metric(
        "Duplicate Actions",
        dups_val,
        delta=dups_delta,
        delta_color="inverse" if dups_delta not in (None, 0) else "off",
    )

    # 3. Goal-Change Adapted
    h_gc = primary.get("goal_change_adapted")
    gc_val = _format_goal_change(h_gc)
    gc_delta: str | None = None
    gc_color = "off"
    if baseline is not None and harness is not None:
        b_gc = baseline.get("goal_change_adapted")
        base_gc_lbl = _format_goal_change(b_gc)
        if h_gc == b_gc or h_gc is None or b_gc is None:
            gc_delta = f"Baseline: {base_gc_lbl}"
            gc_color = "off"
        elif h_gc and not b_gc:
            gc_delta = "Beat Baseline (No → Yes)"
            gc_color = "normal"
        else:
            gc_delta = "- Regressed (Yes → No)"
            gc_color = "normal"
    c3.metric("Goal-Change Adapted", gc_val, delta=gc_delta, delta_color=gc_color)

    # 4. Tokens Used
    tokens_val = int(primary.get("tokens_used", 0) or 0)
    tokens_delta: int | None = None
    if baseline is not None and harness is not None:
        tokens_delta = tokens_val - int(baseline.get("tokens_used", 0) or 0)
    c4.metric(
        "Tokens Used",
        tokens_val,
        delta=tokens_delta,
        delta_color="inverse" if tokens_delta not in (None, 0) else "off",
    )

    # 5. Olostep Credits
    credits_val = float(primary.get("olostep_credits_used", 0.0) or 0.0)
    credits_delta: str | None = None
    credits_color = "off"
    if baseline is not None and harness is not None:
        diff = credits_val - float(baseline.get("olostep_credits_used", 0.0) or 0.0)
        if abs(diff) < 1e-9:
            credits_delta = "0.00 (tied)"
            credits_color = "off"
        else:
            credits_delta = f"{diff:+.2f}"
            credits_color = "inverse"
    c5.metric(
        "Olostep Credits",
        f"{credits_val:.2f}",
        delta=credits_delta,
        delta_color=credits_color,
    )


def _render_trace(record: dict[str, Any]) -> None:
    """Render summary banner, verification reasons, and step-by-step trace."""
    passed = bool(record.get("passed", False))
    status_badge = "✅ PASS" if passed else "❌ FAIL"
    st.caption(
        f"**{status_badge}** · Run `{record.get('run_id', '—')}` · "
        f"Seed `{record.get('seed', '—')}` · "
        f"Tool calls: `{record.get('tool_calls', 0)}` · "
        f"Duplicates: `{record.get('duplicate_actions', 0)}` · "
        f"Latency: `{record.get('latency_s', 0.0)}s` · "
        f"Live Olostep: `{record.get('live_olostep', False)}`"
    )

    reasons = record.get("reasons") or []
    if reasons:
        with st.expander("Verification Reasons", expanded=not passed):
            for reason in reasons:
                st.write(f"- {reason}")

    trace = record.get("trace") or []
    if not trace:
        st.info("No trace events recorded.")
        return

    for idx, event in enumerate(trace, start=1):
        event_type = event.get("type") or event.get("event") or "step"
        step_num = event.get("step", idx)

        if event_type in {"goal_change", "goal_update"}:
            version = event.get("goal_version")
            ver_suffix = f" (v{version})" if version is not None else ""
            st.warning(
                f"**Step {step_num} — Goal Change{ver_suffix}:** "
                f"{event.get('message', 'Environment goal updated.')}"
            )
            if event.get("updated_goal"):
                with st.expander(f"Step {step_num} · Updated Goal JSON"):
                    st.json(event["updated_goal"])
            continue

        if event_type == "verify_before_done":
            v_passed = bool(event.get("passed", False))
            v_badge = "PASS" if v_passed else "FAIL"
            with st.expander(
                f"Step {step_num} · Verify Before Done — [{v_badge}]",
                expanded=not v_passed,
            ):
                content = event.get("content")
                if content:
                    st.markdown(content)
                reasons = event.get("reasons") or []
                if reasons:
                    st.markdown("**Reasons**")
                    for reason in reasons:
                        st.write(f"- {reason}")
            continue

        if event_type == "final_message":
            with st.expander(f"Step {step_num} · Final Message", expanded=True):
                content = event.get("content") or "(empty)"
                st.markdown(content)
            continue

        tool_name = event.get("tool_name", "tool")
        result = event.get("result")
        error = event.get("error")
        if not error and isinstance(result, dict) and result.get("status") == "error":
            error = result.get("error") or result.get("message") or "error"
        is_error = bool(error) or (
            isinstance(result, dict) and result.get("status") == "error"
        )
        skipped_dup = bool(event.get("skipped_duplicate", False))
        if is_error:
            badge = "ERROR"
        elif skipped_dup:
            badge = "SKIPPED DUP"
        else:
            badge = "OK"
        header = f"Step {step_num} · `{tool_name}` — [{badge}]"

        with st.expander(header, expanded=is_error):
            if error:
                st.error(f"Error: {error}")
            meta_parts: list[str] = []
            if event.get("idempotency_key"):
                meta_parts.append(f"Key: `{str(event['idempotency_key'])[-16:]}`")
            if event.get("latency_ms") is not None:
                meta_parts.append(f"Latency: `{event['latency_ms']} ms`")
            if meta_parts:
                st.caption(" · ".join(meta_parts))
            st.markdown("**Arguments**")
            st.json(event.get("arguments", {}))
            st.markdown("**Result**")
            if isinstance(result, (dict, list)):
                st.json(result)
            else:
                st.write(result)


def main() -> None:
    """Render the 2-column Streamlit comparison dashboard."""
    st.set_page_config(
        page_title="AI-02: Harness — TECHNEX'26 Agentic Arena",
        layout="wide",
    )
    st.title("AI-02: Harness — TECHNEX'26 Agentic Arena")
    st.caption(
        "Side-by-side live comparison of a Raw Baseline agent vs. Harness-protected execution under deterministic chaos."
    )

    if "baseline_result" not in st.session_state:
        st.session_state["baseline_result"] = None
    if "harness_result" not in st.session_state:
        st.session_state["harness_result"] = None
    if "harness_notice" not in st.session_state:
        st.session_state["harness_notice"] = None

    # --- Top Controls Bar ---
    with st.container(border=True):
        ctrl1, ctrl2, ctrl3 = st.columns([2, 1, 1.5])
        with ctrl1:
            env_name = st.selectbox("Environment", ENV_OPTIONS, index=0)
        with ctrl2:
            seed = int(st.number_input("Seed", value=42, step=1))
        with ctrl3:
            live_olostep = st.toggle(
                "live_olostep (Live Olostep API)",
                value=False,
                help="Off = cached replay (default). Flip ON to call the live Olostep API for the judge demo.",
            )

        ch1, ch2, ch3, ch4, btn_col = st.columns([1.2, 1.1, 1, 1.3, 1.4])
        with ch1:
            timeout_after_write = st.checkbox("timeout_after_write", value=True)
        with ch2:
            random_500 = st.checkbox("random_500", value=True)
        with ch3:
            stale_read = st.checkbox("stale_read", value=True)
        with ch4:
            mid_run_goal_change = st.checkbox("mid_run_goal_change", value=True)
        with btn_col:
            run_clicked = st.button(
                "Run Comparison",
                type="primary",
                width="stretch",
            )

    if run_clicked:
        fault_config = FaultConfig(
            timeout_after_write=timeout_after_write,
            random_500=0.2 if random_500 else 0.0,
            stale_read=stale_read,
            mid_run_goal_change=mid_run_goal_change,
            seed=seed,
        )
        logger = TrialLogger()

        with st.spinner(f"Running Raw Baseline on `{env_name}` (seed={seed})..."):
            try:
                baseline_res = run_baseline(
                    env_name=env_name,
                    seed=seed,
                    fault_config=fault_config,
                    config_path=CONFIG_PATH,
                    live_olostep=live_olostep,
                    logger=logger,
                )
                st.session_state["baseline_result"] = baseline_res
            except Exception as exc:
                st.error(f"Baseline run failed: {exc}")

        run_harness_fn, stub_reason = _resolve_run_harness()
        if run_harness_fn is None:
            st.session_state["harness_result"] = None
            st.session_state["harness_notice"] = stub_reason
        else:
            with st.spinner(f"Running Harness Agent on `{env_name}` (seed={seed})..."):
                try:
                    harness_res = _invoke_harness(
                        run_harness_fn,
                        env_name=env_name,
                        seed=seed,
                        fault_config=fault_config,
                        live_olostep=live_olostep,
                        logger=logger,
                    )
                    st.session_state["harness_result"] = harness_res
                    st.session_state["harness_notice"] = None
                except NotImplementedError as exc:
                    st.session_state["harness_result"] = None
                    st.session_state["harness_notice"] = (
                        f"`core/harness_runner.py` raised `NotImplementedError`: {exc}"
                    )
                except Exception as exc:
                    st.session_state["harness_notice"] = None
                    st.error(f"Harness run failed: {exc}")

    baseline_record = _to_record(st.session_state.get("baseline_result"))
    harness_record = _to_record(st.session_state.get("harness_result"))

    # --- Top Before / After Scoreboard ---
    _render_scoreboard(baseline_record, harness_record)

    st.divider()

    # --- 2-Column Side-by-Side Live Trace ---
    left_col, right_col = st.columns(2)

    with left_col:
        st.subheader("Raw Baseline Agent")
        if baseline_record is None:
            st.info("Click **Run Comparison** to run the Raw Baseline agent.")
        else:
            _render_trace(baseline_record)

    with right_col:
        st.subheader("Harness Agent")
        harness_notice = st.session_state.get("harness_notice")
        if harness_record is not None:
            _render_trace(harness_record)
        elif harness_notice:
            st.warning(harness_notice)
        else:
            _, stub_reason = _resolve_run_harness()
            if stub_reason:
                st.info(stub_reason)
            else:
                st.info("Click **Run Comparison** to run the Harness agent.")

    st.divider()
    _render_history()


def _render_history() -> None:
    """Render aggregated Benchmark History from eval/logs/trials.db."""
    st.subheader("Benchmark History (`eval/logs/trials.db`)")
    try:
        trials = TrialLogger().load_all()
    except Exception as exc:
        st.caption(f"No history available yet ({exc}).")
        return

    if not trials:
        st.info("No logged trials yet. Run a comparison above to populate the history chart.")
        return

    base_rows = [t for t in trials if t.get("runner") == "baseline"]
    harn_rows = [t for t in trials if t.get("runner") == "harness"]

    def _rate(rows: list[dict[str, Any]]) -> float:
        return (sum(1 for r in rows if r.get("passed")) / len(rows) * 100.0) if rows else 0.0

    def _avg_dups(rows: list[dict[str, Any]]) -> float:
        return (sum(int(r.get("duplicate_actions", 0) or 0) for r in rows) / len(rows)) if rows else 0.0

    b_pass, h_pass = _rate(base_rows), _rate(harn_rows)
    b_dup, h_dup = _avg_dups(base_rows), _avg_dups(harn_rows)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Logged Runs", len(trials))
    m2.metric("Baseline Pass Rate", f"{b_pass:.0f}%", delta=f"{len(base_rows)} run(s)", delta_color="off")
    m3.metric("Harness Pass Rate", f"{h_pass:.0f}%", delta=f"{h_pass - b_pass:+.0f}% vs Baseline" if base_rows and harn_rows else None)
    m4.metric(
        "Avg Duplicates (Harness)",
        f"{h_dup:.2f}",
        delta=f"{h_dup - b_dup:+.2f} vs Baseline" if base_rows and harn_rows else None,
        delta_color="inverse" if base_rows and harn_rows and abs(h_dup - b_dup) > 1e-9 else "off",
    )

    chart_l, chart_r = st.columns(2)
    with chart_l:
        st.caption("Pass Rate (%) — Baseline vs. Harness")
        st.bar_chart({"Pass Rate (%)": {"Baseline": round(b_pass, 1), "Harness": round(h_pass, 1)}})
    with chart_r:
        st.caption("Avg Duplicate Actions — Lower is Better")
        st.bar_chart({"Avg Duplicates": {"Baseline": round(b_dup, 2), "Harness": round(h_dup, 2)}})

    with st.expander(f"All Logged Runs ({len(trials)})", expanded=False):
        table_rows = [
            {
                "Runner": t.get("runner"),
                "Env": t.get("env_name"),
                "Seed": t.get("seed"),
                "Passed": "PASS" if t.get("passed") else "FAIL",
                "Duplicates": t.get("duplicate_actions", 0),
                "Tool Calls": t.get("tool_calls", 0),
                "Tokens": t.get("tokens_used", 0),
                "Goal Adapted": _format_goal_change(t.get("goal_change_adapted")),
                "Latency (s)": t.get("latency_s", 0.0),
                "Run ID": t.get("run_id"),
            }
            for t in trials
        ]
        st.dataframe(table_rows, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
