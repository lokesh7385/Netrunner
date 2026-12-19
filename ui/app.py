"""Placeholder 2-column Streamlit comparison app: Raw vs. Harness (Step 6 stub)."""

import streamlit as st


def main() -> None:
    """Render side-by-side Baseline vs. Harness run viewer.

    TODO (Step 6):
        - Load run traces from SQLite / JSONL.
        - Display task selector, fault config, and pass/duplicate/token metrics.
        - Render step-by-step tool calls, retries, ledger updates, and verifier checks.
    """
    st.set_page_config(page_title="AI-02: Harness", layout="wide")
    st.title("AI-02: Harness — Raw vs. Harness")

    left_col, right_col = st.columns(2)
    with left_col:
        st.subheader("Raw Baseline")
        st.info("TODO (Step 6): Baseline trace viewer.")
    with right_col:
        st.subheader("Harness")
        st.info("TODO (Step 6): Harness trace viewer.")


if __name__ == "__main__":
    main()
