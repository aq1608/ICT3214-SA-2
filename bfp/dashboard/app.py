"""Streamlit dashboard shell + page router.

Multi-page app surfacing the pipeline on PRECOMPUTED artifacts only - the
dashboard never trains or scores live. Run with:
    streamlit run bfp/dashboard/app.py

Keep module import side-effect free; all UI work happens inside main().
See Requirements 12.1, 12.2.
"""
from __future__ import annotations

from . import pages

# Page registry: label -> render function. main() builds a sidebar selector
# over PAGES.keys() and dispatches to the chosen render function.
PAGES = {
    "Overview": pages.overview,
    "Model comparison": pages.model_comparison,
    "Live stream": pages.live_stream,
    "Entity investigation": pages.entity_investigation,
    "Fund-flow / explanation": pages.fund_flow_view,
    "Synthetic-data validation": pages.synthetic_validation,
    "Downloads": pages.downloads,
}


def main() -> None:
    """Render the dashboard shell and route to the selected page."""
    import streamlit as st

    st.set_page_config(page_title="Blockchain Forensics Pipeline", layout="wide")
    st.sidebar.title("Blockchain Forensics")
    st.sidebar.caption("Detect -> Attribute -> Explain")
    choice = st.sidebar.radio("Page", list(PAGES.keys()))
    PAGES[choice]()


if __name__ == "__main__":
    main()