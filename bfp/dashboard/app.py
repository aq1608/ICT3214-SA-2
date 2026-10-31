"""Streamlit dashboard shell + page router (Member 6).

Multi-page app surfacing the pipeline on PRECOMPUTED artifacts only - the
dashboard never trains or scores live. Run with:
    streamlit run bfp/dashboard/app.py

Keep module import side-effect free; all UI work happens inside main().
See Requirements 12.1, 12.2.
"""
from __future__ import annotations

from . import pages

# Page registry: label -> render function. Member 6 wires these to Streamlit
# navigation (e.g. st.sidebar.radio over PAGES.keys()).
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
    """Render the dashboard shell and route to the selected page.

    Member 6: load precomputed artifacts once, render a sidebar selector over
    PAGES, and dispatch to the chosen render function.
    """
    raise NotImplementedError("bfp.dashboard.app.main - Member 6")


if __name__ == "__main__":
    main()
