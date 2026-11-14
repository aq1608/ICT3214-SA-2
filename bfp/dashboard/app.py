"""Streamlit dashboard shell + page router.

Multi-page app surfacing the pipeline on PRECOMPUTED artifacts only - the
dashboard never trains or scores live. Run with:
    streamlit run bfp/dashboard/app.py

Keep module import side-effect free; all UI work happens inside main().
See Requirements 12.1, 12.2.
"""
from __future__ import annotations

from bfp.dashboard import pages

# Page registry: label -> render function. main() builds st.navigation over
# these (one URL per page) and badges each with whether its artifacts exist.
PAGES = {
    "Overview": pages.overview,
    "Model comparison": pages.model_comparison,
    "Live stream": pages.live_stream,
    "Entity investigation": pages.entity_investigation,
    "Fund-flow / explanation": pages.fund_flow_view,
    "Synthetic-data validation": pages.synthetic_validation,
    "Downloads": pages.downloads,
    "Live chain": pages.live_chain,
    "Wallets": pages.wallets,
    "Reproduce": pages.reproduce,
    "Demo control": pages.demo_control,
}

ICONS = {
    "Overview": ":material/dashboard:",
    "Model comparison": ":material/leaderboard:",
    "Live stream": ":material/stream:",
    "Entity investigation": ":material/person_search:",
    "Fund-flow / explanation": ":material/hub:",
    "Synthetic-data validation": ":material/science:",
    "Downloads": ":material/download:",
    "Live chain": ":material/currency_bitcoin:",
    "Wallets": ":material/account_balance_wallet:",
    "Reproduce": ":material/replay:",
    "Demo control": ":material/settings_remote:",
}


# sidebar grouping (every PAGES label appears exactly once)
SECTIONS = {
    "Detect": ["Overview", "Model comparison", "Live stream"],
    "Attribute & explain": ["Entity investigation", "Fund-flow / explanation", "Wallets",
                            "Downloads"],
    "Data": ["Synthetic-data validation", "Reproduce"],
    "Live demo": ["Live chain", "Demo control"],
}


def _slug(label: str) -> str:
    import re
    return re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")


def main() -> None:
    """Render the dashboard shell and route to the selected page."""
    import streamlit as st

    st.set_page_config(page_title="Blockchain Forensics Pipeline", layout="wide",
                       page_icon=":material/policy:")
    status = pages.stage_status()
    nav = {}
    for label, fn in PAGES.items():
        ready = status.get(label, True)
        nav[label] = st.Page(fn, title=label if ready else f"{label} (no data)",
                             icon=ICONS[label] if ready else ":material/hourglass_empty:",
                             url_path=_slug(label), default=label == "Overview")
    pages.NAV.clear()
    pages.NAV.update(nav)

    page = st.navigation({
        section: [nav[label] for label in labels] for section, labels in SECTIONS.items()})
    st.sidebar.caption("Blockchain Forensics Pipeline · Detect → Attribute → Explain")
    pages.glossary_sidebar()
    missing = [k for k, v in status.items() if not v]
    if missing:
        st.sidebar.caption("Pages marked *(no data)* are waiting on pipeline "
                           "artifacts; run `scripts/demo.py`.")
    page.run()


if __name__ == "__main__":
    main()
