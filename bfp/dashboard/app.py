"""Streamlit dashboard shell + page router.

Multi-page app surfacing the pipeline on PRECOMPUTED artifacts only - the
dashboard never trains or scores live. Run with:
    streamlit run bfp/dashboard/app.py

The sidebar follows the pipeline: start at the Overview, then Detect, then
Attribute & explain, then the live demo; the admin pages come last.

Keep module import side-effect free; all UI work happens inside main().
See Requirements 12.1, 12.2.
"""
from __future__ import annotations

from bfp.dashboard import pages

# Page registry: label -> render function. main() builds st.navigation over
# these (one URL per page) and badges each with whether its artifacts exist.
PAGES = {
    "About the project": pages.about,
    "Overview": pages.overview,
    "Model comparison": pages.model_comparison,
    "Stream replay": pages.live_stream,
    "Synthetic data": pages.synthetic_validation,
    "Entity investigation": pages.entity_investigation,
    "Wallets & actors": pages.wallets,
    "Threat feeds": pages.threat_feeds,
    "Live chain": pages.live_chain,
    "Demo control": pages.demo_control,
    "Reproduce": pages.reproduce,
}

ICONS = {
    "About the project": ":material/info:",
    "Overview": ":material/dashboard:",
    "Model comparison": ":material/leaderboard:",
    "Stream replay": ":material/replay:",
    "Synthetic data": ":material/science:",
    "Entity investigation": ":material/person_search:",
    "Wallets & actors": ":material/account_balance_wallet:",
    "Threat feeds": ":material/rss_feed:",
    "Live chain": ":material/currency_bitcoin:",
    "Demo control": ":material/settings_remote:",
    "Reproduce": ":material/terminal:",
}

# sidebar grouping, in pipeline order (every PAGES label appears exactly once)
SECTIONS = {
    "Start here": ["About the project", "Overview"],
    "1 · Detect": ["Model comparison", "Stream replay", "Synthetic data"],
    "2 · Attribute & explain": ["Entity investigation", "Wallets & actors", "Threat feeds"],
    "3 · Live demo": ["Live chain"],
    "Admin": ["Demo control", "Reproduce"],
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
                             url_path=_slug(label), default=label == "About the project")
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
