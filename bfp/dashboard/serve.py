"""Launch the dashboard: ``python -m bfp.dashboard.serve [streamlit flags]``.

Same as ``streamlit run bfp/dashboard/app.py`` plus one fix. Streamlit 1.40
starts every server in its legacy ``pages/``-directory mode and only switches to
``st.navigation`` mode after the first session has run the app. The very first
visitor who opens a page URL directly (``/entity-investigation`` ...) therefore
gets a "Page not found" dialog. Selecting the ``st.navigation`` strategy before
the server starts removes it.
"""
from __future__ import annotations

import os
import sys


def _prefer_navigation_strategy() -> None:
    try:
        from streamlit.runtime.pages_manager import PagesManager, PagesStrategyV2
    except ImportError:  # internals moved in another Streamlit version: harmless no-op
        return
    PagesManager.DefaultStrategy = PagesStrategyV2


def main(argv: list[str] | None = None) -> int:
    from streamlit.web import cli

    _prefer_navigation_strategy()
    app = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.py")
    sys.argv = ["streamlit", "run", app, *(sys.argv[1:] if argv is None else argv)]
    return cli.main()


if __name__ == "__main__":
    raise SystemExit(main())
