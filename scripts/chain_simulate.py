"""Entry point for the live regtest demo: see bfp/chain/simulate.py and docs/LIVE_DEMO.md."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from bfp.chain.simulate import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
