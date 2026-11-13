"""Control the live regtest demo from the command line.

    python scripts/chain_ctl.py attack     # start a laundering campaign on the next block
    python scripts/chain_ctl.py status     # one-line status of the simulator + monitor
    python scripts/chain_ctl.py reset      # clear artifacts/live/ outputs (keeps the chain)

Inside Docker:  docker compose exec simulator python scripts/chain_ctl.py attack
(The control file lives in the shared ./artifacts/live/ volume, so running this
on the host works too.)
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from bfp.chain._io import live_path, read_json  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["attack", "status", "reset"])
    args = ap.parse_args()
    if args.command == "attack":
        os.makedirs(live_path("control"), exist_ok=True)
        open(live_path("control", "attack"), "w").close()
        print("Campaign requested: the simulator starts it on its next round (~1 block).")
    elif args.command == "status":
        sim = read_json(live_path("simulator.json"), {}) or {}
        st = read_json(live_path("state.json"), {}) or {}
        m = st.get("metrics", {})
        print(f"simulator: round {sim.get('round')} height {sim.get('height')} "
              f"campaign {sim.get('campaign')}")
        print(f"monitor:   height {st.get('height')} addresses {st.get('addresses')} "
              f"alerts {st.get('alerts')} precision {m.get('precision')} recall {m.get('recall')}")
    else:
        for f in glob.glob(live_path("*.json")):
            if os.path.basename(f) not in ("demo_feed.json", "ground_truth.json"):
                os.remove(f)
        print("Cleared live outputs; the monitor rewrites them on the next block.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
