"""Live Bitcoin regtest demo (integration extension).

A local Bitcoin Core node in ``-regtest`` mode stands in for "the blockchain":

* ``simulate``  - licit background traffic + a simulated ransomware laundering
                  campaign (peel chain -> fan-out -> sweep -> exchange cash-out);
* ``graph``     - incremental address graph + behavioural features per block;
* ``detector``  - AML-typology rules + Isolation Forest (DetectorInference);
* ``learned``   - Random Forest trained on labelled chain data the simulator
                  generated earlier; behaviour only, no CTI features
                  (DetectorInference; ``scripts/train_chain_detector.py``);
* ``monitor``   - streams new blocks through the existing scorer, attribution,
                  fund-flow, report and STIX stages; writes ``artifacts/live/``.

See ``docs/LIVE_DEMO.md``. Nothing here touches mainnet or real funds.
"""
from .detector import RULES, ChainRiskDetector
from .graph import FEATURES, NEIGHBOUR_FEATURES, LiveAddressGraph, canon
from .learned import LearnedChainDetector
from .rpc import BitcoinRPC, RPCError

__all__ = ["BitcoinRPC", "RPCError", "LiveAddressGraph", "FEATURES", "NEIGHBOUR_FEATURES",
           "ChainRiskDetector", "LearnedChainDetector", "RULES", "canon"]
