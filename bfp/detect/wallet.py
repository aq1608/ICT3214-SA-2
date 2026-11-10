"""Wallet-level detector for attribution (Member 4 -> Member 5).

Member 5's attribution and forensic reports work on the Elliptic++ **wallet**
graph (real Bitcoin addresses), so they need P(illicit) per wallet, and their
SubgraphX / GNNExplainer need a detector whose ``score_graph`` runs on masked
copies of a wallet's neighbourhood. This is an inductive GraphSAGE trained on
the wallet graph with the same strict-inductive protocol as the transaction
GNNs (see `_inductive.py`).

Caveat to report: several Elliptic++ wallet features are lifetime aggregates
computed over the full history (Member 1's data notes), so wallet-level numbers
carry some look-ahead even though training only sees train-period wallets and
their edges.
"""
from __future__ import annotations

from ._inductive import InductiveGnnDetector


class WalletGraphSageDetector(InductiveGnnDetector):
    """Inductive GraphSAGE on the Elliptic++ wallet graph. Member 4."""

    model_id = "wallet_graphsage"

    def __init__(self, threshold: float = 0.5, hidden_dim: int = 64, lr: float = 0.01, **kwargs) -> None:
        super().__init__(threshold=threshold, hidden_dim=hidden_dim, lr=lr, **kwargs)

    def _build_module(self, in_dim: int):
        from torch_geometric.nn import GraphSAGE

        return GraphSAGE(in_dim, self.hidden_dim, self.num_layers,
                         out_channels=2, dropout=self.dropout)
