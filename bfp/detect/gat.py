"""GATv2 and GCN detectors (comparison models from the literature).

* ``GatV2Detector``: the graph-attention classifier of Chia et al. (2026,
  "Blockchain Transaction Anomaly Detection", SoutheastCon): three GATv2 layers
  (Brody et al. 2022), 8 attention heads, hidden size 128, batch normalisation,
  ELU and dropout 0.3, trained with class-weighted cross-entropy.
* ``GcnDetector``: the two-layer GCN (Kipf & Welling 2017) that Weber et al. (2019)
  report on this dataset (illicit F1 0.418) and Chia et al. reuse: 128 hidden
  units, ReLU, dropout 0.5, lr 0.01, weight decay 5e-4.

Both are strict-inductive like the other GNNs here (see ``_inductive.py``): train
on the train-period subgraph, early-stop on validation AUPRC, threshold tuned on
validation. Their factories in ``scripts/train_detect.py`` also switch on the
paper's gradient clipping and plateau learning-rate schedule, and the
``*_rolling`` variants train with the paper's sliding window + warm start
(``window=5``).

Batch normalisation keeps running statistics, so in evaluation mode it is a fixed
per-feature affine map: scoring a disjoint union of graphs still equals scoring
each one separately, which the explainers rely on.
"""
from __future__ import annotations

from ._inductive import InductiveGnnDetector


def _gatv2_net(in_dim: int, hidden_dim: int, num_layers: int, heads: int, dropout: float):
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.nn import GATv2Conv

    per_head = max(1, hidden_dim // heads)
    width = per_head * heads

    class _GatV2Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.convs = nn.ModuleList()
            self.norms = nn.ModuleList()
            d = in_dim
            for _ in range(max(1, num_layers) - 1):
                self.convs.append(GATv2Conv(d, per_head, heads=heads, dropout=dropout))
                self.norms.append(nn.BatchNorm1d(width))
                d = width
            self.convs.append(GATv2Conv(d, 2, heads=1, dropout=dropout))

        def forward(self, x, edge_index):
            for conv, norm in zip(self.convs[:-1], self.norms):
                x = F.dropout(F.elu(norm(conv(x, edge_index))), p=dropout, training=self.training)
            return self.convs[-1](x, edge_index)

    return _GatV2Net()


def _gcn_net(in_dim: int, hidden_dim: int, num_layers: int, dropout: float):
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.nn import GCNConv

    class _GcnNet(nn.Module):
        def __init__(self):
            super().__init__()
            dims = [in_dim] + [hidden_dim] * (max(1, num_layers) - 1) + [2]
            self.convs = nn.ModuleList(GCNConv(a, b) for a, b in zip(dims[:-1], dims[1:]))

        def forward(self, x, edge_index):
            for conv in self.convs[:-1]:
                x = F.dropout(F.relu(conv(x, edge_index)), p=dropout, training=self.training)
            return self.convs[-1](x, edge_index)

    return _GcnNet()


class GatV2Detector(InductiveGnnDetector):
    """Three-layer GATv2, 8 heads (Chia et al. 2026)."""

    model_id = "gat"

    def __init__(self, threshold: float = 0.5, heads: int = 8, **kwargs) -> None:
        kwargs.setdefault("num_layers", 3)
        kwargs.setdefault("dropout", 0.3)
        super().__init__(threshold=threshold, **kwargs)
        self.heads = heads

    def _build_module(self, in_dim: int):
        return _gatv2_net(in_dim, self.hidden_dim, self.num_layers, self.heads, self.dropout)

    def _hyper(self) -> dict:
        return {**super()._hyper(), "heads": self.heads}


class GcnDetector(InductiveGnnDetector):
    """Two-layer GCN (Kipf & Welling 2017; Weber et al. 2019's GNN baseline)."""

    model_id = "gcn"

    def __init__(self, threshold: float = 0.5, **kwargs) -> None:
        kwargs.setdefault("num_layers", 2)
        kwargs.setdefault("dropout", 0.5)
        kwargs.setdefault("lr", 0.01)
        super().__init__(threshold=threshold, **kwargs)

    def _build_module(self, in_dim: int):
        return _gcn_net(in_dim, self.hidden_dim, self.num_layers, self.dropout)
