"""Contrastive GNN detector - SOTA target (Member 4).

A GraphSAGE encoder trained with a combined objective: supervised
class-weighted cross-entropy on the labelled nodes PLUS a GraphCL-style
contrastive term (NT-Xent) that pulls each node's embedding toward an augmented
view of itself (random feature masking) and away from other nodes. The
contrastive term makes embeddings robust to the feature obfuscation launderers
use, which is the motivation for subgraph-contrastive learning on Bitcoin
(Ouyang et al. 2024, Bit-CHetG).

Honest scope: the contrast is between *node* embeddings, and each embedding
summarises the node's 2-hop neighbourhood (its computation subgraph). It is not
yet the full subgraph-level Bit-CHetG model (whose code is no longer public).

Trained strict-inductively (see `_inductive.py`); core PyG only, so it installs
on the project's torch 2.13.
"""
from __future__ import annotations

from ._inductive import InductiveGnnDetector


def _contrastive_net(in_dim: int, hidden_dim: int, num_layers: int, dropout: float):
    import torch.nn as nn
    from torch_geometric.nn import GraphSAGE

    class _ContrastiveNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = GraphSAGE(in_dim, hidden_dim, num_layers,
                                     out_channels=hidden_dim, dropout=dropout)
            self.head = nn.Linear(hidden_dim, 2)
            self.proj = nn.Linear(hidden_dim, hidden_dim)

        def embed(self, x, edge_index):
            return self.encoder(x, edge_index)

        def forward(self, x, edge_index):
            return self.head(self.embed(x, edge_index))

    return _ContrastiveNet()


class SubgraphContrastiveDetector(InductiveGnnDetector):
    """Contrastive GraphSAGE encoder + classifier head. Member 4."""

    model_id = "subgraph_contrastive"

    def __init__(
        self,
        threshold: float = 0.5,
        contrastive_weight: float = 0.5,
        mask_rate: float = 0.2,
        temperature: float = 0.5,
        contrast_sample: int = 1024,
        lr: float = 0.01,
        **kwargs,
    ) -> None:
        kwargs.setdefault("loss", "focal")  # README spec: focal loss
        super().__init__(threshold=threshold, lr=lr, **kwargs)
        self.contrastive_weight = contrastive_weight
        self.mask_rate = mask_rate
        self.temperature = temperature
        self.contrast_sample = contrast_sample

    def _build_module(self, in_dim: int):
        return _contrastive_net(in_dim, self.hidden_dim, self.num_layers, self.dropout)

    def _extra_loss(self, module, x, edge_index):
        """NT-Xent between the clean view and a feature-masked view."""
        import torch
        import torch.nn.functional as F

        if self.contrastive_weight <= 0:
            return None
        h1 = module.proj(module.embed(x, edge_index))
        keep = (torch.rand_like(x) > self.mask_rate).float()
        h2 = module.proj(module.embed(x * keep, edge_index))
        # Sample a subset of nodes so the similarity matrix stays small.
        idx = torch.randperm(h1.shape[0])[: min(self.contrast_sample, h1.shape[0])]
        a = F.normalize(h1[idx], dim=1)
        b = F.normalize(h2[idx], dim=1)
        logits = a @ b.t() / self.temperature
        target = torch.arange(a.shape[0])
        nt_xent = 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target))
        return self.contrastive_weight * nt_xent

    def _hyper(self) -> dict:
        return {
            **super()._hyper(),
            "contrastive_weight": self.contrastive_weight,
            "mask_rate": self.mask_rate,
            "temperature": self.temperature,
            "contrast_sample": self.contrast_sample,
        }
