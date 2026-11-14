"""Shared strict-inductive GNN base for the Member 4 detectors.

Every GNN built on this base:

- trains on the **train-period subgraph only** (nodes with ``time_step`` up to
  the last train step, and only the edges among them), so no validation- or
  test-period node, edge or feature is ever seen during training;
- early-stops on validation illicit-class AUPRC, computed on the subgraph up to
  the last validation step (still no test-period data);
- trains with class-weighted **focal loss** (``loss="focal"``, the README spec
  for the Member 4 models) or plain class-weighted cross-entropy (``loss="ce"``);
- tunes its operating threshold to the F1-best point on validation;
- scores *any* graph it is given in ``score_graph``. This is what Member 5's
  SubgraphX / GNNExplainer rely on: they call ``score_graph`` on masked copies
  of a node's computation graph, so the result must change when the graph does.

Plain message passing without batch statistics (no BatchNorm) keeps disjoint
components independent, so scoring a disjoint union of graphs equals scoring
each one separately (Member 5 batches masked copies this way).

Subclasses implement ``_build_module`` and may override ``_node_inputs`` (extra
per-node inputs, e.g. a time encoding) and ``_extra_loss`` (e.g. a contrastive
term). The scoring contract is enforced by ``BaseDetector._finalize_scores``.
"""
from __future__ import annotations

import copy
import os
import pickle
from typing import Sequence

import numpy as np

from bfp.contracts import GraphArtifacts, SplitAssignment

from .base import BaseDetector


def induced_subgraph(edge_index: np.ndarray, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Edges among the ``keep`` nodes, relabelled to 0..keep.sum()-1.

    Returns ``(local_edge_index, old_to_new)`` where ``old_to_new[i]`` is the
    local id of node ``i`` (or -1 when dropped).
    """
    old_to_new = np.full(keep.shape[0], -1, dtype=np.int64)
    old_to_new[keep] = np.arange(int(keep.sum()), dtype=np.int64)
    ei = np.asarray(edge_index, dtype=np.int64)
    if ei.shape[1] == 0:
        return np.zeros((2, 0), dtype=np.int64), old_to_new
    emask = keep[ei[0]] & keep[ei[1]]
    return old_to_new[ei[:, emask]], old_to_new


def focal_loss(logits, target, weight=None, gamma: float = 2.0):
    """Class-weighted focal loss (Lin et al. 2017) for 2-class logits.

    ``FL = -w_y * (1 - p_y)^gamma * log(p_y)``, averaged with the class weights
    as normaliser (the same reduction as weighted ``F.cross_entropy``), so
    ``gamma=0`` gives exactly weighted cross-entropy. Easy, confidently-right
    nodes (mostly licit) are down-weighted, focusing training on hard cases.
    """
    import torch
    import torch.nn.functional as F

    logp = F.log_softmax(logits, dim=1).gather(1, target.view(-1, 1)).squeeze(1)
    mod = (1.0 - logp.exp()).clamp_min(0.0) ** gamma
    w = weight[target] if weight is not None else torch.ones_like(logp)
    return -(w * mod * logp).sum() / w.sum().clamp_min(1e-12)


class InductiveGnnDetector(BaseDetector):
    """Base for strict-inductive GNN detectors (Member 4)."""

    model_id = "inductive_gnn"

    def __init__(
        self,
        threshold: float = 0.5,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.5,
        epochs: int = 200,
        patience: int = 20,
        eval_every: int = 1,
        lr: float = 0.005,
        weight_decay: float = 5e-4,
        undirected: bool = True,
        loss: str = "ce",
        focal_gamma: float = 2.0,
        tune_threshold: bool = True,
        seed: int = 42,
        verbose: bool = False,
    ) -> None:
        super().__init__(threshold=threshold)
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.epochs = epochs
        self.patience = patience
        self.eval_every = max(1, int(eval_every))
        self.lr = lr
        self.weight_decay = weight_decay
        self.undirected = undirected
        if loss not in ("ce", "focal"):
            raise ValueError(f"loss must be 'ce' or 'focal', got {loss!r}")
        self.loss = loss
        self.focal_gamma = float(focal_gamma)
        self.tune_threshold = tune_threshold
        self.seed = seed
        self.verbose = verbose
        self._in_dim: int | None = None
        self._cached_scores: np.ndarray | None = None
        # Training diagnostics (persisted, useful for the report).
        self.best_epoch_: int | None = None
        self.val_auprc_: float | None = None
        self.history_: list[tuple[int, float, float]] = []

    # ----- subclass hooks -----
    def _build_module(self, in_dim: int):
        """Return a torch module mapping ``(x, edge_index)`` to (N, 2) logits."""
        raise NotImplementedError(f"bfp.detect.{self.model_id}._build_module")

    def _node_inputs(self, graph: GraphArtifacts) -> np.ndarray:
        """Per-node model input. Default: the node features."""
        return np.asarray(graph.node_features, dtype=np.float32)

    def _extra_loss(self, module, x, edge_index):
        """Optional additional training loss (e.g. contrastive). Default: none."""
        return None

    def _hyper(self) -> dict:
        """Constructor arguments needed to rebuild the module in ``load``."""
        return {
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
            "undirected": self.undirected,
            "loss": self.loss,
            "focal_gamma": self.focal_gamma,
            "seed": self.seed,
        }

    # ----- helpers -----
    def _edges(self, edge_index: np.ndarray):
        import torch
        from torch_geometric.utils import to_undirected

        ei = torch.from_numpy(np.ascontiguousarray(edge_index, dtype=np.int64))
        if self.undirected and ei.shape[1] > 0:
            ei = to_undirected(ei)
        return ei

    def _forward_proba(self, x: np.ndarray, edge_index: np.ndarray) -> np.ndarray:
        """P(illicit) for every node of a graph given its inputs and edges."""
        import torch

        if self._model is None:
            raise RuntimeError(f"{self.model_id}: score called before fit")
        self._model.eval()
        with torch.no_grad():
            logits = self._model(torch.from_numpy(np.ascontiguousarray(x)), self._edges(edge_index))
            proba = torch.softmax(logits, dim=1)[:, 1]
        return proba.cpu().numpy().astype(np.float64)

    # ----- training -----
    def fit(
        self,
        train: GraphArtifacts,
        split: SplitAssignment,
        class_weights: np.ndarray | None = None,
    ) -> None:
        import torch
        import torch.nn.functional as F
        from sklearn.metrics import average_precision_score, precision_recall_curve

        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        labels = np.asarray(train.labels)
        ts = np.asarray(train.time_step)
        x_all = self._node_inputs(train)
        self._in_dim = int(x_all.shape[1])
        self._num_nodes = int(train.num_nodes)

        train_ids = np.asarray(split.train_nodes, dtype=np.int64)
        val_ids = np.asarray(split.val_nodes, dtype=np.int64)
        train_ids = train_ids[labels[train_ids] != -1]
        val_ids = val_ids[labels[val_ids] != -1]
        if train_ids.size == 0:
            raise ValueError(f"{self.model_id}: no labelled training nodes")

        # Strict inductive: the train graph holds train-period nodes and the
        # edges among them; the validation graph adds the validation period.
        t_train = int(ts[train_ids].max())
        t_val = int(ts[val_ids].max()) if val_ids.size else t_train
        keep_tr = ts <= t_train
        keep_va = ts <= t_val
        ei_tr, map_tr = induced_subgraph(train.edge_index, keep_tr)
        ei_va, map_va = induced_subgraph(train.edge_index, keep_va)

        x_tr = torch.from_numpy(np.ascontiguousarray(x_all[keep_tr]))
        e_tr = self._edges(ei_tr)
        idx_tr = torch.from_numpy(map_tr[train_ids])
        y_tr = torch.from_numpy(labels[train_ids].astype(np.int64))
        x_va, idx_va, y_va = x_all[keep_va], map_va[val_ids], labels[val_ids].astype(np.int64)
        can_validate = val_ids.size > 0 and len(np.unique(y_va)) == 2

        if class_weights is not None:
            weight = torch.tensor(np.asarray(class_weights, dtype=np.float32))
        else:
            yk = labels[train_ids]
            counts = np.clip(np.array([(yk == 0).sum(), (yk == 1).sum()], np.float32), 1, None)
            weight = torch.tensor(counts.sum() / (2.0 * counts), dtype=torch.float32)

        model = self._build_module(self._in_dim)
        self._model = model
        optim = torch.optim.Adam(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        best_state, best_auprc, best_epoch, bad = None, -1.0, 0, 0
        self.history_ = []
        for epoch in range(1, self.epochs + 1):
            model.train()
            optim.zero_grad()
            logits = model(x_tr, e_tr)
            if self.loss == "focal":
                loss = focal_loss(logits[idx_tr], y_tr, weight, self.focal_gamma)
            else:
                loss = F.cross_entropy(logits[idx_tr], y_tr, weight=weight)
            extra = self._extra_loss(model, x_tr, e_tr)
            if extra is not None:
                loss = loss + extra
            loss.backward()
            optim.step()

            if not can_validate or epoch % self.eval_every:
                continue
            p_va = self._forward_proba(x_va, ei_va)[idx_va]
            auprc = float(average_precision_score(y_va, p_va))
            self.history_.append((epoch, float(loss.item()), auprc))
            if self.verbose:
                print(f"  [{self.model_id}] epoch {epoch:4d} loss={loss.item():.4f} val AUPRC={auprc:.4f}")
            if auprc > best_auprc:
                best_state, best_auprc, best_epoch, bad = copy.deepcopy(model.state_dict()), auprc, epoch, 0
            else:
                bad += self.eval_every
                if bad >= self.patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
            self.best_epoch_, self.val_auprc_ = best_epoch, best_auprc
        else:
            self.best_epoch_, self.val_auprc_ = self.epochs, None

        if self.tune_threshold and can_validate:
            p_va = self._forward_proba(x_va, ei_va)[idx_va]
            prec, rec, thr = precision_recall_curve(y_va, p_va)
            f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
            if f1.size:
                self._threshold = float(np.clip(thr[int(np.argmax(f1))], 0.0, 1.0))

        # Inference over the whole graph with the trained (inductive) model.
        self._cached_scores = self._forward_proba(x_all, train.edge_index)

    # ----- scoring -----
    def score(self, node_ids: Sequence[int]) -> np.ndarray:
        """P(illicit) for nodes of the graph passed to ``fit``."""
        if self._cached_scores is None:
            raise RuntimeError(f"{self.model_id}: score called before fit")
        ids = np.asarray(list(node_ids), dtype=np.int64)
        if ids.size == 0:
            return np.empty((0,), dtype=np.float64)
        invalid = ids[(ids < 0) | (ids >= self._num_nodes)]
        if invalid.size > 0:
            raise KeyError(
                f"{self.model_id}: unknown node id(s) {invalid.tolist()} "
                f"outside [0, {self._num_nodes})"
            )
        return self._finalize_scores(self._cached_scores[ids], expected_len=ids.size)

    def score_graph(self, graph: GraphArtifacts) -> np.ndarray:
        """Run the model on ``graph`` itself and score every node in it."""
        raw = self._forward_proba(self._node_inputs(graph), graph.edge_index)
        return self._finalize_scores(raw, expected_len=int(graph.num_nodes))

    # ----- persistence -----
    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        state = {
            "model_id": self.model_id,
            "threshold": self._threshold,
            "hyper": self._hyper(),
            "in_dim": self._in_dim,
            "state_dict": None if self._model is None else self._model.state_dict(),
            "num_nodes": self._num_nodes,
            "cached_scores": self._cached_scores,
            "best_epoch": self.best_epoch_,
            "val_auprc": self.val_auprc_,
            "history": self.history_,
        }
        with open(path, "wb") as fh:
            pickle.dump(state, fh)

    @classmethod
    def load(cls, path: str) -> "InductiveGnnDetector":
        with open(path, "rb") as fh:
            state = pickle.load(fh)
        obj = cls(threshold=state["threshold"], **state["hyper"])
        obj.model_id = state["model_id"]
        obj._in_dim = state["in_dim"]
        obj._num_nodes = state["num_nodes"]
        obj._cached_scores = state["cached_scores"]
        obj.best_epoch_ = state.get("best_epoch")
        obj.val_auprc_ = state.get("val_auprc")
        obj.history_ = state.get("history", [])
        if state["state_dict"] is not None and obj._in_dim is not None:
            obj._model = obj._build_module(obj._in_dim)
            obj._model.load_state_dict(state["state_dict"])
            obj._model.eval()
        return obj
