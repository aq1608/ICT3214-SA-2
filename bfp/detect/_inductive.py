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
        grad_clip: float | None = None,
        lr_schedule: bool = False,
        lr_factor: float = 0.5,
        lr_patience: int = 10,
        window: int | None = None,
        window_epochs: int = 50,
        window_patience: int = 10,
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
        # Training tweaks (Chia et al. 2026, GCN section): gradient-norm clipping and
        # a learning rate that halves when validation AUPRC stops improving.
        self.grad_clip = None if grad_clip is None else float(grad_clip)
        self.lr_schedule = bool(lr_schedule)
        self.lr_factor = float(lr_factor)
        self.lr_patience = int(lr_patience)
        # Sliding-window training with warm start (Chia et al. 2026): ``window``
        # train steps + 1 validation step per window, stride 1, one model carried
        # across windows. None = train once on the whole train period.
        self.window = None if window is None else int(window)
        self.window_epochs = int(window_epochs)
        self.window_patience = int(window_patience)
        self.lr_drops_: list[int] = []          # epochs at which the LR was cut
        self.windows_: list[dict] = []          # per-window diagnostics (rolling mode)
        self._in_mean: np.ndarray | None = None  # input scaler (rolling mode)
        self._in_std: np.ndarray | None = None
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
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "grad_clip": self.grad_clip,
            "lr_schedule": self.lr_schedule,
            "window": self.window,
            "window_epochs": self.window_epochs,
            "window_patience": self.window_patience,
        }

    def _model_inputs(self, graph: GraphArtifacts) -> np.ndarray:
        """Model input: ``_node_inputs``, standardised when a scaler was fitted."""
        x = self._node_inputs(graph)
        if self._in_mean is not None:
            x = ((x - self._in_mean) / self._in_std).astype(np.float32)
        return x

    def _loss(self, model, x, edge_index, idx, y, weight):
        import torch.nn.functional as F

        logits = model(x, edge_index)
        if self.loss == "focal":
            loss = focal_loss(logits[idx], y, weight, self.focal_gamma)
        else:
            loss = F.cross_entropy(logits[idx], y, weight=weight)
        extra = self._extra_loss(model, x, edge_index)
        return loss if extra is None else loss + extra

    def _step(self, model, optim, loss) -> None:
        import torch

        loss.backward()
        if self.grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), self.grad_clip)
        optim.step()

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
        from sklearn.metrics import average_precision_score

        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if self.window:
            return self._fit_rolling(train, split)
        self._in_mean = self._in_std = None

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

        # LR schedule: with validation, cut the LR when val AUPRC plateaus and record
        # the epochs; without validation (the train+val refit), replay those cuts.
        replay = set() if can_validate or not self.lr_schedule else set(self.lr_drops_)
        if can_validate:
            self.lr_drops_ = []

        best_state, best_auprc, best_epoch, bad, bad_lr = None, -1.0, 0, 0, 0
        self.history_ = []
        for epoch in range(1, self.epochs + 1):
            model.train()
            optim.zero_grad()
            loss = self._loss(model, x_tr, e_tr, idx_tr, y_tr, weight)
            self._step(model, optim, loss)
            if epoch in replay:
                self._cut_lr(optim)

            if not can_validate or epoch % self.eval_every:
                continue
            p_va = self._forward_proba(x_va, ei_va)[idx_va]
            auprc = float(average_precision_score(y_va, p_va))
            self.history_.append((epoch, float(loss.item()), auprc))
            if self.verbose:
                print(f"  [{self.model_id}] epoch {epoch:4d} loss={loss.item():.4f} val AUPRC={auprc:.4f}")
            if auprc > best_auprc:
                best_state, best_auprc, best_epoch = copy.deepcopy(model.state_dict()), auprc, epoch
                bad = bad_lr = 0
            else:
                bad += self.eval_every
                bad_lr += self.eval_every
                if self.lr_schedule and bad_lr >= self.lr_patience:
                    self._cut_lr(optim)
                    self.lr_drops_.append(epoch)
                    bad_lr = 0
                if bad >= self.patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
            self.best_epoch_, self.val_auprc_ = best_epoch, best_auprc
            self.lr_drops_ = [e for e in self.lr_drops_ if e <= best_epoch]
        else:
            self.best_epoch_, self.val_auprc_ = self.epochs, None

        if self.tune_threshold and can_validate:
            self._tune_threshold(y_va, self._forward_proba(x_va, ei_va)[idx_va])

        # Inference over the whole graph with the trained (inductive) model.
        self._cached_scores = self._forward_proba(x_all, train.edge_index)

    def _cut_lr(self, optim) -> None:
        for group in optim.param_groups:
            group["lr"] = group["lr"] * self.lr_factor

    def _tune_threshold(self, y_val: np.ndarray, p_val: np.ndarray) -> None:
        """Set the threshold to the F1-best point on validation."""
        from sklearn.metrics import precision_recall_curve

        prec, rec, thr = precision_recall_curve(y_val, p_val)
        f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
        if f1.size:
            self._threshold = float(np.clip(thr[int(np.argmax(f1))], 0.0, 1.0))

    # ----- sliding-window training (Chia et al. 2026) -----
    def _fit_rolling(self, train: GraphArtifacts, split: SplitAssignment) -> None:
        """Train one model over sliding windows of the train period, warm-started.

        For every window: ``window`` consecutive train steps plus the next step as
        an in-window validation step (both inside the train period), stride 1. The
        window's subgraph holds only nodes from those steps and the edges among
        them. Each window refits a StandardScaler on its train-step nodes and
        recomputes balanced class weights from its labels (so the ``class_weights``
        passed to ``fit`` are not used), trains up to ``window_epochs`` with early
        stopping on the in-window step, and hands its weights and optimizer state
        to the next window. A last window covers the final ``window`` train steps
        with no in-window validation, for the median best epoch count of the
        earlier windows. The global validation split (if any) is only used to
        report AUPRC and tune the threshold, as in ``fit``.
        """
        import torch

        labels = np.asarray(train.labels)
        ts = np.asarray(train.time_step)
        x_raw = self._node_inputs(train)
        self._in_dim = int(x_raw.shape[1])
        self._num_nodes = int(train.num_nodes)

        train_ids = np.asarray(split.train_nodes, dtype=np.int64)
        train_ids = train_ids[labels[train_ids] != -1]
        val_ids = np.asarray(split.val_nodes, dtype=np.int64)
        val_ids = val_ids[labels[val_ids] != -1]
        if train_ids.size == 0:
            raise ValueError(f"{self.model_id}: no labelled training nodes")
        steps = np.unique(ts[train_ids])
        W = max(1, min(int(self.window), len(steps)))

        model = self._build_module(self._in_dim)
        self._model = model
        optim = torch.optim.Adam(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        self.windows_, self.history_, self.lr_drops_ = [], [], []

        for i in range(0, len(steps) - W):
            best_ep = self._train_window(model, optim, x_raw, train.edge_index, ts, labels,
                                         train_ids, steps[i:i + W], steps[i + W],
                                         self.window_epochs)
            self.windows_.append({"train_steps": [int(steps[i]), int(steps[i + W - 1])],
                                  "val_step": int(steps[i + W]), **best_ep})
        done = [w["best_epoch"] for w in self.windows_ if w.get("best_epoch")]
        final_epochs = int(np.median(done)) if done else self.window_epochs
        last = self._train_window(model, optim, x_raw, train.edge_index, ts, labels,
                                  train_ids, steps[-W:], None, final_epochs)
        self.windows_.append({"train_steps": [int(steps[-W]), int(steps[-1])],
                              "val_step": None, **last})
        self.best_epoch_ = None                 # nothing for a refit to reuse

        can_validate = val_ids.size > 0 and len(np.unique(labels[val_ids])) == 2
        if can_validate:
            from sklearn.metrics import average_precision_score

            keep_va = ts <= int(ts[val_ids].max())
            ei_va, map_va = induced_subgraph(train.edge_index, keep_va)
            x_va = self._scaled(x_raw[keep_va])
            p_va = self._forward_proba(x_va, ei_va)[map_va[val_ids]]
            y_va = labels[val_ids].astype(np.int64)
            self.val_auprc_ = float(average_precision_score(y_va, p_va))
            if self.tune_threshold:
                self._tune_threshold(y_va, p_va)
        else:
            self.val_auprc_ = None
        self._cached_scores = self._forward_proba(self._scaled(x_raw), train.edge_index)

    def _scaled(self, x: np.ndarray) -> np.ndarray:
        return ((x - self._in_mean) / self._in_std).astype(np.float32)

    def _train_window(self, model, optim, x_raw, edge_index, ts, labels, train_ids,
                      tr_steps, va_step, epochs) -> dict:
        """Train ``model`` on one window; returns its diagnostics."""
        import torch
        from sklearn.metrics import average_precision_score

        lo, hi = int(tr_steps[0]), int(tr_steps[-1] if va_step is None else va_step)
        keep = (ts >= lo) & (ts <= hi)
        ei, mp = induced_subgraph(edge_index, keep)
        in_train = (ts >= lo) & (ts <= int(tr_steps[-1]))
        mean = x_raw[in_train].mean(axis=0)
        std = x_raw[in_train].std(axis=0)
        self._in_mean, self._in_std = mean.astype(np.float32), np.where(std < 1e-6, 1.0, std).astype(np.float32)
        x = torch.from_numpy(np.ascontiguousarray(self._scaled(x_raw[keep])))
        e = self._edges(ei)

        t_ids = train_ids[(ts[train_ids] >= lo) & (ts[train_ids] <= int(tr_steps[-1]))]
        v_ids = train_ids[ts[train_ids] == va_step] if va_step is not None else train_ids[:0]
        y_tr = labels[t_ids].astype(np.int64)
        counts = np.clip(np.array([(y_tr == 0).sum(), (y_tr == 1).sum()], np.float32), 1, None)
        weight = torch.tensor(counts.sum() / (2.0 * counts), dtype=torch.float32)
        idx_tr, yt = torch.from_numpy(mp[t_ids]), torch.from_numpy(y_tr)
        y_va = labels[v_ids].astype(np.int64)
        validate = v_ids.size > 0 and len(np.unique(y_va)) == 2

        best_state, best, best_ep, bad = None, -1.0, epochs, 0
        for ep in range(1, epochs + 1):
            model.train()
            optim.zero_grad()
            loss = self._loss(model, x, e, idx_tr, yt, weight)
            self._step(model, optim, loss)
            if not validate:
                continue
            model.eval()
            with torch.no_grad():
                p = torch.softmax(model(x, e), dim=1)[:, 1].numpy()[mp[v_ids]]
            auprc = float(average_precision_score(y_va, p))
            if auprc > best:
                best_state, best, best_ep, bad = copy.deepcopy(model.state_dict()), auprc, ep, 0
            else:
                bad += 1
                if bad >= self.window_patience:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        if self.verbose:
            print(f"  [{self.model_id}] window {lo}-{int(tr_steps[-1])} -> {va_step}: "
                  f"best epoch {best_ep}" + (f", val AUPRC {best:.4f}" if validate else ""))
        return {"best_epoch": int(best_ep), "val_auprc": best if validate else None,
                "n_train": int(t_ids.size)}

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
        raw = self._forward_proba(self._model_inputs(graph), graph.edge_index)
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
            "lr_drops": self.lr_drops_,
            "windows": self.windows_,
            "in_mean": self._in_mean,
            "in_std": self._in_std,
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
        obj.lr_drops_ = list(state.get("lr_drops") or [])
        obj.windows_ = list(state.get("windows") or [])
        obj._in_mean, obj._in_std = state.get("in_mean"), state.get("in_std")
        if state["state_dict"] is not None and obj._in_dim is not None:
            obj._model = obj._build_module(obj._in_dim)
            obj._model.load_state_dict(state["state_dict"])
            obj._model.eval()
        return obj
