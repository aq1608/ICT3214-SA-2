"""Synthetic minority-class generators (Member 2).

Each implements the ``Generator`` protocol: fit(train) then generate(n). Every
produced row MUST be stamped Provenance.SYNTHETIC (design Property 5). Calling
generate() before fit() must raise. See Requirements 3.1-3.4, 3.7.

Shared guarantees (enforced in ``_BaseGenerator``):

* fit only learns from REAL nodes labelled ``target_label`` (illicit) in the graph it
  is given - pass ``bfp.synth.augment.train_view(graph, split)`` so val/test labels
  are masked and can never be used;
* ``generate`` raises ``GeneratorNotFittedError`` before ``fit``;
* every returned row is ``Provenance.SYNTHETIC``; node ids are ``N_real + i``;
  ``edge_index`` is local (0..n-1); edges to real nodes are in ``last_bridge_edges``
  (global ids) - feed both to ``bfp.synth.augment.merge``;
* no synthetic feature row is byte-identical to ANY real row of the fit graph
  (including held-out rows); such rows get a 1e-4-std jitter;
* a synthetic node's ``time_step`` is the *latest* time step of the real rows it
  was derived from (never earlier -> no look-ahead for temporal models);
* reproducible: same seed + same input -> same output.
"""
from __future__ import annotations

import numpy as np

from bfp.contracts import GraphArtifacts, Provenance, all_synthetic, validate_graph

from .augment import empty_synthetic
from .digress import (
    TYPE_TO_LABEL,
    TYPOLOGIES,
    DiscreteGraphDiffusion,
    SmallGraph,
    extract_subgraphs,
    label_to_type,
    sample_quality,
)

__all__ = ["SmoteGenerator", "GraphSmoteGenerator", "CtganGenerator", "TvaeGenerator",
           "DiGressGenerator", "GeneratorNotFittedError"]


class GeneratorNotFittedError(RuntimeError):
    """generate() was called before fit()."""


def _row_hashes(X: np.ndarray) -> set[bytes]:
    X = np.ascontiguousarray(X, dtype=np.float32)
    return {X[i].tobytes() for i in range(X.shape[0])}


class _BaseGenerator:
    """Shared base for synthetic generators."""

    name: str = "base"

    def __init__(self, seed: int = 42, target_label: int = 1) -> None:
        self.seed = int(seed)
        self.target_label = int(target_label)
        self._fitted = False
        self.last_bridge_edges = np.zeros((2, 0), dtype=np.int64)
        self.last_parents: np.ndarray | None = None
        self.last_subgraph_ids: np.ndarray | None = None

    # ---------------------------------------------------------------- #
    def fit(self, train: GraphArtifacts) -> None:
        validate_graph(train)
        real = train.provenance == int(Provenance.REAL)
        pool = np.flatnonzero((train.labels == self.target_label) & real)
        if pool.size < 2:
            raise ValueError(f"{self.name}: need >= 2 real nodes with label {self.target_label}, "
                             f"got {pool.size} (did you pass train_view(graph, split)?)")
        self._n_real = train.num_nodes
        self._F = train.node_features.shape[1]
        self._real_hashes = _row_hashes(train.node_features[real])
        self._col_std = np.maximum(train.node_features[real].std(axis=0), 1e-6)
        self.rng = np.random.default_rng(self.seed)
        self._fit(train, pool)
        self._fitted = True

    def generate(self, n: int) -> GraphArtifacts:
        if not self._fitted:
            raise GeneratorNotFittedError(f"{self.name}.generate() called before fit()")
        n = int(n)
        if n < 0:
            raise ValueError("n must be >= 0")
        self.last_bridge_edges = np.zeros((2, 0), dtype=np.int64)
        if n == 0:
            return empty_synthetic(self._F, self._n_real)
        X, t, y, ei = self._generate(n)
        X = self._dedupe_against_real(np.asarray(X, dtype=np.float32))
        out = GraphArtifacts(
            edge_index=np.asarray(ei, dtype=np.int64).reshape(2, -1),
            node_features=X,
            time_step=np.asarray(t, dtype=np.int32),
            labels=np.asarray(y, dtype=np.int8),
            node_ids=np.arange(self._n_real, self._n_real + n, dtype=np.int64),
            provenance=all_synthetic(n))
        validate_graph(out)
        return out

    def _dedupe_against_real(self, X: np.ndarray) -> np.ndarray:
        X = np.ascontiguousarray(X, dtype=np.float32)
        for i in range(X.shape[0]):
            while X[i].tobytes() in self._real_hashes:
                X[i] = X[i] + (self.rng.normal(size=self._F) * 1e-4 * self._col_std).astype(np.float32)
        return X

    # subclass hooks
    def _fit(self, train: GraphArtifacts, pool: np.ndarray) -> None:  # pragma: no cover
        raise NotImplementedError

    def _generate(self, n: int):  # pragma: no cover
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# SMOTE (Chawla et al. 2002)
# --------------------------------------------------------------------------- #
class SmoteGenerator(_BaseGenerator):
    """Tabular SMOTE oversampling for the classical baseline.

    For each synthetic row: pick a minority row x_i uniformly, one of its k nearest
    minority neighbours x_nn, and emit x_i + lambda (x_nn - x_i), lambda ~ U(0, 1).
    Equivalent to ``imblearn.over_sampling.SMOTE``; implemented directly so that we
    can return only the new rows, their parents and their time step. No edges.
    """

    name = "smote"

    def __init__(self, seed: int = 42, k_neighbors: int = 5, target_label: int = 1) -> None:
        super().__init__(seed, target_label)
        self.k = k_neighbors

    def _fit(self, train, pool):
        from sklearn.neighbors import NearestNeighbors

        self._pool = pool
        self._X = train.node_features[pool].astype(np.float64)
        self._t = train.time_step[pool]
        k = min(self.k, len(pool) - 1)
        self._nn = NearestNeighbors(n_neighbors=k + 1).fit(self._X).kneighbors(
            self._X, return_distance=False)[:, 1:]

    def _generate(self, n):
        base = self.rng.integers(0, len(self._pool), n)
        nb = self._nn[base, self.rng.integers(0, self._nn.shape[1], n)]
        lam = self.rng.uniform(1e-6, 1 - 1e-6, size=(n, 1))
        X = self._X[base] + lam * (self._X[nb] - self._X[base])
        t = np.maximum(self._t[base], self._t[nb])
        self.last_parents = np.column_stack([self._pool[base], self._pool[nb]])
        return X, t, np.full(n, self.target_label), np.zeros((2, 0))


# --------------------------------------------------------------------------- #
# GraphSMOTE (Zhao, Zhang & Wang, WSDM 2021)
# --------------------------------------------------------------------------- #
class GraphSmoteGenerator(_BaseGenerator):
    """GraphSMOTE - synthesises minority nodes and edges on the graph.

    1. Encoder: SGC-style propagation H = [X, AX, A^2X] (A = sym-normalised adjacency
       with self loops), reduced with PCA -> embedding Z. (GraphSMOTE trains a
       GraphSAGE encoder end-to-end with the classifier; we use a parameter-free
       propagation encoder so the generator is model-agnostic and reusable by every
       detector - documented deviation.)
    2. SMOTE in embedding space between a minority node and one of its k nearest
       minority neighbours; the same lambda interpolates the raw features.
    3. Edge generator: a logistic-regression link predictor on [z_u * z_v, |z_u - z_v|]
       trained on observed edges vs. random same-time-step non-edges (GraphSMOTE's
       decoder role). Each synthetic node links to the top candidates above
       ``edge_threshold`` (parents' neighbourhoods + a random sample of its time step),
       with degree drawn from its parents and edge direction from their in/out ratio.
    """

    name = "graphsmote"

    def __init__(self, seed: int = 42, k_neighbors: int = 5, hops: int = 2, emb_dim: int = 64,
                 edge_threshold: float = 0.5, n_random_candidates: int = 200,
                 target_label: int = 1) -> None:
        super().__init__(seed, target_label)
        self.k, self.hops, self.emb_dim = k_neighbors, hops, emb_dim
        self.edge_threshold, self.n_rand = edge_threshold, n_random_candidates

    def _fit(self, train, pool):
        import scipy.sparse as sp
        from sklearn.decomposition import PCA
        from sklearn.linear_model import LogisticRegression
        from sklearn.neighbors import NearestNeighbors

        n = train.num_nodes
        ei = train.edge_index
        X = train.node_features.astype(np.float64)
        mu, sd = X.mean(0), np.maximum(X.std(0), 1e-9)
        H0 = (X - mu) / sd
        A = sp.coo_matrix((np.ones(ei.shape[1]), (ei[0], ei[1])), shape=(n, n)).tocsr()
        A = ((A + A.T) > 0).astype(np.float64) + sp.eye(n)
        dinv = 1.0 / np.sqrt(np.asarray(A.sum(1)).ravel())
        Ahat = sp.diags(dinv) @ A @ sp.diags(dinv)
        hs, h = [H0], H0
        for _ in range(self.hops):
            h = Ahat @ h
            hs.append(h)
        H = np.hstack(hs)
        d = min(self.emb_dim, H.shape[1], n - 1)
        self._Z = PCA(n_components=d, random_state=self.seed).fit_transform(H)
        self._X = X
        self._t = train.time_step
        self._pool = pool
        k = min(self.k, len(pool) - 1)
        self._nn = NearestNeighbors(n_neighbors=k + 1).fit(self._Z[pool]).kneighbors(
            self._Z[pool], return_distance=False)[:, 1:]
        # adjacency lists + degrees
        self._out = [[] for _ in range(n)]
        self._in = [[] for _ in range(n)]
        for a, b in zip(ei[0].tolist(), ei[1].tolist()):
            self._out[a].append(b)
            self._in[b].append(a)
        self._indeg = np.array([len(x) for x in self._in])
        self._outdeg = np.array([len(x) for x in self._out])
        self._by_t = {int(t): np.flatnonzero(self._t == t) for t in np.unique(self._t)}
        # link predictor
        m = min(ei.shape[1], 20000)
        pos = ei[:, self.rng.choice(ei.shape[1], m, replace=False)] if ei.shape[1] else \
            np.zeros((2, 0), np.int64)
        u = self.rng.integers(0, n, 4 * m)
        v = np.array([self.rng.choice(self._by_t[int(self._t[x])]) for x in u])
        keep = u != v
        neg = np.vstack([u[keep], v[keep]])[:, :m]
        P = np.hstack([pos, neg])
        y = np.r_[np.ones(pos.shape[1]), np.zeros(neg.shape[1])]
        self._lp = LogisticRegression(max_iter=2000, C=1.0).fit(self._pair_feats(P[0], P[1]), y) \
            if pos.shape[1] and neg.shape[1] else None

    def _pair_feats(self, u, v, zu=None):
        za = self._Z[u] if zu is None else zu
        zb = self._Z[v]
        return np.hstack([za * zb, np.abs(za - zb)])

    def _generate(self, n):
        base_l = self.rng.integers(0, len(self._pool), n)
        nb_l = self._nn[base_l, self.rng.integers(0, self._nn.shape[1], n)]
        b, nb = self._pool[base_l], self._pool[nb_l]
        lam = self.rng.uniform(1e-6, 1 - 1e-6, size=(n, 1))
        X = self._X[b] + lam * (self._X[nb] - self._X[b])
        Z = self._Z[b] + lam * (self._Z[nb] - self._Z[b])
        t = np.maximum(self._t[b], self._t[nb])
        self.last_parents = np.column_stack([b, nb])
        src, dst = [], []
        for i in range(n):
            ti = int(t[i])
            parents = [p for p in (b[i], nb[i]) if self._t[p] == ti] or [b[i]]
            cand = set()
            for p in parents:
                for q in self._out[p] + self._in[p]:
                    cand.add(q)
                    cand.update(self._out[q])
                    cand.update(self._in[q])
            pool_t = self._by_t[ti]
            cand.update(self.rng.choice(pool_t, min(self.n_rand, len(pool_t)), replace=False).tolist())
            cand.difference_update(parents)
            cand = np.fromiter(cand, dtype=np.int64) if cand else np.zeros(0, np.int64)
            cand = cand[self._t[cand] == ti]
            if cand.size == 0 or self._lp is None:
                continue
            prob = self._lp.predict_proba(self._pair_feats(None, cand, np.repeat(Z[i:i + 1], len(cand), 0)))[:, 1]
            p = parents[int(self.rng.integers(len(parents)))]
            target_deg = max(int(self._indeg[p] + self._outdeg[p]), 1)
            order = np.argsort(-prob)
            chosen = [c for c in order[:target_deg] if prob[c] >= self.edge_threshold] or [order[0]]
            p_in = (self._indeg[p] + 0.5) / (self._indeg[p] + self._outdeg[p] + 1.0)
            gid = self._n_real + i
            for c in chosen:
                if self.rng.random() < p_in:
                    src.append(int(cand[c]))
                    dst.append(gid)
                else:
                    src.append(gid)
                    dst.append(int(cand[c]))
        self._pending_bridges = np.array([src, dst], dtype=np.int64).reshape(2, -1)
        return X, t, np.full(n, self.target_label), np.zeros((2, 0))

    def generate(self, n: int) -> GraphArtifacts:
        out = super().generate(n)
        if n:
            self.last_bridge_edges = self._pending_bridges
        return out


# --------------------------------------------------------------------------- #
# CTGAN / TVAE (Xu et al. 2019) via SDV
# --------------------------------------------------------------------------- #
class _SdvGenerator(_BaseGenerator):
    _cls_name = ""

    def __init__(self, seed: int = 42, epochs: int = 100, batch_size: int = 500,
                 target_label: int = 1, **kwargs) -> None:
        super().__init__(seed, target_label)
        self.epochs, self.batch_size, self.kwargs = epochs, batch_size, kwargs

    def _fit(self, train, pool):
        try:
            import pandas as pd
            import torch
            from sdv import single_table
            from sdv.metadata import Metadata
        except ImportError as e:  # pragma: no cover
            raise ImportError(f"{self.name} needs SDV: pip install -e .[synth]") from e
        torch.manual_seed(self.seed)
        cols = [f"f{i}" for i in range(self._F)]
        df = pd.DataFrame(train.node_features[pool].astype(np.float64), columns=cols)
        df["time_step"] = train.time_step[pool].astype(str)
        self._tname = "nodes"
        md = Metadata.detect_from_dataframes({self._tname: df})
        md.update_column(column_name="time_step", sdtype="categorical", table_name=self._tname)
        for c in cols:
            md.update_column(column_name=c, sdtype="numerical", table_name=self._tname)
        bs = max(10, min(self.batch_size, (len(df) // 10) * 10 or 10))
        cls = getattr(single_table, self._cls_name)
        self._model = cls(md, epochs=self.epochs, batch_size=bs, enforce_min_max_values=False,
                          enforce_rounding=False, enable_gpu=False, **self.kwargs)
        import contextlib
        import io

        # SDV prints a multi-hundred-line "PerformanceAlert" for wide tables (165 features
        # -> ~1.8k CTGAN columns); capture it and keep one line in self.fit_notes.
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            try:
                self._model.fit({self._tname: df})
            except Exception:  # SDV 1.x single-table API takes a DataFrame
                self._model.fit(df)
        self.fit_notes = [ln for ln in buf.getvalue().splitlines() if ln.startswith("PerformanceAlert")]
        self._cols = cols

    def _generate(self, n):
        import torch

        torch.manual_seed(self.seed + 1)
        np.random.seed(self.seed + 1)
        s = self._model.sample(num_rows=n)
        if isinstance(s, dict):
            s = s[self._tname]
        X = s[self._cols].to_numpy(dtype=np.float64)
        t = s["time_step"].astype(int).to_numpy()
        return X, t, np.full(n, self.target_label), np.zeros((2, 0))


class CtganGenerator(_SdvGenerator):
    """CTGAN (SDV) - GAN synthesis of tabular transaction features.

    Fitted on the REAL illicit training rows (features + time_step as a categorical
    column, so synthetic rows get a plausible training-window time step).
    """

    name = "ctgan"
    _cls_name = "CTGANSynthesizer"


class TvaeGenerator(_SdvGenerator):
    """TVAE (SDV) - VAE synthesis of tabular transaction features."""

    name = "tvae"
    _cls_name = "TVAESynthesizer"


# --------------------------------------------------------------------------- #
# DiGress (Vignac et al. 2023)
# --------------------------------------------------------------------------- #
class DiGressGenerator(_BaseGenerator):
    """DiGress - discrete denoising diffusion for laundering subgraphs.

    fit(): extracts k-hop laundering subgraphs around every train-labelled illicit
    node (``extract_subgraphs``), labels each with a typology, and trains the
    typology-conditioned ``DiscreteGraphDiffusion``. ``holdout_frac`` keeps a share of
    real subgraphs out of training for honest MMD/W1 validation (``holdout_subgraphs``).

    generate(n): samples whole subgraphs (sizes from the empirical distribution,
    optionally a fixed ``typology``) until exactly ``n`` nodes exist. Node types
    give labels (illicit 1 / licit 0 / unknown -1). Node features are interpolated
    between two real training-window rows of the same type with the closest degree.
    ``last_subgraph_ids`` / ``last_typologies`` / ``last_samples`` describe the output.
    """

    name = "digress"

    def __init__(self, seed: int = 42, max_nodes: int = 12, min_nodes: int = 3, hops: int = 2,
                 diffusion_steps: int = 50, hidden: tuple[int, ...] = (128, 128),
                 noise_samples_per_graph: int | None = None, max_iter: int = 60,
                 max_graphs: int | None = 2000, holdout_frac: float = 0.0,
                 typology: str | None = None, feature_k: int = 5, target_label: int = 1) -> None:
        super().__init__(seed, target_label)
        self.max_nodes, self.min_nodes, self.hops = max_nodes, min_nodes, hops
        self.T, self.hidden, self.nspg, self.max_iter = diffusion_steps, hidden, noise_samples_per_graph, max_iter
        self.max_graphs, self.holdout_frac, self.feature_k = max_graphs, holdout_frac, feature_k
        self.typology = None if typology is None else TYPOLOGIES.index(typology)
        self.holdout_subgraphs: list[SmallGraph] = []
        self.train_subgraphs: list[SmallGraph] = []

    def _fit(self, train, pool):
        graphs = extract_subgraphs(train.edge_index, train.labels, train.time_step, train.provenance,
                                   max_nodes=self.max_nodes, min_nodes=self.min_nodes, hops=self.hops,
                                   max_graphs=self.max_graphs, seed=self.seed)
        if len(graphs) < 4:
            raise ValueError(f"digress: only {len(graphs)} laundering subgraphs could be extracted")
        idx = self.rng.permutation(len(graphs))
        n_hold = int(round(self.holdout_frac * len(graphs)))
        self.holdout_subgraphs = [graphs[i] for i in sorted(idx[:n_hold])]
        self.train_subgraphs = [graphs[i] for i in sorted(idx[n_hold:])]
        self.model = DiscreteGraphDiffusion(
            T=self.T, max_nodes=self.max_nodes, hidden=self.hidden,
            noise_samples_per_graph=self.nspg, max_iter=self.max_iter, seed=self.seed,
        ).fit(self.train_subgraphs)
        # feature pools: REAL rows inside the training window, by node type
        t_hi = max(g.t for g in self.train_subgraphs)
        real = train.provenance == int(Provenance.REAL)
        types = label_to_type(train.labels)
        deg = np.bincount(train.edge_index.ravel(), minlength=train.num_nodes)
        self._pools = {}
        for k in range(3):
            ids = np.flatnonzero(real & (types == k) & (train.time_step <= t_hi))
            if ids.size == 0:
                ids = pool
            self._pools[k] = (ids, deg[ids])
        self._Xall = train.node_features
        self.illicit_fraction = float(np.mean(np.concatenate([g.x for g in self.train_subgraphs]) == 0))

    def _features_for(self, k: int, d: int) -> np.ndarray:
        ids, degs = self._pools[k]
        near = np.argsort(np.abs(degs - d), kind="stable")[: max(self.feature_k, 2)]
        a, b = self.rng.choice(near, 2, replace=len(near) < 2)
        lam = self.rng.uniform(1e-6, 1 - 1e-6)
        return self._Xall[ids[a]] + lam * (self._Xall[ids[b]] - self._Xall[ids[a]])

    def generate_subgraphs(self, k: int, typology: str | None = None) -> list[SmallGraph]:
        if not self._fitted:
            raise GeneratorNotFittedError("digress.generate_subgraphs() called before fit()")
        ty = self.typology if typology is None else TYPOLOGIES.index(typology)
        return self.model.sample(k, typology=ty, rng=self.rng)

    def _generate(self, n):
        sizes = []
        pool = sum(self.model.size_by_typology.values(), []) if self.typology is None else \
            self.model.size_by_typology.get(self.typology) or sum(self.model.size_by_typology.values(), [])
        while sum(sizes) < n:
            sizes.append(int(self.rng.choice(pool)))
        sizes[-1] -= sum(sizes) - n
        if sizes[-1] <= 0:
            sizes.pop()
        if self.typology is None:
            ys = self.rng.choice(len(TYPOLOGIES), size=len(sizes), p=self.model.typology_freq)
            samples = []
            for y in np.unique(ys):
                pos = np.flatnonzero(ys == y)
                samples += list(zip(pos, self.model.sample(len(pos), typology=int(y),
                                                            sizes=[sizes[i] for i in pos], rng=self.rng)))
            samples = [g for _, g in sorted(samples, key=lambda p: p[0])]
        else:
            samples = self.model.sample(len(sizes), typology=self.typology, sizes=sizes, rng=self.rng)
        X, T, Y, E, S = [], [], [], [], []
        off = 0
        for sid, g in enumerate(samples):
            ei = g.edge_index()
            deg = np.bincount(ei.ravel(), minlength=g.n)
            for i in range(g.n):
                X.append(self._features_for(int(g.x[i]), int(deg[i])))
            T.append(np.full(g.n, g.t))
            Y.append(TYPE_TO_LABEL[g.x])
            E.append(ei + off)
            S.append(np.full(g.n, sid))
            off += g.n
        self.last_samples = samples
        self.last_subgraph_ids = np.concatenate(S)
        self.last_typologies = [TYPOLOGIES[g.typology] for g in samples]
        return np.vstack(X), np.concatenate(T), np.concatenate(Y), np.concatenate(E, axis=1)

    def quality(self, samples: list[SmallGraph] | None = None) -> dict:
        """Validity / uniqueness / novelty / typology-match of ``samples`` (default: last)."""
        return sample_quality(samples if samples is not None else self.last_samples,
                              self.model.train_hashes)
