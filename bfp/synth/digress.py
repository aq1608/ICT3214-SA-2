"""DiGress-style discrete denoising diffusion for laundering subgraphs (Member 2).

Faithful to the DiGress framework (Vignac et al., ICLR 2023, arXiv:2209.14734):

* graphs are categorical: node types X in {illicit, licit, unknown}; for each node pair
  i<j an edge type E in {none, i->j, j->i} (direction = payment flow);
* **marginal noise model** - Q_t = a_t I + (1 - a_t) 1 m^T, where m is the empirical
  marginal of node / edge types in the training subgraphs, with a cosine schedule;
  so q(G_t | G_0) and the posterior q(G_{t-1} | G_t, G_0) are closed-form;
* **x0-parameterisation** - a denoiser predicts p(G_0 | G_t) per node and per pair, and
  the reverse step samples G_{t-1} ~ sum_{x0} p(x0 | G_t) q(G_{t-1} | G_t, x0);
* **structural features** - the denoiser sees noisy in/out/total degrees, neighbour-type
  counts, common neighbours and triangle counts (DiGress adds cycle/spectral features
  for the same reason: MPNN-style denoisers cannot count structure on their own);
* **conditioning** - every input carries the target laundering typology (peel chain,
  fan-out, fan-in, scatter-gather, cycle, other) and the timestep, so sampling can be
  conditioned on a typology.

Deviation (documented in the report): the denoiser is a pair of multilayer perceptrons
(scikit-learn ``MLPClassifier``) over these permutation-equivariant hand-built
features, instead of DiGress's graph transformer. That keeps the generator CPU-only
and fast enough for Elliptic-scale subgraphs (<= ~12 nodes); the diffusion process,
posterior and sampling are the DiGress ones.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

NODE_TYPES = ("illicit", "licit", "unknown")       # type index -> label 1 / 0 / -1
TYPE_TO_LABEL = np.array([1, 0, -1], dtype=np.int8)
EDGE_TYPES = ("none", "fwd", "bwd")                 # pair i<j: fwd = i->j, bwd = j->i
TYPOLOGIES = ("peel_chain", "fan_out", "fan_in", "scatter_gather", "cycle", "other")
KX, KE, KY = len(NODE_TYPES), len(EDGE_TYPES), len(TYPOLOGIES)


def label_to_type(labels: np.ndarray) -> np.ndarray:
    lab = np.asarray(labels)
    return np.where(lab == 1, 0, np.where(lab == 0, 1, 2)).astype(np.int64)


@dataclass
class SmallGraph:
    """A small directed, typed graph (one laundering subgraph)."""

    x: np.ndarray                 # (n,) node type ids
    e: np.ndarray                 # (n, n) edge type ids; only the strict upper triangle is used
    typology: int = TYPOLOGIES.index("other")
    t: int = 0                    # time step the subgraph comes from
    src_nodes: np.ndarray | None = None   # real node ids (for extracted graphs)

    @property
    def n(self) -> int:
        return int(self.x.shape[0])

    def edge_index(self) -> np.ndarray:
        iu, ju = np.triu_indices(self.n, k=1)
        et = self.e[iu, ju]
        src = np.concatenate([iu[et == 1], ju[et == 2]])
        dst = np.concatenate([ju[et == 1], iu[et == 2]])
        return np.vstack([src, dst]).astype(np.int64)


def from_edge_index(n: int, edge_index: np.ndarray) -> np.ndarray:
    e = np.zeros((n, n), dtype=np.int64)
    for a, b in zip(edge_index[0].tolist(), edge_index[1].tolist()):
        if a == b:
            continue
        i, j = (a, b) if a < b else (b, a)
        if e[i, j] == 0:
            e[i, j] = 1 if a < b else 2
    return e


# --------------------------------------------------------------------------- #
# Typology labelling (heuristic, mirrors AMLSim / Elliptic2 laundering "shapes")
# --------------------------------------------------------------------------- #
def classify_typology(n: int, edge_index: np.ndarray) -> int:
    import networkx as nx

    g = nx.DiGraph()
    g.add_nodes_from(range(n))
    g.add_edges_from(zip(edge_index[0].tolist(), edge_index[1].tolist()))
    if g.number_of_edges() == 0:
        return TYPOLOGIES.index("other")
    try:
        nx.find_cycle(g)
        return TYPOLOGIES.index("cycle")
    except nx.NetworkXNoCycle:
        pass
    ind = np.array([d for _, d in g.in_degree()])
    outd = np.array([d for _, d in g.out_degree()])
    # scatter-gather: a source fans out to >=2 intermediaries that reconverge on one sink
    for s in np.flatnonzero(outd >= 2):
        succ = set(g.successors(int(s)))
        for t in np.flatnonzero(ind >= 2):
            if t != s and len(succ & set(g.predecessors(int(t)))) >= 2:
                return TYPOLOGIES.index("scatter_gather")
    if outd.max() >= 3 and outd.max() >= ind.max():
        return TYPOLOGIES.index("fan_out")
    if ind.max() >= 3:
        return TYPOLOGIES.index("fan_in")
    if nx.dag_longest_path_length(g) >= 3 and max(outd.max(), ind.max()) <= 2:
        return TYPOLOGIES.index("peel_chain")
    return TYPOLOGIES.index("other")


# --------------------------------------------------------------------------- #
# Subgraph extraction from the (train-view) transaction graph
# --------------------------------------------------------------------------- #
def extract_subgraphs(edge_index: np.ndarray, labels: np.ndarray, time_step: np.ndarray,
                      provenance: np.ndarray | None = None, max_nodes: int = 12,
                      min_nodes: int = 3, hops: int = 2, max_graphs: int | None = None,
                      seed: int = 42) -> list[SmallGraph]:
    """k-hop neighbourhoods around each labelled-illicit REAL node (illicit neighbours first)."""
    n = len(labels)
    nbrs: list[list[int]] = [[] for _ in range(n)]
    for a, b in zip(edge_index[0].tolist(), edge_index[1].tolist()):
        if a != b:
            nbrs[a].append(b)
            nbrs[b].append(a)
    seeds = np.flatnonzero((labels == 1) & ((provenance == 0) if provenance is not None else True))
    out, seen = [], set()
    types = label_to_type(labels)
    eset = set(zip(edge_index[0].tolist(), edge_index[1].tolist()))
    for s in seeds.tolist():
        order, depth = [s], {s: 0}
        q = [s]
        while q and len(order) < max_nodes:
            u = q.pop(0)
            if depth[u] >= hops:
                continue
            cand = sorted(set(nbrs[u]) - set(depth), key=lambda v: (labels[v] != 1, v))
            for v in cand:
                if len(order) >= max_nodes:
                    break
                depth[v] = depth[u] + 1
                order.append(v)
                q.append(v)
        if len(order) < min_nodes:
            continue
        key = frozenset(order)
        if key in seen:
            continue
        seen.add(key)
        loc = {v: i for i, v in enumerate(order)}
        ei = np.array([[loc[a], loc[b]] for a in order for b in nbrs[a]
                       if b in loc and (a, b) in eset], dtype=np.int64).reshape(-1, 2).T
        m = len(order)
        e = from_edge_index(m, ei)
        g = SmallGraph(types[order], e, classify_typology(m, ei), int(time_step[s]),
                       np.asarray(order, dtype=np.int64))
        out.append(g)
    if max_graphs is not None and len(out) > max_graphs:
        rng = np.random.default_rng(seed)
        out = [out[i] for i in sorted(rng.choice(len(out), max_graphs, replace=False))]
    return out


# --------------------------------------------------------------------------- #
# Diffusion model
# --------------------------------------------------------------------------- #
def _cosine_alpha_bar(T: int, s: float = 0.008) -> np.ndarray:
    steps = np.arange(T + 1, dtype=np.float64)
    f = np.cos(((steps / T) + s) / (1 + s) * np.pi / 2) ** 2
    ab = f / f[0]
    return np.clip(ab, 1e-6, 1.0)


def _onehot(idx: np.ndarray, k: int) -> np.ndarray:
    o = np.zeros((len(idx), k), dtype=np.float64)
    o[np.arange(len(idx)), idx] = 1.0
    return o


def _features(batch: list[tuple[np.ndarray, np.ndarray, int]], t_frac: np.ndarray,
              max_nodes: int) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Node rows and pair rows for a batch of noisy graphs (x_t, e_t, typology)."""
    node_rows, pair_rows, spans = [], [], []
    for (x, e, y), tf in zip(batch, t_frac):
        n = len(x)
        d = np.zeros((n, n))
        iu, ju = np.triu_indices(n, k=1)
        et = e[iu, ju]
        d[iu[et == 1], ju[et == 1]] = 1
        d[ju[et == 2], iu[et == 2]] = 1
        u = np.maximum(d, d.T)
        outd, ind, deg = d.sum(1), d.sum(0), u.sum(1)
        xo = _onehot(x, KX)
        nbr_t = u @ xo
        uu = u @ u
        dd = d @ d                                   # directed 2-paths i->k->j
        tri = np.einsum("ij,ji->i", uu, u) / 2.0
        # undirected shortest-path distance (n <= max_nodes, so BFS by matrix powers)
        dist = np.full((n, n), float(n))
        np.fill_diagonal(dist, 0.0)
        reach = np.eye(n, dtype=bool)
        frontier = np.eye(n)
        for step in range(1, n):
            frontier = (frontier @ u) > 0
            new = frontier & ~reach
            if not new.any():
                break
            dist[new] = step
            reach |= new
            frontier = frontier.astype(float)
        comp = reach.sum(1)                          # size of own component
        n_comp = len({tuple(r) for r in reach})
        dens = u.sum() / max(n * (n - 1), 1)
        glob = np.concatenate([[n / max_nodes, tf, dens, n_comp / n], xo.mean(0),
                               _onehot(np.array([y]), KY)[0]])
        nf = np.column_stack([xo, ind / n, outd / n, deg / n, nbr_t / n, tri / max(n, 1),
                              comp / n, (deg == 0).astype(float)])
        node_rows.append(np.hstack([nf, np.repeat(glob[None], n, 0)]))
        if len(iu):
            pf = np.column_stack([_onehot(et, KE), xo[iu], xo[ju], ind[iu] / n, outd[iu] / n,
                                  ind[ju] / n, outd[ju] / n, uu[iu, ju] / n,
                                  dd[iu, ju] / n, dd[ju, iu] / n, np.minimum(dist[iu, ju], n) / n,
                                  reach[iu, ju].astype(float), comp[iu] / n, comp[ju] / n])
            pair_rows.append(np.hstack([pf, np.repeat(glob[None], len(iu), 0)]))
        spans.append((n, len(iu)))
    nr = np.vstack(node_rows) if node_rows else np.zeros((0, 1))
    pr = np.vstack(pair_rows) if pair_rows else np.zeros((0, 1))
    return nr, pr, spans


@dataclass
class DiscreteGraphDiffusion:
    """Marginal-transition discrete diffusion over small typed digraphs."""

    T: int = 50
    max_nodes: int = 12
    hidden: tuple[int, ...] = (128, 128)
    noise_samples_per_graph: int | None = None   # None = auto: clip(3000 / #graphs, 6, 30)
    max_iter: int = 60
    seed: int = 42
    m_x: np.ndarray = field(default=None, repr=False)
    m_e: np.ndarray = field(default=None, repr=False)
    size_by_typology: dict = field(default_factory=dict, repr=False)
    t_by_typology: dict = field(default_factory=dict, repr=False)
    typology_freq: np.ndarray = field(default=None, repr=False)
    _node_clf: object = field(default=None, repr=False)
    _pair_clf: object = field(default=None, repr=False)

    # ---------------------------------------------------------------- #
    def fit(self, graphs: list[SmallGraph]) -> "DiscreteGraphDiffusion":
        from sklearn.neural_network import MLPClassifier

        if len(graphs) < 2:
            raise ValueError("need at least 2 training subgraphs")
        if max(g.n for g in graphs) > self.max_nodes:
            raise ValueError(f"subgraph larger than max_nodes={self.max_nodes}")
        rng = np.random.default_rng(self.seed)
        self.alpha_bar = _cosine_alpha_bar(self.T)
        cx = np.bincount(np.concatenate([g.x for g in graphs]), minlength=KX).astype(float)
        ce = np.zeros(KE)
        for g in graphs:
            iu, ju = np.triu_indices(g.n, k=1)
            ce += np.bincount(g.e[iu, ju], minlength=KE)
        self.m_x = (cx + 1e-3) / (cx + 1e-3).sum()
        self.m_e = (ce + 1e-3) / (ce + 1e-3).sum()
        for g in graphs:
            self.size_by_typology.setdefault(g.typology, []).append(g.n)
            self.t_by_typology.setdefault(g.typology, []).append(g.t)
        tf = np.bincount([g.typology for g in graphs], minlength=KY).astype(float)
        self.typology_freq = tf / tf.sum()

        nspg = self.noise_samples_per_graph or int(np.clip(np.ceil(3000 / len(graphs)), 6, 30))
        self.noise_samples_used = nspg
        batch, tfr, yx, ye = [], [], [], []
        for _ in range(nspg):
            for g in graphs:
                t = int(rng.integers(1, self.T + 1))
                xt, et = self._noise(g.x, g.e, t, rng)
                batch.append((xt, et, g.typology))
                tfr.append(t / self.T)
                yx.append(g.x)
                iu, ju = np.triu_indices(g.n, k=1)
                ye.append(g.e[iu, ju])
        nx_, pe_, _ = _features(batch, np.asarray(tfr), self.max_nodes)
        yx_, ye_ = np.concatenate(yx), np.concatenate(ye)
        # No early stopping: every epoch sees freshly-noised graphs at all timesteps, and
        # validation accuracy is dominated by the "no edge" class, so it stops far too early.
        kw = dict(hidden_layer_sizes=self.hidden, max_iter=self.max_iter, early_stopping=False,
                  tol=1e-5, n_iter_no_change=self.max_iter, random_state=self.seed,
                  batch_size=512, learning_rate_init=1e-3, alpha=1e-4)
        self._node_clf = MLPClassifier(**kw).fit(nx_, yx_)
        self._pair_clf = MLPClassifier(**kw).fit(pe_, ye_)
        self.train_hashes = {wl_hash(g) for g in graphs}
        return self

    def _noise(self, x, e, t, rng):
        ab = self.alpha_bar[t]
        px = ab * _onehot(x, KX) + (1 - ab) * self.m_x
        xt = _sample_rows(px, rng)
        iu, ju = np.triu_indices(len(x), k=1)
        pe = ab * _onehot(e[iu, ju], KE) + (1 - ab) * self.m_e
        et = np.zeros_like(e)
        et[iu, ju] = _sample_rows(pe, rng)
        return xt, et

    @staticmethod
    def _proba(clf, feats, k):
        out = np.zeros((len(feats), k))
        if len(feats):
            out[:, clf.classes_] = clf.predict_proba(feats)
        return out

    def _posterior(self, p0: np.ndarray, xt: np.ndarray, t: int, m: np.ndarray) -> np.ndarray:
        """p(x_{t-1} | x_t) = sum_c p0[c] q(x_{t-1} | x_t, x0=c) for categorical rows."""
        k = len(m)
        a_t = self.alpha_bar[t] / self.alpha_bar[t - 1]
        ab_prev = self.alpha_bar[t - 1] if t - 1 > 0 else 1.0
        qt = a_t * np.eye(k) + (1 - a_t) * np.tile(m, (k, 1))       # Q_t[k_prev, k_t]
        qbar = ab_prev * np.eye(k) + (1 - ab_prev) * np.tile(m, (k, 1))  # Qbar_{t-1}[x0, k_prev]
        left = qt[:, xt].T                                            # (rows, k_prev)
        unnorm = left[:, None, :] * qbar[None, :, :]                  # (rows, x0, k_prev)
        unnorm /= np.maximum(unnorm.sum(-1, keepdims=True), 1e-12)
        return np.einsum("rc,rck->rk", p0, unnorm)

    # ---------------------------------------------------------------- #
    def sample(self, k: int, typology: int | None = None, sizes: list[int] | None = None,
               rng: np.random.Generator | None = None) -> list[SmallGraph]:
        if self._node_clf is None:
            raise RuntimeError("DiscreteGraphDiffusion.sample() called before fit()")
        rng = rng or np.random.default_rng(self.seed)
        ys = ([typology] * k if typology is not None
              else list(rng.choice(KY, size=k, p=self.typology_freq)))
        if sizes is None:
            sizes = []
            for y in ys:
                pool = self.size_by_typology.get(y) or sum(self.size_by_typology.values(), [])
                sizes.append(int(rng.choice(pool)))
        xs = [_sample_rows(np.tile(self.m_x, (n, 1)), rng) for n in sizes]
        es = []
        for n in sizes:
            e = np.zeros((n, n), dtype=np.int64)
            iu, ju = np.triu_indices(n, k=1)
            e[iu, ju] = _sample_rows(np.tile(self.m_e, (len(iu), 1)), rng)
            es.append(e)
        for t in range(self.T, 0, -1):
            nf, pf, spans = _features(list(zip(xs, es, ys)), np.full(k, t / self.T), self.max_nodes)
            px0 = self._proba(self._node_clf, nf, KX)
            pe0 = self._proba(self._pair_clf, pf, KE)
            xt_all = np.concatenate(xs)
            et_all = np.concatenate([e[np.triu_indices(len(e), k=1)] for e in es]) if pf.size \
                else np.zeros(0, dtype=np.int64)
            px = self._posterior(px0, xt_all, t, self.m_x)
            pe = self._posterior(pe0, et_all, t, self.m_e) if len(et_all) else pe0
            new_x = _sample_rows(px, rng)
            new_e = _sample_rows(pe, rng) if len(et_all) else et_all
            oi = oe = 0
            for gi, (n, p) in enumerate(spans):
                xs[gi] = new_x[oi:oi + n]
                e = np.zeros((n, n), dtype=np.int64)
                iu, ju = np.triu_indices(n, k=1)
                e[iu, ju] = new_e[oe:oe + p]
                es[gi] = e
                oi += n
                oe += p
        out = []
        for x, e, y in zip(xs, es, ys):
            tpool = self.t_by_typology.get(y) or sum(self.t_by_typology.values(), [])
            out.append(SmallGraph(x, e, int(y), int(rng.choice(tpool))))
        return out


def _sample_rows(p: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    if p.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    p = p / p.sum(1, keepdims=True)
    u = rng.random(p.shape[0])[:, None]
    return np.minimum((np.cumsum(p, axis=1) < u).sum(1), p.shape[1] - 1).astype(np.int64)


# --------------------------------------------------------------------------- #
# Sample-quality metrics (DiGress / GraphRNN conventions)
# --------------------------------------------------------------------------- #
def wl_hash(g: SmallGraph) -> str:
    """Weisfeiler-Lehman hash of the typed digraph (isomorphism proxy for novelty/uniqueness)."""
    import warnings

    import networkx as nx

    h = nx.DiGraph()
    for i, t in enumerate(g.x.tolist()):
        h.add_node(i, t=str(t))
    ei = g.edge_index()
    h.add_edges_from(zip(ei[0].tolist(), ei[1].tolist()))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return nx.weisfeiler_lehman_graph_hash(h, node_attr="t", iterations=3)


def sample_quality(samples: list[SmallGraph], train_hashes: set[str]) -> dict:
    """validity (weakly connected AND >=1 illicit node), uniqueness, novelty, typology match."""
    import networkx as nx

    if not samples:
        return {"n": 0}
    valid, hashes, match = [], [], []
    for g in samples:
        h = nx.DiGraph()
        h.add_nodes_from(range(g.n))
        ei = g.edge_index()
        h.add_edges_from(zip(ei[0].tolist(), ei[1].tolist()))
        valid.append(nx.is_weakly_connected(h) and bool((g.x == 0).any()))
        hashes.append(wl_hash(g))
        match.append(classify_typology(g.n, ei) == g.typology)
    uniq = len(set(hashes)) / len(hashes)
    novel = float(np.mean([h not in train_hashes for h in hashes]))
    return {"n": len(samples), "validity": float(np.mean(valid)), "uniqueness": uniq,
            "novelty": novel, "typology_match": float(np.mean(match)),
            "typology_counts": dict(Counter(TYPOLOGIES[g.typology] for g in samples))}
