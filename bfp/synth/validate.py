"""Statistical validation of synthetic data (Member 2).

MMD + first-Wasserstein distance on node-degree and clustering-coefficient
distributions. See Requirements 3.5, 3.6.

Definitions (so the numbers in the report are unambiguous):

* ``mmd(real, synth)`` - Maximum Mean Discrepancy with a Gaussian RBF kernel,
  ``sqrt(max(MMD^2_biased, 0))``. Bandwidth = median pairwise distance of the pooled
  sample (median heuristic, Gretton et al. 2012). Inputs may be 1-D samples
  (degrees, clustering coefficients) or 2-D ``(n, d)`` feature matrices. Range
  ``[0, sqrt(2)]``; 0 = identical distributions.
* ``wasserstein1(real, synth)`` - exact 1-D earth-mover distance between the
  empirical distributions; for 2-D inputs the mean of the per-column distances.
  With ``normalize=True`` (default) values are divided by the real sample's
  standard deviation, so the distance is in units of "real std" and comparable
  across degrees (unbounded) and clustering coefficients ([0, 1]).
* Large inputs are subsampled (``max_samples``, seeded) - deterministic.

Acceptance thresholds come from ``configs/default.yaml``: ``synth.mmd_max`` and
``synth.wasserstein_max``. Always report the real-vs-real noise floor (fit half
vs held-out half) next to the synthetic numbers.
"""
from __future__ import annotations

import numpy as np

from bfp.contracts import GraphArtifacts

__all__ = [
    "DistributionValidatorImpl",
    "degree_sequence",
    "clustering_sequence",
    "graph_stat_samples",
]


class DistributionValidatorImpl:
    """Compute distribution distances between real and synthetic data."""

    def __init__(self, seed: int = 42, max_samples: int = 2000, normalize: bool = True) -> None:
        self.seed = seed
        self.max_samples = max_samples
        self.normalize = normalize

    # ------------------------------------------------------------------ #
    @staticmethod
    def _as2d(a: np.ndarray) -> np.ndarray:
        a = np.asarray(a, dtype=np.float64)
        if a.ndim == 1:
            a = a[:, None]
        if a.ndim != 2:
            raise ValueError("expected a 1-D sample or an (n, d) matrix")
        if a.shape[0] == 0:
            raise ValueError("empty sample")
        if not np.isfinite(a).all():
            raise ValueError("sample contains NaN/inf")
        return a

    def _sub(self, a: np.ndarray, salt: int) -> np.ndarray:
        if a.shape[0] <= self.max_samples:
            return a
        rng = np.random.default_rng(self.seed + salt)
        return a[rng.choice(a.shape[0], self.max_samples, replace=False)]

    def mmd(self, real: np.ndarray, synth: np.ndarray) -> float:
        x = self._sub(self._as2d(real), 1)
        y = self._sub(self._as2d(synth), 2)
        if x.shape[1] != y.shape[1]:
            raise ValueError("real and synth have different dimensionality")
        z = np.vstack([x, y])
        sq = np.sum(z * z, axis=1)
        d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * z @ z.T, 0.0)
        iu = np.triu_indices(len(z), k=1)
        med = np.median(d2[iu]) if len(iu[0]) else 0.0
        bw2 = med if med > 1e-12 else 1.0  # sigma^2 = median squared distance
        k = np.exp(-d2 / (2.0 * bw2))
        n = len(x)
        kxx, kyy, kxy = k[:n, :n].mean(), k[n:, n:].mean(), k[:n, n:].mean()
        return float(np.sqrt(max(kxx + kyy - 2.0 * kxy, 0.0)))

    def wasserstein1(self, real: np.ndarray, synth: np.ndarray) -> float:
        x = self._as2d(real)
        y = self._as2d(synth)
        if x.shape[1] != y.shape[1]:
            raise ValueError("real and synth have different dimensionality")
        out = []
        for j in range(x.shape[1]):
            w = _w1_1d(x[:, j], y[:, j])
            if self.normalize:
                sd = x[:, j].std()
                w = w / sd if sd > 1e-12 else w
            out.append(w)
        return float(np.mean(out))

    # ------------------------------------------------------------------ #
    def compare(self, real: np.ndarray, synth: np.ndarray, mmd_max: float | None = None,
                w1_max: float | None = None) -> dict:
        """Both distances + pass/fail against thresholds (raw W1 included for reference)."""
        raw = DistributionValidatorImpl(self.seed, self.max_samples, normalize=False)
        out = {"mmd": self.mmd(real, synth), "w1": self.wasserstein1(real, synth),
               "w1_raw": raw.wasserstein1(real, synth),
               "n_real": int(np.asarray(real).shape[0]), "n_synth": int(np.asarray(synth).shape[0])}
        if mmd_max is not None:
            out["mmd_pass"] = out["mmd"] <= mmd_max
        if w1_max is not None:
            out["w1_pass"] = out["w1"] <= w1_max
        return out


def _w1_1d(u: np.ndarray, v: np.ndarray) -> float:
    """Exact W1 between two empirical 1-D distributions (integral of |F_u - F_v|)."""
    u, v = np.sort(u), np.sort(v)
    allv = np.concatenate([u, v])
    allv.sort(kind="mergesort")
    deltas = np.diff(allv)
    cu = np.searchsorted(u, allv[:-1], side="right") / len(u)
    cv = np.searchsorted(v, allv[:-1], side="right") / len(v)
    return float(np.sum(np.abs(cu - cv) * deltas))


# --------------------------------------------------------------------------- #
# Graph statistics
# --------------------------------------------------------------------------- #
def degree_sequence(graph: GraphArtifacts, nodes: np.ndarray | None = None) -> np.ndarray:
    """Total (in+out, undirected-equivalent) degree of each node (or of ``nodes``)."""
    deg = np.bincount(graph.edge_index.ravel(), minlength=graph.num_nodes) if graph.num_edges \
        else np.zeros(graph.num_nodes, dtype=np.int64)
    return deg if nodes is None else deg[np.asarray(nodes, dtype=np.int64)]


def clustering_sequence(graph: GraphArtifacts, nodes: np.ndarray | None = None) -> np.ndarray:
    """Local clustering coefficient on the undirected simple graph (NetworkX definition)."""
    import networkx as nx

    g = nx.Graph()
    g.add_nodes_from(range(graph.num_nodes))
    ei = graph.edge_index
    g.add_edges_from((int(a), int(b)) for a, b in zip(ei[0], ei[1]) if a != b)
    target = range(graph.num_nodes) if nodes is None else [int(i) for i in nodes]
    cc = nx.clustering(g, nodes=list(target))
    return np.array([cc[i] for i in target], dtype=np.float64)


def graph_stat_samples(graphs: list[tuple[int, np.ndarray]]) -> dict[str, np.ndarray]:
    """Pooled node-level degree / clustering samples over many small graphs.

    ``graphs`` is a list of ``(num_nodes, edge_index)``. Used for subgraph-level
    validation (DiGress vs real laundering subgraphs), GraphRNN/DiGress-style.
    """
    import networkx as nx

    degs, ccs, sizes, dens = [], [], [], []
    for n, ei in graphs:
        g = nx.Graph()
        g.add_nodes_from(range(n))
        g.add_edges_from((int(a), int(b)) for a, b in zip(ei[0], ei[1]) if a != b)
        degs.extend(d for _, d in g.degree())
        ccs.extend(nx.clustering(g).values())
        sizes.append(n)
        dens.append(nx.density(g) if n > 1 else 0.0)
    return {"degree": np.asarray(degs, float), "clustering": np.asarray(ccs, float),
            "size": np.asarray(sizes, float), "density": np.asarray(dens, float)}
