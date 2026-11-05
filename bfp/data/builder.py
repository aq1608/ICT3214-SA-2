"""Graph construction from Elliptic / Elliptic++ / Elliptic2 (Member 1).

One entry point, :meth:`GraphBuilderImpl.build`, turns a directory of raw CSVs
into validated :class:`~bfp.contracts.GraphArtifacts`. Everything that can fail
on malformed input is checked *before* a single byte is written, so a bad raw
directory never leaves a half-built ``artifacts/`` behind.

Supported ``BuildConfig.dataset`` values:

``elliptic``
    The Kaggle release: header-less ``elliptic_txs_features.csv`` (txId, time
    step, 93 local + 72 aggregate features), ``elliptic_txs_classes.csv``,
    ``elliptic_txs_edgelist.csv``.
``elliptic++``
    The Elliptic++ transactions dataset: same 165 features plus 17
    de-anonymised ones.
``elliptic++wallets``
    The Elliptic++ actors dataset: one node per wallet address (its first
    appearance) and the address-to-address edge list. The only dataset whose
    node keys are real Bitcoin addresses.
``elliptic2``
    The labelled candidate laundering subgraphs, at cluster level; no
    timestamps. The 49.3M-node background graph is not loaded: only the features
    of subgraph nodes are read from it.

Raw directories are searched recursively, so Kaggle / Google-Drive archives can
be unzipped as they come. See ``docs/DATA.md`` for the data dictionary.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from bfp.contracts import GraphArtifacts, Provenance, SchemaError, all_real, validate_graph

from . import io as _io

__all__ = ["BuildConfig", "BuildResult", "GraphBuilderImpl", "DATASETS"]

DATASETS = ("elliptic", "elliptic++", "elliptic++wallets", "elliptic2")

#: Elliptic's class codes. "unknown" / "3" is an *unlabelled* node, not a class.
_LABEL_CODES = {"1": 1, "2": 0, "3": -1, "unknown": -1, "": -1, "nan": -1}

_FEATURE_SETS = ("all", "local", "elliptic")
_NORMALIZE_MODES = ("auto", "none", "zscore", "log1p_zscore")


@dataclass(frozen=True)
class BuildConfig:
    """Configuration for a graph build.

    Args:
        seed: reserved for reproducibility; the build itself is deterministic.
        dataset: one of :data:`DATASETS`.
        feature_set: ``all`` | ``local`` (Weber "LF", 93 features) |
            ``elliptic`` (Weber "AF", 165 features).
        normalize: ``auto`` leaves Elliptic's already-standardised features
            alone and applies signed-log1p + z-score to raw ones.
        fit_until_t: last time step used to fit imputation medians and z-score
            statistics. ``None`` fits on everything (Elliptic2 has no time).
        out_dir: when set, the graph is persisted there after validation.
    """

    seed: int = 42
    dataset: str = "elliptic"
    feature_set: str = "all"
    normalize: str = "auto"
    fit_until_t: int | None = None
    out_dir: str | None = None


@dataclass
class BuildResult:
    """Everything the build produced besides the graph itself."""

    graph: GraphArtifacts
    node_keys: list[str]
    feature_names: list[str]
    meta: dict
    side_tables: dict[str, pd.DataFrame] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# raw-file helpers
# --------------------------------------------------------------------------- #
def _find(root: str, name: str) -> str | None:
    """First (lexicographically) file called ``name`` anywhere under ``root``."""
    hits = []
    want = name.lower()
    for dirpath, _, files in os.walk(root):
        hits.extend(os.path.join(dirpath, f) for f in files if f.lower() == want)
    return sorted(hits)[0] if hits else None


def _require(root: str, name: str) -> str:
    path = _find(root, name)
    if path is None:
        raise SchemaError(f"{name} not found under {root!r}")
    return path


def _read_csv(path: str, **kw) -> pd.DataFrame:
    try:
        return pd.read_csv(path, **kw)
    except SchemaError:
        raise
    except Exception as exc:  # noqa: BLE001 - any parse failure is a schema failure
        raise SchemaError(f"cannot parse {path}: {exc}") from exc


def _read_csv_rows_with(path: str, column: str, wanted: np.ndarray) -> pd.DataFrame:
    """Rows whose ``column`` is in ``wanted``, read in chunks for files too big for RAM."""
    try:
        kept = []
        for chunk in pd.read_csv(path, chunksize=1_000_000):
            _require_columns(chunk, [column], path)
            kept.append(chunk[chunk[column].isin(wanted)])
    except SchemaError:
        raise
    except Exception as exc:  # noqa: BLE001 - any parse failure is a schema failure
        raise SchemaError(f"cannot parse {path}: {exc}") from exc
    if not kept:
        raise SchemaError(f"{path} has no data rows")
    return pd.concat(kept, ignore_index=True)


def _require_columns(df: pd.DataFrame, columns, path: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise SchemaError(f"{path} is missing column(s) {missing}; found {list(df.columns)[:8]}...")


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _encode_labels(values: pd.Series, path: str) -> np.ndarray:
    """Map Elliptic class codes to {1 illicit, 0 licit, -1 unknown}."""
    def one(v):
        s = str(v).strip()
        if s.endswith(".0"):
            s = s[:-2]
        s = s.lower()
        if s not in _LABEL_CODES:
            raise SchemaError(f"{path}: unexpected class value {v!r}")
        return _LABEL_CODES[s]

    return np.array([one(v) for v in values], dtype=np.int8)


# --------------------------------------------------------------------------- #
# feature handling
# --------------------------------------------------------------------------- #
def _is_prestandardised(dataset: str, name: str) -> bool:
    """Columns Elliptic already z-scored; ``normalize: auto`` leaves these alone."""
    if dataset == "elliptic":
        return True
    if dataset == "elliptic++":
        return name.startswith(("Local_feature_", "Aggregate_feature_"))
    return False


def _select_features(dataset: str, names: list[str], feature_set: str) -> list[int]:
    if feature_set not in _FEATURE_SETS:
        raise SchemaError(f"feature_set must be one of {_FEATURE_SETS}, got {feature_set!r}")
    if feature_set == "all" or dataset in ("elliptic++wallets", "elliptic2"):
        return list(range(len(names)))
    if dataset == "elliptic":
        local = [i for i, n in enumerate(names) if n.startswith("local_")]
        agg = [i for i, n in enumerate(names) if n.startswith("agg_")]
    else:  # elliptic++
        local = [i for i, n in enumerate(names) if n.startswith("Local_feature_")]
        agg = [i for i, n in enumerate(names) if n.startswith("Aggregate_feature_")]
    return local if feature_set == "local" else local + agg


def _clean_and_normalize(
    X: np.ndarray, names: list[str], dataset: str, mode: str, fit_mask: np.ndarray,
) -> tuple[np.ndarray, str, dict]:
    """Impute, optionally standardise, and report what was touched.

    Statistics come from ``fit_mask`` rows only (the training window), so no
    test-period value ever influences a training feature.
    """
    if mode not in _NORMALIZE_MODES:
        raise SchemaError(f"normalize must be one of {_NORMALIZE_MODES}, got {mode!r}")
    Z = np.asarray(X, dtype=np.float64)
    cleaning = {}

    bad = ~np.isfinite(Z)
    cleaning["non_finite_feature_cells_imputed"] = int(bad.sum())
    if bad.any():
        Z[bad] = np.nan
        fit_rows = Z[fit_mask] if fit_mask.any() else Z
        with np.errstate(all="ignore"):
            med = np.nanmedian(fit_rows, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        Z = np.where(np.isnan(Z), med, Z)

    if mode == "none":
        cols: list[int] = []
        kind = "none"
    elif mode == "auto":
        cols = [i for i, n in enumerate(names) if not _is_prestandardised(dataset, n)]
        kind = "log1p_zscore"
    else:
        cols = list(range(len(names)))
        kind = mode

    if not cols:
        cleaning["features_standardised"] = 0
        return Z.astype(np.float32), "none (features already standardised)", cleaning

    sub = Z[:, cols]
    if kind == "log1p_zscore":
        sub = np.sign(sub) * np.log1p(np.abs(sub))
    rows = sub[fit_mask] if fit_mask.any() else sub
    mu, sd = rows.mean(axis=0), rows.std(axis=0)
    constant = sd < 1e-12
    out = (sub - mu) / np.where(constant, 1.0, sd)
    out[:, constant] = 0.0
    Z[:, cols] = out
    cleaning["features_standardised"] = len(cols)
    cleaning["constant_features_zeroed"] = int(constant.sum())
    return Z.astype(np.float32), kind, cleaning


# --------------------------------------------------------------------------- #
# builder
# --------------------------------------------------------------------------- #
class GraphBuilderImpl:
    """Ingest raw CSVs and produce validated :class:`GraphArtifacts`.

    Implements the ``GraphBuilder`` protocol. After a build, ``last_build``
    carries the node keys, feature names, metadata and side tables.
    """

    def __init__(self) -> None:
        self.last_build: BuildResult | None = None

    # -- public ------------------------------------------------------------ #
    def build(self, raw_dir: str, cfg: BuildConfig) -> GraphArtifacts:
        if cfg.dataset not in DATASETS:
            raise SchemaError(f"dataset must be one of {DATASETS}, got {cfg.dataset!r}")
        if not os.path.isdir(raw_dir):
            raise SchemaError(f"raw directory does not exist: {raw_dir!r}")

        readers = {
            "elliptic": self._read_elliptic,
            "elliptic++": self._read_ellipticpp,
            "elliptic++wallets": self._read_ellipticpp_wallets,
            "elliptic2": self._read_elliptic2,
        }
        base, X, names, sources, notes, extra = readers[cfg.dataset](raw_dir)
        base = base.reset_index(drop=True)

        # ---- canonical node order: sorted raw id -> contiguous node ids ----
        dup_mask = base["raw_id"].duplicated()
        dup = int(dup_mask.sum())
        if dup:
            base = base[~dup_mask]
            notes.append(f"dropped {dup} duplicate node row(s), kept the first occurrence")
        order = base.sort_values("raw_id", kind="mergesort").index.to_numpy()
        base = base.loc[order].reset_index(drop=True)
        X = np.asarray(X, dtype=np.float64)[order]
        raw_index = pd.Index(base["raw_id"])
        n = len(base)
        if n == 0:
            raise SchemaError(f"{cfg.dataset}: no nodes found under {raw_dir!r}")

        # ---- features ------------------------------------------------------
        keep = _select_features(cfg.dataset, names, cfg.feature_set)
        names = [names[i] for i in keep]
        X = X[:, keep] if keep else np.zeros((n, 0), dtype=np.float64)
        time_step = base["time_step"].to_numpy(dtype=np.int32)
        labels = base["label"].to_numpy(dtype=np.int8)

        fit_mask = (np.ones(n, dtype=bool) if cfg.fit_until_t is None
                    else time_step <= int(cfg.fit_until_t))
        if cfg.fit_until_t is not None and not fit_mask.any():
            notes.append(f"no node has time_step <= {cfg.fit_until_t}; "
                         "feature statistics fitted on all rows instead")
        X, kind, cleaning = _clean_and_normalize(X, names, cfg.dataset, cfg.normalize, fit_mask)
        stats_fitted_on = ("none (features already standardised)" if kind.startswith("none")
                           else "all time steps" if cfg.fit_until_t is None or not fit_mask.any()
                           else f"time_step <= {int(cfg.fit_until_t)}")

        # ---- edges ---------------------------------------------------------
        edge_index, edge_cleaning = _build_edge_index(extra["edges"], raw_index)
        cleaning.update(edge_cleaning)
        cleaning["duplicate_node_rows_dropped"] = dup

        graph = GraphArtifacts(
            edge_index=edge_index,
            node_features=np.ascontiguousarray(X, dtype=np.float32),
            time_step=np.ascontiguousarray(time_step, dtype=np.int32),
            labels=np.ascontiguousarray(labels, dtype=np.int8),
            node_ids=np.arange(n, dtype=np.int64),
            provenance=all_real(n),
        )
        validate_graph(graph)

        node_keys = [str(k) for k in base["raw_id"].tolist()]
        side_tables = _side_tables(extra, raw_index)
        meta = _meta(cfg, graph, names, cleaning, stats_fitted_on, sources, notes)

        self.last_build = BuildResult(graph=graph, node_keys=node_keys, feature_names=names,
                                      meta=meta, side_tables=side_tables)
        if cfg.out_dir:
            _io.save_graph(graph, cfg.out_dir, node_keys=node_keys, feature_names=names,
                           meta=meta, side_tables=side_tables)
        return graph

    # -- per-dataset readers ---------------------------------------------- #
    # Each returns (base, X, feature_names, sources, notes, extra) where `base`
    # has raw_id / time_step / label columns, `X` is the (N, F) raw feature block
    # in the same row order, and `extra["edges"]` is a two-column frame of raw
    # ids. Nothing is written and nothing is reordered here.
    def _read_elliptic(self, root: str):
        f_path = _require(root, "elliptic_txs_features.csv")
        c_path = _require(root, "elliptic_txs_classes.csv")
        e_path = _require(root, "elliptic_txs_edgelist.csv")

        feats = _read_csv(f_path, header=None)
        expected = 2 + 93 + 72
        if feats.shape[1] != expected:
            raise SchemaError(
                f"{f_path}: expected {expected} columns (txId, time step, 93 local, 72 "
                f"aggregate) in the header-less Kaggle file, found {feats.shape[1]}")
        names = [f"local_{i}" for i in range(1, 94)] + [f"agg_{i}" for i in range(1, 73)]
        raw_id = feats.iloc[:, 0].to_numpy(dtype=np.int64)
        X = feats.iloc[:, 2:].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)

        classes = _read_csv(c_path, dtype=str)
        _require_columns(classes, ["txId", "class"], c_path)
        label_of = dict(zip(classes["txId"].astype(str), _encode_labels(classes["class"], c_path)))
        base = pd.DataFrame({
            "raw_id": raw_id,
            "time_step": feats.iloc[:, 1].to_numpy(dtype=np.int64),
            "label": [label_of.get(str(t), -1) for t in raw_id],
        })

        edges = _read_csv(e_path)
        _require_columns(edges, ["txId1", "txId2"], e_path)
        extra = _read_actor_maps(root)
        extra["edges"] = edges[["txId1", "txId2"]].astype(np.int64)

        notes = ["Elliptic features are published pre-standardised, so normalize=auto is a no-op."]
        if "addr_tx" in extra or "tx_addr" in extra:
            notes.append("Elliptic++ actor edge lists found next to the Elliptic files; "
                         "wallet->transaction map built (txIds are shared across releases).")
        return base, X, names, [f_path, c_path, e_path, *extra.pop("sources")], notes, extra

    def _read_ellipticpp(self, root: str):
        f_path = _require(root, "txs_features.csv")
        c_path = _require(root, "txs_classes.csv")
        e_path = _require(root, "txs_edgelist.csv")

        feats = _read_csv(f_path)
        _require_columns(feats, ["txId", "Time step"], f_path)
        names = [c for c in feats.columns if c not in ("txId", "Time step", "class")]
        if not names:
            raise SchemaError(f"{f_path}: no feature columns besides txId / Time step")
        raw_id = feats["txId"].to_numpy(dtype=np.int64)
        X = feats[names].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)

        classes = _read_csv(c_path, dtype=str)
        _require_columns(classes, ["txId", "class"], c_path)
        label_of = dict(zip(classes["txId"].astype(str), _encode_labels(classes["class"], c_path)))
        base = pd.DataFrame({
            "raw_id": raw_id,
            "time_step": feats["Time step"].to_numpy(dtype=np.int64),
            "label": [label_of.get(str(t), -1) for t in raw_id],
        })

        edges = _read_csv(e_path)
        _require_columns(edges, ["txId1", "txId2"], e_path)
        extra = _read_actor_maps(root)
        extra["edges"] = edges[["txId1", "txId2"]].astype(np.int64)

        notes = ["The 165 Local_/Aggregate_ features are pre-standardised; the 17 de-anonymised "
                 "columns are signed-log1p + z-scored under normalize=auto."]
        return base, X, names, [f_path, c_path, e_path, *extra.pop("sources")], notes, extra

    def _read_ellipticpp_wallets(self, root: str):
        f_path = _require(root, "wallets_features.csv")
        e_path = _require(root, "AddrAddr_edgelist.csv")
        sources = [f_path, e_path]

        feats = _read_csv(f_path)
        _require_columns(feats, ["address", "Time step"], f_path)
        if "class" not in feats.columns:  # published separately, in wallets_classes.csv
            c_path = _require(root, "wallets_classes.csv")
            sources.append(c_path)
            classes = _read_csv(c_path, dtype=str)
            _require_columns(classes, ["address", "class"], c_path)
            feats["class"] = feats["address"].astype(str).map(
                dict(zip(classes["address"], classes["class"])))
        names = [c for c in feats.columns if c not in ("address", "Time step", "class")]
        if not names:
            raise SchemaError(f"{f_path}: no wallet feature columns found")
        # one node per address: its first appearance (lowest time step)
        first = (feats.sort_values(["address", "Time step"], kind="mergesort")
                 .drop_duplicates(subset="address", keep="first").reset_index(drop=True))
        base = pd.DataFrame({
            "raw_id": first["address"].astype(str),
            "time_step": first["Time step"].to_numpy(dtype=np.int64),
            "label": _encode_labels(first["class"], f_path),
        })
        X = first[names].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)

        edges = _read_csv(e_path, dtype=str)
        _require_columns(edges, ["input_address", "output_address"], e_path)

        notes = ["One node per wallet address, taken from its first appearance. Several "
                 "Elliptic++ wallet features are lifetime aggregates computed over the full "
                 "history - a known look-ahead caveat for temporal wallet experiments.",
                 "Node keys are real Bitcoin addresses, so this is the dataset CTI feeds "
                 "align against directly."]
        extra = {"edges": edges[["input_address", "output_address"]].astype(str)}
        return base, X, names, sources, notes, extra

    def _read_elliptic2(self, root: str):
        n_path = _require(root, "background_nodes.csv")
        e_path = _require(root, "edges.csv")
        cc_path = _require(root, "connected_components.csv")
        m_path = _require(root, "nodes.csv")

        comps = _read_csv(cc_path)
        _require_columns(comps, ["ccId", "ccLabel"], cc_path)
        member = _read_csv(m_path)
        _require_columns(member, ["clId", "ccId"], m_path)
        suspicious = comps["ccLabel"].astype(str).str.strip().str.lower().isin(
            {"suspicious", "1", "true", "illicit"})
        cc_label = dict(zip(comps["ccId"], suspicious.to_numpy().astype(np.int8)))
        member = member.assign(ccLabel=member["ccId"].map(cc_label))
        if member["ccLabel"].isna().any():
            raise SchemaError(f"{m_path}: ccId values absent from {os.path.basename(cc_path)}")

        # Only labelled-subgraph nodes become graph nodes, so every label below is
        # a real one: the background clusters were never labelled either way.
        feats = _read_csv_rows_with(n_path, "clId", member["clId"].unique())
        names = [c for c in feats.columns if c != "clId"]
        if not names:
            raise SchemaError(f"{n_path}: no cluster feature columns found")
        X = feats[names].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        flagged = set(member.loc[member["ccLabel"] == 1, "clId"])
        base = pd.DataFrame({
            "raw_id": feats["clId"].to_numpy(),
            # Elliptic2 publishes no timestamps
            "time_step": np.zeros(len(feats), dtype=np.int64),
            "label": [1 if c in flagged else 0 for c in feats["clId"]],
        })

        edges = _read_csv(e_path)
        _require_columns(edges, ["clId1", "clId2"], e_path)

        notes = ["Elliptic2 has no timestamps: time_step is 0 for every node and the split is "
                 "by connected component, not by time.",
                 "Graph = labelled subgraph nodes and edges only (nodes.csv, edges.csv); the "
                 "background graph is not loaded, it only supplies these nodes' features.",
                 "A node is labelled illicit when it belongs to at least one suspicious subgraph."]
        missing = member["clId"].nunique() - feats["clId"].nunique()
        if missing:
            notes.append(f"{missing} subgraph node(s) have no row in background_nodes.csv "
                         "and were dropped.")
        extra = {"edges": edges[["clId1", "clId2"]],
                 "membership": member[["clId", "ccId", "ccLabel"]]}
        return base, X, names, [n_path, e_path, cc_path, m_path], notes, extra


# --------------------------------------------------------------------------- #
# shared post-processing
# --------------------------------------------------------------------------- #
def _read_actor_maps(root: str) -> dict:
    """Optional Elliptic++ wallet<->transaction edge lists, and the files they came from."""
    extra: dict = {"sources": []}
    addr_tx = _find(root, "AddrTx_edgelist.csv")
    tx_addr = _find(root, "TxAddr_edgelist.csv")
    if addr_tx:
        df = _read_csv(addr_tx)
        cols = {c.lower(): c for c in df.columns}
        a, t = cols.get("input_address") or cols.get("address"), cols.get("txid")
        if a and t:
            extra["addr_tx"] = pd.DataFrame({"address": df[a].astype(str),
                                             "txId": pd.to_numeric(df[t], errors="coerce")})
            extra["sources"].append(addr_tx)
    if tx_addr:
        df = _read_csv(tx_addr)
        cols = {c.lower(): c for c in df.columns}
        a, t = cols.get("output_address") or cols.get("address"), cols.get("txid")
        if a and t:
            extra["tx_addr"] = pd.DataFrame({"address": df[a].astype(str),
                                             "txId": pd.to_numeric(df[t], errors="coerce")})
            extra["sources"].append(tx_addr)
    return extra


def _build_edge_index(edges: pd.DataFrame, raw_index: pd.Index) -> tuple[np.ndarray, dict]:
    """Map raw-id edges onto node ids, dropping danglers, self loops and duplicates."""
    a, b = edges.columns[0], edges.columns[1]
    src = raw_index.get_indexer(edges[a])
    dst = raw_index.get_indexer(edges[b])
    dangling = (src < 0) | (dst < 0)
    src, dst = src[~dangling], dst[~dangling]
    loops = src == dst
    src, dst = src[~loops], dst[~loops]
    stacked = np.vstack([src, dst]).astype(np.int64)
    # np.unique(axis=1) deduplicates and gives a deterministic column order
    unique = np.unique(stacked, axis=1) if stacked.shape[1] else np.zeros((2, 0), dtype=np.int64)
    cleaning = {
        "edges_raw": int(len(edges)),
        "edges_with_unknown_endpoint_dropped": int(dangling.sum()),
        "self_loops_dropped": int(loops.sum()),
        "duplicate_edges_dropped": int(stacked.shape[1] - unique.shape[1]),
    }
    return np.ascontiguousarray(unique, dtype=np.int64), cleaning


def _side_tables(extra: dict, raw_index: pd.Index) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}
    frames = []
    for key, direction in (("addr_tx", "in"), ("tx_addr", "out")):
        df = extra.get(key)
        if df is None or df.empty:
            continue
        tx = pd.to_numeric(df["txId"], errors="coerce")
        known = tx.notna().to_numpy()
        node_id = raw_index.get_indexer(tx[known].astype(np.int64))
        hit = node_id >= 0
        frames.append(pd.DataFrame({"address": df["address"].to_numpy()[known][hit],
                                    "node_id": node_id[hit].astype(np.int64),
                                    "direction": direction}))
    if frames:
        wallet_tx = (pd.concat(frames, ignore_index=True)
                     .drop_duplicates()
                     .sort_values(["node_id", "direction", "address"], kind="mergesort")
                     .reset_index(drop=True))
        tables["wallet_tx_map"] = wallet_tx[["address", "node_id", "direction"]]

    membership = extra.get("membership")
    if membership is not None:
        node_id = raw_index.get_indexer(membership["clId"])
        keep = node_id >= 0
        tables["subgraph_membership"] = pd.DataFrame({
            "node_id": node_id[keep].astype(np.int64),
            "ccId": membership["ccId"].to_numpy()[keep],
            "ccLabel": membership["ccLabel"].to_numpy(dtype=np.int8)[keep],
        }).sort_values(["ccId", "node_id"], kind="mergesort").reset_index(drop=True)
    return tables


def _meta(cfg: BuildConfig, graph: GraphArtifacts, names: list[str], cleaning: dict,
          stats_fitted_on: str, sources: list[str], notes: list[str]) -> dict:
    y, t = graph.labels, graph.time_step
    illicit, licit, unknown = (int((y == 1).sum()), int((y == 0).sum()), int((y == -1).sum()))
    deg = np.bincount(graph.edge_index.ravel(), minlength=graph.num_nodes) if graph.num_edges \
        else np.zeros(graph.num_nodes, dtype=np.int64)
    steps = sorted({int(v) for v in np.unique(t)})
    per_step = []
    for s in steps:
        m = t == s
        per_step.append({"time_step": s,
                         "illicit": int((y[m] == 1).sum()),
                         "licit": int((y[m] == 0).sum()),
                         "unknown": int((y[m] == -1).sum())})
    return {
        "dataset": cfg.dataset,
        "config": {"seed": cfg.seed, "feature_set": cfg.feature_set,
                   "normalize": cfg.normalize, "fit_until_t": cfg.fit_until_t},
        "num_nodes": graph.num_nodes,
        "num_edges": graph.num_edges,
        "num_features": len(names),
        "time_steps": [int(t.min()), int(t.max())],
        "label_counts": {"illicit": illicit, "licit": licit, "unknown": unknown},
        "class_imbalance": {
            "illicit_to_licit": _imbalance(illicit, licit),
            "illicit_to_all_nodes": _imbalance(illicit, graph.num_nodes),
            "pos_weight_licit_over_illicit": round(licit / illicit, 3) if illicit else None,
        },
        "degree": {"mean": float(deg.mean()) if graph.num_nodes else 0.0,
                   "max": int(deg.max()) if graph.num_nodes else 0,
                   "isolated_nodes": int((deg == 0).sum())},
        "cleaning": {k: int(v) for k, v in cleaning.items()},
        "stats_fitted_on": stats_fitted_on,
        "per_time_step": per_step,
        "provenance": {"real": int((graph.provenance == int(Provenance.REAL)).sum()),
                       "synthetic": int((graph.provenance == int(Provenance.SYNTHETIC)).sum())},
        "source_files": {os.path.basename(p): _sha256_file(p) for p in sources},
        "notes": notes,
    }


def _imbalance(illicit: int, other: int) -> str:
    if illicit == 0:
        return "n/a (no illicit nodes)"
    return f"1:{other / illicit:.1f}"
