"""Simulated AML data: AMLSim, IBM IT-AML ("AMLworld"), and a built-in typology simulator.

* ``load_amlworld(csv)`` - IBM "Realistic Synthetic Financial Transactions for AML"
  (Altman et al., NeurIPS 2023, arXiv:2306.16424; Kaggle
  ``ealtman2019/ibm-transactions-for-anti-money-laundering-aml``), files such as
  ``HI-Small_Trans.csv`` with columns Timestamp, From Bank, Account, To Bank,
  Account (-> ``Account.1`` in pandas), Amount Received, Receiving Currency,
  Amount Paid, Payment Currency, Payment Format, Is Laundering.
* ``load_amlsim(dir)`` - output of IBM AMLSim (github.com/IBM/AMLSim):
  ``transactions.csv`` (tran_id, orig_acct, bene_acct, tx_type, base_amt,
  tran_timestamp, is_sar, alert_id) - older ``tx_log.csv`` column names also accepted.
* ``TypologySimulator`` - a small, dependency-free AMLSim-style generator of the
  laundering typologies AMLSim injects (fan-in, fan-out, cycle, scatter-gather,
  peel chain / stack) plus licit random trees. Used to pre-train / sanity-check the
  DiGress model and as a fully controlled synthetic benchmark.

All outputs are account-level graphs stamped ``Provenance.SYNTHETIC``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from bfp.contracts import GraphArtifacts, SchemaError, all_synthetic, validate_graph

from .digress import TYPOLOGIES, SmallGraph, classify_typology, from_edge_index

__all__ = ["load_amlworld", "load_amlsim", "transactions_to_graph", "TypologySimulator"]


def transactions_to_graph(src: pd.Series, dst: pd.Series, amount: pd.Series, ts: pd.Series,
                          is_laundering: pd.Series, step_seconds: int = 86_400,
                          extra_cat: pd.Series | None = None) -> tuple[GraphArtifacts, list[str]]:
    """Account graph: node = account, edge = (deduplicated) payment, label = touched laundering.

    Features per account (log1p-scaled): #out, #in, total/mean/max paid, total/mean/max
    received, distinct counterparties out/in, active days, (+ one-hot share of ``extra_cat``).
    ``time_step`` = index of the first active period (``step_seconds`` buckets, 1-based).
    """
    df = pd.DataFrame({"src": src.astype(str), "dst": dst.astype(str),
                       "amt": pd.to_numeric(amount, errors="coerce").fillna(0.0),
                       "ts": pd.to_datetime(ts, errors="coerce"),
                       "y": pd.to_numeric(is_laundering, errors="coerce").fillna(0).astype(int)})
    if df["ts"].isna().all():
        df["ts"] = pd.to_datetime(pd.to_numeric(ts, errors="coerce"), unit="s")
    if extra_cat is not None:
        df["cat"] = extra_cat.astype(str).to_numpy()
    accounts = np.sort(pd.unique(pd.concat([df["src"], df["dst"]])))
    idx = pd.Index(accounts)
    s, d = idx.get_indexer(df["src"]), idx.get_indexer(df["dst"])
    n = len(accounts)
    t0 = df["ts"].min()
    step = ((df["ts"] - t0).dt.total_seconds() // step_seconds).fillna(0).astype(int) + 1

    def agg(col, by, fn):
        return pd.Series(df[col].to_numpy()).groupby(by).agg(fn).reindex(range(n)).fillna(0).to_numpy()

    feats = {
        "n_out": np.bincount(s, minlength=n), "n_in": np.bincount(d, minlength=n),
        "paid_total": agg("amt", s, "sum"), "paid_mean": agg("amt", s, "mean"),
        "paid_max": agg("amt", s, "max"), "recv_total": agg("amt", d, "sum"),
        "recv_mean": agg("amt", d, "mean"), "recv_max": agg("amt", d, "max"),
        "uniq_dst": pd.Series(d).groupby(s).nunique().reindex(range(n)).fillna(0).to_numpy(),
        "uniq_src": pd.Series(s).groupby(d).nunique().reindex(range(n)).fillna(0).to_numpy(),
    }
    first = np.full(n, np.iinfo(np.int32).max)
    np.minimum.at(first, s, step.to_numpy())
    np.minimum.at(first, d, step.to_numpy())
    days = pd.concat([pd.Series(step.to_numpy(), index=s), pd.Series(step.to_numpy(), index=d)])
    feats["active_steps"] = days.groupby(level=0).nunique().reindex(range(n)).fillna(0).to_numpy()
    names = list(feats)
    X = np.column_stack([np.log1p(np.abs(feats[k]).astype(float)) for k in names])
    if extra_cat is not None:
        oh = pd.crosstab(pd.Series(s), df["cat"]).reindex(range(n)).fillna(0)
        oh = oh.div(oh.sum(1).replace(0, 1), axis=0)
        X = np.hstack([X, oh.to_numpy()])
        names += [f"share_{c}" for c in oh.columns]
    lab = np.zeros(n, dtype=np.int8)
    bad = df["y"].to_numpy() == 1
    lab[s[bad]] = 1
    lab[d[bad]] = 1
    pairs = np.unique(np.vstack([s, d])[:, s != d], axis=1)
    g = GraphArtifacts(edge_index=pairs.astype(np.int64), node_features=X.astype(np.float32),
                       time_step=first.astype(np.int32), labels=lab,
                       node_ids=np.arange(n, dtype=np.int64), provenance=all_synthetic(n))
    validate_graph(g)
    return g, names


def load_amlworld(csv_path: str, max_rows: int | None = None) -> tuple[GraphArtifacts, list[str]]:
    df = pd.read_csv(csv_path, nrows=max_rows)
    need = ["Timestamp", "From Bank", "Account", "To Bank", "Account.1", "Amount Paid",
            "Payment Format", "Is Laundering"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise SchemaError(f"{csv_path}: not an AMLworld transactions file, missing {miss}")
    src = df["From Bank"].astype(str) + ":" + df["Account"].astype(str)
    dst = df["To Bank"].astype(str) + ":" + df["Account.1"].astype(str)
    return transactions_to_graph(src, dst, df["Amount Paid"], df["Timestamp"], df["Is Laundering"],
                                 extra_cat=df["Payment Format"])


_AMLSIM_ALIASES = {
    "src": ["orig_acct", "nameOrig", "orig", "src"], "dst": ["bene_acct", "nameDest", "bene", "dst"],
    "amt": ["base_amt", "amount", "amt"], "ts": ["tran_timestamp", "step", "timestamp"],
    "y": ["is_sar", "isSAR", "is_fraud", "isFraud"],
}


def load_amlsim(output_dir: str) -> tuple[GraphArtifacts, list[str]]:
    import os

    for name in ("transactions.csv", "tx_log.csv"):
        p = os.path.join(output_dir, name)
        if os.path.exists(p):
            df = pd.read_csv(p)
            break
    else:
        raise SchemaError(f"no transactions.csv / tx_log.csv in {output_dir}")
    cols = {}
    for k, opts in _AMLSIM_ALIASES.items():
        hit = next((c for c in opts if c in df.columns), None)
        if hit is None:
            raise SchemaError(f"AMLSim output missing a {k} column (tried {opts})")
        cols[k] = df[hit]
    ts = cols["ts"]
    if ts.name == "step":  # AMLSim steps are days
        ts = pd.to_datetime(pd.to_numeric(ts) * 86_400, unit="s")
    y = cols["y"].astype(str).str.lower().isin(["1", "true", "t", "yes"]).astype(int)
    return transactions_to_graph(cols["src"], cols["dst"], cols["amt"], ts, y)


class TypologySimulator:
    """AMLSim-style typology injector producing labelled small digraphs."""

    KINDS = ("peel_chain", "fan_out", "fan_in", "scatter_gather", "cycle")

    def __init__(self, seed: int = 42, min_nodes: int = 4, max_nodes: int = 10,
                 unknown_frac: float = 0.15) -> None:
        self.rng = np.random.default_rng(seed)
        self.min_nodes, self.max_nodes, self.unknown_frac = min_nodes, max_nodes, unknown_frac

    def _edges(self, kind: str, n: int) -> list[tuple[int, int]]:
        ids = list(range(n))
        if kind == "peel_chain":
            return list(zip(ids[:-1], ids[1:]))
        if kind == "fan_out":
            return [(0, j) for j in ids[1:]]
        if kind == "fan_in":
            return [(j, n - 1) for j in ids[:-1]]
        if kind == "scatter_gather":
            return [(0, m) for m in ids[1:-1]] + [(m, n - 1) for m in ids[1:-1]]
        if kind == "cycle":
            return list(zip(ids, ids[1:] + ids[:1]))
        raise ValueError(kind)

    def sample(self, k: int, kinds: tuple[str, ...] | None = None) -> list[SmallGraph]:
        kinds = kinds or self.KINDS
        out = []
        for i in range(k):
            kind = kinds[i % len(kinds)]
            n = int(self.rng.integers(self.min_nodes, self.max_nodes + 1))
            ei = np.array(self._edges(kind, n), dtype=np.int64).T
            perm = self.rng.permutation(n)            # random node order
            ei = perm[ei]
            x = np.zeros(n, dtype=np.int64)
            x[self.rng.random(n) < self.unknown_frac] = 2
            out.append(SmallGraph(x, from_edge_index(n, ei), classify_typology(n, ei),
                                  t=int(self.rng.integers(1, 30))))
        return out

    def as_graph(self, graphs: list[SmallGraph], num_features: int = 8) -> GraphArtifacts:
        """Disjoint union as GraphArtifacts (features = simple structural statistics)."""
        offs, eis, xs, ts = 0, [], [], []
        for g in graphs:
            eis.append(g.edge_index() + offs)
            xs.append(g.x)
            ts.append(np.full(g.n, g.t, dtype=np.int32))
            offs += g.n
        n = offs
        ei = np.concatenate(eis, axis=1) if eis else np.zeros((2, 0), np.int64)
        outd = np.bincount(ei[0], minlength=n)
        ind = np.bincount(ei[1], minlength=n)
        base = np.column_stack([np.log1p(outd), np.log1p(ind)])
        X = np.hstack([base, self.rng.normal(size=(n, max(num_features - 2, 0)))]).astype(np.float32)
        types = np.concatenate(xs)
        labels = np.array([1, 0, -1], dtype=np.int8)[types]
        g = GraphArtifacts(edge_index=ei.astype(np.int64), node_features=X,
                           time_step=np.concatenate(ts), labels=labels,
                           node_ids=np.arange(n, dtype=np.int64), provenance=all_synthetic(n))
        validate_graph(g)
        return g

    @staticmethod
    def typology_names() -> tuple[str, ...]:
        return TYPOLOGIES
