"""Property-based tests for bfp.synth (Member 2).

Property 5 - synthetic provenance always labelled. Plus: generate-before-fit
raises, no real (incl. held-out) row is ever emitted, no val/test label is used,
synthetic time steps never exceed the training window, merge keeps val/test
real, determinism under a seed, and the MMD / Wasserstein maths.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bfp.contracts import Provenance, is_all_synthetic, validate_graph
from bfp.data import BuildConfig, GraphBuilderImpl, SplitRule, TemporalSplitterImpl
from bfp.data.mock import make_mock
from bfp.synth import (
    CtganGenerator,
    DiGressGenerator,
    DistributionValidatorImpl,
    GeneratorNotFittedError,
    GraphSmoteGenerator,
    SmoteGenerator,
    TvaeGenerator,
    TypologySimulator,
    merge,
    n_for_ratio,
    train_view,
)
from bfp.synth.digress import TYPOLOGIES, DiscreteGraphDiffusion, classify_typology
from bfp.synth.simulators import load_amlsim, load_amlworld

FAST = {
    "smote": lambda: SmoteGenerator(seed=7),
    "graphsmote": lambda: GraphSmoteGenerator(seed=7, emb_dim=16),
    "digress": lambda: DiGressGenerator(seed=7, diffusion_steps=8, hidden=(32,), max_iter=5,
                                        noise_samples_per_graph=2, max_graphs=60),
}


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = make_mock(str(tmp_path_factory.mktemp("m")), seed=3, nodes_per_step=40)
    g = GraphBuilderImpl().build(d["elliptic"], BuildConfig(dataset="elliptic", fit_until_t=29))
    s = TemporalSplitterImpl().split(g, SplitRule(29, 34))
    return g, s, train_view(g, s)


@pytest.fixture(scope="module")
def fitted(data):
    _, _, v = data
    out = {}
    for name, mk in FAST.items():
        gen = mk()
        gen.fit(v)
        out[name] = gen
    return out


# --------------------------------------------------------------------------- #
# Property 5 - provenance
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", list(FAST))
def test_generate_before_fit_raises(name):
    with pytest.raises(GeneratorNotFittedError):
        FAST[name]().generate(5)


@settings(max_examples=12, deadline=None)
@given(n=st.integers(0, 60), name=st.sampled_from(list(FAST)))
def test_property_5_all_rows_synthetic(fitted, data, n, name):
    g, s, _ = data
    out = fitted[name].generate(n)
    assert out.num_nodes == n
    assert validate_graph(out)
    assert is_all_synthetic(out.provenance) or n == 0
    assert (out.node_ids == np.arange(g.num_nodes, g.num_nodes + n)).all()
    # synthetic time never later than the training window -> no look-ahead
    assert (out.time_step <= 29).all()
    b = fitted[name].last_bridge_edges
    if b.size:
        assert b.min() >= 0 and b.max() < g.num_nodes + n


@pytest.mark.parametrize("name", list(FAST))
def test_never_emits_a_real_row_or_uses_heldout_labels(fitted, data, name):
    g, s, _ = data
    gen = fitted[name]
    out = gen.generate(80)
    real = {np.ascontiguousarray(r, dtype=np.float32).tobytes() for r in g.node_features}
    assert not any(np.ascontiguousarray(r, dtype=np.float32).tobytes() in real
                   for r in out.node_features)
    if gen.last_parents is not None:   # SMOTE-family: parents are train-labelled illicit only
        train_ill = set(s.train_nodes[g.labels[s.train_nodes] == 1].tolist())
        assert set(gen.last_parents.ravel().tolist()) <= train_ill


def test_merge_keeps_val_test_real(fitted, data):
    g, s, _ = data
    gen = fitted["graphsmote"]
    n = n_for_ratio(g, s, 1 / 3)
    out = gen.generate(n)
    ag, asp = merge(g, s, out, gen.last_bridge_edges)
    assert validate_graph(ag)
    assert (ag.provenance[asp.val_nodes] == int(Provenance.REAL)).all()
    assert (ag.provenance[asp.test_nodes] == int(Provenance.REAL)).all()
    assert (asp.val_nodes == s.val_nodes).all() and (asp.test_nodes == s.test_nodes).all()
    tr = asp.train_nodes
    assert (ag.labels[tr] == 1).sum() >= np.ceil((ag.labels[tr] == 0).sum() / 3) - 1
    # the temporal splitter accepts the augmented graph (synthetic in train window only)
    re = TemporalSplitterImpl().split(ag, SplitRule(29, 34))
    assert set(re.train_nodes) == set(tr)


@pytest.mark.parametrize("name", ["smote", "graphsmote"])
def test_deterministic(data, name):
    _, _, v = data
    outs = []
    for _ in range(2):
        gen = FAST[name]()
        gen.fit(v)
        outs.append(gen.generate(30))
    assert np.array_equal(outs[0].node_features, outs[1].node_features)


def test_fit_requires_minority(data):
    g, _, _ = data
    blank = type(g)(g.edge_index, g.node_features, g.time_step, np.full(g.num_nodes, -1, np.int8),
                    g.node_ids, g.provenance)
    with pytest.raises(ValueError):
        SmoteGenerator().fit(blank)


def test_digress_subgraph_outputs(fitted):
    gen = fitted["digress"]
    out = gen.generate(40)
    assert len(gen.last_subgraph_ids) == 40
    assert len(set(gen.last_subgraph_ids)) == len(gen.last_samples)
    # edges stay inside their subgraph
    sid = gen.last_subgraph_ids
    assert (sid[out.edge_index[0]] == sid[out.edge_index[1]]).all()
    q = gen.quality()
    assert 0 <= q["validity"] <= 1 and 0 <= q["novelty"] <= 1


@pytest.mark.slow
@pytest.mark.parametrize("cls", [CtganGenerator, TvaeGenerator])
def test_sdv_generators(data, cls):
    pytest.importorskip("sdv")
    _, _, v = data
    gen = cls(seed=1, epochs=1, batch_size=50)
    with pytest.raises(GeneratorNotFittedError):
        gen.generate(3)
    gen.fit(v)
    out = gen.generate(25)
    assert is_all_synthetic(out.provenance) and out.num_nodes == 25
    assert (out.time_step <= 29).all() and out.num_edges == 0


# --------------------------------------------------------------------------- #
# Validator maths
# --------------------------------------------------------------------------- #
_vals = st.lists(st.floats(-50, 50, allow_nan=False), min_size=2, max_size=200)


@settings(max_examples=100, deadline=None)
@given(_vals, _vals)
def test_mmd_w1_metric_properties(a, b):
    v = DistributionValidatorImpl(normalize=False)
    a, b = np.array(a), np.array(b)
    assert v.mmd(a, a) == pytest.approx(0, abs=1e-6)
    assert v.wasserstein1(a, a) == pytest.approx(0, abs=1e-9)
    assert v.mmd(a, b) >= 0 and v.wasserstein1(a, b) >= 0
    assert v.mmd(a, b) == pytest.approx(v.mmd(b, a), abs=1e-6)  # MMD is symmetric; 1e-6 absorbs float summation-order noise on near-zero values
    assert v.wasserstein1(a, b) == pytest.approx(v.wasserstein1(b, a), abs=1e-9)


@settings(max_examples=60, deadline=None)
@given(_vals, _vals, st.floats(-10, 10))
def test_w1_matches_scipy_and_shift(a, b, c):
    scipy_stats = pytest.importorskip("scipy.stats")
    v = DistributionValidatorImpl(normalize=False)
    a, b = np.array(a), np.array(b)
    assert v.wasserstein1(a, b) == pytest.approx(scipy_stats.wasserstein_distance(a, b), abs=1e-7)
    assert v.wasserstein1(a, a + c) == pytest.approx(abs(c), abs=1e-7)


def test_mmd_detects_difference():
    rng = np.random.default_rng(0)
    v = DistributionValidatorImpl()
    x, y = rng.normal(size=500), rng.normal(size=500)
    assert v.mmd(x, y) < 0.1 < v.mmd(x, y + 2)
    assert v.wasserstein1(x, y) < 0.15 < v.wasserstein1(x, y + 1)
    with pytest.raises(ValueError):
        v.mmd(np.array([]), y)


# --------------------------------------------------------------------------- #
# Simulators + diffusion internals
# --------------------------------------------------------------------------- #
def test_typology_simulator_labels():
    sim = TypologySimulator(seed=0)
    gs = sim.sample(50)
    for g, kind in zip(gs, [TypologySimulator.KINDS[i % 5] for i in range(50)]):
        assert TYPOLOGIES[classify_typology(g.n, g.edge_index())] == kind
    art = sim.as_graph(gs)
    assert is_all_synthetic(art.provenance) and validate_graph(art)


def test_diffusion_posterior_is_distribution():
    m = DiscreteGraphDiffusion(T=10, hidden=(8,), max_iter=2, noise_samples_per_graph=2)
    with pytest.raises(RuntimeError):
        m.sample(2)
    m.fit(TypologySimulator(seed=1).sample(20))
    rng = np.random.default_rng(0)
    p0 = rng.dirichlet(np.ones(3), size=7)
    xt = rng.integers(0, 3, 7)
    for t in (1, 5, 10):
        post = m._posterior(p0, xt, t, m.m_x)
        assert np.allclose(post.sum(1), 1) and (post >= 0).all()
    assert np.allclose(m._posterior(p0, xt, 1, m.m_x), p0)   # final step returns p(x0)


def test_amlworld_and_amlsim_loaders(tmp_path):
    aml = pd.DataFrame({
        "Timestamp": ["2022/09/01 00:20", "2022/09/01 00:25", "2022/09/02 10:00"],
        "From Bank": [10, 10, 20], "Account": ["A1", "A1", "B2"],
        "To Bank": [20, 30, 30], "Account.1": ["B2", "C3", "C3"],
        "Amount Received": [100.0, 5.0, 7.0], "Receiving Currency": ["US Dollar"] * 3,
        "Amount Paid": [100.0, 5.0, 7.0], "Payment Currency": ["US Dollar"] * 3,
        "Payment Format": ["ACH", "Cash", "ACH"], "Is Laundering": [0, 1, 0]})
    p = tmp_path / "HI-Small_Trans.csv"
    aml.rename(columns={"Account.1": "Account"}).to_csv(p, index=False)  # real file repeats "Account"
    g, names = load_amlworld(str(p))
    assert g.num_nodes == 3 and is_all_synthetic(g.provenance)
    assert g.labels.tolist() == [1, 0, 1]   # 10:A1 and 30:C3 touched the laundering tx
    sim = pd.DataFrame({"tran_id": [1, 2], "orig_acct": [1, 2], "bene_acct": [2, 3],
                        "tx_type": ["TRANSFER"] * 2, "base_amt": [10.0, 20.0],
                        "tran_timestamp": ["2017-01-01T00:00:00Z", "2017-01-03T00:00:00Z"],
                        "is_sar": [False, True], "alert_id": [-1, 7]})
    sim.to_csv(tmp_path / "transactions.csv", index=False)
    g2, _ = load_amlsim(str(tmp_path))
    assert g2.num_nodes == 3 and g2.labels.tolist() == [0, 1, 1]
    assert g2.time_step.tolist() == [1, 1, 3]
