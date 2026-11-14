"""Shared pytest fixtures for the bfp test suite.

Group mates: add real fixtures here (sample graph, splits, feeds) as your
packages land. Keep fixture names stable so other members can reuse them.
"""
from __future__ import annotations

import numpy as np
import pytest

from bfp.contracts import GraphArtifacts, Provenance, SplitAssignment


@pytest.fixture
def tiny_graph() -> GraphArtifacts:
    """A tiny valid graph for smoke tests.

    4 nodes, 3 edges, 2 time steps, labels [licit, illicit, unknown, licit].
    """
    return GraphArtifacts(
        edge_index=np.array([[0, 1, 2], [1, 2, 3]], dtype=np.int64),
        node_features=np.zeros((4, 5), dtype=np.float32),
        time_step=np.array([1, 1, 2, 2], dtype=np.int32),
        labels=np.array([0, 1, -1, 0], dtype=np.int8),
        node_ids=np.arange(4, dtype=np.int64),
        provenance=np.full((4,), int(Provenance.REAL), dtype=np.int8),
    )


@pytest.fixture
def mock_training_graph() -> GraphArtifacts:
    """A larger synthetic graph sized for training a feature-based detector.

    Mimics the Elliptic setup: imbalanced licit/illicit classes with a block of
    `unknown` (-1) labels, several time steps assigned so every temporal split
    partition is non-empty, and separable-ish features so a classifier can
    actually learn. Lets Members 3 & 4 develop detectors before Member 1's real
    graph lands (README rule 3: mock upstream artifacts).

    210 nodes, 10 features, ~10% illicit among labelled nodes, 30 unknown.
    Time steps: nodes are split into thirds -> ts 1-2 (train), ts 3 (val),
    ts 4-5 (test), guaranteeing labelled nodes in each partition.
    """
    rng = np.random.default_rng(42)
    n, f = 210, 10

    illicit = (rng.random(n) < 0.12).astype(np.int64)
    features = rng.normal(0.0, 1.0, size=(n, f)).astype(np.float32)
    features[illicit == 1] += 1.5  # shift illicit cluster so it is learnable

    labels = illicit.astype(np.int8)
    # Scatter 30 unknown (-1) labels across the range (not only at the end),
    # so every time-step bucket keeps some labelled nodes.
    unknown_idx = rng.choice(n, size=30, replace=False)
    labels[unknown_idx] = -1

    # Deterministic time steps: first third ts in {1,2}, middle third ts 3,
    # last third ts in {4,5}. This guarantees non-empty train/val/test.
    time_step = np.empty(n, dtype=np.int32)
    third = n // 3
    time_step[:third] = rng.integers(1, 3, size=third)        # 1..2
    time_step[third:2 * third] = 3                            # 3
    time_step[2 * third:] = rng.integers(4, 6, size=n - 2 * third)  # 4..5

    src = np.arange(n - 1, dtype=np.int64)
    dst = np.arange(1, n, dtype=np.int64)
    edge_index = np.vstack([src, dst])

    return GraphArtifacts(
        edge_index=edge_index,
        node_features=features,
        time_step=time_step,
        labels=labels,
        node_ids=np.arange(n, dtype=np.int64),
        provenance=np.full((n,), int(Provenance.REAL), dtype=np.int8),
    )


@pytest.fixture
def mock_split(mock_training_graph: GraphArtifacts) -> SplitAssignment:
    """A temporal split over the mock graph (train ts<=2 < val ts3 < test ts>=4).

    Only labelled nodes are included, mirroring the real Temporal_Splitter. The
    mock graph's time-step layout guarantees all three partitions are non-empty.
    """
    ts = mock_training_graph.time_step
    labels = mock_training_graph.labels
    labelled = labels != -1

    train = np.where(labelled & (ts <= 2))[0].astype(np.int64)
    val = np.where(labelled & (ts == 3))[0].astype(np.int64)
    test = np.where(labelled & (ts >= 4))[0].astype(np.int64)

    return SplitAssignment(
        train_nodes=train,
        val_nodes=val,
        test_nodes=test,
        split_rule="mock: ts<=2 train, ts==3 val, ts>=4 test",
        seed=42,
    )