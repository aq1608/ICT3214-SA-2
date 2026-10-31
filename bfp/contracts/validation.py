"""Validation helpers and typed errors (shared contract).

Import from ``bfp.contracts``.
"""
from __future__ import annotations

import numpy as np

from .schema import GraphArtifacts


class SchemaError(ValueError):
    """Raised when raw input data is missing a required column or is malformed."""


class LeakageError(ValueError):
    """Raised when a temporal split would leak information across partitions."""


class StixValidationError(ValueError):
    """Raised when a produced STIX 2.1 bundle fails schema validation."""


def validate_graph(graph: GraphArtifacts) -> bool:
    """Validate a GraphArtifacts against the Model-1 rules.

    Checks:
        - edge_index has shape (2, E) and every id in [0, N)
        - node_features has N rows
        - time_step has length N and contains no NaN
        - labels in {-1, 0, 1}
        - provenance in {0, 1}
        - node_ids has no duplicates

    Returns True when valid; raises SchemaError otherwise.
    """
    n = graph.num_nodes

    if graph.edge_index.ndim != 2 or graph.edge_index.shape[0] != 2:
        raise SchemaError("edge_index must have shape (2, E)")
    if graph.num_edges > 0:
        if graph.edge_index.min() < 0 or graph.edge_index.max() >= n:
            raise SchemaError("edge_index references a node id outside [0, N)")

    if graph.node_features.shape[0] != n:
        raise SchemaError("node_features must have N rows")

    if graph.time_step.shape[0] != n:
        raise SchemaError("time_step must have length N")
    if np.isnan(graph.time_step.astype(np.float64)).any():
        raise SchemaError("time_step contains NaN")

    if graph.labels.shape[0] != n:
        raise SchemaError("labels must have length N")
    if not np.isin(graph.labels, (-1, 0, 1)).all():
        raise SchemaError("labels must be in {-1, 0, 1}")

    if graph.provenance.shape[0] != n:
        raise SchemaError("provenance must have length N")
    if not np.isin(graph.provenance, (0, 1)).all():
        raise SchemaError("provenance must be in {0, 1}")

    if len(np.unique(graph.node_ids)) != n:
        raise SchemaError("node_ids must be unique")

    return True
