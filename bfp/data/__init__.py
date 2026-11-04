"""Member 1 - Data Engineering & Graph Construction.

Builds the wallet-transaction graph, the leak-free temporal splits and the
canonical address index every other package consumes.

    from bfp.data import BuildConfig, GraphBuilderImpl, SplitRule, TemporalSplitterImpl
    from bfp.data import io as dio

    graph = GraphBuilderImpl().build("data/raw/elliptic", BuildConfig(fit_until_t=29))
    split = TemporalSplitterImpl().split(graph, SplitRule(29, 34))
    dio.save_graph(graph, "artifacts/graph")

One command rebuilds everything: ``python scripts/build_data.py``. No raw data
to hand? ``python -m bfp.data.mock --out data/mock`` first. Full data dictionary
and artifact layout: ``docs/DATA.md``.
"""
from . import io
from .address import (
    AddressCanonicalizerImpl,
    AddressCollisionError,
    InvalidAddressError,
    is_valid_bitcoin_address,
    load_address_index,
)
from .builder import DATASETS, BuildConfig, BuildResult, GraphBuilderImpl
from .feeds import FEED_NAMES, load_feeds
from .split import (
    SplitRule,
    SubgraphSplitRule,
    SubgraphSplitterImpl,
    TemporalSplitterImpl,
)

__all__ = [
    "io",
    # graph construction
    "GraphBuilderImpl",
    "BuildConfig",
    "BuildResult",
    "DATASETS",
    # splits
    "TemporalSplitterImpl",
    "SplitRule",
    "SubgraphSplitterImpl",
    "SubgraphSplitRule",
    # addresses
    "AddressCanonicalizerImpl",
    "InvalidAddressError",
    "AddressCollisionError",
    "is_valid_bitcoin_address",
    "load_address_index",
    # CTI feeds
    "load_feeds",
    "FEED_NAMES",
]
