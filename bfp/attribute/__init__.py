"""Member 5 - Attribution.

Match flagged wallets against CTI feeds (OFAC / Ransomwhere / CryptoScamDB),
cluster into actors/campaigns, map to MITRE ATT&CK, and emit STIX 2.1 bundles.
"""
from .attack import TECHNIQUES, AttackMapperImpl
from .attribution import attribution_for, coverage_report
from .cluster import ActorClustererImpl
from .context import FeedRecord, build_feed_context, load_feed_context, normalize_address
from .feeds import FeedMatcherImpl
from .stix import StixExporterImpl, validate_bundle

__all__ = [
    "FeedMatcherImpl",
    "ActorClustererImpl",
    "AttackMapperImpl",
    "StixExporterImpl",
    "TECHNIQUES",
    "FeedRecord",
    "attribution_for",
    "build_feed_context",
    "coverage_report",
    "load_feed_context",
    "normalize_address",
    "validate_bundle",
]
