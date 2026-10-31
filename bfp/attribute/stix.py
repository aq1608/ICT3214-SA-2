"""STIX 2.1 bundle export (Member 5).

Produce schema-valid STIX 2.1 (spec_version "2.1", "<type>--<UUID>" ids): one
cryptocurrency-address observable per wallet linked via one indicator and one
relationship to a single actor identity; one attack-pattern per technique.
Raise StixValidationError and never persist an invalid bundle. Raise on a
zero-wallet cluster. See design Algorithm 7 and Requirements 8.1-8.6.
"""
from __future__ import annotations

from typing import Sequence

from bfp.contracts import ActorCluster


class StixExporterImpl:
    """Export an actor cluster + its wallets as a STIX 2.1 bundle (dict)."""

    def export(self, actor: ActorCluster, wallets: Sequence[str]) -> dict:
        raise NotImplementedError("bfp.attribute.stix - Member 5")
