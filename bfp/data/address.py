"""Address canonicalization + address_index (Member 1)."""
from __future__ import annotations

from typing import Mapping, Sequence

from bfp.contracts import AddressIndex, GraphArtifacts


class AddressCanonicalizerImpl:
    """Normalize addresses and build the canonical address <-> node-id index.

    Implements the ``AddressCanonicalizer`` protocol. See design Algorithm 3 and
    Requirements 2.1-2.11.
    """

    def canonicalize(self, address: str) -> str:
        """Idempotent, deterministic canonical form.

        Base58 is case-preserving; bech32 is lowercased; unrecognized formats
        are rejected (raise).
        """
        raise NotImplementedError("bfp.data.address.canonicalize - Member 1")

    def build_index(
        self, graph: GraphArtifacts, feeds: Mapping[str, Sequence[str]]
    ) -> AddressIndex:
        """Build a bijective canonical-address <-> node-id index with feed keys.

        Raise on collisions; persist to artifacts/address_index.parquet.
        """
        raise NotImplementedError("bfp.data.address.build_index - Member 1")
