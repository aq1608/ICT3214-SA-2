"""MITRE ATT&CK mapping (Member 5).

Map a cluster''s behaviour only to techniques whose criteria are satisfied;
return nothing and mark no-mapped-technique when none match.
See Requirements 7.6, 7.7.
"""
from __future__ import annotations

from bfp.contracts import ActorCluster


class AttackMapperImpl:
    """Map actor behaviour to MITRE ATT&CK technique identifiers."""

    def map_techniques(self, actor: ActorCluster) -> list[str]:
        raise NotImplementedError("bfp.attribute.attack - Member 5")
