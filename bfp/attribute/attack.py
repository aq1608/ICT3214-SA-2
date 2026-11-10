"""MITRE ATT&CK mapping.

Maps an actor cluster to MITRE ATT&CK technique identifiers ONLY when the
cluster's observed type satisfies a mapping rule; an actor that matches no rule
returns an empty list and is marked as having no mapped technique (Requirements
7.6, 7.7). No technique is attached speculatively.

The mapping key is the feed the cluster came from (encoded in its label as
``<feed>:<key>``), which is the strongest observable we have about the actor's
behaviour:

* ``ofac``         sanctioned entity moving funds  -> T1657 Financial Theft
* ``ransomwhere``  ransomware payment address      -> T1486 Data Encrypted for
                                                       Impact (+ T1657)
* ``cryptoscamdb`` scam / phishing campaign        -> T1566 Phishing (+ T1657)

Unattributed clusters (``label is None``) satisfy no rule and map to nothing.
Technique ids and names follow https://attack.mitre.org/techniques/enterprise/.
"""
from __future__ import annotations

from bfp.contracts import ActorCluster

__all__ = ["AttackMapperImpl", "TECHNIQUE_NAMES"]

# id -> human-readable name (used by the STIX exporter and the report)
TECHNIQUE_NAMES = {
    "T1657": "Financial Theft",
    "T1486": "Data Encrypted for Impact",
    "T1566": "Phishing",
}

# feed label -> techniques whose criteria that actor type satisfies
_FEED_RULES = {
    "ofac": ["T1657"],
    "ransomwhere": ["T1486", "T1657"],
    "cryptoscamdb": ["T1566", "T1657"],
}


class AttackMapperImpl:
    """Map actor behaviour to MITRE ATT&CK technique identifiers."""

    def map_techniques(self, actor: ActorCluster) -> list[str]:
        if actor.label is None:
            return []                           # unattributed -> no mapping
        feed = actor.label.split(":", 1)[0].strip().lower()
        techniques = _FEED_RULES.get(feed, [])
        # dedupe while preserving order
        seen, out = set(), []
        for t in techniques:
            if t not in seen:
                seen.add(t)
                out.append(t)
        return out