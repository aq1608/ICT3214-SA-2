"""MITRE ATT&CK mapping (Member 5).

Map a cluster''s behaviour only to techniques whose criteria are satisfied;
return nothing and mark no-mapped-technique when none match.
See Requirements 7.6, 7.7.

The evidence is what the CTI feeds report about the cluster's wallets (the
feed category: ransomware / phishing / scam). Each technique below has one
explicit criterion; nothing is inferred from on-chain shape alone, because
ATT&CK has no technique for "launders funds" and inventing one would be a
fabricated mapping. Sanctions listing (OFAC) maps to nothing on its own: it is
a legal status, not an observed behaviour.

Technique ids are from MITRE ATT&CK Enterprise (T1657 since v13).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from bfp.contracts import ActorCluster

from .context import FeedRecord


@dataclass(frozen=True)
class Technique:
    technique_id: str
    name: str
    tactic: str
    criterion: str

    @property
    def url(self) -> str:
        return f"https://attack.mitre.org/techniques/{self.technique_id}/"


TECHNIQUES: dict[str, Technique] = {t.technique_id: t for t in (
    Technique("T1486", "Data Encrypted for Impact", "impact",
              "a wallet is listed by a ransomware feed (Ransomwhere, or category 'ransomware')"),
    Technique("T1657", "Financial Theft", "impact",
              "a wallet is listed as receiving ransom, scam or phishing proceeds"),
    Technique("T1566", "Phishing", "initial-access",
              "a wallet is listed with feed category 'phishing'"),
)}


@dataclass(frozen=True)
class Evidence:
    feeds: frozenset[str]
    categories: frozenset[str]   # lower-cased


_RULES: dict[str, Callable[[Evidence], bool]] = {
    "T1486": lambda e: "ransomware" in e.categories or "ransomwhere" in e.feeds,
    "T1657": lambda e: bool(e.categories & {"ransomware", "scamming", "scam", "phishing"})
                       or "ransomwhere" in e.feeds,
    "T1566": lambda e: "phishing" in e.categories,
}


class AttackMapperImpl:
    """Map actor behaviour to MITRE ATT&CK technique identifiers.

    Args:
        context: canonical address -> feed records; the only evidence used.
    """

    NO_TECHNIQUE = "no-mapped-technique"

    def __init__(self, context: Mapping[str, Sequence[FeedRecord]] | None = None) -> None:
        self.context = context or {}
        self.last_rationale: dict[str, str] = {}

    def evidence(self, actor: ActorCluster) -> Evidence:
        recs = [r for w in actor.wallets for r in self.context.get(w, ())]
        return Evidence(frozenset(r.feed for r in recs),
                        frozenset(r.category.lower() for r in recs if r.category))

    def map_techniques(self, actor: ActorCluster) -> list[str]:
        ev = self.evidence(actor)
        ids = sorted(t for t, rule in _RULES.items() if rule(ev))
        if ids:
            self.last_rationale = {t: TECHNIQUES[t].criterion for t in ids}
        else:
            self.last_rationale = {self.NO_TECHNIQUE: "no ATT&CK criterion met by the feed evidence"}
        return ids
