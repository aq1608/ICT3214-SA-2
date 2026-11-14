"""STIX 2.1 bundle export (Member 5).

Produce schema-valid STIX 2.1 (spec_version "2.1", "<type>--<UUID>" ids): one
cryptocurrency-address observable per wallet linked via one indicator and one
relationship to a single actor identity; one attack-pattern per technique.
Raise StixValidationError and never persist an invalid bundle. Raise on a
zero-wallet cluster. See design Algorithm 7 and Requirements 8.1-8.6.

Bundle layout for a cluster with W wallets and T techniques:

* 1 ``identity`` - the producer (this pipeline), ``created_by_ref`` of everything
* 1 ``threat-actor`` - the actor; ``threat_actor_types`` ``["criminal"]`` when
  a feed names it, ``["unknown"]`` for an honest unattributed cluster
* W ``cryptocurrency-wallet`` observables (``value`` = address). STIX 2.1 has
  no built-in crypto-address SCO; this is the type OpenCTI uses, so the bundle
  imports there directly. Its id is a deterministic UUIDv5 as the spec
  requires for SCOs.
* W ``indicator`` (pattern ``[cryptocurrency-wallet:value = '<addr>']``) and
  W ``relationship`` indicator --indicates--> threat-actor
* T ``attack-pattern`` (with the ``mitre-attack`` external id) and
  T ``relationship`` threat-actor --uses--> attack-pattern

All ids are UUIDv5 over the content, so the same cluster always yields the same
bundle (byte-identical artifacts); pass ``timestamp`` to fix the dates too.
"""
from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from typing import Sequence

from bfp.contracts import ActorCluster, StixValidationError

from .attack import TECHNIQUES
from .context import normalize_address

#: STIX 2.1 namespace for deterministic SCO ids (spec section 2.9).
SCO_NAMESPACE = uuid.UUID("00abedb4-aa42-466c-9c01-fed23315a9b7")
#: Namespace for this pipeline's SDO/SRO ids.
BFP_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "https://github.com/ict3214/bfp")

WALLET_SCO = "cryptocurrency-wallet"
PRODUCER_NAME = "bfp - Blockchain Forensics Pipeline"

_ID = re.compile(r"^([a-z0-9][a-z0-9-]+[a-z0-9])--"
                 r"[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")
_TS = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z$")
_SDO_REQUIRED = {
    "identity": ("name",),
    "threat-actor": ("name",),
    "indicator": ("pattern", "pattern_type", "valid_from"),
    "attack-pattern": ("name",),
    "relationship": ("relationship_type", "source_ref", "target_ref"),
}
_SCO_TYPES = {WALLET_SCO}


def _fmt_ts(ts: str | datetime | None) -> str:
    if ts is None:
        ts = datetime.now(timezone.utc)
    if isinstance(ts, datetime):
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        ts = ts.astimezone(timezone.utc)
        return ts.strftime("%Y-%m-%dT%H:%M:%S.") + f"{ts.microsecond // 1000:03d}Z"
    if not _TS.match(ts):
        raise ValueError(f"timestamp must be RFC 3339 UTC like 2024-01-01T00:00:00.000Z, got {ts!r}")
    return ts


def _sdo_id(kind: str, *parts: str) -> str:
    return f"{kind}--{uuid.uuid5(BFP_NAMESPACE, '|'.join((kind, *parts)))}"


def _sco_id(kind: str, contributing: dict) -> str:
    blob = json.dumps(contributing, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return f"{kind}--{uuid.uuid5(SCO_NAMESPACE, blob)}"


def _pattern_literal(value: str) -> str:
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


# --------------------------------------------------------------------------- #
# validation
# --------------------------------------------------------------------------- #
def validate_bundle(bundle: dict) -> None:
    """Raise :class:`StixValidationError` unless ``bundle`` is valid STIX 2.1.

    Structural checks (types, id format, spec_version, timestamps, required
    properties, every ``*_ref`` resolving inside the bundle) are always run;
    when ``python-stix2`` is installed the bundle is also parsed by it.
    """
    def fail(msg: str) -> None:
        raise StixValidationError(msg)

    if not isinstance(bundle, dict) or bundle.get("type") != "bundle":
        fail("not a STIX bundle (type must be 'bundle')")
    m = _ID.match(str(bundle.get("id", "")))
    if not m or m.group(1) != "bundle":
        fail(f"bad bundle id {bundle.get('id')!r}")
    objs = bundle.get("objects")
    if not isinstance(objs, list) or not objs:
        fail("bundle has no objects")

    ids: set[str] = set()
    for o in objs:
        if not isinstance(o, dict):
            fail("bundle object is not a JSON object")
        t, oid = o.get("type"), str(o.get("id", ""))
        m = _ID.match(oid)
        if not m or m.group(1) != t:
            fail(f"id {oid!r} does not match '<type>--<UUID>' for type {t!r}")
        if oid in ids:
            fail(f"duplicate id {oid}")
        ids.add(oid)
        if o.get("spec_version") != "2.1":
            fail(f"{oid}: spec_version must be '2.1'")
        if t in _SCO_TYPES:
            if not isinstance(o.get("value"), str) or not o["value"]:
                fail(f"{oid}: observable needs a non-empty 'value'")
            continue
        if t not in _SDO_REQUIRED:
            fail(f"{oid}: unexpected object type {t!r}")
        for ts_key in ("created", "modified"):
            if not _TS.match(str(o.get(ts_key, ""))):
                fail(f"{oid}: '{ts_key}' is not an RFC 3339 UTC timestamp")
        if o["modified"] < o["created"]:
            fail(f"{oid}: modified precedes created")
        for key in _SDO_REQUIRED[t]:
            if o.get(key) in (None, ""):
                fail(f"{oid}: missing required property '{key}'")
        if t == "indicator":
            if o["pattern_type"] != "stix":
                fail(f"{oid}: pattern_type must be 'stix'")
            if not _TS.match(str(o["valid_from"])):
                fail(f"{oid}: valid_from is not a timestamp")
            if not (o["pattern"].startswith("[") and o["pattern"].endswith("]")):
                fail(f"{oid}: pattern is not a STIX pattern")

    for o in objs:
        refs = [o[k] for k in ("source_ref", "target_ref", "created_by_ref") if k in o]
        for r in refs:
            if r not in ids:
                fail(f"{o['id']}: reference {r!r} does not resolve inside the bundle")

    try:
        import stix2  # optional; the structural checks above stand on their own
    except ImportError:
        return
    try:
        stix2.parse(json.dumps(bundle), allow_custom=True, version="2.1")
    except Exception as exc:  # noqa: BLE001 - any stix2 complaint means invalid
        raise StixValidationError(f"python-stix2 rejected the bundle: {exc}") from exc


# --------------------------------------------------------------------------- #
# export
# --------------------------------------------------------------------------- #
class StixExporterImpl:
    """Export an actor cluster + its wallets as a STIX 2.1 bundle (dict).

    Args:
        timestamp: ``created``/``modified``/``valid_from`` for every object;
            defaults to now (UTC). Fix it for byte-identical reruns.
    """

    def __init__(self, timestamp: str | datetime | None = None) -> None:
        self.timestamp = timestamp

    def export(self, actor: ActorCluster, wallets: Sequence[str]) -> dict:
        keys = sorted({k for k in (normalize_address(w) for w in wallets) if k})
        if not keys:
            raise ValueError(f"actor {actor.actor_id!r} has no wallets to export")
        unknown = [t for t in actor.attack_techniques if t not in TECHNIQUES]
        if unknown:
            raise StixValidationError(f"unknown ATT&CK technique ids: {unknown}")

        ts = _fmt_ts(self.timestamp)
        common = {"spec_version": "2.1", "created": ts, "modified": ts}
        producer = {"type": "identity", "id": _sdo_id("identity", PRODUCER_NAME), **common,
                    "name": PRODUCER_NAME, "identity_class": "system"}
        by = {"created_by_ref": producer["id"]}

        attributed = actor.label is not None
        ta = {"type": "threat-actor", "id": _sdo_id("threat-actor", actor.actor_id), **common, **by,
              "name": actor.label if attributed else f"Unattributed cluster {actor.actor_id}",
              "threat_actor_types": ["criminal"] if attributed else ["unknown"],
              "description": (
                  f"Actor named by CTI feed evidence: {actor.label}." if attributed else
                  "On-chain cluster flagged by the detector; no CTI feed lists any of its "
                  "wallets, so no actor is claimed.")}
        objects = [producer, ta]

        for key in keys:
            sco = {"type": WALLET_SCO, "spec_version": "2.1",
                   "id": _sco_id(WALLET_SCO, {"value": key}), "value": key}
            ind = {"type": "indicator", "id": _sdo_id("indicator", WALLET_SCO, key), **common, **by,
                   "name": f"Bitcoin wallet {key}",
                   "indicator_types": ["malicious-activity" if attributed else "anomalous-activity"],
                   "pattern": f"[{WALLET_SCO}:value = {_pattern_literal(key)}]",
                   "pattern_type": "stix", "valid_from": ts}
            rel = {"type": "relationship", "id": _sdo_id("relationship", ind["id"], "indicates", ta["id"]),
                   **common, **by, "relationship_type": "indicates",
                   "source_ref": ind["id"], "target_ref": ta["id"]}
            objects += [sco, ind, rel]

        for tid in sorted(set(actor.attack_techniques)):
            t = TECHNIQUES[tid]
            ap = {"type": "attack-pattern", "id": _sdo_id("attack-pattern", tid), **common, **by,
                  "name": t.name,
                  "kill_chain_phases": [{"kill_chain_name": "mitre-attack", "phase_name": t.tactic}],
                  "external_references": [{"source_name": "mitre-attack",
                                           "external_id": tid, "url": t.url}]}
            rel = {"type": "relationship", "id": _sdo_id("relationship", ta["id"], "uses", ap["id"]),
                   **common, **by, "relationship_type": "uses",
                   "source_ref": ta["id"], "target_ref": ap["id"]}
            objects += [ap, rel]

        bundle = {"type": "bundle",
                  "id": _sdo_id("bundle", actor.actor_id, *keys, *sorted(actor.attack_techniques)),
                  "objects": objects}
        validate_bundle(bundle)
        return bundle
