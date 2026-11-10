"""STIX 2.1 bundle export.

Emits a schema-valid STIX 2.1 bundle for an actor cluster (design Algorithm 7,
Requirements 8.1-8.6, Property 6):

* every object carries ``spec_version`` "2.1" and an id ``<type>--<UUID>``;
* every wallet becomes a distinct ``cryptocurrency-address`` (SCO), linked via
  exactly one ``indicator`` and one ``relationship`` ("indicates") to a single
  actor ``identity`` (SDO);
* each unique MITRE ATT&CK technique becomes one ``attack-pattern`` with an
  ``external_reference`` to mitre-attack;
* the finished bundle is validated; on failure a ``StixValidationError`` is
  raised and nothing is persisted (Requirement 8.4). A zero-wallet cluster
  raises before producing a bundle (8.5).

Built as plain dicts (not the ``stix2`` library): the dict path has no heavy
dependency and validates once at the end, which keeps a 100k-wallet bundle well
inside the 60 s budget (8.6). UUIDs are derived deterministically from object
content so the same input yields the same bundle (reproducible demos). If the
``stix2`` library is installed, ``export`` can be asked to cross-validate.
"""
from __future__ import annotations

import time
import uuid
from typing import Sequence

from bfp.contracts import ActorCluster, StixValidationError

try:  # name->technique map is nice-to-have, not required
    from .attack import TECHNIQUE_NAMES
except Exception:  # pragma: no cover
    TECHNIQUE_NAMES = {}

__all__ = ["StixExporterImpl", "stix_schema_valid"]

_NAMESPACE = uuid.UUID("00abedb4-aa42-466c-9c01-fed23315a9b7")  # STIX 2.1 OASIS namespace
_FIXED_TS = "2024-01-01T00:00:00.000Z"  # fixed timestamp -> reproducible bundles
_ID_RE_TYPES = {
    "identity", "indicator", "relationship", "attack-pattern",
    "cryptocurrency-address",
}


def _det_id(obj_type: str, *parts: str) -> str:
    """Deterministic ``<type>--<UUIDv5>`` id from the object's defining parts."""
    return f"{obj_type}--{uuid.uuid5(_NAMESPACE, obj_type + '|' + '|'.join(parts))}"


def stix_schema_valid(bundle: dict) -> bool:
    """Minimal STIX 2.1 structural validation (Property 6).

    Checks the bundle envelope and that every object has a 2.1 spec_version and
    a well-formed ``<known-type>--<UUID>`` id. Not a full OASIS validator, but
    enough to guarantee the invariants the pipeline and OpenCTI/MISP rely on.
    """
    if not isinstance(bundle, dict):
        return False
    if bundle.get("type") != "bundle" or not str(bundle.get("id", "")).startswith("bundle--"):
        return False
    objs = bundle.get("objects")
    if not isinstance(objs, list) or not objs:
        return False
    for o in objs:
        if not isinstance(o, dict):
            return False
        if o.get("spec_version") != "2.1":
            return False
        oid = str(o.get("id", ""))
        otype = o.get("type")
        if otype not in _ID_RE_TYPES or "--" not in oid:
            return False
        prefix, _, suffix = oid.partition("--")
        if prefix != otype:
            return False
        try:
            uuid.UUID(suffix)
        except ValueError:
            return False
    return True


class StixExporterImpl:
    """Export an actor cluster + its wallets as a STIX 2.1 bundle (dict)."""

    def __init__(self, cross_validate_with_stix2: bool = False) -> None:
        self.cross_validate_with_stix2 = cross_validate_with_stix2

    def export(self, actor: ActorCluster, wallets: Sequence[str]) -> dict:
        wallets = list(wallets)
        if not wallets:
            raise StixValidationError(
                f"actor {actor.actor_id!r} has no wallets; nothing exportable")

        t0 = time.perf_counter()
        objects: list[dict] = []

        actor_name = actor.label or f"unattributed-cluster:{actor.actor_id}"
        identity_id = _det_id("identity", actor.actor_id)
        objects.append({
            "type": "identity", "spec_version": "2.1", "id": identity_id,
            "created": _FIXED_TS, "modified": _FIXED_TS,
            "name": actor_name, "identity_class": "unknown",
        })

        for w in wallets:
            addr_id = _det_id("cryptocurrency-address", w)
            ind_id = _det_id("indicator", actor.actor_id, w)
            rel_id = _det_id("relationship", ind_id, identity_id)
            objects.append({
                "type": "cryptocurrency-address", "spec_version": "2.1",
                "id": addr_id, "value": w,
            })
            objects.append({
                "type": "indicator", "spec_version": "2.1", "id": ind_id,
                "created": _FIXED_TS, "modified": _FIXED_TS,
                "name": f"Illicit wallet {w}",
                "pattern": f"[cryptocurrency-address:value = '{w}']",
                "pattern_type": "stix", "valid_from": _FIXED_TS,
            })
            objects.append({
                "type": "relationship", "spec_version": "2.1", "id": rel_id,
                "created": _FIXED_TS, "modified": _FIXED_TS,
                "relationship_type": "indicates",
                "source_ref": ind_id, "target_ref": identity_id,
            })

        for tech in dict.fromkeys(actor.attack_techniques):  # unique, ordered
            ap_id = _det_id("attack-pattern", tech)
            objects.append({
                "type": "attack-pattern", "spec_version": "2.1", "id": ap_id,
                "created": _FIXED_TS, "modified": _FIXED_TS,
                "name": TECHNIQUE_NAMES.get(tech, tech),
                "external_references": [{
                    "source_name": "mitre-attack", "external_id": tech,
                    "url": f"https://attack.mitre.org/techniques/{tech}/",
                }],
            })

        bundle = {
            "type": "bundle",
            "id": f"bundle--{uuid.uuid5(_NAMESPACE, 'bundle|' + actor.actor_id)}",
            "objects": objects,
        }

        if not stix_schema_valid(bundle):
            raise StixValidationError(
                f"produced bundle for {actor.actor_id!r} failed STIX 2.1 validation")

        if self.cross_validate_with_stix2:  # optional strict check if lib present
            try:
                import stix2  # noqa: F401
                stix2.parse(bundle, allow_custom=True)
            except ImportError:
                pass
            except Exception as exc:  # pragma: no cover
                raise StixValidationError(f"stix2 rejected bundle: {exc}") from exc

        self.last_export_seconds = time.perf_counter() - t0
        return bundle