from __future__ import annotations

from typing import Any

from reel_worker.schemas import (
    Certainty,
    ClaimKind,
    Entity,
    EntityType,
    Evidence,
    KeyTakeaway,
    Recommendation,
    Uncertainty,
)


def parse_fused_output(
    raw_json: dict[str, Any],
    valid_evidence_ids: set[str],
) -> tuple[str, list[str], list[Entity], list[KeyTakeaway], list[Recommendation], list[Uncertainty]]:
    """Safely map VLM JSON output into schema-validated objects, dropping invalid evidence refs."""
    summary = str(raw_json.get("summary") or "").strip()
    topics = [str(t).strip() for t in (raw_json.get("topics") or []) if str(t).strip()]

    def filter_evs(evs: Any) -> list[str]:
        if not isinstance(evs, list):
            return []
        return [str(x) for x in evs if str(x) in valid_evidence_ids]

    entities: list[Entity] = []
    for raw_ent in raw_json.get("entities") or []:
        if not isinstance(raw_ent, dict) or not raw_ent.get("name"):
            continue
        etype_str = str(raw_ent.get("type", "concept")).lower()
        try:
            etype = EntityType(etype_str)
        except ValueError:
            etype = EntityType.CONCEPT
        cert_str = str(raw_ent.get("certainty", "unknown")).lower()
        try:
            cert = Certainty(cert_str)
        except ValueError:
            cert = Certainty.UNKNOWN
        entities.append(
            Entity(
                type=etype,
                name=str(raw_ent["name"]),
                certainty=cert,
                aliases=[str(a) for a in (raw_ent.get("aliases") or [])],
                evidence_ids=filter_evs(raw_ent.get("evidence_ids")),
            )
        )

    takeaways: list[KeyTakeaway] = []
    for raw_kt in raw_json.get("key_takeaways") or []:
        if not isinstance(raw_kt, dict) or not raw_kt.get("text"):
            continue
        kind_str = str(raw_kt.get("kind", "uncertain")).lower()
        try:
            kind = ClaimKind(kind_str)
        except ValueError:
            kind = ClaimKind.UNCERTAIN
        takeaways.append(
            KeyTakeaway(
                text=str(raw_kt["text"]),
                kind=kind,
                evidence_ids=filter_evs(raw_kt.get("evidence_ids")),
            )
        )

    recs: list[Recommendation] = []
    for raw_rec in raw_json.get("recommendations") or []:
        if not isinstance(raw_rec, dict) or not raw_rec.get("item"):
            continue
        kind_str = str(raw_rec.get("kind", "creator_claim")).lower()
        try:
            kind = ClaimKind(kind_str)
        except ValueError:
            kind = ClaimKind.CREATOR_CLAIM
        recs.append(
            Recommendation(
                item=str(raw_rec["item"]),
                stance=str(raw_rec.get("stance", "mentioned")),
                kind=kind,
                reason=raw_rec.get("reason"),
                evidence_ids=filter_evs(raw_rec.get("evidence_ids")),
            )
        )

    uncertainties: list[Uncertainty] = []
    for raw_u in raw_json.get("uncertainties") or []:
        if not isinstance(raw_u, dict) or not raw_u.get("field"):
            continue
        uncertainties.append(
            Uncertainty(
                field=str(raw_u["field"]),
                reason=str(raw_u.get("reason", "insufficient evidence")),
            )
        )

    return summary, topics, entities, takeaways, recs, uncertainties
