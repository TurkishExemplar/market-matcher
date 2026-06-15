"""Classify the set-theoretic relation between two candidate markets.

Explainable rules first (direction + threshold structure, which are *reliable*
when the subject matches), with an optional identity model and an LLM-verifier
hook for the residual `overlap` cases. Every edge carries a human-readable reason.
"""

from __future__ import annotations

from typing import Optional

from . import text as T
from .model import Market, Relation

# Identity requires the same subject (entities) and the same numbers.
IDENTITY_ENTITY = 0.6
# Structural (subset/disjoint) rules only fire when the two markets share a subject —
# strong proper-noun overlap OR strong token overlap is enough on its own.
SAME_SUBJECT_ENTITY = 0.5
SAME_SUBJECT_JACCARD = 0.5


def _threshold(title: str) -> Optional[int]:
    """The market's comparison threshold: the largest non-year number, so a price
    or count (100000) dominates day-of-month noise like 'Dec 31'. None if absent."""
    th = T.thresholds(T.numbers(title))
    return max(int(n) for n in th) if th else None


def _conf(feats: dict, base: float) -> float:
    """Scale a rule's base confidence by how strongly the subjects agree."""
    return round(min(1.0, base * (0.6 + 0.4 * feats["entity_overlap"])), 3)


def classify(
    a: Market,
    b: Market,
    feats: dict,
    identity_prob: Optional[float] = None,
) -> tuple[Relation, float, str]:
    ta, tb = T.tokens(a.title), T.tokens(b.title)
    da, db = T.direction(ta), T.direction(tb)
    tha, thb = _threshold(a.title), _threshold(b.title)
    same_subject = feats["entity_overlap"] >= SAME_SUBJECT_ENTITY or feats["jaccard"] >= SAME_SUBJECT_JACCARD
    direction_conflict = da is not None and db is not None and da != db

    # 1) Opposite direction on the same subject -> disjoint (or overlap if a gap exists).
    if da and db and da != db and same_subject:
        up_th = tha if da == "up" else thb
        down_th = thb if da == "up" else tha
        if up_th is not None and down_th is not None:
            if up_th >= down_th:
                return (Relation.DISJOINT, _conf(feats, 0.85),
                        f"opposite direction; above {up_th} and below {down_th} cannot both hold")
            return (Relation.OVERLAP, _conf(feats, 0.6),
                    f"opposite direction with a gap ({down_th}..{up_th}) — both can hold")
        return (Relation.DISJOINT, _conf(feats, 0.7), "opposite direction on the same proposition")

    # 2) Same direction, differing single thresholds -> subset / superset.
    if da and db and da == db and tha is not None and thb is not None and tha != thb and same_subject:
        harder_is_a = (tha > thb) if da == "up" else (tha < thb)
        if harder_is_a:
            return (Relation.SUBSET, _conf(feats, 0.85),
                    f"a's threshold is stricter ({tha} vs {thb}, {da}); a YES implies b YES")
        return (Relation.SUPERSET, _conf(feats, 0.85),
                f"a's threshold is looser ({tha} vs {thb}, {da}); b YES implies a YES")

    # 3) Identity: same subject (entities) and compatible thresholds — same number,
    #    or neither side cites one. Comparing the threshold (largest non-year number)
    #    rather than raw num_overlap makes this robust to date noise like "Dec 31".
    #    Lexical similarity sets the confidence, not the gate — genuine cross-venue
    #    identity is often only ~0.4 Jaccard.
    numbers_ok = (tha is None and thb is None) or (tha is not None and thb == tha)
    if feats["entity_overlap"] >= IDENTITY_ENTITY and numbers_ok and not direction_conflict:
        conf = identity_prob if identity_prob is not None else round((feats["jaccard"] + feats["cosine"]) / 2, 3)
        return (Relation.IDENTITY, conf, "same subject and threshold; no opposing signal")

    # 4) Residual: related wording, no structural or identity signal.
    conf = identity_prob if identity_prob is not None else round(feats["cosine"] * 0.6, 3)
    return (Relation.OVERLAP, conf, "related wording; no identity/subset/disjoint signal")
