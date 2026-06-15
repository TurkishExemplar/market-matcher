"""Lexical features for a candidate pair — used for both the rules and the model."""

from __future__ import annotations

from . import text as T

FEATURE_NAMES = ["jaccard", "cosine", "len_ratio", "num_overlap", "entity_overlap"]


def featurize(a_title: str, b_title: str, jaccard: float, cosine: float) -> dict[str, float]:
    len_ratio = min(len(a_title), len(b_title)) / max(len(a_title), len(b_title), 1)

    na, nb = T.numbers(a_title), T.numbers(b_title)
    num_overlap = (len(na & nb) / len(na | nb)) if (na or nb) else 1.0

    ea, eb = T.entities(a_title), T.entities(b_title)
    entity_overlap = (len(ea & eb) / len(ea | eb)) if (ea or eb) else 1.0

    return {
        "jaccard": jaccard,
        "cosine": cosine,
        "len_ratio": len_ratio,
        "num_overlap": num_overlap,
        "entity_overlap": entity_overlap,
    }


def to_vector(feats: dict[str, float]) -> list[float]:
    return [feats[name] for name in FEATURE_NAMES]
