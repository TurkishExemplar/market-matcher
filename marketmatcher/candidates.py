"""Two-stage candidate generation: Jaccard pre-filter -> TF-IDF cosine.

This narrows the O(N*M) pair space cheaply before the (more expensive) relation
classification runs. Note we do NOT drop polarity/threshold conflicts here — those
survive as candidates and become typed `disjoint`/`subset` edges downstream.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from . import text as T

if TYPE_CHECKING:
    from .model import Market

JACCARD_THRESHOLD = 0.15
COSINE_THRESHOLD = 0.35


def candidate_pairs(
    left: list["Market"],
    right: list["Market"],
    jaccard_threshold: float = JACCARD_THRESHOLD,
    cosine_threshold: float = COSINE_THRESHOLD,
) -> list[tuple[int, int, float, float]]:
    """Return (left_idx, right_idx, jaccard, cosine) for pairs clearing both gates."""
    if not left or not right:
        return []

    left_norm = [T.normalize(m.title) for m in left]
    right_norm = [T.normalize(m.title) for m in right]
    left_tok = [set(s.split()) for s in left_norm]
    right_tok = [set(s.split()) for s in right_norm]

    # Stage 1: Jaccard token overlap.
    cands: list[tuple[int, int, float]] = []
    for i, ti in enumerate(left_tok):
        if not ti:
            continue
        for j, tj in enumerate(right_tok):
            if not tj:
                continue
            jac = len(ti & tj) / len(ti | tj)
            if jac > jaccard_threshold:
                cands.append((i, j, jac))
    if not cands:
        return []

    # Stage 2: TF-IDF cosine on the survivors.
    try:
        tfidf = TfidfVectorizer().fit_transform(left_norm + right_norm)
    except ValueError:
        return []  # empty vocabulary
    offset = len(left)

    out: list[tuple[int, int, float, float]] = []
    for i, j, jac in cands:
        cos = float(cosine_similarity(tfidf[i], tfidf[offset + j])[0][0])
        if cos > cosine_threshold:
            out.append((i, j, jac, cos))
    return out
