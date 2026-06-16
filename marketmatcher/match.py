"""Top-level entrypoint: match markets across two sources into typed, scored edges."""

from __future__ import annotations

from typing import Optional

from . import relations as R
from .candidates import COSINE_THRESHOLD, JACCARD_THRESHOLD, candidate_pairs
from .features import featurize, to_vector
from .model import Market, MatchEdge, Relation


def match(
    left: list[Market],
    right: list[Market],
    *,
    min_confidence: float = 0.0,
    identity_model: Optional[object] = None,
    verifier: Optional[object] = None,
    jaccard_threshold: float = JACCARD_THRESHOLD,
    cosine_threshold: float = COSINE_THRESHOLD,
) -> list[MatchEdge]:
    """Link markets in `left` to markets in `right`, typed by relation and scored.

    Returns a list of MatchEdge (not one-to-one) sorted by descending confidence —
    a market can legitimately be the superset of several others.

    - `identity_model`: an `IdentityModel` to sharpen identity/overlap confidence.
    - `verifier`: an `LLMVerifier` to confirm/correct the residual `overlap` edges
      (the ones lexical features can't resolve). Edges of other relations are left
      to the rules. With no verifier (the default), matching is purely local.
    """
    edges: list[MatchEdge] = []
    use_model = identity_model is not None and getattr(identity_model, "is_trained", False)

    for i, j, jac, cos in candidate_pairs(left, right, jaccard_threshold, cosine_threshold):
        a, b = left[i], right[j]
        feats = featurize(a.title, b.title, jac, cos)
        id_prob = identity_model.proba(to_vector(feats)) if use_model else None
        relation, confidence, reason = R.classify(a, b, feats, id_prob)
        if confidence >= min_confidence:
            edges.append(
                MatchEdge(
                    a=a, b=b, relation=relation,
                    confidence=round(confidence, 3), reason=reason, features=feats,
                )
            )

    # Optional LLM pass: re-decide only the uncertain `overlap` edges.
    if verifier is not None:
        for e in edges:
            if e.relation == Relation.OVERLAP:
                verdict = verifier.verify(e.a.title, e.b.title)
                if verdict is not None:
                    rel, conf, reason = verdict
                    e.relation, e.confidence, e.reason = rel, round(conf, 3), reason

    edges.sort(key=lambda e: e.confidence, reverse=True)
    return edges
