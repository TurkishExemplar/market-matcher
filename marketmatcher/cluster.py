"""Collapse pairwise `identity` edges into same-event clusters across many sources.

Where `match()` links two sources, `cluster()` takes one pool of markets (from any
number of sources), finds every identity edge, and unions them into connected
components — one cluster per distinct real-world event. Singletons are returned
too, so every market lands in exactly one cluster (a clean dedup view).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from . import relations as R
from . import text as T
from .candidates import COSINE_THRESHOLD, JACCARD_THRESHOLD
from .features import featurize, to_vector
from .model import Market, Relation


@dataclass
class Cluster:
    members: list[Market] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.members)

    @property
    def canonical_title(self) -> str:
        """The longest member title — usually the most descriptive phrasing."""
        return max((m.title for m in self.members), key=len) if self.members else ""

    @property
    def sources(self) -> list[str]:
        return sorted({m.venue for m in self.members})


def cluster(
    markets: list[Market],
    *,
    min_confidence: float = 0.5,
    identity_model: Optional[object] = None,
    verifier: Optional[object] = None,
    jaccard_threshold: float = JACCARD_THRESHOLD,
    cosine_threshold: float = COSINE_THRESHOLD,
) -> list[Cluster]:
    """Group `markets` into same-event clusters, largest first.

    Only `identity` edges (optionally LLM-verified) merge markets — `subset`,
    `overlap`, and `disjoint` never do. Pass an `IdentityModel`/`LLMVerifier` to
    sharpen the identity decision exactly as in `match()`.
    """
    n = len(markets)
    if n == 0:
        return []

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    norm = [T.normalize(m.title) for m in markets]
    tok = [set(s.split()) for s in norm]
    use_model = identity_model is not None and getattr(identity_model, "is_trained", False)

    tfidf = None
    if any(norm):
        try:
            tfidf = TfidfVectorizer().fit_transform(norm)
        except ValueError:
            tfidf = None

    if tfidf is not None:
        for i in range(n):
            ti = tok[i]
            if not ti:
                continue
            for j in range(i + 1, n):
                tj = tok[j]
                if not tj:
                    continue
                jac = len(ti & tj) / len(ti | tj)
                if jac <= jaccard_threshold:
                    continue
                cos = float(cosine_similarity(tfidf[i], tfidf[j])[0][0])
                if cos <= cosine_threshold:
                    continue
                a, b = markets[i], markets[j]
                feats = featurize(a.title, b.title, jac, cos)
                id_prob = identity_model.proba(to_vector(feats)) if use_model else None
                relation, confidence, _ = R.classify(a, b, feats, id_prob)
                if relation == Relation.OVERLAP and verifier is not None:
                    verdict = verifier.verify(a.title, b.title)
                    if verdict is not None:
                        relation, confidence, _ = verdict
                if relation == Relation.IDENTITY and confidence >= min_confidence:
                    union(i, j)

    groups: dict[int, Cluster] = {}
    for idx in range(n):
        groups.setdefault(find(idx), Cluster()).members.append(markets[idx])
    return sorted(groups.values(), key=len, reverse=True)
