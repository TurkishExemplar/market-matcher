"""Grow the identity model's training set from resolved markets.

A resolved pair yields a (noisy) identity label: markets that settle to OPPOSITE
outcomes are definitely NOT the same event (a strong negative), while markets that
settle the SAME way are merely consistent with identity (a weaker positive — they
could coincide). So feed pairs the matcher already flagged as candidates: then a
positive means "looked alike AND resolved together", which is a real identity
signal. Append with `label_from_resolution(...)`, then `IdentityModel().train()`.
"""

from __future__ import annotations

import csv
import os
from typing import Iterable

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from . import text as T
from .features import FEATURE_NAMES, featurize
from .model import Market  # noqa: F401  (documents the expected pair element type)

LABELS_CSV = os.getenv("MM_LABELS_CSV", "labels.csv")


def label_from_resolution(pairs: Iterable[tuple], labels_csv: str = LABELS_CSV) -> int:
    """Append feature+label rows from resolved market pairs.

    `pairs`: iterable of `(a, b, a_resolved_yes, b_resolved_yes)` where a, b are
    `Market` objects and the outcomes are booleans. The label is 1 if both settled
    the same way, else 0. Returns the number of rows written.
    """
    pairs = list(pairs)
    if not pairs:
        return 0

    # One TF-IDF space over this batch, so cosine is computed consistently.
    corpus = [T.normalize(m.title) for p in pairs for m in (p[0], p[1])]
    vec = TfidfVectorizer().fit(corpus)

    rows: list[tuple[list[float], int]] = []
    for a, b, a_yes, b_yes in pairs:
        cos = float(cosine_similarity(
            vec.transform([T.normalize(a.title)]),
            vec.transform([T.normalize(b.title)]),
        )[0][0])
        feats = featurize(a.title, b.title, _jaccard(a.title, b.title), cos)
        label = 1 if bool(a_yes) == bool(b_yes) else 0
        rows.append(([feats[name] for name in FEATURE_NAMES], label))

    write_header = not os.path.exists(labels_csv)
    with open(labels_csv, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(FEATURE_NAMES + ["label"])
        for fv, label in rows:
            w.writerow(fv + [label])
    return len(rows)


def _jaccard(a: str, b: str) -> float:
    ta, tb = T.tokens(a), T.tokens(b)
    return len(ta & tb) / len(ta | tb) if (ta and tb) else 0.0
