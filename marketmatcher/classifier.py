"""Optional Random Forest that scores P(identity) for a candidate pair.

Purely a confidence signal for the identity/overlap distinction — the structural
relations (subset/superset/disjoint) come from explainable rules, not the model.
Train it from a labeled CSV with `seed_labels.py`; the matcher works without it.
"""

from __future__ import annotations

import csv
import os
import pickle
import sys
from typing import Optional

from .features import FEATURE_NAMES

MODEL_PATH = os.getenv("MM_MODEL_PATH", "identity_model.pkl")
MIN_TRAIN_ROWS = int(os.getenv("MM_MIN_TRAIN_ROWS", "20"))


class IdentityModel:
    def __init__(self, model_path: str = MODEL_PATH) -> None:
        self.model_path = model_path
        self.model = None
        if os.path.exists(model_path):
            try:
                with open(model_path, "rb") as f:
                    self.model = pickle.load(f)
            except Exception as e:
                print(f"[identity-model] load failed: {e}", file=sys.stderr)

    @property
    def is_trained(self) -> bool:
        return self.model is not None

    def proba(self, vector: list[float]) -> Optional[float]:
        """P(identity) for a feature vector, or None if no model / on failure."""
        if self.model is None:
            return None
        try:
            return float(self.model.predict_proba([vector])[0][1])
        except Exception as e:
            print(f"[identity-model] predict failed: {e}", file=sys.stderr)
            return None

    def train(self, labels_csv: str) -> bool:
        if not os.path.exists(labels_csv):
            return False
        X: list[list[float]] = []
        y: list[int] = []
        with open(labels_csv, newline="") as f:
            for row in csv.DictReader(f):
                try:
                    X.append([float(row[name]) for name in FEATURE_NAMES])
                    y.append(int(row["label"]))
                except (KeyError, ValueError):
                    continue
        if len(X) < MIN_TRAIN_ROWS or len(set(y)) < 2:
            return False
        from sklearn.ensemble import RandomForestClassifier

        model = RandomForestClassifier(n_estimators=200, random_state=42)
        model.fit(X, y)
        with open(self.model_path, "wb") as f:
            pickle.dump(model, f)
        self.model = model
        return True
