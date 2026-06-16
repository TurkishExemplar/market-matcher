"""Optional LLM semantic verifier — confirm or correct residual `overlap` edges.

Lexical features can't resolve same-template / different-meaning pairs ("Fed" vs
"Federal Reserve", "primary" vs "presidency"). This runs a cheap model
(Claude Haiku 4.5 by default) on the pairs the rules labeled `overlap`, asking it
to classify the relation directly. It is:

  - Optional & key-free by default: no `anthropic` package or no API key -> the
    verifier is disabled and `match()` stays purely rule-based.
  - Cached: verdicts are keyed by the (normalized) ordered title pair, so a pair
    seen before costs nothing. Pass `cache_path=...` to persist across runs — and
    a populated cache is reused even when no API key is present.

Wire it in with `match(left, right, verifier=LLMVerifier())`.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Optional

from .model import Relation
from .text import normalize

DEFAULT_MODEL = os.getenv("MM_LLM_MODEL", "claude-haiku-4-5")

_SCHEMA = {
    "type": "object",
    "properties": {
        "relation": {"type": "string", "enum": [r.value for r in Relation]},
        "confidence": {"type": "number"},
        "reason": {"type": "string"},
    },
    "required": ["relation", "confidence", "reason"],
    "additionalProperties": False,
}

_SYSTEM = (
    "You classify the logical relationship between two binary (YES/NO) market "
    "questions, A and B, by their resolution conditions. Return exactly one "
    "relation describing A relative to B:\n"
    "- identity: A resolves YES exactly when B does (the same event).\n"
    "- subset: whenever A is YES, B must be YES (A is the stricter condition).\n"
    "- superset: whenever B is YES, A must be YES (A is the looser condition).\n"
    "- disjoint: A and B cannot both resolve YES.\n"
    "- overlap: related, but none of the above.\n"
    "Weigh entities, thresholds, dates, and direction. Different subjects, dates, "
    "or offices are usually overlap or disjoint, never identity. "
    "Give a one-sentence reason."
)


class LLMVerifier:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        cache_path: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> None:
        self.model = model
        self.cache_path = cache_path
        self.cache: dict[str, dict] = {}
        if cache_path and os.path.exists(cache_path):
            try:
                with open(cache_path) as f:
                    self.cache = json.load(f)
            except (OSError, json.JSONDecodeError):
                self.cache = {}

        # Disabled (rule-only fallback) unless both a key and the SDK are present.
        self._client = None
        key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if key:
            try:
                import anthropic

                self._client = anthropic.Anthropic(api_key=key)
            except ImportError:
                self._client = None

    @property
    def enabled(self) -> bool:
        """True if a live API call can be made (SDK installed and key present)."""
        return self._client is not None

    def verify(self, a_title: str, b_title: str) -> Optional[tuple[Relation, float, str]]:
        """Classify the A-vs-B relation. Returns (relation, confidence, reason),
        or None if a verdict is unavailable (disabled with no cache, or on error).
        Cached verdicts are served even when the verifier is disabled."""
        ck = normalize(a_title) + " ||| " + normalize(b_title)
        if ck in self.cache:
            c = self.cache[ck]
            return Relation(c["relation"]), float(c["confidence"]), c["reason"]
        if self._client is None:
            return None

        try:
            resp = self._client.messages.create(
                model=self.model,
                max_tokens=256,
                system=_SYSTEM,
                messages=[{"role": "user", "content": f"A: {a_title}\nB: {b_title}"}],
                output_config={"format": {"type": "json_schema", "schema": _SCHEMA}},
            )
            text = next(b.text for b in resp.content if b.type == "text")
            data = json.loads(text)
            relation = Relation(data["relation"])
            confidence = max(0.0, min(1.0, float(data["confidence"])))
            reason = "[llm] " + str(data.get("reason", "")).strip()
        except Exception as e:  # network / parse / auth — degrade to rule-only
            print(f"[llm-verifier] {e}", file=sys.stderr)
            return None

        self.cache[ck] = {"relation": relation.value, "confidence": confidence, "reason": reason}
        self._persist()
        return relation, confidence, reason

    def _persist(self) -> None:
        if not self.cache_path:
            return
        try:
            tmp = self.cache_path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(self.cache, f)
            os.replace(tmp, self.cache_path)
        except OSError as e:
            print(f"[llm-verifier] cache write failed: {e}", file=sys.stderr)
