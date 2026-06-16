"""Match with the optional LLM verifier refining residual `overlap` edges.

Needs `pip install anthropic` and ANTHROPIC_API_KEY. Without them the verifier is
disabled and this behaves exactly like examples/basic.py (pure rules).

Run from the repo root:  python examples/with_llm.py
"""

from marketmatcher import LLMVerifier, Market, match

# Pairs lexical rules can't resolve: synonym entities and same-name/different-office.
left = [
    Market("a1", "source-a", "Will the Fed cut rates at the June 2026 meeting?"),
    Market("a2", "source-a", "Will Gavin Newsom win the 2028 Democratic primary?"),
]
right = [
    Market("b1", "source-b", "Will the Federal Reserve lower rates in June 2026?"),
    Market("b2", "source-b", "Will Gavin Newsom win the 2028 presidential election?"),
]

verifier = LLMVerifier(cache_path=".mm_cache.json")
print(f"verifier enabled: {verifier.enabled}  (False -> rule-only fallback)\n")

for e in match(left, right, verifier=verifier, min_confidence=0.0):
    print(f"{e.relation.value:9} {e.confidence:.2f}  {e.a.title[:34]!r} ~ {e.b.title[:34]!r}")
    print(f"            {e.reason}")
