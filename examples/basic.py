"""Match markets across two venues and print typed, scored edges.

Run from the repo root:  python examples/basic.py
"""

from marketmatcher import Market, match

left = [
    Market("p1", "polymarket", "Will Bitcoin close above $100,000 by end of 2026?"),
    Market("p2", "polymarket", "Will Bitcoin close above $110,000 by end of 2026?"),
    Market("p3", "polymarket", "Will the Lakers win the 2026 NBA Championship?"),
]
right = [
    Market("k1", "kalshi", "Will Bitcoin be above 100000 at end of 2026?"),
    Market("k2", "kalshi", "Will Bitcoin close below 100000 by end of 2026?"),
    Market("k3", "kalshi", "Will the Celtics win the 2026 NBA title?"),
]

for e in match(left, right, min_confidence=0.0):
    print(f"{e.relation.value:9} {e.confidence:.2f}  {e.a.title[:38]!r} ~ {e.b.title[:38]!r}")
    print(f"            reason: {e.reason}")
