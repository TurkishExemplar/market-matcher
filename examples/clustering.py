"""Cluster a pool of markets from several sources into distinct events.

Run from the repo root:  python examples/clustering.py
"""

from marketmatcher import Market, cluster

markets = [
    Market("p1", "source-a", "Will Bitcoin close above $100,000 by end of 2026?"),
    Market("k1", "source-b", "Will Bitcoin be above 100000 at end of 2026?"),
    Market("m1", "source-c", "Will Bitcoin finish above 100000 at end of 2026?"),
    Market("p2", "source-a", "Will Bitcoin close above $110,000 by end of 2026?"),  # stricter -> own event
    Market("p3", "source-a", "Will the Lakers win the 2026 NBA Championship?"),
    Market("k3", "source-b", "Will the LA Lakers win the 2026 NBA title?"),
    Market("p4", "source-a", "Will the Celtics win the 2026 NBA Championship?"),    # different team
]

for c in cluster(markets, min_confidence=0.5):
    tag = f"{len(c)} market(s) across {c.sources}"
    print(f"[{tag}]  {c.canonical_title}")
    for m in c.members:
        print(f"    - ({m.venue}) {m.title}")
