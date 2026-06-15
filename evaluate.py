"""Relation-classification accuracy battery.

Runs a set of labeled (left, right, expected-relation) cases through the matcher
and reports accuracy, listing any mismatches. Honest by design — it surfaces the
cases the v1 lexical features get wrong (e.g. synonym entities like
"Fed" vs "Federal Reserve") rather than hiding them.

Run from the repo root:  python evaluate.py
"""

from marketmatcher import Market, Relation, match

# (left title, right title, expected relation, note)
CASES = [
    ("Will Bitcoin close above 100000 in 2026?", "Will Bitcoin be above 100000 by end of 2026?", Relation.IDENTITY, "same threshold/direction"),
    ("Will Bitcoin close above 110000 in 2026?", "Will Bitcoin close above 100000 in 2026?", Relation.SUBSET, "stricter threshold implies looser"),
    ("Will Bitcoin close above 100000 in 2026?", "Will Bitcoin close above 110000 in 2026?", Relation.SUPERSET, "looser threshold is implied by stricter"),
    ("Will Bitcoin close above 100000 in 2026?", "Will Bitcoin close below 100000 in 2026?", Relation.DISJOINT, "above vs below same level"),
    ("Will Bitcoin close above 90000 in 2026?", "Will Bitcoin close below 100000 in 2026?", Relation.OVERLAP, "above 90k / below 100k can both hold"),
    ("Will the Lakers win the 2026 NBA Championship?", "Will the Celtics win the 2026 NBA title?", Relation.OVERLAP, "different team, same template"),
    ("Will Newsom win the 2028 Democratic primary?", "Will Newsom win the 2028 presidential election?", Relation.OVERLAP, "primary vs general — different office"),
    ("Will Ethereum reach 5000 in 2026?", "Will Ethereum reach 5000 by end of 2026?", Relation.IDENTITY, "same reworded"),
    # Known v1 limitation: synonym entities ("Fed" vs "Federal Reserve") aren't unified,
    # so this lands as OVERLAP rather than IDENTITY. Listed honestly.
    ("Will the Fed cut rates in June 2026?", "Will the Federal Reserve lower rates in June 2026?", Relation.IDENTITY, "synonym entity (v1 limitation)"),
]


def main() -> None:
    left = [Market(f"L{i}", "left", c[0]) for i, c in enumerate(CASES)]
    right = [Market(f"R{i}", "right", c[1]) for i, c in enumerate(CASES)]
    edges = match(left, right, min_confidence=0.0)
    by_pair = {(e.a.id, e.b.id): e for e in edges}

    correct = 0
    print(f"{'expected':9}  {'predicted':9}  {'conf':>4}  case")
    print("-" * 78)
    for i, (lt, rt, expected, note) in enumerate(CASES):
        edge = by_pair.get((f"L{i}", f"R{i}"))
        predicted = edge.relation.value if edge else "none"
        ok = edge is not None and edge.relation == expected
        correct += ok
        mark = "OK " if ok else "XX "
        conf = f"{edge.confidence:.2f}" if edge else "  - "
        print(f"{mark}{expected.value:9}  {predicted:9}  {conf:>4}  {note}")
    print("-" * 78)
    print(f"accuracy: {correct}/{len(CASES)} = {correct / len(CASES) * 100:.0f}%")


if __name__ == "__main__":
    main()
