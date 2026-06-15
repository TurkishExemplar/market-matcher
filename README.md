# market-matcher

**Open-source, relation-typed event matching for prediction markets.**

The same real-world event is worded differently on every venue — "Will Bitcoin
close above $100,000 by Dec 31, 2026?" (Polymarket) vs "Will Bitcoin be above
100000 at end of 2026?" (Kalshi). Deciding whether two markets are *the same
event* — and if not, *how* they relate — is the hard part of any cross-venue
tool (arbitrage scanners, aggregators, dashboards).

`market-matcher` does exactly that, locally and explainably. It doesn't just say
"match / no match"; it returns a **set-theoretic relation** with a confidence
score and a human-readable reason.

## Why this exists

[pmxt](https://github.com/pmxt-dev/pmxt) is "CCXT for prediction markets" — a
great normalized API across Polymarket, Kalshi, and ~9 other venues. But its
cross-venue **matching lives in the hosted Router** (`api.pmxt.dev`); the
open-source core has no matching at all. `market-matcher` is that missing piece:
a local, open, explainable matcher you can run yourself and inspect. It pairs
naturally with pmxt — pmxt fetches and executes; market-matcher decides what
lines up.

## The relation taxonomy

| Relation  | Meaning | Example |
|-----------|---------|---------|
| `identity`  | `a.YES ⟺ b.YES` — same condition | "above 100k by 2026" ⟺ "above 100000 end of 2026" |
| `subset`    | `a.YES ⟹ b.YES` — a is stricter | "above **110k**" ⟹ "above **100k**" |
| `superset`  | `b.YES ⟹ a.YES` — a is looser | "above **100k**" ⟸ "above **110k**" |
| `overlap`   | related, neither implies the other | "above 90k" vs "below 100k" (both can hold) |
| `disjoint`  | can't both be YES | "above 100k" vs "below 100k" |

This is the payoff: a naive fuzzy matcher sees "above 100k" and "below 100k" as a
~0.9-similar **match** and an arbitrage bot built on it prints a phantom edge.
market-matcher labels that pair `disjoint`, and labels "above 100k" vs "above
110k" as `subset`/`superset` instead of a false identity.

## Install

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## Quickstart

```python
from marketmatcher import Market, match

left = [
    Market("p1", "polymarket", "Will Bitcoin close above $100,000 by Dec 31, 2026?"),
    Market("p2", "polymarket", "Will Bitcoin close above $110,000 by Dec 31, 2026?"),
]
right = [
    Market("k1", "kalshi", "Will Bitcoin be above 100000 at end of 2026?"),
    Market("k2", "kalshi", "Will Bitcoin close below 100000 by Dec 31 2026?"),
]

for e in match(left, right, min_confidence=0.5):
    print(e.relation.value, round(e.confidence, 2), "—", e.reason)
# identity  0.63 — same subject and threshold; no opposing signal          (p1~k1)
# subset    0.85 — a's threshold is stricter (110000 vs 100000, up); ...    (p2~k1)
# disjoint  0.85 — opposite direction; above 100000 and below 100000 ...    (p1~k2)
```

`Market` is venue-agnostic — build it from anything. For live data, the optional
pmxt adapter maps a venue feed straight in:

```python
from marketmatcher.sources.pmxt_source import fetch_markets   # needs `pip install pmxt`
poly = fetch_markets("Polymarket", limit=500)
kalshi = fetch_markets("Kalshi", limit=500)
edges = match(poly, kalshi, min_confidence=0.5)
```

## How it works

1. **Candidate generation** — Jaccard token overlap (`>0.15`) then TF-IDF cosine
   (`>0.35`) to cheaply narrow the O(N·M) pair space (`candidates.py`).
2. **Relation classification** — explainable rules decide the relation
   (`relations.py`): direction words (above/below) + threshold structure give
   `subset`/`superset`/`disjoint` *reliably* when the subject matches; proper-noun
   **entity overlap** separates "Lakers" from "Celtics" and "Newsom-primary" from
   "Newsom-presidency".
3. **Confidence** — a heuristic 0–1 score, optionally sharpened for the
   identity/overlap call by a small Random Forest over `[jaccard, cosine,
   len_ratio, num_overlap, entity_overlap]` (`classifier.py`). Bootstrap it with
   `python seed_labels.py`; it's entirely optional.

Run the accuracy battery (honest — it lists the cases v1 gets wrong):

```bash
python evaluate.py
```

## Honest limitations (v1)

- **Synonym entities aren't unified** — "Fed" vs "Federal Reserve" reads as low
  entity overlap, so a true identity can land as `overlap`. (Listed in `evaluate.py`.)
- **Single-winner fields read as `overlap`, not `disjoint`** — "Lakers win" vs
  "Celtics win" can't both be YES, but the matcher can't know a field is mutually
  exclusive from text alone.
- Lexical features can't fully resolve same-template/different-meaning pairs. The
  roadmap below is about closing that gap.

## Roadmap

- **LLM semantic verifier** — a cheap last-pass (e.g. Claude Haiku) on residual
  `overlap` pairs to confirm/correct the relation; verdict-cached by market pair.
- **Auto-labeling from resolution** — when both markets settle, derive a label
  and retrain the identity model (the training-data flywheel).
- **Clustering** — collapse pairwise edges into same-event clusters across N venues.
- **More venues** — anything pmxt exposes.

## License

MIT.
