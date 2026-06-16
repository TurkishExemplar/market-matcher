# market-matcher

**Relation-typed matching for binary markets.**

The same question gets worded differently everywhere — "Will Bitcoin close above
$100,000 by Dec 31, 2026?" and "Will Bitcoin be above 100000 at end of 2026?" are
the same market; "Will Bitcoin close above 110000?" is a *stricter* version of it;
"Will Bitcoin close below 100000?" is its *opposite*. Deciding whether two markets
are the same — and if not, **how they relate** — is the hard part of deduplicating
catalogs, linking equivalent questions across sources, or building a unified view.

`market-matcher` does that, locally and explainably. It doesn't just say
"match / no match" — it returns a **set-theoretic relation** with a confidence
score and a human-readable reason.

## The relation taxonomy

| Relation  | Meaning | Example |
|-----------|---------|---------|
| `identity`  | `a.YES ⟺ b.YES` — same condition | "above 100k by 2026" ⟺ "above 100000 end of 2026" |
| `subset`    | `a.YES ⟹ b.YES` — a is stricter | "above **110k**" ⟹ "above **100k**" |
| `superset`  | `b.YES ⟹ a.YES` — a is looser | "above **100k**" ⟸ "above **110k**" |
| `overlap`   | related, neither implies the other | "above 90k" vs "below 100k" (both can hold) |
| `disjoint`  | can't both be YES | "above 100k" vs "below 100k" |

This is the payoff: a naive fuzzy matcher sees "above 100k" and "below 100k" as a
~0.9-similar **match**. market-matcher labels that pair `disjoint`, labels "above
100k" vs "above 110k" as `subset`/`superset`, and reserves `identity` for markets
that genuinely resolve together — so downstream code can dedupe, merge, or link
without conflating opposites and near-misses.

## Install

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## Quickstart

```python
from marketmatcher import Market, match

left = [
    Market("p1", "source-a", "Will Bitcoin close above $100,000 by Dec 31, 2026?"),
    Market("p2", "source-a", "Will Bitcoin close above $110,000 by Dec 31, 2026?"),
]
right = [
    Market("k1", "source-b", "Will Bitcoin be above 100000 at end of 2026?"),
    Market("k2", "source-b", "Will Bitcoin close below 100000 by Dec 31 2026?"),
]

for e in match(left, right, min_confidence=0.5):
    print(e.relation.value, round(e.confidence, 2), "—", e.reason)
# identity  0.63 — same subject and threshold; no opposing signal          (p1~k1)
# subset    0.85 — a's threshold is stricter (110000 vs 100000, up); ...    (p2~k1)
# disjoint  0.85 — opposite direction; above 100000 and below 100000 ...    (p1~k2)
```

`Market` is source-agnostic — `id`, a `source` label, and the `title` (the
question text used for matching) are all it needs. Build them from a database,
a CSV, an API response, or anything else.

## Clustering

To dedupe a *pool* of markets from many sources into distinct events, use
`cluster()` — it unions `identity` edges into connected components (one cluster
per event; singletons included, so every market lands somewhere):

```python
from marketmatcher import cluster

for c in cluster(markets, min_confidence=0.5):
    print(len(c), c.sources, "—", c.canonical_title)
    # 3 ['source-a', 'source-b', 'source-c'] — Will Bitcoin close above $100,000 ...
```

Only `identity` merges — a stricter "above 110k" stays its own cluster, and
"Lakers" never merges with "Celtics". Pass `identity_model=` / `verifier=` to
sharpen the identity decision exactly as in `match()`.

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

## Optional: LLM semantic verifier

The rules can't unify synonym entities ("Fed" / "Federal Reserve") or separate
same-name / different-office pairs ("Newsom primary" / "Newsom presidency") —
those land as `overlap`. The optional verifier runs a cheap model (Claude
Haiku 4.5 by default) on exactly those `overlap` pairs and classifies the
relation directly:

```python
from marketmatcher import match, LLMVerifier

edges = match(left, right, verifier=LLMVerifier(cache_path=".mm_cache.json"))
```

- **Optional & key-free by default** — with no `anthropic` package or
  `ANTHROPIC_API_KEY`, the verifier is disabled and matching stays pure-rules.
- **Cached** — verdicts are keyed by the title pair, so repeated pairs cost
  nothing; `cache_path` persists the cache across runs (and a populated cache is
  reused even with no key present).
- **Cheap** — only the `overlap` residual is sent: a few hundred tokens per *new*
  pair on Haiku 4.5, so steady-state runs are essentially free.

Enable it with `pip install anthropic` and `export ANTHROPIC_API_KEY=...`.
Override the model via `LLMVerifier(model=...)` or the `MM_LLM_MODEL` env var.

## Growing the model from resolutions

The optional identity model improves with data. When markets settle, turn
resolved pairs into training labels — opposite outcomes are a definite negative,
same outcomes a (weaker) positive — and retrain:

```python
from marketmatcher import label_from_resolution, IdentityModel

label_from_resolution([(a, b, a_resolved_yes, b_resolved_yes), ...])  # appends to labels.csv
IdentityModel().train("labels.csv")
```

Feed it pairs the matcher already flagged, so a positive means "looked alike *and*
resolved together" — a genuine identity signal rather than a coincidence.

## Honest limitations (v1)

- **Synonym entities aren't unified** by the rules — "Fed" vs "Federal Reserve"
  reads as low entity overlap, so a true identity lands as `overlap`. The optional
  LLM verifier (above) resolves these.
- **Single-winner fields read as `overlap`, not `disjoint`** — "Lakers win" vs
  "Celtics win" can't both be YES, but the matcher can't know a field is mutually
  exclusive from text alone.
- Lexical features can't fully resolve same-template/different-meaning pairs. The
  roadmap below is about closing that gap.

## Roadmap

- **Embedding-based candidates** — swap TF-IDF for sentence embeddings to catch
  paraphrases the lexical pre-filter misses.
- **Multilingual matching** — link the same event across languages.

## License

MIT.
