"""Bootstrap the optional identity model with a starter label set, then train it.

Run from the repo root:  python seed_labels.py   ->  writes labels.csv + identity_model.pkl

Labels are identity-vs-not: TRUE = the same event phrased two ways, FALSE = the
look-alikes that fool fuzzy matching (different threshold/entity/office). This is a
*bootstrap*, not a validated dataset — real labels accrue from market resolutions
over time (see the roadmap). The matcher works fine with no model at all.
"""

import csv

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from marketmatcher import text as _text  # noqa: F401  (ensures package import works)
from marketmatcher.classifier import IdentityModel
from marketmatcher.features import FEATURE_NAMES, featurize
from marketmatcher import text as T

# TRUE: same event, two phrasings (identity).
TRUE = [
    ("Will Bitcoin close above $100,000 by December 31, 2026?", "Will Bitcoin be above 100000 by end of 2026?"),
    ("Will Ethereum reach $5,000 in 2026?", "Will ETH be above 5000 dollars by end of 2026?"),
    ("Will a Democrat win the 2028 presidential election?", "Will the Democratic party win the Presidency in 2028?"),
    ("Will Gavin Newsom win the 2028 Democratic nomination?", "Will Gavin Newsom be the 2028 Democratic nominee?"),
    ("Will the Lakers win the 2026 NBA Championship?", "Will the Los Angeles Lakers win the 2026 NBA title?"),
    ("Will SpaceX land humans on Mars before 2030?", "Will SpaceX put people on Mars before 2030?"),
    ("Will US CPI inflation be above 3% in 2026?", "Will US inflation exceed 3 percent during 2026?"),
    ("Will Trump win the 2024 presidential election?", "Will Donald Trump win the 2024 election?"),
    ("Will US unemployment rise above 5% in 2026?", "Will the US unemployment rate exceed 5% in 2026?"),
    ("Will Apple stock close above $300 in 2026?", "Will AAPL trade above 300 dollars by end of 2026?"),
    ("Will there be a US government shutdown in 2026?", "Will the US government shut down during 2026?"),
    ("Will OpenAI release GPT-6 in 2026?", "Will OpenAI launch GPT-6 during 2026?"),
    ("Will the S&P 500 close above 7000 in 2026?", "Will the S&P 500 index exceed 7000 by end of 2026?"),
    ("Will Kamala Harris win the 2028 Democratic nomination?", "Will Kamala Harris be the 2028 Democratic nominee?"),
    ("Will Manchester City win the 2026 Premier League?", "Will Man City win the 2026 EPL title?"),
    ("Will the US enter a recession in 2026?", "Will there be a US recession during 2026?"),
    ("Will Joe Biden run for president in 2028?", "Will Joe Biden be a 2028 presidential candidate?"),
    ("Will gold close above $3000 per ounce in 2026?", "Will gold exceed 3000 dollars an ounce by end of 2026?"),
    ("Will the Chiefs win the 2027 Super Bowl?", "Will the Kansas City Chiefs win Super Bowl 2027?"),
    ("Will Argentina win the 2026 World Cup?", "Will Argentina be 2026 FIFA World Cup champions?"),
]

# FALSE: not the same event (look-alikes the matcher must NOT call identity).
FALSE = [
    ("Will Newsom win the 2028 Democratic primary?", "Will Newsom win the 2028 presidential election?"),
    ("Will the Democrats win the Senate in 2026?", "Will the Democrats win the House in 2026?"),
    ("Will the Lakers win the 2026 NBA Championship?", "Will the Celtics win the 2026 NBA Championship?"),
    ("Will it rain in New York on July 4 2026?", "Will it rain in Los Angeles on July 4 2026?"),
    ("Will Bitcoin close above 100000 in 2026?", "Will Bitcoin close above 110000 in 2026?"),
    ("Will Mexico win the 2026 World Cup?", "Will Brazil win the 2026 World Cup?"),
    ("Will Bitcoin close above 100000 in 2026?", "Will Ethereum close above 100000 in 2026?"),
    ("Will Trump win the 2028 Republican primary?", "Will Trump win the 2028 presidential election?"),
    ("Will the Chiefs win the 2027 Super Bowl?", "Will the Eagles win the 2027 Super Bowl?"),
    ("Will Apple announce a new iPhone in 2026?", "Will Apple announce a new iPad in 2026?"),
    ("Will the Fed cut rates in June 2026?", "Will the Fed cut rates in September 2026?"),
    ("Will gold close above 3000 in 2026?", "Will silver close above 3000 in 2026?"),
    ("Will the US enter a recession in 2026?", "Will the US enter a recession in 2028?"),
    ("Will LeBron James win the 2028 Democratic primary?", "Will the Democratic party win the Presidency in 2028?"),
    ("Will Tesla deliver 2 million cars in 2026?", "Will Tesla open 2 million charging stations in 2026?"),
    ("Will Nvidia close above 200 in 2026?", "Will AMD close above 200 in 2026?"),
    ("Will Biden win the 2024 election?", "Will Trump win the 2024 election?"),
    ("Will CPI inflation exceed 3% in 2026?", "Will GDP growth exceed 3% in 2026?"),
    ("Will the UK hold a general election in 2026?", "Will France hold a general election in 2026?"),
    ("Will it snow in Chicago in December 2026?", "Will it snow in Denver in December 2026?"),
]


def main() -> None:
    corpus = [T.normalize(s) for pair in TRUE + FALSE for s in pair]
    vec = TfidfVectorizer().fit(corpus)

    def features(a: str, b: str) -> list[float]:
        cos = float(cosine_similarity(vec.transform([T.normalize(a)]), vec.transform([T.normalize(b)]))[0][0])
        feats = featurize(a, b, T_jaccard(a, b), cos)
        return [feats[name] for name in FEATURE_NAMES]

    rows = [(features(a, b), 1) for a, b in TRUE] + [(features(a, b), 0) for a, b in FALSE]
    with open("labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FEATURE_NAMES + ["label"])
        for fv, y in rows:
            w.writerow(fv + [y])
    print(f"wrote labels.csv: {len(TRUE)} identity + {len(FALSE)} non-identity = {len(rows)} rows")

    model = IdentityModel()
    if model.train("labels.csv"):
        importances = dict(zip(FEATURE_NAMES, model.model.feature_importances_.round(3)))
        print(f"trained {model.model_path}; feature importances: {importances}")
    else:
        print("training skipped (need >= MIN_TRAIN_ROWS rows and both classes)")


def T_jaccard(a: str, b: str) -> float:
    ta, tb = T.tokens(a), T.tokens(b)
    return len(ta & tb) / len(ta | tb) if (ta and tb) else 0.0


if __name__ == "__main__":
    main()
