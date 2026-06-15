"""Optional pmxt adapter — pull live markets from prediction-market venues.

pmxt (https://github.com/pmxt-dev/pmxt) is "CCXT for prediction markets": one
normalized API across Polymarket, Kalshi, and ~9 other venues. market-matcher is
the layer pmxt's open core leaves out — deciding which markets are the *same event*.

This adapter is intentionally thin and import-guarded: the matcher works without
pmxt installed (build `Market` objects from any source). Field access follows
pmxt's UnifiedMarket shape; adjust to your installed pmxt version if it differs.
"""

from __future__ import annotations

from ..model import Market


def fetch_markets(venue: str, limit: int = 200, **client_kwargs) -> list[Market]:
    """Fetch active markets from a venue via pmxt and map to `Market`.

    Example:
        markets = fetch_markets("Polymarket", limit=500)

    `venue` is a pmxt exchange class name (e.g. "Polymarket", "Kalshi").
    """
    try:
        import pmxt
    except ImportError as e:
        raise RuntimeError(
            "pmxt is not installed. Install it (`pip install pmxt`) or build "
            "marketmatcher.Market objects directly from your own data source."
        ) from e

    exchange_cls = getattr(pmxt, venue, None)
    if exchange_cls is None:
        raise ValueError(f"pmxt has no exchange named {venue!r}")
    exchange = exchange_cls(**client_kwargs)

    raw = exchange.fetch_markets({"limit": limit})
    out: list[Market] = []
    for m in raw:
        get = m.get if isinstance(m, dict) else (lambda k, d=None: getattr(m, k, d))
        outcomes = get("outcomes") or []
        yes_price = no_price = None
        if outcomes:
            yes_price = _outcome_price(outcomes, ("yes", "Yes", "YES"))
            no_price = _outcome_price(outcomes, ("no", "No", "NO"))
        out.append(
            Market(
                id=str(get("marketId") or get("id") or ""),
                venue=venue,
                title=get("title") or "",
                yes_price=yes_price,
                no_price=no_price,
                metadata={"raw": m},
            )
        )
    return out


def _outcome_price(outcomes, labels) -> float | None:
    for o in outcomes:
        label = o.get("label") if isinstance(o, dict) else getattr(o, "label", None)
        if label in labels:
            price = o.get("price") if isinstance(o, dict) else getattr(o, "price", None)
            return float(price) if price is not None else None
    return None
