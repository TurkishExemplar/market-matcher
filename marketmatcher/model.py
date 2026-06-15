"""Core data types: a venue-agnostic Market, the relation taxonomy, and a MatchEdge."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Relation(str, Enum):
    """Set-theoretic relation between two markets' YES conditions.

    Mirrors the taxonomy a good cross-venue matcher needs (and that fuzzy
    title matching can't express):

    - IDENTITY:  a.YES <=> b.YES        (same resolution condition)
    - SUBSET:    a.YES  => b.YES        (a is the stricter/narrower condition)
    - SUPERSET:  b.YES  => a.YES        (a is the looser/broader condition)
    - OVERLAP:   related, neither implies the other
    - DISJOINT:  a.YES and b.YES cannot both be true
    """

    IDENTITY = "identity"
    SUBSET = "subset"
    SUPERSET = "superset"
    OVERLAP = "overlap"
    DISJOINT = "disjoint"


@dataclass
class Market:
    """A single binary market. Field shape follows pmxt's UnifiedMarket so a pmxt
    feed maps in directly, but it is source-agnostic — build these from anything."""

    id: str
    venue: str
    title: str
    yes_price: Optional[float] = None
    no_price: Optional[float] = None
    metadata: dict = field(default_factory=dict)


@dataclass
class MatchEdge:
    """A typed, scored link between two markets."""

    a: Market
    b: Market
    relation: Relation
    confidence: float
    reason: str = ""
    features: dict = field(default_factory=dict)
