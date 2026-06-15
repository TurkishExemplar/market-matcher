"""market-matcher — open-source, relation-typed event matching for prediction markets."""

from .classifier import IdentityModel
from .match import match
from .model import Market, MatchEdge, Relation

__all__ = ["Market", "MatchEdge", "Relation", "match", "IdentityModel"]
__version__ = "0.1.0"
