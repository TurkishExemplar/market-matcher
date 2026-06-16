"""market-matcher — relation-typed matching for binary markets."""

from .classifier import IdentityModel
from .llm_verifier import LLMVerifier
from .match import match
from .model import Market, MatchEdge, Relation

__all__ = ["Market", "MatchEdge", "Relation", "match", "IdentityModel", "LLMVerifier"]
__version__ = "0.2.0"
