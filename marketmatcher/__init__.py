"""market-matcher — relation-typed matching for binary markets."""

from .classifier import IdentityModel
from .cluster import Cluster, cluster
from .labeling import label_from_resolution
from .llm_verifier import LLMVerifier
from .match import match
from .model import Market, MatchEdge, Relation

__all__ = [
    "Market",
    "MatchEdge",
    "Relation",
    "match",
    "cluster",
    "Cluster",
    "IdentityModel",
    "LLMVerifier",
    "label_from_resolution",
]
__version__ = "0.3.0"
