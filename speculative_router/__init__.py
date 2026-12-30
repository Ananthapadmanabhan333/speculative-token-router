"""
Speculative Token Router (STR)
Low-Latency Speculative Decoding & KV-Cache Bounded Verification for LLM Runtimes
"""

from .types import (
    RoutingPolicy,
    TokenCandidate,
    SpeculativeDraft,
    VerificationResult,
    RouterConfig,
)
from .interfaces import DraftModelProtocol, TargetModelProtocol

__version__ = "0.1.0"
__all__ = [
    "RoutingPolicy",
    "TokenCandidate",
    "SpeculativeDraft",
    "VerificationResult",
    "RouterConfig",
    "DraftModelProtocol",
    "TargetModelProtocol",
]
