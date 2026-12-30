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
from .kv_manager import KVCacheBudgetManager
from .simulator import SimulatedDraftModel, SimulatedTargetModel
from .router import SpeculativeTokenRouter

__version__ = "0.1.0"
__all__ = [
    "RoutingPolicy",
    "TokenCandidate",
    "SpeculativeDraft",
    "VerificationResult",
    "RouterConfig",
    "DraftModelProtocol",
    "TargetModelProtocol",
    "KVCacheBudgetManager",
    "SimulatedDraftModel",
    "SimulatedTargetModel",
    "SpeculativeTokenRouter",
]
