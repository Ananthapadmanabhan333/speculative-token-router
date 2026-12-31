from dataclasses import dataclass, field
from enum import Enum
from typing import List, Dict, Optional, Tuple, Any
import numpy as np


class RoutingPolicy(str, Enum):
    ADAPTIVE_DRAFT = "ADAPTIVE_DRAFT"
    FIXED_WINDOW = "FIXED_WINDOW"
    TREE_SPECULATIVE = "TREE_SPECULATIVE"
    KV_BUDGET_AWARE = "KV_BUDGET_AWARE"


@dataclass
class TokenCandidate:
    token_id: int
    logprob: float
    parent_index: int = -1
    depth: int = 0
    token_str: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "token_id": self.token_id,
            "logprob": self.logprob,
            "parent_index": self.parent_index,
            "depth": self.depth,
            "token_str": self.token_str,
        }


@dataclass
class SpeculativeDraft:
    request_id: str
    tokens: List[int]
    logprobs: List[float]
    draft_length: int
    draft_model_latency_ms: float
    tree_branches: Optional[List[List[int]]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "tokens": list(self.tokens),
            "logprobs": list(self.logprobs),
            "draft_length": self.draft_length,
            "draft_model_latency_ms": self.draft_model_latency_ms,
            "tree_branches": self.tree_branches,
        }


@dataclass
class VerificationResult:
    request_id: str
    accepted_tokens: List[int]
    num_accepted: int
    num_drafted: int
    acceptance_rate: float
    bonus_token: Optional[int]
    kv_cache_allocated_kb: float
    verification_latency_ms: float
    effective_speedup: float
    route_action: str

    @property
    def produced_tokens(self) -> List[int]:
        """All tokens emitted by this verification step (accepted drafts plus optional bonus/correction token)."""
        tokens = list(self.accepted_tokens)
        if self.bonus_token is not None:
            tokens.append(self.bonus_token)
        return tokens

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "accepted_tokens": list(self.accepted_tokens),
            "num_accepted": self.num_accepted,
            "num_drafted": self.num_drafted,
            "acceptance_rate": self.acceptance_rate,
            "bonus_token": self.bonus_token,
            "kv_cache_allocated_kb": self.kv_cache_allocated_kb,
            "verification_latency_ms": self.verification_latency_ms,
            "effective_speedup": self.effective_speedup,
            "route_action": self.route_action,
        }


@dataclass
class RouterConfig:
    max_draft_length: int = 8
    min_draft_length: int = 1
    default_draft_length: int = 4
    acceptance_threshold: float = 0.65
    kv_cache_capacity_mb: float = 512.0
    bytes_per_kv_token: int = 128            # e.g. 16 layers x 2 (k+v) x 4 bytes fp32
    latency_budget_ms: float = 35.0
    policy: RoutingPolicy = RoutingPolicy.KV_BUDGET_AWARE

    def __post_init__(self) -> None:
        if self.min_draft_length < 1:
            raise ValueError(f"min_draft_length must be >= 1, got {self.min_draft_length}")
        if self.max_draft_length < self.min_draft_length:
            raise ValueError(
                f"max_draft_length ({self.max_draft_length}) must be >= min_draft_length ({self.min_draft_length})"
            )
        if not (self.min_draft_length <= self.default_draft_length <= self.max_draft_length):
            raise ValueError(
                f"default_draft_length ({self.default_draft_length}) must be within "
                f"[{self.min_draft_length}, {self.max_draft_length}]"
            )
        if not (0.0 <= self.acceptance_threshold <= 1.0):
            raise ValueError(f"acceptance_threshold must be in [0.0, 1.0], got {self.acceptance_threshold}")
        if self.kv_cache_capacity_mb < 0.0:
            raise ValueError(f"kv_cache_capacity_mb must be >= 0.0, got {self.kv_cache_capacity_mb}")
        if self.bytes_per_kv_token <= 0:
            raise ValueError(f"bytes_per_kv_token must be > 0, got {self.bytes_per_kv_token}")
        if self.latency_budget_ms <= 0.0:
            raise ValueError(f"latency_budget_ms must be > 0.0, got {self.latency_budget_ms}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_draft_length": self.max_draft_length,
            "min_draft_length": self.min_draft_length,
            "default_draft_length": self.default_draft_length,
            "acceptance_threshold": self.acceptance_threshold,
            "kv_cache_capacity_mb": self.kv_cache_capacity_mb,
            "bytes_per_kv_token": self.bytes_per_kv_token,
            "latency_budget_ms": self.latency_budget_ms,
            "policy": self.policy.value,
        }
