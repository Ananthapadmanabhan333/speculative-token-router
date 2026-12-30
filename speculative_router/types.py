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


@dataclass
class SpeculativeDraft:
    request_id: str
    tokens: List[int]
    logprobs: List[float]
    draft_length: int
    draft_model_latency_ms: float
    tree_branches: Optional[List[List[int]]] = None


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
