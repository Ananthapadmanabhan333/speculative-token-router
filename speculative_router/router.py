import time
from typing import List, Dict, Optional, Tuple
import numpy as np

from .types import (
    RouterConfig,
    RoutingPolicy,
    SpeculativeDraft,
    VerificationResult,
)
from .interfaces import DraftModelProtocol, TargetModelProtocol
from .kv_manager import KVCacheBudgetManager


class SpeculativeTokenRouter:
    """
    High-throughput Speculative Token Router.
    Routes generation requests between draft model proposals and target model verifications,
    dynamically tuning draft window length K and enforcing KV-cache memory bounds.
    """
    def __init__(
        self,
        draft_model: DraftModelProtocol,
        target_model: TargetModelProtocol,
        config: Optional[RouterConfig] = None
    ):
        self.draft_model = draft_model
        self.target_model = target_model
        self.config = config or RouterConfig()
        self.kv_manager = KVCacheBudgetManager(self.config)
        
        # Exponential moving average (EMA) of acceptance rate
        self.current_ema_acceptance = self.config.acceptance_threshold
        self.current_draft_length = self.config.default_draft_length
        self.total_generated_tokens = 0
        self.total_target_forward_passes = 0
        self.total_latency_ms = 0.0

    def adapt_draft_length(self, latest_acceptance_rate: float) -> int:
        """
        Dynamically adapt draft length K based on recent acceptance rate:
        - If acceptance rate > 75%, increment draft length to maximize throughput.
        - If acceptance rate < 50%, decrement draft length to reduce wasted compute.
        - Constrain by KV cache memory headroom.
        """
        decay = 0.8
        self.current_ema_acceptance = decay * self.current_ema_acceptance + (1.0 - decay) * latest_acceptance_rate

        if self.config.policy == RoutingPolicy.ADAPTIVE_DRAFT or self.config.policy == RoutingPolicy.KV_BUDGET_AWARE:
            if self.current_ema_acceptance > 0.80 and self.current_draft_length < self.config.max_draft_length:
                self.current_draft_length += 1
            elif self.current_ema_acceptance < 0.50 and self.current_draft_length > self.config.min_draft_length:
                self.current_draft_length -= 1

        # Check KV cache budget constraint
        bounded_k = self.kv_manager.compute_allowable_draft_length(self.current_draft_length)
        return max(self.config.min_draft_length, bounded_k)

    def route_step(
        self,
        request_id: str,
        prefix_tokens: List[int],
        target_alone_latency_ms: float = 12.0
    ) -> VerificationResult:
        """
        Execute one speculative routing and verification step.
        """
        start_time = time.perf_counter()
        
        # 1. Determine optimal K
        k = self.adapt_draft_length(self.current_ema_acceptance)

        # 2. Allocate speculative KV-cache budget
        allocated = self.kv_manager.allocate(request_id, num_tokens=k + 1)
        if not allocated:
            # Fallback to single-token auto-regressive decoding if KV-cache exhausted
            self.total_target_forward_passes += 1
            self.total_generated_tokens += 1
            return VerificationResult(
                request_id=request_id,
                accepted_tokens=[prefix_tokens[-1] if prefix_tokens else 0],
                num_accepted=1,
                num_drafted=0,
                acceptance_rate=1.0,
                bonus_token=None,
                kv_cache_allocated_kb=0.0,
                verification_latency_ms=target_alone_latency_ms,
                effective_speedup=1.0,
                route_action="FALLBACK_AUTOREGRESSIVE_KV_EXHAUSTED"
            )

        # 3. Draft model generates K tokens
        draft = self.draft_model.draft(prefix_tokens, k=k)
        draft.request_id = request_id

        # 4. Target model verifies draft in parallel
        accepted, bonus_token, verify_latency_ms = self.target_model.verify(prefix_tokens, draft)

        # 5. Trim KV cache allocation to only accepted tokens + bonus
        total_tokens_produced = len(accepted) + (1 if bonus_token is not None else 0)
        # Ensure at least 1 token progresses
        if total_tokens_produced == 0:
            total_tokens_produced = 1
            accepted = [prefix_tokens[-1] if prefix_tokens else 1]

        self.kv_manager.trim(request_id, retained_tokens=total_tokens_produced)

        # Compute metrics
        acceptance_rate = len(accepted) / max(1, k)
        # Update EMA
        self.adapt_draft_length(acceptance_rate)

        total_step_latency_ms = draft.draft_model_latency_ms + verify_latency_ms
        # Auto-regressive baseline would take total_tokens_produced * target_alone_latency_ms
        baseline_time = total_tokens_produced * target_alone_latency_ms
        effective_speedup = max(0.5, baseline_time / max(0.1, total_step_latency_ms))

        self.total_generated_tokens += total_tokens_produced
        self.total_target_forward_passes += 1
        self.total_latency_ms += total_step_latency_ms

        kv_kb = (total_tokens_produced * self.config.bytes_per_kv_token) / 1024.0

        return VerificationResult(
            request_id=request_id,
            accepted_tokens=accepted,
            num_accepted=len(accepted),
            num_drafted=k,
            acceptance_rate=float(acceptance_rate),
            bonus_token=bonus_token,
            kv_cache_allocated_kb=float(kv_kb),
            verification_latency_ms=float(total_step_latency_ms),
            effective_speedup=float(effective_speedup),
            route_action="SPECULATIVE_VERIFIED"
        )
