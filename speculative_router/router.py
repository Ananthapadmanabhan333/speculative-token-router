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
        self.total_drafted_tokens = 0
        self.total_accepted_tokens = 0
        self.total_target_forward_passes = 0
        self.total_latency_ms = 0.0
        self.fallback_count = 0

    def reset(self) -> None:
        """Reset router telemetry, adaptive state, and KV-cache allocations."""
        self.kv_manager = KVCacheBudgetManager(self.config)
        self.current_ema_acceptance = self.config.acceptance_threshold
        self.current_draft_length = self.config.default_draft_length
        self.total_generated_tokens = 0
        self.total_drafted_tokens = 0
        self.total_accepted_tokens = 0
        self.total_target_forward_passes = 0
        self.total_latency_ms = 0.0
        self.fallback_count = 0

    def select_draft_length(self) -> int:
        """Select the bounded draft length K for the current step without mutating EMA state."""
        if self.config.policy == RoutingPolicy.FIXED_WINDOW:
            base_k = self.config.default_draft_length
        else:
            base_k = self.current_draft_length

        bounded_k = self.kv_manager.compute_allowable_draft_length(base_k)
        return max(self.config.min_draft_length, min(self.config.max_draft_length, bounded_k))

    def adapt_draft_length(self, latest_acceptance_rate: float) -> int:
        """
        Dynamically adapt draft length K based on recent acceptance rate:
        - If acceptance rate > 80%, increment draft length to maximize throughput.
        - If acceptance rate < 50%, decrement draft length to reduce wasted compute.
        - Constrain by KV cache memory headroom.
        """
        clamped_rate = max(0.0, min(1.0, float(latest_acceptance_rate)))
        decay = 0.8
        self.current_ema_acceptance = decay * self.current_ema_acceptance + (1.0 - decay) * clamped_rate

        if self.config.policy in (
            RoutingPolicy.ADAPTIVE_DRAFT,
            RoutingPolicy.KV_BUDGET_AWARE,
            RoutingPolicy.TREE_SPECULATIVE,
        ):
            if self.current_ema_acceptance > 0.80 and self.current_draft_length < self.config.max_draft_length:
                self.current_draft_length += 1
            elif self.current_ema_acceptance < 0.50 and self.current_draft_length > self.config.min_draft_length:
                self.current_draft_length -= 1

        # Check KV cache budget constraint
        return self.select_draft_length()

    def route_step(
        self,
        request_id: str,
        prefix_tokens: List[int],
        target_alone_latency_ms: float = 12.0
    ) -> VerificationResult:
        """
        Execute one speculative routing and verification step.
        """
        if not request_id:
            raise ValueError("request_id must be a non-empty string")
        if target_alone_latency_ms <= 0.0:
            raise ValueError(f"target_alone_latency_ms must be > 0.0, got {target_alone_latency_ms}")

        # 1. Determine optimal K for this step (without double-adapting EMA)
        k = self.select_draft_length()

        # 2. Track prior committed tokens for this request before allocating speculative slots
        prior_tokens = self.kv_manager.get_allocated_tokens(request_id)
        allocated = self.kv_manager.allocate(request_id, num_tokens=k + 1)
        if not allocated:
            # Fallback to single-token auto-regressive decoding if KV-cache exhausted
            self.total_target_forward_passes += 1
            self.total_generated_tokens += 1
            self.total_latency_ms += target_alone_latency_ms
            self.fallback_count += 1
            return VerificationResult(
                request_id=request_id,
                accepted_tokens=[prefix_tokens[-1] if prefix_tokens else 0],
                num_accepted=1,
                num_drafted=0,
                acceptance_rate=1.0,
                bonus_token=None,
                kv_cache_allocated_kb=0.0,
                verification_latency_ms=float(target_alone_latency_ms),
                effective_speedup=1.0,
                route_action="FALLBACK_AUTOREGRESSIVE_KV_EXHAUSTED"
            )

        # 3. Draft model generates K tokens
        draft = self.draft_model.draft(prefix_tokens, k=k)
        draft.request_id = request_id

        # 4. Target model verifies draft in parallel
        accepted, bonus_token, verify_latency_ms = self.target_model.verify(prefix_tokens, draft)

        # Compute genuine draft acceptance metrics BEFORE adding any fallback/correction token
        num_accepted = len(accepted)
        acceptance_rate = num_accepted / max(1, k)

        # Ensure at least 1 token progresses (target model emits a correction token on full rejection)
        if num_accepted == 0 and bonus_token is None:
            bonus_token = prefix_tokens[-1] if prefix_tokens else 1

        total_tokens_produced = num_accepted + (1 if bonus_token is not None else 0)

        # 5. Trim speculative KV cache slots while preserving previously committed tokens for request_id
        self.kv_manager.trim(request_id, retained_tokens=prior_tokens + total_tokens_produced)

        # Update EMA and adapt K once per step
        self.adapt_draft_length(acceptance_rate)

        total_step_latency_ms = draft.draft_model_latency_ms + verify_latency_ms

        # Back off draft length if step exceeded latency budget under adaptive policies
        if (
            total_step_latency_ms > self.config.latency_budget_ms
            and self.config.policy in (RoutingPolicy.ADAPTIVE_DRAFT, RoutingPolicy.KV_BUDGET_AWARE, RoutingPolicy.TREE_SPECULATIVE)
            and self.current_draft_length > self.config.min_draft_length
        ):
            self.current_draft_length -= 1

        # Auto-regressive baseline would take total_tokens_produced * target_alone_latency_ms
        baseline_time = total_tokens_produced * target_alone_latency_ms
        effective_speedup = baseline_time / max(1e-6, total_step_latency_ms)

        self.total_generated_tokens += total_tokens_produced
        self.total_drafted_tokens += k
        self.total_accepted_tokens += num_accepted
        self.total_target_forward_passes += 1
        self.total_latency_ms += total_step_latency_ms

        kv_kb = (total_tokens_produced * self.config.bytes_per_kv_token) / 1024.0

        return VerificationResult(
            request_id=request_id,
            accepted_tokens=accepted,
            num_accepted=num_accepted,
            num_drafted=k,
            acceptance_rate=float(acceptance_rate),
            bonus_token=bonus_token,
            kv_cache_allocated_kb=float(kv_kb),
            verification_latency_ms=float(total_step_latency_ms),
            effective_speedup=float(effective_speedup),
            route_action="SPECULATIVE_VERIFIED"
        )

    def route_sequence(
        self,
        request_id: str,
        prefix_tokens: List[int],
        max_new_tokens: int,
        target_alone_latency_ms: float = 12.0,
        release_kv_on_complete: bool = True,
    ) -> Tuple[List[int], List[VerificationResult]]:
        """
        Generate up to max_new_tokens for a single request across multiple speculative steps.
        Returns (generated_tokens, step_results).
        """
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
        working_prefix = list(prefix_tokens)
        generated: List[int] = []
        steps: List[VerificationResult] = []

        try:
            while len(generated) < max_new_tokens:
                res = self.route_step(
                    request_id=request_id,
                    prefix_tokens=working_prefix,
                    target_alone_latency_ms=target_alone_latency_ms,
                )
                steps.append(res)
                emitted = res.produced_tokens
                remaining = max_new_tokens - len(generated)
                chosen = emitted[:remaining]
                generated.extend(chosen)
                working_prefix.extend(chosen)
        finally:
            if release_kv_on_complete:
                self.kv_manager.release(request_id)

        return generated, steps

    def get_metrics(self) -> Dict[str, float]:
        """Return aggregate throughput, acceptance, and KV-cache telemetry."""
        avg_acceptance = (
            self.total_accepted_tokens / self.total_drafted_tokens
            if self.total_drafted_tokens > 0
            else 0.0
        )
        tokens_per_step = (
            self.total_generated_tokens / self.total_target_forward_passes
            if self.total_target_forward_passes > 0
            else 0.0
        )
        tokens_per_sec = (
            self.total_generated_tokens / (self.total_latency_ms / 1000.0)
            if self.total_latency_ms > 0.0
            else 0.0
        )
        return {
            "total_generated_tokens": float(self.total_generated_tokens),
            "total_drafted_tokens": float(self.total_drafted_tokens),
            "total_accepted_tokens": float(self.total_accepted_tokens),
            "total_target_forward_passes": float(self.total_target_forward_passes),
            "total_latency_ms": float(self.total_latency_ms),
            "fallback_count": float(self.fallback_count),
            "current_draft_length": float(self.current_draft_length),
            "current_ema_acceptance": float(self.current_ema_acceptance),
            "overall_acceptance_rate": float(avg_acceptance),
            "tokens_per_step": float(tokens_per_step),
            "tokens_per_sec": float(tokens_per_sec),
            "kv_utilization_ratio": float(self.kv_manager.utilization_ratio),
        }
