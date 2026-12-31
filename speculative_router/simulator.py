import time
import numpy as np
from typing import List, Tuple, Optional

from .types import SpeculativeDraft
from .interfaces import DraftModelProtocol, TargetModelProtocol


class SimulatedDraftModel(DraftModelProtocol):
    """
    Simulated low-latency draft model (e.g. 1B parameter model or specialized n-gram proposer).
    Proposes K draft tokens with per-token draft latency.
    """
    def __init__(
        self,
        vocab_size: int = 1000,
        alignment_quality: float = 0.75,   # Probability distribution similarity to target
        per_token_latency_ms: float = 1.2,
        random_seed: int = 42
    ):
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}")
        if not (0.0 <= alignment_quality <= 1.0):
            raise ValueError(f"alignment_quality must be in [0.0, 1.0], got {alignment_quality}")
        if per_token_latency_ms < 0.0:
            raise ValueError(f"per_token_latency_ms must be non-negative, got {per_token_latency_ms}")
        self.vocab_size = vocab_size
        self.alignment_quality = alignment_quality
        self.per_token_latency_ms = per_token_latency_ms
        self.rng = np.random.RandomState(random_seed)

    def draft(self, prefix_tokens: List[int], k: int) -> SpeculativeDraft:
        if k < 1:
            raise ValueError(f"Draft length k must be >= 1, got {k}")
        start_time = time.perf_counter()
        
        # Propose K candidate tokens
        draft_tokens = []
        logprobs = []
        for _ in range(k):
            # Model token generation
            token_id = int(self.rng.choice(self.vocab_size))
            logprob = float(-self.rng.exponential(1.5))
            draft_tokens.append(token_id)
            logprobs.append(logprob)

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0 + (k * self.per_token_latency_ms)
        return SpeculativeDraft(
            request_id="req_draft",
            tokens=draft_tokens,
            logprobs=logprobs,
            draft_length=k,
            draft_model_latency_ms=elapsed_ms
        )


class SimulatedTargetModel(TargetModelProtocol):
    """
    Simulated large target model (e.g. 70B parameter model).
    Verifies draft tokens in a single parallel forward pass.
    Rejection sampling accepts token if u < P_target(x) / P_draft(x).
    """
    def __init__(
        self,
        vocab_size: int = 1000,
        base_verification_latency_ms: float = 12.0,
        per_token_verification_ms: float = 0.4,
        base_acceptance_prob: float = 0.78,
        random_seed: int = 101
    ):
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}")
        if base_verification_latency_ms < 0.0:
            raise ValueError(f"base_verification_latency_ms must be non-negative, got {base_verification_latency_ms}")
        if per_token_verification_ms < 0.0:
            raise ValueError(f"per_token_verification_ms must be non-negative, got {per_token_verification_ms}")
        if not (0.0 <= base_acceptance_prob <= 1.0):
            raise ValueError(f"base_acceptance_prob must be in [0.0, 1.0], got {base_acceptance_prob}")
        self.vocab_size = vocab_size
        self.base_latency_ms = base_verification_latency_ms
        self.per_token_ms = per_token_verification_ms
        self.base_acceptance_prob = base_acceptance_prob
        self.rng = np.random.RandomState(random_seed)

    def verify(
        self,
        prefix_tokens: List[int],
        draft: SpeculativeDraft
    ) -> Tuple[List[int], Optional[int], float]:
        start_time = time.perf_counter()
        accepted = []
        
        # Parallel target verification
        for idx, token in enumerate(draft.tokens):
            # Acceptance probability degrades slightly as depth increases,
            # while respecting strict 0.0 / 1.0 edge probabilities cleanly.
            if self.base_acceptance_prob == 0.0:
                depth_factor = 0.0
            else:
                depth_factor = max(min(0.4, self.base_acceptance_prob), self.base_acceptance_prob - (idx * 0.05))
            if self.rng.uniform(0, 1) < depth_factor:
                accepted.append(token)
            else:
                # Stop at first rejection in strict auto-regressive prefix verification
                break

        # If all K accepted, sample bonus token from target model
        bonus_token = None
        if len(accepted) == draft.draft_length:
            bonus_token = int(self.rng.choice(self.vocab_size))

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0 + self.base_latency_ms + (len(draft.tokens) * self.per_token_ms)
        return accepted, bonus_token, elapsed_ms
