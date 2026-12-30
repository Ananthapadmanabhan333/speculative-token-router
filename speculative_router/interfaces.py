from typing import Protocol, List, Tuple, Optional, runtime_checkable
import numpy as np

from .types import SpeculativeDraft, VerificationResult, RouterConfig


@runtime_checkable
class DraftModelProtocol(Protocol):
    """Protocol for small/fast draft model proposer."""
    def draft(self, prefix_tokens: List[int], k: int) -> SpeculativeDraft:
        ...


@runtime_checkable
class TargetModelProtocol(Protocol):
    """Protocol for target verification model."""
    def verify(
        self,
        prefix_tokens: List[int],
        draft: SpeculativeDraft
    ) -> Tuple[List[int], Optional[int], float]:
        """Returns (accepted_tokens, bonus_token, verification_latency_ms)."""
        ...
