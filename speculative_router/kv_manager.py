from typing import Dict, Optional
import numpy as np

from .types import RouterConfig


class KVCacheBudgetManager:
    """
    Manages KV-Cache allocation, memory footprint, and draft length constraints.
    Prevents cache eviction and latency spikes in concurrent LLM inference runs.
    """
    def __init__(self, config: RouterConfig):
        self.config = config
        self.capacity_bytes = int(config.kv_cache_capacity_mb * 1024 * 1024)
        self.allocated_bytes = 0
        self.active_allocations: Dict[str, int] = {}  # request_id -> allocated_bytes
        self.eviction_count = 0

    @property
    def utilization_ratio(self) -> float:
        """Fraction of KV-cache memory currently allocated."""
        if self.capacity_bytes == 0:
            return 1.0
        return min(1.0, self.allocated_bytes / self.capacity_bytes)

    @property
    def free_bytes(self) -> int:
        return max(0, self.capacity_bytes - self.allocated_bytes)

    def allocate(self, request_id: str, num_tokens: int) -> bool:
        """Allocate KV cache memory for num_tokens."""
        required = num_tokens * self.config.bytes_per_kv_token
        if self.free_bytes >= required:
            self.allocated_bytes += required
            self.active_allocations[request_id] = self.active_allocations.get(request_id, 0) + required
            return True
        return False

    def release(self, request_id: str) -> None:
        """Free all KV-cache memory allocated to request_id."""
        if request_id in self.active_allocations:
            freed = self.active_allocations.pop(request_id)
            self.allocated_bytes = max(0, self.allocated_bytes - freed)

    def trim(self, request_id: str, retained_tokens: int) -> None:
        """Trim speculative allocated slots down to actually accepted tokens."""
        if request_id in self.active_allocations:
            current = self.active_allocations[request_id]
            needed = retained_tokens * self.config.bytes_per_kv_token
            if current > needed:
                freed = current - needed
                self.allocated_bytes = max(0, self.allocated_bytes - freed)
                self.active_allocations[request_id] = needed

    def compute_allowable_draft_length(self, base_k: int) -> int:
        """
        Dynamically scale draft length based on memory headroom.
        If KV utilization > 85%, throttle draft length to 1 or 2 to avoid OOM/thrashing.
        """
        util = self.utilization_ratio
        if util > 0.90:
            return self.config.min_draft_length
        elif util > 0.75:
            return max(self.config.min_draft_length, base_k // 2)
        return min(self.config.max_draft_length, base_k)
