import pytest
from speculative_router.types import RouterConfig
from speculative_router.kv_manager import KVCacheBudgetManager


def test_kv_cache_allocation_and_release():
    config = RouterConfig(kv_cache_capacity_mb=1.0, bytes_per_kv_token=128)
    mgr = KVCacheBudgetManager(config)
    
    assert mgr.utilization_ratio == 0.0
    assert mgr.allocate("req_1", num_tokens=100) is True
    assert mgr.allocated_bytes == 100 * 128
    assert mgr.utilization_ratio > 0.0

    mgr.release("req_1")
    assert mgr.allocated_bytes == 0
    assert mgr.utilization_ratio == 0.0


def test_kv_cache_trimming():
    config = RouterConfig(kv_cache_capacity_mb=1.0, bytes_per_kv_token=128)
    mgr = KVCacheBudgetManager(config)
    mgr.allocate("req_1", num_tokens=10)
    assert mgr.allocated_bytes == 10 * 128
    
    # Trim from 10 to 4 accepted tokens
    mgr.trim("req_1", retained_tokens=4)
    assert mgr.allocated_bytes == 4 * 128


def test_kv_cache_throttling_draft_length():
    config = RouterConfig(kv_cache_capacity_mb=0.1, bytes_per_kv_token=1024, max_draft_length=8, min_draft_length=1)
    mgr = KVCacheBudgetManager(config)
    
    # Normal headroom: returns base K
    assert mgr.compute_allowable_draft_length(6) == 6

    # Fill cache up to > 80%
    mgr.allocate("req_fill", num_tokens=85)
    assert mgr.utilization_ratio >= 0.80
    assert mgr.compute_allowable_draft_length(6) <= 3
