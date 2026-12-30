import pytest
from speculative_router.types import RouterConfig, RoutingPolicy
from speculative_router.simulator import SimulatedDraftModel, SimulatedTargetModel
from speculative_router.router import SpeculativeTokenRouter


def test_router_speculative_verification_step():
    draft_model = SimulatedDraftModel(vocab_size=500, per_token_latency_ms=0.5, random_seed=42)
    target_model = SimulatedTargetModel(vocab_size=500, base_acceptance_prob=0.85, random_seed=99)
    config = RouterConfig(default_draft_length=4, max_draft_length=6)
    
    router = SpeculativeTokenRouter(draft_model, target_model, config)
    res = router.route_step("req_100", prefix_tokens=[1, 2, 3])
    
    assert res.num_accepted >= 0
    assert res.num_drafted > 0
    assert res.verification_latency_ms > 0.0
    assert res.effective_speedup > 0.0
    assert router.total_generated_tokens > 0


def test_router_adaptation_on_high_acceptance():
    draft_model = SimulatedDraftModel(vocab_size=500, random_seed=42)
    # Target model accepts virtually all draft tokens
    target_model = SimulatedTargetModel(vocab_size=500, base_acceptance_prob=1.0, random_seed=99)
    config = RouterConfig(default_draft_length=3, max_draft_length=7, policy=RoutingPolicy.ADAPTIVE_DRAFT)
    
    router = SpeculativeTokenRouter(draft_model, target_model, config)
    for i in range(10):
        router.route_step(f"req_{i}", prefix_tokens=[1, 2, 3])
    
    # Draft length should have adapted upward
    assert router.current_draft_length > 3


def test_router_fallback_when_kv_exhausted():
    draft_model = SimulatedDraftModel(vocab_size=500, random_seed=42)
    target_model = SimulatedTargetModel(vocab_size=500, random_seed=99)
    # Extremely small KV cache capacity (only 1KB)
    config = RouterConfig(kv_cache_capacity_mb=0.001, bytes_per_kv_token=256)
    
    router = SpeculativeTokenRouter(draft_model, target_model, config)
    # Fill cache
    router.kv_manager.allocate("blocking_req", num_tokens=100)
    
    res = router.route_step("req_overflow", prefix_tokens=[10, 20])
    assert "FALLBACK_AUTOREGRESSIVE_KV_EXHAUSTED" in res.route_action
