import json
import sys
from pathlib import Path

import pytest

# Ensure repository root is importable for benchmark module tests
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.run_benchmark import run_benchmark_suite
from speculative_router import (
    KVCacheBudgetManager,
    RouterConfig,
    RoutingPolicy,
    SimulatedDraftModel,
    SimulatedTargetModel,
    SpeculativeDraft,
    SpeculativeTokenRouter,
    TokenCandidate,
    VerificationResult,
)


class TestSerializationAndConfigValidation:
    def test_dataclass_to_dict_serialization(self):
        cand = TokenCandidate(token_id=42, logprob=-0.5, parent_index=0, depth=1, token_str="hello")
        draft = SpeculativeDraft(
            request_id="req_1",
            tokens=[42, 43],
            logprobs=[-0.5, -0.7],
            draft_length=2,
            draft_model_latency_ms=2.4,
            tree_branches=[[42, 43]],
        )
        res = VerificationResult(
            request_id="req_1",
            accepted_tokens=[42],
            num_accepted=1,
            num_drafted=2,
            acceptance_rate=0.5,
            bonus_token=99,
            kv_cache_allocated_kb=0.25,
            verification_latency_ms=14.0,
            effective_speedup=1.71,
            route_action="SPECULATIVE_VERIFIED",
        )
        cfg = RouterConfig()

        assert res.produced_tokens == [42, 99]
        for obj in (cand, draft, res, cfg):
            payload = obj.to_dict()
            assert isinstance(payload, dict)
            assert json.dumps(payload)

    def test_router_config_validation_rejects_invalid_values(self):
        with pytest.raises(ValueError, match="min_draft_length"):
            RouterConfig(min_draft_length=0)
        with pytest.raises(ValueError, match="max_draft_length"):
            RouterConfig(min_draft_length=4, max_draft_length=2, default_draft_length=4)
        with pytest.raises(ValueError, match="default_draft_length"):
            RouterConfig(min_draft_length=2, max_draft_length=6, default_draft_length=8)
        with pytest.raises(ValueError, match="acceptance_threshold"):
            RouterConfig(acceptance_threshold=1.5)
        with pytest.raises(ValueError, match="kv_cache_capacity_mb"):
            RouterConfig(kv_cache_capacity_mb=-1.0)
        with pytest.raises(ValueError, match="bytes_per_kv_token"):
            RouterConfig(bytes_per_kv_token=0)
        with pytest.raises(ValueError, match="latency_budget_ms"):
            RouterConfig(latency_budget_ms=0.0)


class TestKVCacheManagerEdgeCases:
    def test_negative_token_counts_raise_value_error(self):
        mgr = KVCacheBudgetManager(RouterConfig(kv_cache_capacity_mb=1.0, bytes_per_kv_token=128))
        with pytest.raises(ValueError, match="non-negative"):
            mgr.allocate("req_1", num_tokens=-5)
        with pytest.raises(ValueError, match="non-negative"):
            mgr.trim("req_1", retained_tokens=-1)

    def test_trim_to_zero_removes_request_entry(self):
        mgr = KVCacheBudgetManager(RouterConfig(kv_cache_capacity_mb=1.0, bytes_per_kv_token=128))
        assert mgr.allocate("req_1", num_tokens=8) is True
        assert mgr.get_allocated_tokens("req_1") == 8
        mgr.trim("req_1", retained_tokens=0)
        assert mgr.get_allocated_tokens("req_1") == 0
        assert "req_1" not in mgr.active_allocations
        assert mgr.allocated_bytes == 0

    def test_evict_oldest_and_stats(self):
        mgr = KVCacheBudgetManager(RouterConfig(kv_cache_capacity_mb=1.0, bytes_per_kv_token=128))
        assert mgr.evict_oldest() is None
        mgr.allocate("req_a", num_tokens=10)
        mgr.allocate("req_b", num_tokens=20)
        evicted = mgr.evict_oldest()
        assert evicted == "req_a"
        assert mgr.eviction_count == 1
        assert mgr.get_allocated_tokens("req_a") == 0
        assert mgr.get_allocated_tokens("req_b") == 20
        stats = mgr.get_stats()
        assert stats["active_requests"] == 1.0
        assert stats["eviction_count"] == 1.0
        assert stats["allocated_bytes"] == 20 * 128

    def test_zero_capacity_and_high_utilization_throttling(self):
        zero_mgr = KVCacheBudgetManager(RouterConfig(kv_cache_capacity_mb=0.0, bytes_per_kv_token=128))
        assert zero_mgr.utilization_ratio == 1.0
        assert zero_mgr.compute_allowable_draft_length(6) == 1

        cfg = RouterConfig(kv_cache_capacity_mb=0.1, bytes_per_kv_token=1024, max_draft_length=8, min_draft_length=1)
        mgr = KVCacheBudgetManager(cfg)
        mgr.allocate("heavy", num_tokens=95)
        assert mgr.utilization_ratio > 0.90
        assert mgr.compute_allowable_draft_length(6) == 1


class TestSimulatorValidation:
    def test_draft_model_validation(self):
        with pytest.raises(ValueError, match="vocab_size"):
            SimulatedDraftModel(vocab_size=0)
        with pytest.raises(ValueError, match="alignment_quality"):
            SimulatedDraftModel(alignment_quality=1.2)
        with pytest.raises(ValueError, match="per_token_latency_ms"):
            SimulatedDraftModel(per_token_latency_ms=-0.5)
        model = SimulatedDraftModel()
        with pytest.raises(ValueError, match="Draft length k"):
            model.draft([1, 2], k=0)

    def test_target_model_validation_and_zero_acceptance(self):
        with pytest.raises(ValueError, match="vocab_size"):
            SimulatedTargetModel(vocab_size=-10)
        with pytest.raises(ValueError, match="base_verification_latency_ms"):
            SimulatedTargetModel(base_verification_latency_ms=-1.0)
        with pytest.raises(ValueError, match="per_token_verification_ms"):
            SimulatedTargetModel(per_token_verification_ms=-1.0)
        with pytest.raises(ValueError, match="base_acceptance_prob"):
            SimulatedTargetModel(base_acceptance_prob=1.1)

        draft = SimulatedDraftModel(random_seed=7).draft([1, 2], k=4)
        target = SimulatedTargetModel(base_acceptance_prob=0.0, random_seed=7)
        accepted, bonus, latency = target.verify([1, 2], draft)
        assert accepted == []
        assert bonus is None
        assert latency > 0.0


class TestRouterBugFixesAndFeatures:
    def test_full_rejection_reports_zero_acceptance_rate_and_emits_correction_token(self):
        draft_model = SimulatedDraftModel(vocab_size=100, random_seed=42)
        target_model = SimulatedTargetModel(vocab_size=100, base_acceptance_prob=0.0, random_seed=42)
        cfg = RouterConfig(default_draft_length=4, min_draft_length=1, max_draft_length=8)
        router = SpeculativeTokenRouter(draft_model, target_model, cfg)

        res = router.route_step("req_reject", prefix_tokens=[7, 8, 9])
        assert res.num_accepted == 0
        assert res.accepted_tokens == []
        assert res.acceptance_rate == 0.0
        assert res.bonus_token is not None
        assert len(res.produced_tokens) == 1
        assert router.total_generated_tokens == 1
        assert router.total_accepted_tokens == 0
        assert router.total_drafted_tokens == 4

    def test_multi_step_kv_accounting_accumulates_committed_tokens(self):
        draft_model = SimulatedDraftModel(vocab_size=100, random_seed=42)
        target_model = SimulatedTargetModel(vocab_size=100, base_acceptance_prob=0.85, random_seed=99)
        cfg = RouterConfig(default_draft_length=3, min_draft_length=1, max_draft_length=6)
        router = SpeculativeTokenRouter(draft_model, target_model, cfg)

        prefix = [1, 2, 3]
        expected_tokens = 0
        for _ in range(4):
            res = router.route_step("req_multi", prefix_tokens=prefix)
            emitted = res.produced_tokens
            prefix.extend(emitted)
            expected_tokens += len(emitted)
            assert router.kv_manager.get_allocated_tokens("req_multi") == expected_tokens

        router.kv_manager.release("req_multi")
        assert router.kv_manager.allocated_bytes == 0

    def test_fallback_updates_latency_and_fallback_count(self):
        draft_model = SimulatedDraftModel(vocab_size=100, random_seed=1)
        target_model = SimulatedTargetModel(vocab_size=100, random_seed=2)
        cfg = RouterConfig(kv_cache_capacity_mb=0.0, bytes_per_kv_token=256)
        router = SpeculativeTokenRouter(draft_model, target_model, cfg)

        res = router.route_step("req_oom", prefix_tokens=[5], target_alone_latency_ms=15.0)
        assert res.route_action == "FALLBACK_AUTOREGRESSIVE_KV_EXHAUSTED"
        assert router.fallback_count == 1
        assert router.total_latency_ms == pytest.approx(15.0)
        assert router.total_generated_tokens == 1

    def test_latency_budget_triggers_draft_length_backoff(self):
        draft_model = SimulatedDraftModel(vocab_size=100, per_token_latency_ms=5.0, random_seed=1)
        target_model = SimulatedTargetModel(
            vocab_size=100,
            base_verification_latency_ms=20.0,
            base_acceptance_prob=1.0,
            random_seed=2,
        )
        cfg = RouterConfig(
            default_draft_length=4,
            min_draft_length=1,
            max_draft_length=6,
            latency_budget_ms=25.0,
            policy=RoutingPolicy.ADAPTIVE_DRAFT,
        )
        router = SpeculativeTokenRouter(draft_model, target_model, cfg)
        router.route_step("req_lat", prefix_tokens=[1, 2])
        # Step latency (~40ms) exceeded 25ms budget -> draft length backed off below 4
        assert router.current_draft_length < 4

    def test_route_sequence_metrics_and_reset(self):
        draft_model = SimulatedDraftModel(vocab_size=100, random_seed=42)
        target_model = SimulatedTargetModel(vocab_size=100, base_acceptance_prob=0.8, random_seed=101)
        router = SpeculativeTokenRouter(draft_model, target_model, RouterConfig())

        generated, steps = router.route_sequence("req_seq", prefix_tokens=[10, 20], max_new_tokens=20)
        assert len(generated) == 20
        assert len(steps) >= 1
        assert router.kv_manager.get_allocated_tokens("req_seq") == 0

        metrics = router.get_metrics()
        assert metrics["total_generated_tokens"] >= 20.0
        assert metrics["tokens_per_sec"] > 0.0
        assert 0.0 <= metrics["overall_acceptance_rate"] <= 1.0

        router.reset()
        assert router.total_generated_tokens == 0
        assert router.total_latency_ms == 0.0
        assert router.kv_manager.allocated_bytes == 0

    def test_route_step_and_sequence_input_validation(self):
        router = SpeculativeTokenRouter(SimulatedDraftModel(), SimulatedTargetModel())
        with pytest.raises(ValueError, match="request_id"):
            router.route_step("", prefix_tokens=[1])
        with pytest.raises(ValueError, match="target_alone_latency_ms"):
            router.route_step("req_1", prefix_tokens=[1], target_alone_latency_ms=0.0)
        with pytest.raises(ValueError, match="max_new_tokens"):
            router.route_sequence("req_1", prefix_tokens=[1], max_new_tokens=-1)


class TestBenchmarkHarness:
    def test_benchmark_suite_smoke_and_honest_k1_acceptance(self, tmp_path):
        results = run_benchmark_suite(
            num_requests=10,
            target_tokens_per_req=16,
            agreement_prob=0.78,
            output_dir=str(tmp_path),
        )
        assert len(results) == 7
        assert (tmp_path / "results.json").exists()
        assert (tmp_path / "BENCHMARK_REPORT.md").exists()

        k1_row = next(r for r in results if r["mode"] == "fixed_speculative" and r["configured_k"] == 1)
        # Under 78% agreement, K=1 acceptance rate must reflect genuine rejections (< 1.0)
        assert 0.4 <= k1_row["acceptance_rate"] < 1.0
