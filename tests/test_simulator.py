import pytest
from speculative_router.simulator import SimulatedDraftModel, SimulatedTargetModel


def test_draft_model_generation():
    model = SimulatedDraftModel(vocab_size=500, per_token_latency_ms=0.5, random_seed=42)
    draft = model.draft(prefix_tokens=[1, 2, 3], k=5)
    
    assert draft.draft_length == 5
    assert len(draft.tokens) == 5
    assert len(draft.logprobs) == 5
    assert draft.draft_model_latency_ms > 0.0


def test_target_model_verification():
    draft_model = SimulatedDraftModel(vocab_size=500, random_seed=42)
    target_model = SimulatedTargetModel(vocab_size=500, base_acceptance_prob=0.9, random_seed=101)
    
    draft = draft_model.draft([10, 20], k=4)
    accepted, bonus, latency = target_model.verify([10, 20], draft)
    
    assert isinstance(accepted, list)
    assert len(accepted) <= 4
    assert latency > 0.0
