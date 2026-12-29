"""Tests for the Mixture-of-Depths Attention + DeepSeek MoE model (open_mythos.moda)."""

import pytest
import torch

from open_mythos.moda import (
    DeepSeekGate,
    DeepSeekMoE,
    MoDAConfig,
    MoDAModel,
    RMSNorm,
    RotaryEmbedding,
    apply_rotary_emb,
)


def tiny_cfg(**overrides) -> MoDAConfig:
    defaults = dict(
        vocab_size=128,
        d_model=32,
        n_layers=3,
        n_heads_q=4,
        n_heads_kv=2,
        head_dim=8,
        max_seq_len=32,
        n_shared_experts=1,
        n_routed_experts=4,
        n_activated_experts=2,
        expert_hidden_dim=16,
        moe_balance_alpha=0.01,
    )
    defaults.update(overrides)
    return MoDAConfig(**defaults)


@pytest.fixture
def batch():
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(0, 128, (2, 12), generator=g)
    return ids


def test_forward_without_labels_returns_logits_and_no_loss(batch):
    model = MoDAModel(tiny_cfg()).eval()
    logits, loss = model(batch)
    assert logits.shape == (2, 12, 128)
    assert loss is None
    assert torch.isfinite(logits).all()


def test_forward_with_labels_returns_scalar_loss(batch):
    model = MoDAModel(tiny_cfg()).train()
    logits, loss = model(batch, batch)
    assert logits.shape == (2, 12, 128)
    assert loss is not None and loss.ndim == 0
    assert torch.isfinite(loss)


def test_backward_reaches_gate_and_depth_writes(batch):
    torch.manual_seed(0)
    cfg = tiny_cfg()
    model = MoDAModel(cfg).train()
    _, loss = model(batch, batch)
    loss.backward()
    assert model.blocks[0].moe.gate.weight.grad is not None
    assert model.blocks[0].k_write.weight.grad is not None
    missing = [
        name
        for name, p in model.named_parameters()
        if p.grad is None and not name.startswith(f"blocks.{cfg.n_layers - 1}.")
    ]
    assert missing == []


def test_ignore_index_labels(batch):
    model = MoDAModel(tiny_cfg()).eval()
    labels = batch.clone()
    labels[:, :3] = -100
    _, loss = model(batch, labels)
    assert torch.isfinite(loss)


def test_sigmoid_scoring_and_grouped_routing(batch):
    cfg = tiny_cfg(moe_score_func="sigmoid", n_routed_experts=8, moe_n_groups=4, moe_topk_groups=2)
    model = MoDAModel(cfg).eval()
    logits, _ = model(batch)
    assert logits.shape == (2, 12, 128)
    assert torch.isfinite(logits).all()


def test_balance_loss_disabled(batch):
    model = MoDAModel(tiny_cfg(moe_balance_alpha=0.0)).train()
    _, loss = model(batch, batch)
    assert torch.isfinite(loss)


def test_eval_mode_is_deterministic(batch):
    model = MoDAModel(tiny_cfg()).eval()
    a, _ = model(batch)
    b, _ = model(batch)
    assert torch.equal(a, b)


def test_sequence_longer_than_max_seq_len_raises():
    model = MoDAModel(tiny_cfg()).eval()
    with pytest.raises(ValueError, match="max_seq_len"):
        model(torch.randint(0, 128, (1, 33)))


def test_single_token_sequence():
    model = MoDAModel(tiny_cfg()).eval()
    logits, _ = model(torch.randint(0, 128, (1, 1)))
    assert logits.shape == (1, 1, 128)


def test_causal_no_future_leakage(batch):
    model = MoDAModel(tiny_cfg()).eval()
    base, _ = model(batch)
    changed = batch.clone()
    changed[:, -1] = (changed[:, -1] + 1) % 128
    other, _ = model(changed)
    assert torch.allclose(base[:, :-1], other[:, :-1], atol=1e-5)


def test_weight_tying():
    model = MoDAModel(tiny_cfg())
    assert model.lm_head.weight is model.embed.weight


def test_num_parameters_trainable_only():
    model = MoDAModel(tiny_cfg())
    total = model.num_parameters()
    assert total == sum(p.numel() for p in model.parameters())
    for p in model.parameters():
        p.requires_grad_(False)
    assert model.num_parameters(trainable_only=True) == 0
    assert "params=" in repr(model)


def test_rmsnorm_unit_rms():
    norm = RMSNorm(16)
    x = torch.randn(3, 5, 16) * 7
    y = norm(x)
    rms = y.pow(2).mean(-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-2)


def test_rotary_embedding_shapes_and_cache_growth():
    rope = RotaryEmbedding(8, 4)
    cos, sin = rope(4)
    assert cos.shape == (1, 1, 4, 8) and sin.shape == (1, 1, 4, 8)
    cos2, _ = rope(10)
    assert cos2.shape == (1, 1, 10, 8)


def test_apply_rotary_preserves_norm():
    rope = RotaryEmbedding(8, 16)
    cos, sin = rope(6)
    x = torch.randn(2, 4, 6, 8)
    y = apply_rotary_emb(x, cos, sin)
    assert y.shape == x.shape
    assert torch.allclose(y.norm(dim=-1), x.norm(dim=-1), atol=1e-4)


def test_gate_selects_top_k_unique_experts():
    gate = DeepSeekGate(d_model=16, n_routed_experts=6, n_activated=2)
    weights, indices, scores = gate(torch.randn(10, 16))
    assert weights.shape == (10, 2)
    assert indices.shape == (10, 2)
    assert scores.shape == (10, 6)
    assert all(len(set(row.tolist())) == 2 for row in indices)
    assert torch.allclose(scores.sum(-1), torch.ones(10), atol=1e-5)


def test_gate_with_bias_and_route_scale():
    gate = DeepSeekGate(
        d_model=16, n_routed_experts=6, n_activated=3, score_func="sigmoid", use_bias=True, route_scale=2.0
    )
    weights, indices, _ = gate(torch.randn(5, 16))
    assert weights.shape == (5, 3)
    assert torch.isfinite(weights).all()


def test_moe_output_shape_and_eval_has_no_balance_loss():
    moe = DeepSeekMoE(tiny_cfg()).eval()
    out, bal = moe(torch.randn(2, 7, 32))
    assert out.shape == (2, 7, 32)
    assert bal is None
