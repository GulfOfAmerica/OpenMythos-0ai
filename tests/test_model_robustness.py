"""Model robustness: low-precision dtypes, chunked cached continuation, generate, state_dict, ACT."""

import io

import pytest
import torch

from open_mythos.main import MythosConfig, OpenMythos


def tiny_cfg(attn: str = "gqa", **overrides) -> MythosConfig:
    defaults = dict(
        vocab_size=64,
        dim=32,
        n_heads=4,
        n_kv_heads=2,
        max_seq_len=32,
        max_loop_iters=3,
        prelude_layers=1,
        coda_layers=1,
        attn_type=attn,
        n_experts=4,
        n_shared_experts=1,
        n_experts_per_tok=2,
        expert_dim=16,
        act_threshold=0.99,
        lora_rank=4,
        kv_lora_rank=16,
        q_lora_rank=32,
        qk_rope_head_dim=8,
        qk_nope_head_dim=8,
        v_head_dim=8,
    )
    defaults.update(overrides)
    return MythosConfig(**defaults)


def build(attn: str = "gqa", **overrides) -> OpenMythos:
    torch.manual_seed(0)
    return OpenMythos(tiny_cfg(attn, **overrides)).eval()


IDS = torch.randint(0, 64, (2, 9), generator=torch.Generator().manual_seed(1))
LOW_DTYPES = [torch.bfloat16, torch.float16]


# ---------------------------------------------------------------------------
# (a) bf16 / fp16
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("attn", ["gqa", "mla"])
@pytest.mark.parametrize("dtype", LOW_DTYPES)
@pytest.mark.parametrize("cast", ["to", "half_or_bf16"])
def test_low_precision_forward_keeps_rope_complex(attn, dtype, cast):
    model = build(attn)
    if cast == "to":
        model = model.to(dtype)
    elif dtype == torch.float16:
        model = model.half()
    else:
        model = model.bfloat16()
    assert model.freqs_cis.is_complex()
    assert model.freqs_cis_mla.is_complex()
    assert model.embed.weight.dtype == dtype
    with torch.no_grad():
        out = model(IDS)
    assert out.dtype == dtype
    assert torch.isfinite(out.float()).all()


@pytest.mark.parametrize("attn", ["gqa", "mla"])
@pytest.mark.parametrize("dtype", LOW_DTYPES)
def test_low_precision_generate(attn, dtype):
    model = build(attn).to(dtype)
    out = model.generate(IDS[:, :4], max_new_tokens=3, temperature=0)
    assert out.shape == (2, 7)
    assert int(out.min()) >= 0 and int(out.max()) < 64


@pytest.mark.parametrize("attn", ["gqa", "mla"])
def test_dtype_round_trip_back_to_float32(attn):
    model = build(attn)
    with torch.no_grad():
        ref = model(IDS)
    model = model.to(torch.bfloat16).to(torch.float32)
    assert model.freqs_cis.is_complex()
    with torch.no_grad():
        out = model(IDS)
    assert out.dtype == torch.float32
    assert torch.allclose(out, ref, atol=1e-2, rtol=1e-2)


def test_device_move_keeps_rope_complex():
    model = build().to("cpu")
    assert model.freqs_cis.is_complex() and model.freqs_cis_mla.is_complex()


# ---------------------------------------------------------------------------
# (b) chunked continuation after a cached prefix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("attn", ["gqa", "mla"])
@pytest.mark.parametrize("dtype", [torch.float32] + LOW_DTYPES)
def test_chunked_cached_continuation_matches_full_forward(attn, dtype):
    model = build(attn).to(dtype)
    tol = 1e-4 if dtype == torch.float32 else 5e-2
    with torch.no_grad():
        full = model(IDS).float()
        cache: dict = {}
        parts = [
            model(IDS[:, :2], kv_cache=cache, start_pos=0),
            model(IDS[:, 2:6], kv_cache=cache, start_pos=2),
            model(IDS[:, 6:], kv_cache=cache, start_pos=6),
        ]
    chunked = torch.cat(parts, dim=1).float()
    assert chunked.shape == full.shape
    assert torch.allclose(chunked, full, atol=tol, rtol=tol)


@pytest.mark.parametrize("attn", ["gqa", "mla"])
def test_chunked_continuation_is_causal(attn):
    model = build(attn)
    changed = IDS.clone()
    changed[:, -1] = (changed[:, -1] + 1) % 64
    with torch.no_grad():
        outs = []
        for ids in (IDS, changed):
            cache: dict = {}
            model(ids[:, :3], kv_cache=cache, start_pos=0)
            outs.append(model(ids[:, 3:], kv_cache=cache, start_pos=3))
    # Changing the last token must not change earlier continuation outputs.
    # Compare with a tight tolerance: floating-point kernels can differ in the
    # last bits between runs, while a causality leak would be far larger.
    assert torch.allclose(outs[0][:, :-1], outs[1][:, :-1], atol=1e-5, rtol=1e-5)
    # Sanity check: the changed last token does change its own output.
    assert not torch.allclose(outs[0][:, -1], outs[1][:, -1], atol=1e-5, rtol=1e-5)


def test_rectangular_causal_mask_shape():
    mask = OpenMythos._causal_mask(3, torch.device("cpu"), torch.float32, past_len=2)
    assert mask.shape == (1, 1, 3, 5)
    expected = torch.tensor(
        [[0, 0, 0, float("-inf"), float("-inf")],
         [0, 0, 0, 0, float("-inf")],
         [0, 0, 0, 0, 0]]
    )
    assert torch.equal(mask[0, 0], expected)
    square = OpenMythos._causal_mask(3, torch.device("cpu"), torch.float32)
    assert torch.equal(square, torch.triu(torch.full((1, 1, 3, 3), float("-inf")), 1))


# ---------------------------------------------------------------------------
# generate, state_dict, ACT
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("attn", ["gqa", "mla"])
def test_greedy_generate_matches_repeated_full_forward(attn):
    model = build(attn)
    prompt = IDS[:, :4]
    generated = model.generate(prompt, max_new_tokens=5, temperature=0)
    cur = prompt.clone()
    with torch.no_grad():
        for _ in range(5):
            nxt = model(cur)[:, -1].argmax(dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
    assert torch.equal(generated, cur)


@pytest.mark.parametrize("attn", ["gqa", "mla"])
def test_state_dict_round_trip(attn):
    model = build(attn)
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    buf.seek(0)
    clone = OpenMythos(tiny_cfg(attn)).eval()
    clone.load_state_dict(torch.load(buf, weights_only=True))
    assert clone.freqs_cis.is_complex()
    for key, value in model.state_dict().items():
        assert torch.equal(value, clone.state_dict()[key]), key
    with torch.no_grad():
        assert torch.equal(model(IDS), clone(IDS))


@pytest.mark.parametrize("threshold", [0.0, 0.5, 0.99, 1.0, 2.0])
@pytest.mark.parametrize("attn", ["gqa", "mla"])
def test_act_thresholds_stay_finite(attn, threshold):
    model = build(attn, act_threshold=threshold)
    with torch.no_grad():
        out = model(IDS)
        cached = model(IDS, kv_cache={})
    assert torch.isfinite(out).all()
    assert torch.isfinite(cached).all()
    gen = model.generate(IDS[:, :4], max_new_tokens=2, temperature=0)
    assert gen.shape == (2, 6)
