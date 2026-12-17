"""The #1995 temporal-bias probe's pure parts, on small CPU tensors: the penalty, the
fps refusal, the layout and its re-based clocks, and the biased merge against a naive
softmax of the biased logits."""

import pytest
import torch

from bench.h3_reference_token_drop_probe import PreflightFailed
from bench.h3_temporal_bias_probe import (
    biased_attention,
    check_fps,
    clocks_agree,
    find_layout,
    mini_layout,
    naive_reference,
    penalty,
)
from dw.pipeline_processors.h3_keystone_attention import _cpu_flash

STEP = 5.0 / 3.0  # one 24 fps frame in rotary time
ROPE_FRAMES = (0.0, STEP, 5 * STEP, 9 * STEP)  # latent frames 0, 1, 5, 9


def synthetic(target_frames=ROPE_FRAMES, r_offset=300.0):
    """text (5 rows), image ref (4 rows, 2x2), R (4 frames x 4 rows), audio (1 row),
    target (len(target_frames) x 4 rows); video_indices = image + R, then target."""
    rows = []
    for _ in range(5):
        rows.append((0.0, 0.0, 0.0))
    image = len(rows)
    for i in range(2):
        for j in range(2):
            rows.append((r_offset - 10, float(i), float(j)))
    r0 = len(rows)
    for t in ROPE_FRAMES:
        for i in range(2):
            for j in range(2):
                rows.append((r_offset + t, float(i), float(j)))
    r1 = len(rows)
    rows.append((0.0, 0.0, 0.0))
    t0 = len(rows)
    for t in target_frames:
        for i in range(2):
            for j in range(2):
                rows.append((7.0 + t, float(i), float(j)))
    t1 = len(rows)
    position_ids = torch.tensor(rows)
    video_indices = torch.cat([torch.arange(image, r1), torch.arange(t0, t1)])
    return position_ids, video_indices, (r0, r1), (t0, t1)


def test_penalty_is_tara_shape_at_strength_two():
    dt = torch.tensor([0.0, 0.2, -0.2, 0.45, -0.45, 0.7, 5.0])
    got = penalty(dt, 2.0)
    assert got.tolist() == pytest.approx([0, 0, 0, 2.0, 2.0, 6.0, 6.0])
    assert penalty(dt, 0.0).abs().max() == 0


def test_fps_refused_on_mismatch_never_relabelled():
    assert check_fps(24.0, 24.0)
    for bad in (25.0, 30.0, 23.976, None):
        with pytest.raises(PreflightFailed, match="refused"):
            check_fps(bad, 24.0)


def test_layout_rebases_each_clock_to_seconds():
    position_ids, video_indices, r, t = synthetic()
    layout = find_layout(position_ids, video_indices)
    assert layout["r"] == r and layout["t"] == t
    assert layout["latent_frames"] == 4 and layout["grid"] == (2, 2)
    assert layout["image_rows"] == 4
    assert layout["r_frames"] == [(r[0] + 4 * f, r[0] + 4 * f + 4) for f in range(4)]
    seconds = [x * STEP / 40 for x in (0, 1, 5, 9)]
    assert layout["r_frame_sec"].tolist() == pytest.approx(seconds, abs=1e-5)
    assert sorted(set(layout["t_row_sec"].tolist())) == pytest.approx(seconds, abs=1e-5)
    assert clocks_agree(layout)


def test_layout_sees_clocks_that_disagree():
    position_ids, video_indices, _, _ = synthetic(
        target_frames=tuple(2 * x for x in ROPE_FRAMES)
    )
    assert not clocks_agree(find_layout(position_ids, video_indices))


def _qkv(layout, dtype=torch.float32, seed=0):
    gen = torch.Generator().manual_seed(seed)
    shape = (1, 2, layout["sequence"], 8)
    return [torch.randn(shape, generator=gen).to(dtype) * 2 for _ in range(3)]


def _layout():
    position_ids, video_indices, _, _ = synthetic()
    return mini_layout(find_layout(position_ids, video_indices))


def _stock(k, v):
    return lambda q_rows: torch.nn.functional.scaled_dot_product_attention(q_rows, k, v)


@pytest.mark.parametrize("chunk", [1, 5, 1000])
@pytest.mark.parametrize("strength", [0.5, 2.0, 50.0])
def test_merge_matches_naive_biased_softmax(chunk, strength):
    layout = _layout()
    q, k, v = _qkv(layout)
    scale = q.shape[-1] ** -0.5
    got = biased_attention(
        q, k, v, layout, strength, _cpu_flash, scale, chunk, _stock(k, v)
    )
    want = naive_reference(q, k, v, layout, strength, scale)
    assert (got - want).abs().max() < 1e-5
    plain = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    t0, t1 = layout["t"]
    assert (got[:, :, :t0] - plain[:, :, :t0]).abs().max() < 1e-6
    assert (got[:, :, t1:] - plain[:, :, t1:]).abs().max() < 1e-6
    assert (got[:, :, t0:t1] - plain[:, :, t0:t1]).abs().max() > 1e-3


def test_strength_zero_is_stock_attention():
    layout = _layout()
    for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        q, k, v = _qkv(layout, dtype)
        scale = q.shape[-1] ** -0.5
        got = biased_attention(q, k, v, layout, 0.0, _cpu_flash, scale, 4, _stock(k, v))
        plain = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        assert (got.float() - plain.float()).abs().max() < tol


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.bfloat16, 2e-2)])
def test_reference_keeps_its_mass(dtype, tol):
    layout = _layout()
    q, k, _ = _qkv(layout, dtype)
    scale = q.shape[-1] ** -0.5
    r0, r1 = layout["r"]
    indicator = torch.zeros_like(q)
    indicator[:, :, r0:r1] = 1
    plain = torch.nn.functional.scaled_dot_product_attention(q, k, indicator)
    for strength in (2.0, 50.0):
        got = biased_attention(
            q,
            k,
            indicator,
            layout,
            strength,
            _cpu_flash,
            scale,
            3,
            _stock(k, indicator),
        )
        assert (got.float() - plain.float()).abs().max() < tol


def test_bias_moves_mass_toward_the_same_moment():
    """A target query at R frame f's time puts more of R's mass on frame f."""
    layout = _layout()
    q, k, _ = _qkv(layout)
    scale = q.shape[-1] ** -0.5
    (f0, f1), t0 = layout["r_frames"][-1], layout["t"][0]
    v = torch.zeros_like(q)
    v[:, :, f0:f1] = 1
    stock = _stock(k, v)
    before = biased_attention(q, k, v, layout, 0.0, _cpu_flash, scale, 8, stock)
    after = biased_attention(q, k, v, layout, 2.0, _cpu_flash, scale, 8, stock)
    last = layout["t_row_sec"] == layout["t_row_sec"].max()
    rows = t0 + torch.nonzero(last).flatten()
    assert bool((after[:, :, rows] > before[:, :, rows]).all())


def test_processor_at_strength_zero_is_the_stock_processor():
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Attention

    from bench.h3_temporal_bias_probe import Probe, TemporalBiasProcessor

    torch.manual_seed(0)
    attn = MiniMaxH3Attention(hidden_size=16, heads=2, dim_head=8)
    layout = _layout()
    hidden = torch.randn(1, layout["sequence"], 16)
    stock = attn(hidden)
    probe = Probe(0.0, 4, 24.0)
    probe.layout = layout
    attn.set_processor(TemporalBiasProcessor(attn.processor, probe))
    assert (attn(hidden) - stock).abs().max() < 1e-5
    probe.strength = 2.0
    assert (attn(hidden) - stock).abs().max() > 1e-4
    assert probe.calls == 2
