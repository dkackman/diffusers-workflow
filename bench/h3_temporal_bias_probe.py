"""H3 temporal reference-bias probe, for #1995 (stage B of #1988; outside dw).

A measurement probe, not engine code. Arm 1 of `bench/records/temporal-reference-bias.md`:
does biasing the target video's attention toward the `<Video 1>` frames at the same
moment (a TARA-style redistribute bias; concepts only, no TARA code) make H3 ref2va cut
when its reference cuts, without new leaks or a weaker face?

What it runs:

- dw's own `bench/workflows/motion-transfer.json`, in this process, dense
  (`attention_backend: null`), with arm 0's fixture, subject and prompt (the prompt is
  read verbatim from the record's "## Prompt" block);
- a forward pre-hook on `transformer_ref` that finds the layout from `video_indices`
  and the `position_ids` time column alone, as #1990's `find_reference_video` does: the
  reference block is the video rows before the first gap, `<Video 1>` (R) is its rows
  after the image reference's time, the target video is the video rows after the gap.
  Each clock is re-based to its own first time and put in seconds (rotary time / 40: one
  24 fps frame is 5/3 rotary units);
- a wrapper around every block's stock `MiniMaxH3AttnProcessor` (sparse is off, so
  nothing else is installed). Queries outside the target video run the stock dispatcher.
  Target-video queries get the exact partition merge, chunked by query:
    out = (1 - m_R) * out_o + m_R * out_Rb
  where out_o is attention over the keys outside R, out_Rb is attention over R with the
  logits lowered by p(dt) = min(6, strength * (max(|dt| - 0.2, 0) / 0.25)^2) (dt the
  seconds between the query's and the key's re-based times), and m_R is R's share of the
  *unbiased* softmax. It is computed in the equivalent form out_full + m_R * (out_Rb -
  out_R0) (as the keystone re-split's reduced form is), from one pass over all keys and
  an online merge over R's latent frames on dw's keystone LSE op (`pick_lse_op`; the
  keystone itself is never installed). So strength 0 is stock attention, and at any
  strength R keeps exactly its unbiased share of each query's mass: the bias only moves
  mass between R's frames. At strength 2 p is the plan's `2 * (...)^2`;
- pre-flight, on the first forward and before any frame is decoded: RECORD lines for the
  layout found, the fps check (the fixture's own rate must equal H3's 24 fps; a mismatch
  is refused, never relabelled) and, on CPU on a small copy of this layout, that the
  merge reproduces stock attention at strength 0 and keeps R's per-query mass at the run
  strength, within bf16 tolerance. Any failure stops the script with no video made.

Per seed it records wall time, denoise time (the transformer's forwards, synchronised),
s per forward, peak reserved VRAM, the output's cuts (dw's scene-cut detector), SFace
against the subject (dw's face-drift-check) and a 12-frame contact sheet. Beats and
leaks are read by eye afterwards, as arm 0's were.

Idle-only (asks `--server` for running jobs first), never stops or signals any other
process, and starts no seed once `--cap-min` has passed or the previous seed took
longer than `--seed-cap-min`.

usage: CUDA_VISIBLE_DEVICES=1 DW_API_TOKEN=... python bench/h3_temporal_bias_probe.py
           --out ~/probe-1995/out [--seeds 1946] [--strength 2] [--chunk 8192]
           [--server http://localhost:8765] [--asset-dir ...] [--cap-min 105]
       run from the repo root of a dw checkout, with its venv's python.
"""

import argparse
import json
import math
import os
import re
import shutil
import sys
import time
import traceback
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench.h3_reference_token_drop_probe import (  # noqa: E402
    PreflightFailed,
    contact_sheet,
    find_reference_video,
    idle_check,
    log,
    new_file,
    record,
    sface,
)

REPO = Path(__file__).resolve().parent.parent
TEMPLATE = REPO / "bench" / "workflows" / "motion-transfer.json"
RECORD = REPO / "bench" / "records" / "temporal-reference-bias.md"
SUBJECT = "asset:cast/mara-body.png"
FIXTURE = "asset:bench/1988/cuts.mp4"
FIXTURE_CUTS = (40, 82)
H3_FPS = 24.0
ROTARY_PER_SECOND = 40.0  # one 24 fps frame is 5/3 rotary units
FREE_S = 0.2  # TARA defaults: no penalty within 0.2 s
WIDTH_S = 0.25
MAX_PENALTY = 6.0
DEFAULT_STRENGTH = 2.0
DEFAULT_CHUNK = 8192
BF16_TOL = 2e-2


def arm0_prompt():
    """Arm 0's prompt, verbatim: the first code block under the record's Prompt heading."""
    text = RECORD.read_text()
    found = re.search(r"^## Prompt \(verbatim.*?^```\n(.*?)\n^```", text, re.S | re.M)
    if not found:
        raise PreflightFailed(f"no prompt block in {RECORD.name}")
    return found.group(1)


# ---------------------------------------------------------------- the bias


def penalty(dt, strength):
    """p(dt) = min(6, strength * (max(|dt| - 0.2, 0) / 0.25)^2), dt in seconds."""
    excess = (dt.abs() - FREE_S).clamp(min=0) / WIDTH_S
    return (strength * excess**2).clamp(max=MAX_PENALTY)


def check_fps(reference_fps, target_fps):
    """Refuse a reference whose rate is not the target's: re-based seconds would lie."""
    if reference_fps is None or not math.isclose(
        float(reference_fps), float(target_fps), rel_tol=0, abs_tol=1e-3
    ):
        raise PreflightFailed(
            f"reference fps {reference_fps} != target fps {target_fps}: "
            "refused (the probe never relabels a reference's rate)"
        )
    return True


def _contiguous(rows):
    rows = rows.flatten()
    return rows.numel() > 0 and bool((rows[1:] - rows[:-1] == 1).all())


def find_layout(position_ids, video_indices):
    """R and the target video as packed-sequence row ranges, with each row's re-based
    time in seconds and R's per-latent-frame row ranges (frame-major)."""
    import torch

    found = find_reference_video(position_ids, video_indices)
    pos = position_ids.detach().cpu()
    vid = video_indices.detach().cpu()
    gaps = torch.nonzero(vid[1:] - vid[:-1] != 1).flatten()
    target = vid[gaps[0] + 1 :]
    rows = found["rows"]
    if not _contiguous(rows):
        raise PreflightFailed("<Video 1> rows are not one contiguous range")
    if not _contiguous(target):
        raise PreflightFailed("target video rows are not one contiguous range")
    r0, r1 = int(rows[0]), int(rows[-1]) + 1
    t0, t1 = int(target[0]), int(target[-1]) + 1
    if not (r1 <= t0 or t1 <= r0):
        raise PreflightFailed("<Video 1> and the target video overlap")
    r_time = pos[r0:r1, 0].double()
    t_time = pos[t0:t1, 0].double()
    r_frame_times = torch.unique(r_time)
    frames = []
    for ft in r_frame_times:
        idx = torch.nonzero(r_time == ft).flatten()
        if not _contiguous(idx):
            raise PreflightFailed("a <Video 1> latent frame is not contiguous")
        frames.append((r0 + int(idx[0]), r0 + int(idx[-1]) + 1))
    r_sec = (r_frame_times - r_frame_times[0]) / ROTARY_PER_SECOND
    t_sec = (t_time - t_time.min()) / ROTARY_PER_SECOND
    r_steps = torch.diff(r_frame_times)
    t_frame_times = torch.unique(t_time)
    t_steps = torch.diff(t_frame_times)
    return {
        "r": (r0, r1),
        "t": (t0, t1),
        "r_frames": frames,
        "r_frame_sec": r_sec,
        "t_row_sec": t_sec,
        "latent_frames": found["latent_frames"],
        "target_latent_frames": t_frame_times.numel(),
        "grid": found["grid"],
        "image_rows": found["image_rows"],
        "sequence": pos.shape[0],
        "r_steps": r_steps,
        "t_steps": t_steps,
    }


def clocks_agree(layout):
    """True when R's and the target's latent-frame time steps match where both have
    frames: both clocks run at one rate."""
    import torch

    n = min(layout["r_steps"].numel(), layout["t_steps"].numel())
    return n > 0 and torch.allclose(
        layout["r_steps"][:n], layout["t_steps"][:n], atol=1e-6
    )


def biased_target_attention(q, k, v, layout, strength, op, scale, chunk):
    """[B, N, Tq, D] attention output for the target video's queries, with R's logits
    lowered by p(dt) and R's unbiased mass kept (module docstring)."""
    import torch

    t0, t1 = layout["t"]
    t_sec = layout["t_row_sec"]
    frame_sec = layout["r_frame_sec"]
    outs = []
    for c0 in range(t0, t1, chunk):
        c1 = min(c0 + chunk, t1)
        qc = q[:, :, c0:c1]
        out_full, lse_full = op(qc, k, v, scale)
        q_sec = t_sec[c0 - t0 : c1 - t0].to(q.device, torch.float32)
        m_u = m_b = s_u = s_b = acc_u = acc_b = None
        for (f0, f1), fsec in zip(layout["r_frames"], frame_sec):
            out_f, lse_f = op(qc, k[:, :, f0:f1], v[:, :, f0:f1], scale)
            out_f, lse_f = out_f.float(), lse_f.float()
            bias = -penalty(q_sec - float(fsec), strength)  # [Sq]
            x_b = lse_f + bias
            if m_u is None:
                m_u, m_b = lse_f, x_b
                s_u, s_b = torch.ones_like(lse_f), torch.ones_like(x_b)
                acc_u, acc_b = out_f.clone(), out_f.clone()
                continue
            new_u, new_b = torch.maximum(m_u, lse_f), torch.maximum(m_b, x_b)
            a_old, a_new = torch.exp(m_u - new_u), torch.exp(lse_f - new_u)
            s_u = s_u * a_old + a_new
            acc_u = acc_u * a_old[..., None] + out_f * a_new[..., None]
            b_old, b_new = torch.exp(m_b - new_b), torch.exp(x_b - new_b)
            s_b = s_b * b_old + b_new
            acc_b = acc_b * b_old[..., None] + out_f * b_new[..., None]
            m_u, m_b = new_u, new_b
        out_r0 = acc_u / s_u[..., None]
        out_rb = acc_b / s_b[..., None]
        lse_r0 = m_u + torch.log(s_u)
        mass = torch.exp(lse_r0 - lse_full.float()).clamp(max=1.0)
        merged = out_full.float() + mass[..., None] * (out_rb - out_r0)
        outs.append(merged.to(out_full.dtype))
    return torch.cat(outs, dim=2)


def biased_attention(q, k, v, layout, strength, op, scale, chunk, stock):
    """[B, N, S, D]: target queries merged, every other query from `stock(q_rows)`."""
    import torch

    t0, t1 = layout["t"]
    out = torch.empty_like(q)
    if t0 > 0:
        out[:, :, :t0] = stock(q[:, :, :t0])
    if t1 < q.shape[2]:
        out[:, :, t1:] = stock(q[:, :, t1:])
    out[:, :, t0:t1] = biased_target_attention(
        q, k, v, layout, strength, op, scale, chunk
    )
    return out


# ---------------------------------------------------------------- the processor


class Probe:
    def __init__(self, strength, chunk, reference_fps):
        self.strength = strength
        self.chunk = chunk
        self.reference_fps = reference_fps
        self.layout = None
        self.source = None
        self.op = None
        self.preflight = []
        self.checked = False
        self.calls = 0
        self.clip = None

    def check(self, name, ok, **detail):
        self.preflight.append({"check": name, "ok": bool(ok), **detail})
        record("preflight", check=name, ok=bool(ok), **detail)
        if not ok:
            raise PreflightFailed(f"{name}: {detail}")


class TemporalBiasProcessor:
    """The stock H3 processor's projections, norms and rotary embedding, then
    `biased_attention`. The original's backend and parallel config proxy through."""

    def __init__(self, original, probe):
        self._original = original
        self._probe = probe

    @property
    def _attention_backend(self):
        return getattr(self._original, "_attention_backend", None)

    @_attention_backend.setter
    def _attention_backend(self, value):
        self._original._attention_backend = value

    @property
    def _parallel_config(self):
        return getattr(self._original, "_parallel_config", None)

    @_parallel_config.setter
    def _parallel_config(self, value):
        self._original._parallel_config = value

    def __call__(self, attn, hidden_states, rotary_emb=None, attention_mask=None):
        from diffusers.models.attention_dispatch import dispatch_attention_fn
        from diffusers.models.transformers.transformer_minimax_h3 import (
            _apply_rotary_emb,
        )

        from dw.pipeline_processors.h3_keystone_attention import pick_lse_op

        probe = self._probe
        if probe.layout is None or attention_mask is not None:
            raise RuntimeError("temporal bias: no layout for this forward, or a mask")
        if attn.fused_projections:
            query, key, value = attn.to_qkv(hidden_states).chunk(3, dim=-1)
        else:
            query = attn.to_q(hidden_states)
            key = attn.to_k(hidden_states)
            value = attn.to_v(hidden_states)
        query = query.unflatten(-1, (-1, attn.head_dim))
        key = key.unflatten(-1, (-1, attn.head_dim))
        value = value.unflatten(-1, (-1, attn.head_dim))
        query = attn.norm_q(query)
        key = attn.norm_k(key)
        if rotary_emb is not None:
            query = _apply_rotary_emb(query, *rotary_emb)
            key = _apply_rotary_emb(key, *rotary_emb)

        def stock(q_rows):  # [B, N, s, D] -> [B, N, s, D], the stock dispatcher
            out = dispatch_attention_fn(
                q_rows.transpose(1, 2),
                key,
                value,
                attn_mask=None,
                dropout_p=0.0,
                is_causal=False,
                backend=self._attention_backend,
                parallel_config=self._parallel_config,
            )
            return out.transpose(1, 2)

        q, k, v = (x.transpose(1, 2).contiguous() for x in (query, key, value))
        scale = q.shape[-1] ** -0.5
        if probe.op is None:
            probe.op = pick_lse_op(q, k, v, scale)
            record("lse_op", op=probe.op[0], device=str(q.device))
        out = biased_attention(
            q,
            k,
            v,
            probe.layout,
            probe.strength,
            probe.op[1],
            scale,
            probe.chunk,
            stock,
        )
        probe.calls += 1
        hidden_states = out.transpose(1, 2).flatten(2, 3).type_as(query)
        hidden_states = attn.to_out[0](hidden_states)
        return attn.to_out[1](hidden_states)


def mini_layout(layout, tokens_per_frame=3, outside=7):
    """A small CPU copy of a real layout: `outside` rows, then R with this layout's R
    frame times, then the target with its latent frame times; same re-based seconds."""
    import torch

    r_sec = layout["r_frame_sec"]
    t_frames = torch.unique(layout["t_row_sec"])
    r0 = outside
    frames = [
        (r0 + i * tokens_per_frame, r0 + (i + 1) * tokens_per_frame)
        for i in range(r_sec.numel())
    ]
    r1 = frames[-1][1]
    t0 = r1 + 2  # two rows (the target audio's stand-in) between R and the target
    t_row = t_frames.repeat_interleave(tokens_per_frame)
    return {
        "r": (r0, r1),
        "t": (t0, t0 + t_row.numel()),
        "r_frames": frames,
        "r_frame_sec": r_sec,
        "t_row_sec": t_row,
        "sequence": t0 + t_row.numel() + 3,
    }


def naive_reference(q, k, v, layout, strength, scale):
    """float32 softmax of the merge's logits, written out in full: the target queries'
    R logits lowered by p and renormalised to R's unbiased share."""
    import torch

    q, k, v = q.float(), k.float(), v.float()
    logits = torch.einsum("bnqd,bnkd->bnqk", q, k) * scale
    probs = logits.softmax(-1)
    t0, t1 = layout["t"]
    r0, r1 = layout["r"]
    key_sec = torch.cat(
        [
            torch.full((f1 - f0,), float(s))
            for (f0, f1), s in zip(layout["r_frames"], layout["r_frame_sec"])
        ]
    )
    dt = layout["t_row_sec"].float()[:, None] - key_sec[None, :]
    r_logits = logits[:, :, t0:t1, r0:r1] - penalty(dt, strength)
    mass = probs[:, :, t0:t1, r0:r1].sum(-1, keepdim=True)
    probs[:, :, t0:t1, r0:r1] = mass * r_logits.softmax(-1)
    return probs @ v


def cpu_preflight(probe, layout):
    """The merge against stock attention (strength 0) and R's mass (run strength), on a
    small CPU copy of this layout, bf16 like the run."""
    import torch

    from dw.pipeline_processors.h3_keystone_attention import pick_lse_op

    mini = mini_layout(layout)
    gen = torch.Generator().manual_seed(0)
    shape = (1, 2, mini["sequence"], 16)
    q, k, v = (torch.randn(shape, generator=gen).bfloat16() for _ in range(3))
    scale = shape[-1] ** -0.5
    name, op = pick_lse_op(q, k, v, scale)

    def stock(q_rows):
        return torch.nn.functional.scaled_dot_product_attention(q_rows, k, v)

    plain = torch.nn.functional.scaled_dot_product_attention(q, k, v).float()
    at0 = biased_attention(q, k, v, mini, 0.0, op, scale, 5, stock).float()
    err0 = (at0 - plain).abs().max().item()
    probe.check("cpu_strength0_is_stock", err0 <= BF16_TOL, max_abs=err0, op=name)

    r0, r1 = mini["r"]
    indicator = torch.zeros(shape, dtype=torch.bfloat16)
    indicator[:, :, r0:r1] = 1.0
    t0, t1 = mini["t"]
    mass0 = torch.nn.functional.scaled_dot_product_attention(q, k, indicator)
    mass_s = biased_attention(
        q, k, indicator, mini, probe.strength, op, scale, 5, stock
    )
    gap = (mass_s.float() - mass0.float())[:, :, t0:t1].abs().max().item()
    naive = naive_reference(q, k, v, mini, probe.strength, scale)
    got = biased_attention(q, k, v, mini, probe.strength, op, scale, 5, stock)
    err = (got.float() - naive).abs().max().item()
    moved = (got.float() - plain).abs().max().item()
    probe.check(
        "cpu_mass_kept",
        gap <= BF16_TOL and err <= BF16_TOL,
        strength=probe.strength,
        r_mass_max_change=gap,
        vs_naive_max_abs=err,
        output_moved_by=moved,
    )


def run_preflight(probe, kwargs):
    layout = probe.layout
    probe.check(
        "layout",
        layout["latent_frames"] == len(layout["r_frames"])
        and layout["r"][1] - layout["r"][0]
        == layout["latent_frames"] * layout["grid"][0] * layout["grid"][1],
        r_rows=list(layout["r"]),
        target_rows=list(layout["t"]),
        r_latent_frames=layout["latent_frames"],
        target_latent_frames=layout["target_latent_frames"],
        grid=list(layout["grid"]),
        image_rows=layout["image_rows"],
        sequence=layout["sequence"],
        r_seconds=[round(float(x), 3) for x in layout["r_frame_sec"][:6]],
        target_seconds=[
            round(float(x), 3) for x in sorted(set(layout["t_row_sec"].tolist()))[:6]
        ],
    )
    try:
        check_fps(probe.reference_fps, H3_FPS)
        fps_ok = clocks_agree(layout)
    except PreflightFailed as e:
        probe.check("fps", False, reason=str(e))
    probe.check(
        "fps",
        fps_ok,
        reference_fps=probe.reference_fps,
        target_fps=H3_FPS,
        rotary_steps_agree=fps_ok,
    )
    cpu_preflight(probe, layout)
    probe.checked = True


def install(probe, module):
    """The layout pre-hook, the timing post-hook and the processor on every block."""
    import torch

    def sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.monotonic()

    def pre(mod, args, kwargs):
        source = kwargs["position_ids"]
        if probe.source is not source:
            probe.layout = find_layout(source, kwargs["video_indices"])
            probe.source = source
        if not probe.checked:
            run_preflight(probe, kwargs)
        if probe.clip is not None:
            probe.clip.setdefault(
                "first_forward_s", round(time.monotonic() - probe.clip["_start"], 1)
            )
            probe.clip["_t"] = sync()

    def post(mod, args, kwargs, output):
        clip = probe.clip
        if clip is not None:
            clip["denoise_s"] = (
                clip.get("denoise_s", 0.0) + sync() - clip.pop("_t", sync())
            )
            clip["forwards"] = clip.get("forwards", 0) + 1

    blocks = list(module.transformer_blocks)
    for block in blocks:
        block.attn.set_processor(TemporalBiasProcessor(block.attn.processor, probe))
    module.register_forward_pre_hook(pre, with_kwargs=True)
    module.register_forward_hook(post, with_kwargs=True)
    return len(blocks)


def install_hooks(probe):
    """Install on transformer_ref once dw has configured it."""
    from dw.pipeline_processors import pipeline as dw_pipeline

    original_configure = dw_pipeline.configure_components
    installed = []

    def configure_components(pipeline, *args, **kwargs):
        result = original_configure(pipeline, *args, **kwargs)
        module = getattr(pipeline, "transformer_ref", None)
        if module is not None and module not in installed:
            sparse = hasattr(module, "_dw_sparse_state")
            if sparse:
                raise PreflightFailed("sparse attention is installed: arm 1 is dense")
            count = install(probe, module)
            installed.append(module)
            record("hooks", component=type(module).__name__, blocks=count)
        return result

    dw_pipeline.configure_components = configure_components
    return installed


# ---------------------------------------------------------------- scoring and run


def video_fps(path):
    import av

    with av.open(str(path)) as container:
        rate = container.streams.video[0].average_rate
    return float(rate) if rate else None


def output_cuts(clip):
    """dw's scene-cut detector on the output, as `detect_cuts` reads it (arm 0 was
    scored with that task), plus the lasting ones, and each fixture cut's nearest."""
    import imageio.v3 as iio

    from dw.tasks.scene_cuts import content_cuts, lasting_cuts

    frames = iio.imread(str(clip), plugin="pyav")
    measured = content_cuts(list(frames))
    cuts = [i for i, _ in measured]
    kept = lasting_cuts(cuts, frames.shape[0], lambda i: frames[i])
    off_by = {}
    for c in FIXTURE_CUTS:
        near = min(cuts, key=lambda x: abs(x - c)) if cuts else None
        off_by[str(c)] = None if near is None else near - c
    return {
        "frames": int(frames.shape[0]),
        "cuts": cuts,
        "lasting_cuts": kept,
        "cut_detail": {str(i): d for i, d in measured},
        "fixture_cuts": list(FIXTURE_CUTS),
        "off_by": off_by,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seeds", default="1946")
    parser.add_argument("--strength", type=float, default=DEFAULT_STRENGTH)
    parser.add_argument("--chunk", type=int, default=DEFAULT_CHUNK)
    parser.add_argument("--server", default="http://localhost:8765")
    parser.add_argument("--asset-dir", type=Path, default=None)
    parser.add_argument("--cap-min", type=float, default=105.0)
    parser.add_argument("--seed-cap-min", type=float, default=45.0)
    args = parser.parse_args()

    began = time.monotonic()
    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    state = {
        "template": str(TEMPLATE.relative_to(REPO)),
        "subject": SUBJECT,
        "fixture": FIXTURE,
        "strength": args.strength,
        "chunk": args.chunk,
        "attention_backend": None,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "runs": [],
    }

    def save():
        (out / "probe.json").write_text(json.dumps(state, indent=2, default=str))

    from dw.assets import activate_asset_dir, resolve_asset_reference

    if args.asset_dir:
        activate_asset_dir(str(args.asset_dir.expanduser().resolve()))
    try:
        prompt = arm0_prompt()
        resolve_asset_reference(SUBJECT)
        fixture_fps = video_fps(resolve_asset_reference(FIXTURE))
    except Exception as e:
        state["stopped"] = f"{type(e).__name__}: {e}"
        record("stopped", reason=state["stopped"])
        save()
        return 3
    state["prompt"] = prompt
    state["fixture_fps"] = fixture_fps

    idle = idle_check(args.server, os.environ.get("DW_API_TOKEN"))
    idle["at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    state["idle_check"] = idle
    record("idle_check", **idle)
    save()
    if not idle["idle"]:
        log("main server is not idle (or could not be asked): no video made")
        return 2

    import torch

    from dw import startup
    from dw.workflow import workflow_from_file

    startup("INFO")
    probe = Probe(args.strength, args.chunk, fixture_fps)
    install_hooks(probe)
    outputs = out / "dw-outputs"
    workflow = workflow_from_file(str(TEMPLATE), str(outputs))
    pipelines = {}

    for seed in seeds:
        name = f"arm1-{seed}"
        elapsed = time.monotonic() - began
        last = state["runs"][-1] if state["runs"] else None
        if elapsed > args.cap_min * 60 or (
            last and last.get("wall_s", 0) > args.seed_cap_min * 60
        ):
            state["capped"] = f"stopped before {name} after {elapsed / 60:.1f} min"
            record("capped", reason=state["capped"])
            break
        row = {"name": name, "seed": seed}
        probe.clip = {"_start": time.monotonic()}
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        before = set(outputs.rglob("*.mp4")) if outputs.exists() else set()
        try:
            workflow.run(
                {
                    "prompt": prompt,
                    "subject": SUBJECT,
                    "motion": FIXTURE,
                    "seed": seed,
                    "attention_backend": None,
                },
                pipelines,
            )
            row["wall_s"] = round(time.monotonic() - probe.clip["_start"], 1)
            clip = out / f"{name}.mp4"
            shutil.copyfile(new_file(outputs, before, ".mp4"), clip)
            contact_sheet(clip, out / f"{name}.png")
            row.update(clip=clip.name, sheet=f"{name}.png")
        except Exception as e:
            if not probe.checked or any(not c["ok"] for c in probe.preflight):
                state["preflight"] = probe.preflight
                state["stopped"] = f"pre-flight or load failed: {type(e).__name__}: {e}"
                record("stopped", reason=state["stopped"])
                save()
                traceback.print_exc()
                return 3
            row["error"] = f"{type(e).__name__}: {e}"
            row["wall_s"] = round(time.monotonic() - probe.clip["_start"], 1)
            traceback.print_exc()
        counters = {k: v for k, v in probe.clip.items() if not k.startswith("_")}
        counters["denoise_s"] = round(counters.get("denoise_s", 0.0), 1)
        if counters.get("forwards"):
            counters["s_per_forward"] = round(
                counters["denoise_s"] / counters["forwards"], 1
            )
        row.update(counters)
        row["processor_calls"] = probe.calls
        if torch.cuda.is_available():
            row["peak_reserved_gib"] = round(
                torch.cuda.max_memory_reserved() / 2**30, 2
            )
        probe.clip = None
        if "clip" in row:
            for score in (
                lambda: output_cuts(out / row["clip"]),
                lambda: sface(out / row["clip"], out / f"{name}.sface.json", outputs),
            ):
                try:
                    row.update(score())
                except Exception as e:
                    row.setdefault("score_errors", []).append(
                        f"{type(e).__name__}: {e}"
                    )
        state["preflight"] = probe.preflight
        state["runs"].append(row)
        record("run", **row)
        save()
    state["elapsed_min"] = round((time.monotonic() - began) / 60, 1)
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
