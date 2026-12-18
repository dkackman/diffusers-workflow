"""H3 reference token-drop probe, for #1990 (stage 1 of #1989; outside dw).

A measurement probe, not engine code. It asks one question: can H3 ref2va drop half of a
motion reference's tokens before the transformer, keeping the ones that move, and save
real wall time without losing the beats it transfers or the subject's face. The record
is `bench/records/h3-reference-token-drop.md`.

What it runs:

- dw's own `bench/workflows/motion-transfer.json`, in this process (ref2va, the turbo
  ref2v LoRA, int4 SDNQ, 9 steps, 124 frames, 960x544, 24 fps, sparse attention as the
  workflow declares it). The pipeline loads once and every clip reuses it;
- a drop hook on `transformer_ref`: a forward pre-hook, prepended so it runs before dw's
  sparse-attention hook sees the layout, that removes the dropped `<Video 1>` rows from
  `hidden_states`, `position_ids`, `token_tags` and `timestep_indices` and renumbers
  `video_indices`/`audio_indices`/`text_indices` onto the shorter sequence. The kept rows
  keep their own `position_ids`; latent frame 0 is always kept. Dropping input rows is the
  same as gathering after the embedding (every projection in H3's forward is per row). A
  forward hook puts the transformer's video output back at the full row count (dropped
  reference rows as zeros; the scheduler reads only the target rows). The `<Video 1>`
  block is found from `video_indices` and `position_ids`, never a hard-coded count: the
  reference rows are the video rows before the first gap in `video_indices` (the target
  audio sits between them and the target video), the image reference is their first
  rotary time, and `<Video 1>` is every reference row after it;
- the score that picks the kept tokens is this script's own (TARA-H3 is GPL: concepts
  only). The reference pixels are the exact ones H3's VAE encodes (captured by wrapping
  `encode_vae_condition`). Per 16x16 luma block, an exhaustive block match against the
  previous pixel frame within +-8 px gives a motion length and the mean absolute residual
  at the best offset. A token (its pixel footprint over its latent frame's pixel frames;
  pixel frame p maps to latent floor(p * L / F), a proportional approximation of the VAE's
  17n+5 -> 5n+2 chunking) takes the max of each over its blocks. The kept share is the top
  of `rank(residual) * (1 + rank(motion))`, ranks normalised to [0, 1] over the tokens of
  latent frames 1..L-1;
- pre-flight, on the first forward and before any frame is decoded: RECORD lines for the
  layout found, the row counts before and after each drop share, that every kept row's
  position and tag equal the original's, that latent frame 0 is fully kept, that a 0 % drop
  leaves every tensor byte-identical, and whether sparse attention can tile each shortened
  layout. Any failure stops the script, with the reason recorded and no video made. If
  sparse refuses a shortened layout, every clip runs dense (never a mix);
- arm A, the #1947 A2 setup verbatim (`<Picture 1>` asset:cast/mara-body.png, `<Video 1>`
  asset:bench/1946/performer.mp4, A2's prompt read from `bench/records/
  motion-transfer-ref2va.md`): drop 0/50/70 % x seeds 1946, 1947, then 0 % seed 1946 again
  (load-free wall time and run-to-run noise). Each A clip is also scored in this process
  with dw's `workflows/templates/face-drift-check.json` (SFace) against
  asset:cast/mara-body.png, as #1947 did;
- arm B, an existing talking close-up as `<Video 1>` (`--b-video`), 0/50 %, seed 1946. It
  is skipped, and the record says so, when that asset doesn't resolve. It never generates
  one.

Per clip it records the denoise time (the sum of the transformer's forwards, synchronised),
the wall time, the time to the first forward (the first clip's carries the load), peak
reserved VRAM, the sparse/dense decision each call ran with, and a 12-frame contact sheet.
Beat landing (performer f62/f92), mouth timing and reference leaks are read by eye from
the clips afterwards, as #1947 read them.

Idle-only: immediately before loading the model it asks the main server (`--server`) for
running jobs and stops, making no video, if any job is running or the answer can't be
read. It never stops, restarts or signals any server. A clip that fails is recorded with
its error and not retried. It stops starting clips once `--cap-min` (120) minutes have
passed. No third-party files are fetched.

It writes `<out>/<arm>-d<share>-s<seed>[-rerun].mp4`, one contact sheet `<same>.png` and
SFace JSON `<same>.sface.json` per clip, and `<out>/probe.json` (pre-flight, idle check,
every clip's numbers or error). RECORD lines are printed as it goes.

usage: CUDA_VISIBLE_DEVICES=1 DW_API_TOKEN=... python bench/h3_reference_token_drop_probe.py
           --out ~/probe-1989/out [--server http://localhost:8765] [--only A,B]
           [--b-video asset:qa-cast/ep63-shot-ltx-priya.mp4] [--cap-min 120]
       run from the repo root of a dw checkout, with its venv's python.
"""

import argparse
import json
import os
import re
import shutil
import sys
import time
import traceback
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TEMPLATE = REPO / "bench" / "workflows" / "motion-transfer.json"
FACE_CHECK = REPO / "workflows" / "templates" / "face-drift-check.json"
A2_RECORD = REPO / "bench" / "records" / "motion-transfer-ref2va.md"
SUBJECT = "asset:cast/mara-body.png"
A_VIDEO = "asset:bench/1946/performer.mp4"
B_VIDEO = "asset:qa-cast/ep63-shot-ltx-priya.mp4"
SHARES = (0.0, 0.5, 0.7)
A_SEEDS = (1946, 1947)
B_SEED = 1946
BLOCK = 16
RADIUS = 8
SHEET_FRAMES = 12
DENSE_REASON = "probe: every arm runs dense (sparse refused a shortened layout)"
B_PROMPT = """subject_definitions:
<Picture 1> is Mara Kade, a woman shown in full body, head to feet: dark hair in a single braid, a white hard hat with a head lamp, an orange hi-vis work jacket with silver reflective stripes and a radio on the chest, tan work gloves, navy cargo trousers and black work boots.
<Video 1> is a motion reference: footage of a different person talking to the camera in a close-up. It carries movement and mouth timing only.

detailed_description:
The target video is in realistic photographic style. [Shot 1]
CHANGE: <Picture 1> (Mara Kade) talks to the camera in a head-and-shoulders close-up, her mouth, head and eye movements matching <Video 1> moment for moment: she opens and closes her mouth exactly when the person in <Video 1> does. She stands on the wet concrete walkway along the top of a dam at overcast midday, grey water and forested hills behind her. A static, locked-off close-up: the camera does not move, pan or zoom.
PRESERVE: Mara is exactly the woman in <Picture 1>, with the same face, braid, hard hat and orange hi-vis jacket, in every frame. Her appearance comes only from <Picture 1>: nothing of the person in <Video 1> appears, not their face, hair or clothes, and nothing of their background.
Consistency: one continuous shot with no cut or flicker; her identity and clothing are identical in every frame.

overall_soundscape:
Wind over the dam, distant rushing water, her voice speaking calmly."""


def log(*parts):
    print(*parts, flush=True)


def record(stage, **fields):
    log("RECORD", json.dumps({"stage": stage, **fields}, default=str))


class PreflightFailed(RuntimeError):
    pass


def a2_prompt():
    """#1947's A2 prompt, verbatim: the text block under its `### A2` heading."""
    text = A2_RECORD.read_text()
    found = re.search(r"^### A2 .*?```text\n(.*?)\n```", text, re.S | re.M)
    if not found:
        raise PreflightFailed(f"no A2 prompt block in {A2_RECORD.name}")
    return found.group(1)


# ---------------------------------------------------------------- scoring


def average_ranks(values):
    """Ranks of a 1-D tensor in [0, 1], ties sharing their average rank."""
    import torch

    n = values.numel()
    if n < 2:
        return torch.zeros_like(values, dtype=torch.float32)
    _, inverse, counts = torch.unique(values, return_inverse=True, return_counts=True)
    ends = counts.cumsum(0)
    mean_rank = (ends - counts + ends - 1).float() / 2
    return mean_rank[inverse] / (n - 1)


def block_match(luma):
    """Per 16x16 block of frames 1..F-1, the best match in the previous frame within
    +-8 px: (F, bh, bw) motion length in px and mean absolute residual (frame 0 zeros).
    Offsets are tried shortest first, so a tie keeps the smaller motion."""
    import torch
    import torch.nn.functional as fn

    frames, height, width = luma.shape
    hc, wc = height // BLOCK * BLOCK, width // BLOCK * BLOCK
    shape = (frames, hc // BLOCK, wc // BLOCK)
    motion = torch.zeros(shape, device=luma.device)
    residual = torch.zeros(shape, device=luma.device)
    if frames < 2:
        return motion, residual
    cur = luma[1:, :hc, :wc]
    prev = fn.pad(luma[:-1, None], (RADIUS,) * 4, mode="replicate")[:, 0]
    offsets = sorted(
        (
            (dy, dx)
            for dy in range(-RADIUS, RADIUS + 1)
            for dx in range(-RADIUS, RADIUS + 1)
        ),
        key=lambda o: (o[0] ** 2 + o[1] ** 2, o),
    )
    best = torch.full(cur.shape[:1] + shape[1:], float("inf"), device=luma.device)
    length = torch.zeros_like(best)
    for dy, dx in offsets:
        shifted = prev[
            :, RADIUS + dy : RADIUS + dy + hc, RADIUS + dx : RADIUS + dx + wc
        ]
        sad = fn.avg_pool2d((cur - shifted).abs()[:, None], BLOCK)[:, 0]
        better = sad < best
        best = torch.where(better, sad, best)
        length = torch.where(
            better, torch.full_like(length, (dy * dy + dx * dx) ** 0.5), length
        )
    motion[1:], residual[1:] = length, best
    return motion, residual


def token_scores(pixels, latent_frames, grid_h, grid_w):
    """(L, gh, gw) keep scores for the reference's tokens from its (3, F, H, W) uint8
    pixels, plus the facts the record needs."""
    import torch
    import torch.nn.functional as fn

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rgb = pixels.to(device, torch.float32)
    luma = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    motion, residual = block_match(luma)
    frames = luma.shape[0]
    owner = [p * latent_frames // frames for p in range(frames)]
    per_token = []
    for blocks in (motion, residual):
        latent = torch.stack(
            [
                blocks[[p for p in range(frames) if owner[p] == k] or [0]].amax(0)
                for k in range(latent_frames)
            ]
        )
        per_token.append(
            fn.adaptive_max_pool2d(latent[:, None], (grid_h, grid_w))[:, 0]
        )
    tok_motion, tok_residual = per_token
    score = torch.zeros(latent_frames, grid_h, grid_w, device=device)
    rest_m, rest_r = tok_motion[1:].flatten(), tok_residual[1:].flatten()
    score[1:] = (average_ranks(rest_r) * (1 + average_ranks(rest_m))).view(
        latent_frames - 1, grid_h, grid_w
    )
    facts = {
        "pixel_frames": frames,
        "pixel_size": [luma.shape[1], luma.shape[2]],
        "token_px": [luma.shape[1] / grid_h, luma.shape[2] / grid_w],
        "motion_px_mean": round(motion[1:].mean().item(), 3) if frames > 1 else 0.0,
        "residual_mean": round(residual[1:].mean().item(), 3) if frames > 1 else 0.0,
    }
    return score.cpu(), facts


# ---------------------------------------------------------------- layout and drop


def find_reference_video(position_ids, video_indices):
    """The `<Video 1>` rows of a ref2va layout ([image, video] references), from the
    layout alone: rows, latent frame of each row, its (i, j) token, L, gh, gw."""
    import torch

    pos = position_ids.detach().cpu()
    vid = video_indices.detach().cpu()
    gaps = torch.nonzero(vid[1:] - vid[:-1] != 1).flatten()
    if gaps.numel() == 0:
        raise PreflightFailed(
            "video_indices has no gap: no reference block before the target"
        )
    reference = vid[: gaps[0] + 1]
    times = pos[reference, 0]
    image_time = times.min()
    rows = reference[times > image_time]
    if rows.numel() == 0:
        raise PreflightFailed(
            "no reference rows after the image reference's rotary time"
        )
    row_times = pos[rows, 0]
    frame_times = torch.unique(row_times)
    frame = torch.searchsorted(frame_times, row_times)
    first = rows[frame == 0]
    hs, ws = torch.unique(pos[first, 1]), torch.unique(pos[first, 2])
    i = torch.searchsorted(hs, pos[rows, 1])
    j = torch.searchsorted(ws, pos[rows, 2])
    return {
        "rows": rows,
        "frame": frame,
        "i": i,
        "j": j,
        "latent_frames": frame_times.numel(),
        "grid": (hs.numel(), ws.numel()),
        "image_rows": int((times == image_time).sum()),
    }


def keep_rows(found, score, share):
    """The `<Video 1>` rows kept at a drop share: frame 0 always, then the top scores."""
    import torch

    rows, frame = found["rows"], found["frame"]
    total = rows.numel()
    n_keep = total - round(share * total)
    token_score = score[frame, found["i"], found["j"]]
    token_score = torch.where(
        frame == 0, torch.full_like(token_score, float("inf")), token_score
    )
    order = torch.argsort(token_score, descending=True, stable=True)
    n_keep = max(n_keep, int((frame == 0).sum()))
    return rows[order[:n_keep]]


def shorten(kwargs, kept_ref_rows, dropped_ref_rows):
    """The forward's kwargs without the dropped rows, indices renumbered."""
    import torch

    pos = kwargs["position_ids"]
    seq = pos.shape[0]
    keep = torch.ones(seq, dtype=torch.bool)
    keep[dropped_ref_rows] = False
    new_index = torch.cumsum(keep.long(), 0) - 1
    vid_cpu = kwargs["video_indices"].detach().cpu()
    vkeep = keep[vid_cpu]
    out = dict(kwargs)
    for name in ("position_ids", "token_tags", "timestep_indices"):
        value = kwargs[name]
        if value.dim() and value.shape[0] == seq:
            out[name] = value[keep.to(value.device)]
    out["video_indices"] = new_index[vid_cpu[vkeep]].to(kwargs["video_indices"].device)
    for name in ("audio_indices", "text_indices"):
        index = kwargs[name]
        out[name] = new_index[index.detach().cpu()].to(index.device)
    hidden = kwargs["hidden_states"]
    out["hidden_states"] = hidden[:, vkeep.to(hidden.device)]
    return out, keep, vkeep


class Probe:
    """The drop state the hooks read and the numbers they write back."""

    def __init__(self):
        self.share = 0.0
        self.dense = False  # every arm dense: sparse refused a shortened layout
        self.pixels = (
            None  # (3, F, H, W) uint8: the video reference the VAE last encoded
        )
        self.plan = (
            None  # the current call's (source tensor, share) -> shortened kwargs
        )
        self.scores = {}
        self.preflight = []
        self.checked = False
        self.clip = None  # the running clip's counters

    def check(self, name, ok, **detail):
        self.preflight.append({"check": name, "ok": bool(ok), **detail})
        record("preflight", check=name, ok=bool(ok), **detail)
        if not ok:
            raise PreflightFailed(f"{name}: {detail}")


def capture_pixels(probe):
    """Wrap H3's reference VAE encode to keep the frames of a video reference."""
    from diffusers.modular_pipelines.minimax_h3 import encoders

    original = encoders.encode_vae_condition

    def encode_vae_condition(vae, pixels, *args, **kwargs):
        if pixels.dim() == 5 and pixels.shape[2] > 1:
            probe.pixels = pixels[0].detach().cpu()
        return original(vae, pixels, *args, **kwargs)

    encoders.encode_vae_condition = encode_vae_condition


def layout_plan(probe, kwargs, share):
    """Score once per reference, choose the kept rows and shorten the kwargs."""
    import torch

    found = find_reference_video(kwargs["position_ids"], kwargs["video_indices"])
    if probe.pixels is None:
        raise PreflightFailed("the video reference's pixels were not captured")
    key = (tuple(probe.pixels.shape), int(probe.pixels[:, :, ::7, ::7].sum()))
    if key not in probe.scores:
        gh, gw = found["grid"]
        probe.scores[key] = token_scores(probe.pixels, found["latent_frames"], gh, gw)
    score, facts = probe.scores[key]
    kept = keep_rows(found, score, share)
    kept_set = torch.zeros(kwargs["position_ids"].shape[0], dtype=torch.bool)
    kept_set[kept] = True
    dropped = found["rows"][~kept_set[found["rows"]]]
    shortened, keep, vkeep = shorten(kwargs, kept, dropped)
    return found, facts, shortened, keep, vkeep


def run_preflight(probe, module, kwargs):
    """Everything the record needs to trust the drop, before any frame is decoded."""
    import torch

    from dw.sparse_attention import build_tile_map

    names = (
        "hidden_states",
        "position_ids",
        "token_tags",
        "timestep_indices",
        "video_indices",
        "audio_indices",
        "text_indices",
    )
    probe.check(
        "layout_in_kwargs",
        all(n in kwargs for n in names),
        missing=[n for n in names if n not in kwargs],
    )
    probe.check(
        "return_dict_false",
        kwargs.get("return_dict") is False,
        return_dict=kwargs.get("return_dict"),
    )
    pos = kwargs["position_ids"]
    seq = pos.shape[0]
    found = find_reference_video(pos, kwargs["video_indices"])
    frames = probe.pixels.shape[1] if probe.pixels is not None else None
    expected_latents = None if frames is None else 5 * ((frames - 5) // 17) + 2
    gh, gw = found["grid"]
    rows = found["rows"].numel()
    probe.check(
        "video_1_found",
        rows == found["latent_frames"] * gh * gw
        and found["latent_frames"] == expected_latents,
        rows=rows,
        latent_frames=found["latent_frames"],
        grid=[gh, gw],
        pixel_frames=frames,
        latent_frames_from_17n5=expected_latents,
        image_rows=found["image_rows"],
        sequence=seq,
        video_rows=kwargs["video_indices"].numel(),
        hidden_rows=kwargs["hidden_states"].shape[1],
    )
    device = kwargs["hidden_states"].device
    try:
        build_tile_map(pos, kwargs["token_tags"], device)
        full_tiles = None
    except Exception as e:
        full_tiles = f"{type(e).__name__}: {e}"
    record(
        "preflight",
        check="sparse_tiles_full_layout",
        ok=full_tiles is None,
        reason=full_tiles,
    )

    for share in SHARES:
        _, facts, short, keep, vkeep = layout_plan(probe, kwargs, share)
        new_vid = short["video_indices"].cpu()
        orig_vid = kwargs["video_indices"].cpu()[vkeep]
        same_pos = torch.equal(
            short["position_ids"].cpu()[new_vid], pos.cpu()[orig_vid]
        )
        same_tags = torch.equal(
            short["token_tags"].cpu()[new_vid], kwargs["token_tags"].cpu()[orig_vid]
        )
        same_rows = torch.equal(
            short["hidden_states"].cpu(), kwargs["hidden_states"].cpu()[:, vkeep]
        )
        frame0 = found["rows"][found["frame"] == 0]
        probe.check(
            "drop_rows",
            same_pos and same_tags and same_rows and bool(keep[frame0].all()),
            share=share,
            sequence_before=seq,
            sequence_after=int(keep.sum()),
            video_1_rows_before=rows,
            video_1_rows_after=int(keep[found["rows"]].sum()),
            kept_positions_equal=same_pos,
            kept_tags_equal=same_tags,
            kept_hidden_equal=same_rows,
            frame0_kept=bool(keep[frame0].all()),
            scoring=facts,
        )
        if share == 0.0:
            identical = {
                n: (
                    short[n].dtype == kwargs[n].dtype
                    and short[n].shape == kwargs[n].shape
                    and torch.equal(short[n], kwargs[n])
                )
                for n in names
            }
            probe.check(
                "zero_drop_byte_identical", all(identical.values()), tensors=identical
            )
        elif full_tiles is None:
            try:
                build_tile_map(short["position_ids"], short["token_tags"], device)
                reason = None
            except Exception as e:
                reason = f"{type(e).__name__}: {e}"
            record(
                "preflight",
                check="sparse_tiles_shortened",
                ok=reason is None,
                share=share,
                reason=reason,
            )
            if reason is not None:
                probe.dense = True
    record(
        "preflight",
        check="attention_mode",
        ok=True,
        mode="dense" if probe.dense or full_tiles else "sparse",
    )
    probe.checked = True


def install_drop(probe, module):
    """The drop pre-hook (first in line) and the hook that restores the row count."""
    import torch

    def sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.monotonic()

    def pre(mod, args, kwargs):
        clip = probe.clip
        state = getattr(mod, "_dw_sparse_state", None)
        if probe.dense and state is not None and not state.decided:
            state.decided, state.reason = True, DENSE_REASON
        if not probe.checked:
            run_preflight(probe, mod, kwargs)
        if probe.dense and state is not None and not state.decided:
            state.decided, state.reason = True, DENSE_REASON
        source = kwargs["position_ids"]
        if probe.share == 0.0:
            probe.plan = None
        elif probe.plan is None or probe.plan[0] is not source:
            _, _, short, _, vkeep = layout_plan(probe, kwargs, probe.share)
            probe.plan = (source, short, vkeep, kwargs["hidden_states"].shape[1])
            if clip is not None:
                clip["sequence"] = int(short["position_ids"].shape[0])
        if clip is not None:
            clip.setdefault(
                "first_forward_s", round(time.monotonic() - clip["_start"], 1)
            )
            clip["_t"] = sync()
        if probe.plan is None:
            if clip is not None:
                clip.setdefault("sequence", int(source.shape[0]))
            return None
        _, short, _, _ = probe.plan
        merged = dict(kwargs)
        merged.update(short)
        merged["hidden_states"] = kwargs["hidden_states"][
            :, probe.plan[2].to(kwargs["hidden_states"].device)
        ]
        return args, merged

    def post(mod, args, kwargs, output):
        clip = probe.clip
        if clip is not None:
            clip["denoise_s"] = (
                clip.get("denoise_s", 0.0) + sync() - clip.pop("_t", sync())
            )
            clip["forwards"] = clip.get("forwards", 0) + 1
            state = getattr(mod, "_dw_sparse_state", None)
            mode = (
                "none"
                if state is None
                else ("sparse" if state.reason is None else "dense")
            )
            clip.setdefault("attention", set()).add(mode)
            if state is not None and state.reason:
                clip.setdefault("dense_reasons", set()).add(state.reason)
        if probe.plan is None:
            return None
        _, _, vkeep, full_rows = probe.plan
        video, *rest = output
        restored = video.new_zeros(video.shape[0], full_rows, video.shape[2])
        restored[:, vkeep.to(video.device)] = video
        return (restored, *rest)

    return [
        module.register_forward_pre_hook(pre, with_kwargs=True, prepend=True),
        module.register_forward_hook(post, with_kwargs=True, prepend=True),
    ]


def install_hooks(probe):
    """Put the drop hooks on transformer_ref once dw has configured it (after sparse)."""
    from dw.pipeline_processors import pipeline as dw_pipeline

    original_configure = dw_pipeline.configure_components
    installed = []

    def configure_components(pipeline, *args, **kwargs):
        result = original_configure(pipeline, *args, **kwargs)
        module = getattr(pipeline, "transformer_ref", None)
        if module is not None and module not in installed:
            install_drop(probe, module)
            installed.append(module)
            record(
                "hooks",
                component=type(module).__name__,
                sparse_installed=hasattr(module, "_dw_sparse_state"),
            )
        return result

    dw_pipeline.configure_components = configure_components
    capture_pixels(probe)
    return installed


# ---------------------------------------------------------------- the run


def idle_check(server, token):
    """None when the main server has no running job, else why not to start."""
    request = urllib.request.Request(f"{server}/api/jobs?status=running")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            body = json.loads(response.read().decode("utf-8"))
    except Exception as e:  # unreachable, refused token: not proven idle
        return {"idle": False, "error": f"{type(e).__name__}: {e}"}
    if not isinstance(body, dict) or not isinstance(body.get("jobs"), list):
        return {"idle": False, "error": f"unexpected answer: {str(body)[:200]}"}
    running = [j.get("id") for j in body["jobs"]]
    return {"idle": not running, "running": running, "total": body.get("total")}


def contact_sheet(video, png):
    """SHEET_FRAMES evenly spaced frames, 4 x 3, each labelled with its index."""
    import imageio.v3 as iio
    from PIL import Image, ImageDraw

    frames = iio.imread(str(video), plugin="pyav")
    count = frames.shape[0]
    picks = [round(i * (count - 1) / (SHEET_FRAMES - 1)) for i in range(SHEET_FRAMES)]
    h, w = frames.shape[1] // 2, frames.shape[2] // 2
    sheet = Image.new("RGB", (w * 4, h * 3))
    for slot, index in enumerate(picks):
        tile = Image.fromarray(frames[index]).resize((w, h))
        ImageDraw.Draw(tile).text((6, 4), f"f{index}", fill=(255, 255, 0))
        sheet.paste(tile, ((slot % 4) * w, (slot // 4) * h))
    sheet.save(png)


def new_file(root, before, suffix):
    made = sorted(set(root.rglob(f"*{suffix}")) - before)
    if len(made) != 1:
        raise RuntimeError(f"expected one new {suffix}, found {made}")
    return made[0]


def sface(clip, out_json, outputs):
    """dw's face-drift-check on a clip against the cast still: (median, min, found)."""
    from dw.workflow import workflow_from_file

    before = set(outputs.rglob("*.json"))
    workflow_from_file(str(FACE_CHECK), str(outputs)).run(
        {"video": str(clip), "reference": SUBJECT}, {}
    )
    made = new_file(outputs, before, ".json")
    shutil.copyfile(made, out_json)
    shots = json.loads(made.read_text()).get("measurements") or [{}]
    shot = shots[0]
    return {
        "sface_median": shot.get("similarity_median"),
        "sface_min": shot.get("similarity_min"),
        "faces_found": f"{shot.get('faces_found')}/{shot.get('frames_sampled')}",
    }


def clip_list(only, b_video):
    """Arm A's six clips and the 0 % rerun, then arm B's two."""
    if "A" in only:
        for share in SHARES:
            for seed in A_SEEDS:
                yield "A", share, seed, A_VIDEO, False
        yield "A", 0.0, A_SEEDS[0], A_VIDEO, True
    if "B" in only and b_video:
        for share in (0.0, 0.5):
            yield "B", share, B_SEED, b_video, False


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--server", default="http://localhost:8765")
    parser.add_argument("--only", default="A,B")
    parser.add_argument("--b-video", default=B_VIDEO)
    parser.add_argument("--asset-dir", type=Path, default=None)
    parser.add_argument("--cap-min", type=float, default=120.0)
    args = parser.parse_args()

    began = time.monotonic()
    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    only = set(args.only.split(","))
    state = {
        "template": str(TEMPLATE.relative_to(REPO)),
        "subject": SUBJECT,
        "a_video": A_VIDEO,
        "shares": SHARES,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "clips": [],
    }

    def save():
        (out / "probe.json").write_text(json.dumps(state, indent=2, default=str))

    from dw.assets import activate_asset_dir, resolve_asset_reference

    if args.asset_dir:
        activate_asset_dir(str(args.asset_dir.expanduser().resolve()))
    try:
        prompt_a = a2_prompt()
        for ref in (SUBJECT, A_VIDEO):
            resolve_asset_reference(ref)
    except Exception as e:
        state["stopped"] = f"{type(e).__name__}: {e}"
        record("stopped", reason=state["stopped"])
        save()
        return 3
    state["prompt_a"] = prompt_a
    b_video = args.b_video
    try:
        state["b_video_file"] = str(resolve_asset_reference(b_video))
        state["prompt_b"] = B_PROMPT
    except Exception as e:
        state["b_skipped"] = f"{b_video} does not resolve: {e}"
        record("arm_b_skipped", reason=state["b_skipped"])
        b_video = None

    # Immediately before the model loads: the main server must have no running job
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
    probe = Probe()
    install_hooks(probe)
    outputs = out / "dw-outputs"
    workflow = workflow_from_file(str(TEMPLATE), str(outputs))
    pipelines = {}

    for arm, share, seed, video, rerun in clip_list(only, b_video):
        name = f"{arm}-d{round(share * 100)}-s{seed}" + ("-rerun" if rerun else "")
        if time.monotonic() - began > args.cap_min * 60:
            state["capped"] = f"stopped before {name}: {args.cap_min:.0f} min passed"
            record("capped", reason=state["capped"])
            break
        row = {"name": name, "arm": arm, "share": share, "seed": seed, "video": video}
        probe.share, probe.plan = share, None
        probe.clip = {"_start": time.monotonic()}
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        before = set(outputs.rglob("*.mp4")) if outputs.exists() else set()
        try:
            workflow.run(
                {
                    "prompt": prompt_a if arm == "A" else B_PROMPT,
                    "subject": SUBJECT,
                    "motion": video,
                    "seed": seed,
                    "attention_backend": "sparse",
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
        row.update(counters)
        if torch.cuda.is_available():
            row["peak_reserved_gib"] = round(
                torch.cuda.max_memory_reserved() / 2**30, 2
            )
        expected = "dense" if probe.dense else "sparse"
        row["mode_ok"] = row.get("attention") == {expected}
        probe.clip = None
        if arm == "A" and "clip" in row:
            try:
                row.update(
                    sface(out / row["clip"], out / f"{name}.sface.json", outputs)
                )
            except Exception as e:
                row["sface_error"] = f"{type(e).__name__}: {e}"
        state["preflight"] = probe.preflight
        state["mode"] = expected
        state["clips"].append(row)
        record("clip", **row)
        save()
    state["elapsed_min"] = round((time.monotonic() - began) / 60, 1)
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
