"""The keyframe pack block for MiniMax-H3 ref2va (#2017 stage B, #2033):
EXPERIMENTAL, behind DW_EXPERIMENTAL_REMAKE_KEYFRAMES.

Adapted from Viggle AI's Remake inference code (`inference/sample.py`),
Copyright Viggle AI, licensed under the Apache License, Version 2.0
(http://www.apache.org/licenses/LICENSE-2.0). Viggle packs each keyframe still
as a condition row block at its frame's rotary time and holds it through the
early, high-sigma steps only. Changed here: the rows are packed after diffusers'
`MiniMaxH3PrepareConditionLatentsStep` and `prepare_latents`, so the request
generator's draws - the target noise at a seed - are the same with and without
keyframes; each keyframe's noise is drawn from its own generator; and the rows
are held while sigma > `keyframe_until`, where Viggle holds while sigma >= it.

`DwH3KeyframePackStep` runs after `prepare_latents_ref2va`. Each keyframe still
is fitted to the canvas, VAE-encoded the way a guide is
(`DwH3GuideLayoutStep._encode_pixels`), noised to the keyframe level from a
generator seeded `keyframe_encode_seed + i`, and spliced in after the
reference and guide rows (`append_ref2va_guide_rows`) at the target's (h, w)
grid and rotary time `origin + _ROPE_FRAME_RESCALE * frame`, `origin` being
the time of the target's first row. They become condition rows: held at the
condition timestep, never stepped, never decoded. The block leaves
`[(start, count, until)]` under KEYFRAME_RELEASE_ROWS, which the windowed loop
denoiser reads to drop the rows from the forward once sigma <= until
(`h3_keyframes.released_rows`).

The rules and names are h3_keyframes.py, which imports no diffusers; this
module does, so it is imported on first use (`insert_keyframe_pack`).
"""

import logging

import numpy as np
import torch
from diffusers.models import AutoencoderKLMiniMaxH3
from diffusers.modular_pipelines.minimax_h3 import before_denoise
from diffusers.modular_pipelines.modular_pipeline import ModularPipelineBlocks
from diffusers.modular_pipelines.modular_pipeline_utils import (
    ComponentSpec,
    InputParam,
    OutputParam,
)

from .h3_guide_steps import (
    _PACKED,
    DwH3GuideLayoutStep,
    append_ref2va_guide_rows,
    fit_guide_frames,
)
from .h3_rules import REFINE_WINDOWS_INPUT
from .h3_keyframes import (
    DEFAULT_KEYFRAME_UNTIL,
    KEYFRAME_RELEASE_ROWS,
    KEYFRAME_UNTIL_INPUT,
    KEYFRAMES_INPUT,
    keyframe_refusal,
)

logger = logging.getLogger("dw")

KEYFRAME_PACK_BLOCK = "dw_keyframe_pack"
# The block goes in right after this one, in every ref2va core-denoise sequence
PACK_AFTER = "prepare_latents_ref2va"


def keyframe_positions(position_ids, video_indices, num_condition_rows, rows, frame):
    """`(rows, 3)` rotary positions for one keyframe at pixel `frame`: the
    (h, w) of the target's first latent frame, at time `origin +
    _ROPE_FRAME_RESCALE * frame`, `origin` the time of the target's first row.
    The target rows are frame-major, so its first `rows` rows are one frame."""
    target = position_ids[video_indices[num_condition_rows:]]
    positions = target[:rows].clone()
    origin = float(target[0, 0])
    positions[:, 0] = origin + before_denoise._ROPE_FRAME_RESCALE * frame
    return positions


def keyframe_noise(shape, seed):
    """A keyframe's own noise, from a CPU generator seeded `seed` - never the
    request generator, so the draws the target noise comes from are left
    alone, and the same seed gives the same noise on every device."""
    generator = torch.Generator("cpu").manual_seed(int(seed))
    return torch.randn(shape, generator=generator, dtype=torch.float32)


def keyframe_pixels(image, height, width):
    """One keyframe still as `(1, height, width, 3)` uint8, fitted to the
    canvas as a guide clip is."""
    if hasattr(image, "convert"):
        image = image.convert("RGB")
    # A copy: a PIL image's array is read-only, which torch.from_numpy warns about
    frames = np.array(image, dtype=np.uint8, order="C")[None]
    return np.ascontiguousarray(fit_guide_frames(frames, height, width))


class DwH3KeyframePackStep(ModularPipelineBlocks):
    """`keyframes` packed as condition rows after the ref2va reference and
    guide rows; a no-op without them."""

    model_name = "minimax-h3"

    @property
    def description(self):
        return (
            "dw (experimental): `keyframes` - up to four stills, each VAE-encoded and packed as condition rows "
            "at its frame's rotary time, held while sigma > `keyframe_until`. Nothing without `keyframes`."
        )

    @property
    def expected_components(self):
        return [ComponentSpec("vae", AutoencoderKLMiniMaxH3)]

    @property
    def inputs(self):
        return [
            InputParam(name=KEYFRAMES_INPUT, type_hint=list, default=None),
            InputParam(
                name=KEYFRAME_UNTIL_INPUT,
                type_hint=float,
                default=DEFAULT_KEYFRAME_UNTIL,
            ),
            InputParam(name="latents", type_hint=torch.Tensor, default=None),
            InputParam(name="height", type_hint=int, default=None),
            InputParam(name="width", type_hint=int, default=None),
            InputParam(name="num_frames", type_hint=int, default=None),
            InputParam(name="num_condition_video_rows", type_hint=int, default=0),
            InputParam(name=REFINE_WINDOWS_INPUT, type_hint=dict, default=None),
        ] + [InputParam(name=name, default=None) for name in _PACKED]

    @property
    def intermediate_outputs(self):
        return [
            OutputParam("latents", type_hint=torch.Tensor),
            OutputParam("num_condition_video_rows", type_hint=int),
            OutputParam(KEYFRAME_RELEASE_ROWS, type_hint=list),
        ]

    @torch.no_grad()
    def __call__(self, components, state):
        keyframes = state.get(KEYFRAMES_INPUT) or []
        if not keyframes:
            return components, state
        until = state.get(KEYFRAME_UNTIL_INPUT)
        until = DEFAULT_KEYFRAME_UNTIL if until is None else float(until)
        num_frames = state.get("num_frames")
        problem = keyframe_refusal(
            {
                KEYFRAMES_INPUT: list(keyframes),
                KEYFRAME_UNTIL_INPUT: until,
                REFINE_WINDOWS_INPUT: state.get(REFINE_WINDOWS_INPUT),
            },
            ref2va=True,
            num_frames=num_frames,
        )
        if problem:
            raise ValueError(problem)
        device = components._execution_device
        height, width = state.get("height"), state.get("width")
        latents = state.get("latents")
        start = state.get("num_condition_video_rows")
        layout = tuple(state.get(name).cpu() for name in _PACKED) + (start,)
        rows = []
        for index, keyframe in enumerate(keyframes):
            pixels = keyframe_pixels(keyframe["image"], height, width)
            encoded = DwH3GuideLayoutStep._encode_pixels(
                components, torch.from_numpy(pixels), device
            )
            noise = keyframe_noise(
                encoded.shape, components.keyframe_encode_seed + index
            ).to(device)
            noised = components.scheduler.scale_noise(
                encoded.to(device), torch.tensor(components.keyframe_noise_aug), noise
            )
            packed = before_denoise.patchify_video_latents(
                noised, components.patch_size
            )
            positions = keyframe_positions(
                layout[0], layout[2], layout[5], packed.shape[0], keyframe["frame"]
            )
            layout = append_ref2va_guide_rows(layout, positions, components.video_tag)
            rows.append(packed.to(latents.dtype))
            logger.info(
                f"Keyframe {index}: frame {keyframe['frame']}, {packed.shape[0]} rows, "
                f"held while sigma > {until}"
            )
        rows = torch.cat(rows)
        state.set(
            "latents",
            torch.cat([latents[:start], rows.to(latents.device), latents[start:]]),
        )
        for name, value in zip(_PACKED, layout):
            state.set(name, value.to(device))
        state.set("num_condition_video_rows", layout[5])
        state.set(KEYFRAME_RELEASE_ROWS, [(start, rows.shape[0], until)])
        return components, state


def insert_keyframe_pack(pipeline):
    """Put `DwH3KeyframePackStep` after `prepare_latents_ref2va` in every
    ref2va core-denoise sequence. Idempotent; returns whether any has it."""
    from .h3_hold import core_denoise_sequences

    inserted = False
    for prefix, sequence in core_denoise_sequences(pipeline):
        names = list(sequence.sub_blocks)
        name, after = prefix + KEYFRAME_PACK_BLOCK, prefix + PACK_AFTER
        if name not in names and after in names:
            sequence.sub_blocks.insert(
                name, DwH3KeyframePackStep(), names.index(after) + 1
            )
        inserted = inserted or name in sequence.sub_blocks
    return inserted


def takes_keyframes(pipeline):
    """Whether any of the pipeline's core-denoise sequences packs keyframes."""
    from .h3_hold import core_denoise_sequences

    return any(
        prefix + KEYFRAME_PACK_BLOCK in sequence.sub_blocks
        for prefix, sequence in core_denoise_sequences(pipeline)
    )
