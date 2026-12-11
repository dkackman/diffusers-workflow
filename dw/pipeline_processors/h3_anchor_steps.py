"""The MiniMax-H3 latent statistics anchor step dw puts after `after_denoise`.

What the anchor is, and where the step goes, is dw/pipeline_processors/h3_anchor.py,
which inserts it. This module imports diffusers when it loads, so nothing imports
it at module level - `h3_anchor.anchor_block()` imports it on first use.
"""

import logging

import numpy as np
import torch
from diffusers.models import AutoencoderKLMiniMaxH3
from diffusers.modular_pipelines.minimax_h3 import encoders
from diffusers.modular_pipelines.modular_pipeline import ModularPipelineBlocks
from diffusers.modular_pipelines.modular_pipeline_utils import (
    ComponentSpec,
    InputParam,
    OutputParam,
)

from .h3_anchor_stats import (
    anchor_hf_energy,
    channel_statistics,
    match_channel_contrast,
    match_channel_statistics,
)
from .h3_guide_steps import fit_guide_frames
from .h3_rules import (
    ANCHOR_MODE_CONTRAST,
    LATENT_ANCHOR_INPUT,
    LATENT_ANCHOR_MODE_INPUT,
    LATENT_ANCHOR_STRENGTH_INPUT,
    snap_guide_length,
)

logger = logging.getLogger("dw")


def encode_anchor(components, frames, height, width):
    """`frames` ((n, h, w, 3) uint8) encoded on the (height, width) canvas the
    way a guide is: covered and centre-cropped onto it, cut to a whole-latent
    length, and VAE-encoded into the normalized latent space the generated
    latents live in."""
    frames = frames[: snap_guide_length(frames.shape[0])]
    pixels = fit_guide_frames(frames, height, width)
    pixels = torch.from_numpy(np.ascontiguousarray(pixels))
    device = components._execution_device
    # Through the module, so the encode is the one installed when it runs
    return encoders.encode_vae_condition(
        components.vae,
        pixels.to(device).permute(3, 0, 1, 2)[None],
        components.pixel_mean,
        components.pixel_std,
        components.keyframe_encode_seed,
    )


def anchor_statistics(components, frames, height, width):
    """(mean, std) per latent channel of `frames` encoded as `encode_anchor`
    does - what the `full` mode matches."""
    return channel_statistics(encode_anchor(components, frames, height, width))


def anchor_contrast_statistics(components, frames, height, width):
    """(std, high-frequency energy) per latent channel of `frames` encoded as
    `encode_anchor` does - what the `contrast` mode (#1814)
    holds a render to."""
    encoded = encode_anchor(components, frames, height, width)
    _, std = channel_statistics(encoded)
    return std, anchor_hf_energy(encoded)


class DwH3LatentAnchorStep(ModularPipelineBlocks):
    model_name = "minimax-h3"
    # Without this input the step is a pass-through (its own decision,
    # below), so the block narrator leaves it unnamed - no anchor phase in a
    # log that never asked for one (#1181). The narrator still runs it
    idle_without = LATENT_ANCHOR_INPUT

    @property
    def description(self):
        return (
            "dw: rescales each channel of the unpacked video latents to the mean and std of `latent_anchor`'s "
            "latent - the anchor clip VAE-encoded on the canvas - before decode. Audio is untouched. Does "
            "nothing without `latent_anchor`. `latent_anchor_mode` 'contrast' keeps the mean and only "
            "shrinks contrast and detail to the anchor's (measured on the narrated take, for 30 s or less "
            "between resets)."
        )

    @property
    def expected_components(self):
        return [ComponentSpec("vae", AutoencoderKLMiniMaxH3)]

    @property
    def inputs(self):
        return [
            InputParam(name="latents", type_hint=torch.Tensor, required=True),
            InputParam(
                name=LATENT_ANCHOR_INPUT,
                default=None,
                description=(
                    "Video frames, (n, h, w, 3) uint8, whose per-channel latent mean and std the generated "
                    "video latent is rescaled to before decode."
                ),
            ),
            InputParam(
                name=LATENT_ANCHOR_STRENGTH_INPUT,
                default=None,
                description=(
                    "How far the rescale goes, a number in [0, 1]: 1 (or unset) is the full per-channel "
                    "match, 0 leaves the latent alone."
                ),
            ),
            InputParam(
                name=LATENT_ANCHOR_MODE_INPUT,
                default=None,
                description=(
                    "What the rescale does: 'full' (or unset) matches each channel's mean and "
                    "std; 'contrast' keeps the mean, only ever shrinks std to the anchor's, and damps 3x3 "
                    "high-frequency energy down to the anchor's, so detail does not grow. Measured on the "
                    "narrated take, for 30 s or less between resets."
                ),
            ),
            InputParam(name="height", type_hint=int, required=True),
            InputParam(name="width", type_hint=int, required=True),
        ]

    @property
    def intermediate_outputs(self):
        return [OutputParam("latents", type_hint=torch.Tensor)]

    @torch.no_grad()
    def __call__(self, components, state):
        block_state = self.get_block_state(state)
        frames = getattr(block_state, LATENT_ANCHOR_INPUT)
        if frames is None:
            return components, state
        strength = getattr(block_state, LATENT_ANCHOR_STRENGTH_INPUT, None)
        strength = 1.0 if strength is None else float(strength)
        mode = getattr(block_state, LATENT_ANCHOR_MODE_INPUT, None)
        if mode == ANCHOR_MODE_CONTRAST:
            std, energy = anchor_contrast_statistics(
                components, frames, block_state.height, block_state.width
            )
            block_state.latents = match_channel_contrast(
                block_state.latents, std, energy, strength
            )
        else:
            mean, std = anchor_statistics(
                components, frames, block_state.height, block_state.width
            )
            block_state.latents = match_channel_statistics(
                block_state.latents, mean, std, strength
            )
        self.set_block_state(state, block_state)
        return components, state


__all__ = [
    "DwH3LatentAnchorStep",
    "anchor_contrast_statistics",
    "anchor_statistics",
    "encode_anchor",
]
