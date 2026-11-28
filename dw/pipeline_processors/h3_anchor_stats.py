"""The latent statistics arithmetic behind MiniMax-H3's `latent_anchor`
(dw/pipeline_processors/h3_anchor.py, which re-exports these names): a (B, C, T,
H, W) latent's per-channel mean, std and high-frequency energy, and the rescale
of one latent onto another's statistics (`full`) or its contrast (`contrast`). The block (`h3_anchor_steps.py`) reads them from here, so
the block never imports its importer - the layering `h3_mask_cells.py` set.
Torch only: no diffusers.
"""

import torch

# The floor a generated channel's std is held to, so a flat channel is moved
# onto the anchor's mean rather than divided by zero
STD_FLOOR = 1e-6
# The floor a generated channel's high-frequency energy is held to in the
# `contrast` mode's damping ratio, so a flat channel is left alone
ENERGY_FLOOR = 1e-12
# The dims a (batch, channel, frames, height, width) latent is reduced over
CHANNEL_DIMS = (0, 2, 3, 4)


def channel_statistics(latents):
    """(mean, std) per channel of a (B, C, T, H, W) latent, each shaped
    (1, C, 1, 1, 1), in float32 - over every batch item and latent position."""
    values = latents.to(torch.float32)
    mean = values.mean(dim=CHANNEL_DIMS, keepdim=True)
    std = values.std(dim=CHANNEL_DIMS, keepdim=True, unbiased=False)
    return mean, std


def match_channel_statistics(latents, anchor_mean, anchor_std, strength=1.0):
    """`latents` (B, C, T, H, W) rescaled per channel to `anchor_mean` and
    `anchor_std`: `(x - mean_x) / std_x * std_a + mean_a`, computed in float32
    and returned in the latent's own dtype and device.

    `strength` in [0, 1] blends the match with the input, `x + strength *
    (matched - x)`: 1 is the full match, 0 returns `latents` itself."""
    if strength == 0:
        return latents
    if latents.dim() != 5:
        raise ValueError(
            f"latent_anchor works on a (batch, channel, frames, height, width) "
            f"video latent, got shape {tuple(latents.shape)}"
        )
    values = latents.to(torch.float32)
    mean, std = channel_statistics(values)
    anchor_mean = anchor_mean.to(values.device, torch.float32).reshape(1, -1, 1, 1, 1)
    anchor_std = anchor_std.to(values.device, torch.float32).reshape(1, -1, 1, 1, 1)
    if anchor_mean.shape[1] != values.shape[1]:
        raise ValueError(
            f"latent_anchor has {anchor_mean.shape[1]} latent channels and the "
            f"render {values.shape[1]}"
        )
    matched = (values - mean) / std.clamp_min(STD_FLOOR) * anchor_std + anchor_mean
    if strength != 1.0:
        matched = values + strength * (matched - values)
    return matched.to(latents.dtype)


def _high_pass(values):
    """The 3x3 high-pass of a float32 (B, C, T, H, W) latent, per latent frame:
    `x - avg_pool3x3(replicate_pad(x))` (the `_detail` pattern of
    chain_look.py, on latent channels), centred per channel so removing any
    share of it leaves the channel's mean where it was."""
    batch, channels, frames, height, width = values.shape
    planes = values.permute(0, 2, 1, 3, 4).reshape(
        batch * frames, channels, height, width
    )
    padded = torch.nn.functional.pad(planes, (1, 1, 1, 1), mode="replicate")
    blurred = torch.nn.functional.avg_pool2d(padded, 3, stride=1)
    detail = (planes - blurred).reshape(batch, frames, channels, height, width)
    detail = detail.permute(0, 2, 1, 3, 4)
    return detail - detail.mean(dim=CHANNEL_DIMS, keepdim=True)


def anchor_hf_energy(latents):
    """The high-frequency energy per channel of a (B, C, T, H, W) latent,
    shaped (1, C, 1, 1, 1), in float32: the mean square of its per-frame 3x3
    high-pass, over every batch item and latent position. The `contrast`
    anchor mode damps a render's down to its anchor's."""
    detail = _high_pass(latents.to(torch.float32))
    return detail.square().mean(dim=CHANNEL_DIMS, keepdim=True)


def match_channel_contrast(latents, anchor_std, anchor_energy, strength=1.0):
    """`latents` (B, C, T, H, W) held to the anchor's contrast and detail per
    channel without moving its mean (the `contrast` anchor mode, #1814,
    experimental), in float32 and returned in the latent's own dtype:

    1. std only shrinks - a channel above `anchor_std` is scaled about its own
       mean down to it; one at or below it is left alone;
    2. high-frequency damping, after the std step - the per-frame 3x3
       high-pass `hp` is scaled by `r = min(1, sqrt(E_a / E_x))`, its energy
       over the anchor's `anchor_energy` (`anchor_hf_energy`); a channel
       already at or below the anchor's is left alone.

    `strength` in [0, 1] blends the result with the input, `x + strength *
    (result - x)`, as `match_channel_statistics` does."""
    if strength == 0:
        return latents
    if latents.dim() != 5:
        raise ValueError(
            f"latent_anchor works on a (batch, channel, frames, height, width) "
            f"video latent, got shape {tuple(latents.shape)}"
        )
    values = latents.to(torch.float32)
    anchor_std = anchor_std.to(values.device, torch.float32).reshape(1, -1, 1, 1, 1)
    anchor_energy = anchor_energy.to(values.device, torch.float32).reshape(
        1, -1, 1, 1, 1
    )
    if anchor_std.shape[1] != values.shape[1]:
        raise ValueError(
            f"latent_anchor has {anchor_std.shape[1]} latent channels and the "
            f"render {values.shape[1]}"
        )
    mean, std = channel_statistics(values)
    scale = (anchor_std / std.clamp_min(STD_FLOOR)).clamp_max(1.0)
    shrunk = torch.where(scale < 1.0, (values - mean) * scale + mean, values)
    detail = _high_pass(shrunk)
    energy = detail.square().mean(dim=CHANNEL_DIMS, keepdim=True)
    ratio = (anchor_energy / energy.clamp_min(ENERGY_FLOOR)).sqrt().clamp_max(1.0)
    damped = torch.where(ratio < 1.0, shrunk - (1.0 - ratio) * detail, shrunk)
    if strength != 1.0:
        damped = values + strength * (damped - values)
    return damped.to(latents.dtype)
