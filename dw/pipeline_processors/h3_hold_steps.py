"""MiniMax-H3 audio hold and refine: the three blocks dw puts into the denoise
graph, and the arithmetic they run.

What the blocks do, and where they go, is dw/pipeline_processors/h3_hold.py,
which puts them in. They live here, at module level, rather than in a factory
inside h3_hold (#790): a class defined in a function body is counted into that
function, and the factory read as one 261-line function to the ratchet. This
module imports diffusers when it loads, so nothing imports it at module level -
`h3_hold.blocks()` imports it on first use, and validation, which imports
h3_hold and h3_guides, still never loads a modular pipeline.

The rows and sigmas are here too, not in h3_hold, because the blocks call them
and h3_hold imports this module: a helper left behind would make the import a
cycle. The guide blocks (dw/pipeline_processors/h3_guide_steps.py) encode a
guide's audio through `encode_audio_span` here, which this module never
imports back.

The windowed refine's layout block (`DwH3LongRefineLayoutStep`) and the
sequence arithmetic of one window and of a gated guide (`window_rows`,
`window_inputs`, `without_rows`) live here as well; the loop that calls them
is dw/pipeline_processors/h3_windows.py.
"""

import dataclasses
import logging

import torch
from diffusers.models.modeling_utils import get_parameter_dtype
from diffusers.modular_pipelines.minimax_h3.before_denoise import (
    MiniMaxH3PrepareLayoutStep,
    MiniMaxH3SetTimestepsStep,
    align_num_frames,
    patchify_video_latents,
)
from diffusers.modular_pipelines.minimax_h3.before_encoder import (
    MiniMaxH3Ref2VASetupStep,
)
from diffusers.modular_pipelines.minimax_h3.decoders import MiniMaxH3VideoDecodeStep
from diffusers.modular_pipelines.minimax_h3.encoders import (
    MiniMaxH3Ref2VAReferenceEncoderStep,
)
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
    MINIMAX_H3_AUDIO_LATENTS_PER_SECOND,
)
from diffusers.modular_pipelines.minimax_h3.references import MiniMaxH3AudioReference
from diffusers.modular_pipelines.modular_pipeline import (
    ModularPipelineBlocks,
    PipelineState,
)
from diffusers.modular_pipelines.modular_pipeline_utils import InputParam, OutputParam
from diffusers.utils.torch_utils import randn_tensor

from .placement import held_on_device
from .h3_rules import (
    HELD_AUDIO_OUTPUT,
    HELD_AUDIO_RATE_OUTPUT,
    HELD_LATENTS_OUTPUT,
    HELD_ROWS,
    HOLD_AUDIO_INPUT,
    HYBRID_WINDOWS_INPUT,
    REFINE_WINDOWS_INPUT,
    lifts_duration_ceiling,
    REFINE_NOISE,
    REFINE_ROW_NOISE,
    REFINE_SIGMAS_INPUT,
    REFINE_STRENGTH_INPUT,
    REFINE_TILES_INPUT,
)

logger = logging.getLogger("dw")

# Encoded silence pads a track shorter than the video: this many latents of zeros
# are encoded and the middle one taken, clear of any edge effect of the VAE's
SILENCE_LATENTS = 4


def refine_sigmas(strength, num_points, shift):
    """The refine schedule: σ₀ = `strength`, then `num_points` points in all down
    to 0, linear in the unshifted coordinate u and mapped through the scheduler's
    shift σ = shift·u / (1 + (shift−1)·u) - the spacing `set_timesteps` gives a
    full grid, which `set_timesteps(sigmas=...)` does not apply itself.

    Raises:
        ValueError: If `strength` is not in (0, 1] or `num_points` is below 2.
            At 1 the schedule is the stock full grid - a regional edit that
            regenerates its region from noise; which callers may pass 1 is
            `h3_rules.refine_problems`'s rule
    """
    if isinstance(strength, bool) or not isinstance(strength, (int, float)):
        raise ValueError(f"refine_strength must be a number, got {strength!r}")
    if not 0 < strength <= 1:
        raise ValueError(f"refine_strength must be in (0, 1], got {strength}")
    if num_points is None or num_points < 2:
        raise ValueError(
            f"refine_strength needs num_inference_steps of 2 or more, got {num_points}"
        )
    shift = float(shift)
    start = strength / (shift - (shift - 1) * strength)
    sigmas = shifted_sigma_grid(num_points, shift, start)
    sigmas[0], sigmas[-1] = strength, 0.0
    return sigmas.float()


SHIFT_PROVIDED_SIGMAS = "shift_provided_sigmas"


def set_verbatim_sigmas(scheduler, sigmas, device):
    """`scheduler.set_timesteps(sigmas=...)` with the list taken as given.

    The refine schedule is finished - `refine_sigmas` shifts it, and an explicit
    list is the caller's own - so the scheduler must not shift it again.
    diffusers' H3 scheduler decides that from its `shift_provided_sigmas`
    config: unset meant verbatim until 0.44.0, where unset is refused and a
    checkpoint may ship it true. It is held false for this one call and put
    back, since the scheduler is cached and a stock run reads it afterwards.
    A scheduler without the key (diffusers before it existed) is verbatim
    already."""
    config = getattr(scheduler, "config", None)
    before = config.get(SHIFT_PROVIDED_SIGMAS) if config is not None else False
    if config is None or SHIFT_PROVIDED_SIGMAS not in config or before is False:
        scheduler.set_timesteps(sigmas=sigmas, device=device)
        return
    scheduler.register_to_config(**{SHIFT_PROVIDED_SIGMAS: False})
    try:
        scheduler.set_timesteps(sigmas=sigmas, device=device)
    finally:
        scheduler.register_to_config(**{SHIFT_PROVIDED_SIGMAS: before})


def explicit_sigmas(points, strength):
    """A caller's own `refine_sigmas` schedule as the float32 tensor
    `set_timesteps(sigmas=...)` takes, used verbatim - no shift is applied.
    Its first point is pinned to `strength` and its last to 0, the values
    `h3_rules.refine_problems` already held them to within SIGMA_TOLERANCE,
    so the re-noise and the schedule start from the same sigma.

    Raises:
        ValueError: If `points` has fewer than 2 points
    """
    sigmas = torch.tensor([float(point) for point in points], dtype=torch.float64)
    if sigmas.numel() < 2:
        raise ValueError(f"refine_sigmas needs at least 2 points, got {sigmas.numel()}")
    sigmas[0], sigmas[-1] = float(strength), 0.0
    return sigmas.float()


def shifted_sigma_grid(num_points, shift, start=1.0):
    """`num_points` sigmas, float64, linear in the unshifted coordinate u from
    `start` down to 0 and mapped through σ = shift·u / (1 + (shift−1)·u). At
    `start` 1 this is the grid stock `set_timesteps(num_inference_steps)` builds -
    the copy `refine_sigmas` rests on, pinned against it by
    tests/test_h3_refine.py."""
    shift = float(shift)
    u = torch.linspace(start, 0.0, int(num_points), dtype=torch.float64)
    return shift * u / (1 + (shift - 1) * u)


def as_channels_samples(waveform):
    """A waveform as a float32 `(channels, samples)` tensor - a bare mono
    `(samples,)` one gains its channel axis."""
    waveform = torch.as_tensor(waveform).float()
    if waveform.ndim == 1:
        waveform = waveform[None]
    return waveform


def fit_samples(waveform, num_samples):
    """Crop a `(channels, samples)` waveform to `num_samples`, or pad it with
    silence to that length."""
    missing = num_samples - waveform.shape[-1]
    if missing <= 0:
        return waveform[..., :num_samples]
    return torch.nn.functional.pad(waveform, (0, missing))


def fit_latents(latents, num_latents, silence):
    """Crop `(channels, n, C)` audio latents to `num_latents` per channel, or pad
    them with `silence` - one `(channels, 1, C)` latent of encoded silence,
    repeated."""
    missing = num_latents - latents.shape[1]
    if missing <= 0:
        return latents[:, :num_latents]
    padding = silence.to(latents.dtype).expand(-1, missing, -1)
    return torch.cat([latents, padding], dim=1)


def encode_audio_latents(encoder, components, waveform):
    """`(channels, n, C)` normalized audio latents of a VAE-rate stereo waveform,
    through `encoder` - a MiniMaxH3Ref2VAReferenceEncoderStep, whose soundtrack
    encode takes the posterior mode."""
    sub_state = PipelineState()
    sub_state.set(
        "normalized_references",
        [
            MiniMaxH3AudioReference(
                audio=waveform, sample_rate=components.audio_sampling_rate
            )
        ],
    )
    _, sub_state = encoder(components, sub_state)
    rows = sub_state.get("audio_condition_latents")[0]
    return rows.reshape(components.audio_channels, -1, components.audio_latent_channels)


def encode_audio_span(encoder, components, waveform, num_latents):
    """`(channels, num_latents, C)` latents of a VAE-rate stereo waveform: cut or
    padded with silence to `num_latents` latents of samples, encoded, and any
    latent the encode falls short by filled with encoded silence."""
    samples_per_latent = (
        components.audio_sampling_rate // MINIMAX_H3_AUDIO_LATENTS_PER_SECOND
    )
    waveform = fit_samples(waveform, num_latents * samples_per_latent)
    latents = encode_audio_latents(encoder, components, waveform)
    if latents.shape[1] >= num_latents:
        return fit_latents(latents, num_latents, None)
    silence = encode_audio_latents(
        encoder, components, torch.zeros(2, SILENCE_LATENTS * samples_per_latent)
    )
    middle = silence.shape[1] // 2
    return fit_latents(latents, num_latents, silence[:, middle : middle + 1])


def row_timestep_plan(block_state, device, condition_video_timestep):
    """The row-timestep plan `set_timesteps` builds, over the state's
    `timesteps` and `audio_timesteps`, with the conditioning video rows at
    `condition_video_timestep(timestep)` and the reference audio rows clean
    (1.0) - stock pins the video ones at max(t, keyframe_noise_aug)."""
    return [
        tuple(
            tensor.to(device)
            for tensor in MiniMaxH3SetTimestepsStep.build_row_timesteps(
                block_state.video_indices,
                block_state.audio_indices,
                block_state.num_condition_video_rows,
                block_state.num_condition_audio_rows,
                block_state.text_indices.numel(),
                float(timestep),
                float(audio_timestep),
                condition_video_timestep(float(timestep)),
                1.0,
            )
        )
        for timestep, audio_timestep in zip(
            block_state.timesteps, block_state.audio_timesteps
        )
    ]


@dataclasses.dataclass
class EncodedAudioReference(MiniMaxH3AudioReference):
    """A `hold_audio` reference carrying `latents`, the hold block's own
    `(channels, num_latents, C)` encode of it from an earlier run on the same
    target, which the block then writes in place of encoding again. The tiled
    refine (dw/pipeline_processors/h3_tiles.py) hands every tile after the
    first one of these, built by `h3_hold.encoded_hold_audio`."""

    latents: torch.Tensor | None = None

    @classmethod
    def of(cls, reference, latents):
        fields = {
            f.name: getattr(reference, f.name) for f in dataclasses.fields(reference)
        }
        fields["latents"] = latents
        return cls(**fields)


class DwH3HoldAudioStep(ModularPipelineBlocks):
    model_name = "minimax-h3"

    def __init__(self):
        super().__init__()
        # Called, not copied: the encode a Ref2VA soundtrack reference takes
        self._encoder = MiniMaxH3Ref2VAReferenceEncoderStep()

    @property
    def description(self):
        return (
            "dw: holds `hold_audio` as the target soundtrack - encodes it like a Ref2VA soundtrack reference, "
            "writes it over the target audio rows and widens `num_condition_audio_rows` over them, so the "
            "denoiser treats it as clean conditioning. Does nothing without `hold_audio`."
        )

    @property
    def inputs(self):
        return [
            InputParam(
                name=HOLD_AUDIO_INPUT,
                type_hint=MiniMaxH3AudioReference,
                default=None,
                description="The soundtrack to generate the video to, as a MiniMaxH3AudioReference.",
            ),
            InputParam(name="audio_latents", type_hint=torch.Tensor, required=True),
            InputParam(name="num_audio_latents", type_hint=int, required=True),
            InputParam(name="num_condition_audio_rows", type_hint=int, default=0),
            InputParam(name="num_frames", type_hint=int, required=True),
        ]

    @property
    def intermediate_outputs(self):
        return [
            OutputParam("audio_latents", type_hint=torch.Tensor),
            OutputParam("num_condition_audio_rows", type_hint=int),
            OutputParam(HELD_ROWS, type_hint=int),
            OutputParam(HELD_AUDIO_OUTPUT, type_hint=torch.Tensor),
            OutputParam(HELD_AUDIO_RATE_OUTPUT, type_hint=int),
            OutputParam(
                HELD_LATENTS_OUTPUT,
                type_hint=torch.Tensor,
                description=(
                    "The encode of the held track, `(channels, num_latents, C)`: handed back through an "
                    "EncodedAudioReference, the block writes it instead of encoding again."
                ),
            ),
        ]

    @torch.no_grad()
    def __call__(self, components, state):
        block_state = self.get_block_state(state)
        block_state.dw_held_audio_rows = 0
        block_state.dw_held_audio = None
        block_state.dw_held_audio_sampling_rate = None
        block_state.dw_held_audio_latents = None
        held = block_state.hold_audio
        if held is None:
            self.set_block_state(state, block_state)
            return components, state

        vae_rate = components.audio_sampling_rate
        duration = block_state.num_frames / components.fps
        num_latents = block_state.num_audio_latents
        original = as_channels_samples(held.audio)
        rate = held.sample_rate or vae_rate

        latents = getattr(held, "latents", None)
        if latents is None:
            # Onto the VAE's rate and channels the way a Ref2VA reference is,
            # then padded with silence to the whole target - a short track
            # encodes with its silence rather than having it appended in
            # latent space
            waveform = MiniMaxH3Ref2VASetupStep._normalize_audio_condition(
                original, rate, vae_rate, max_duration=duration
            )
            latents = encode_audio_span(
                self._encoder, components, waveform, num_latents
            )
        block_state.dw_held_audio_latents = latents

        # Channel-major target rows, after any Ref2VA reference rows
        audio_latents = block_state.audio_latents
        start = block_state.num_condition_audio_rows or 0
        rows = latents.reshape(-1, components.audio_latent_channels)
        audio_latents[start : start + rows.shape[0]] = rows.to(
            audio_latents.device, audio_latents.dtype
        )
        block_state.audio_latents = audio_latents
        block_state.num_condition_audio_rows = start + rows.shape[0]
        block_state.dw_held_audio_rows = rows.shape[0]

        # What the step's result plays: the caller's own track, not the VAE
        # round trip of it, fitted to the video at the rate it came at
        fitted = fit_samples(original, int(round(duration * rate)))
        block_state.dw_held_audio = fitted[None]
        block_state.dw_held_audio_sampling_rate = int(rate)

        logger.info(
            f"Holding {original.shape[-1] / rate:.2f}s of audio as the "
            f"{duration:.2f}s target soundtrack ({rows.shape[0]} rows)"
        )
        self.set_block_state(state, block_state)
        return components, state


class DwH3RefineScheduleStep(ModularPipelineBlocks):
    model_name = "minimax-h3"

    @property
    def description(self):
        return (
            "dw: with `refine_strength`, re-denoises the passed `latents` from that sigma - replaces both "
            "schedules with `num_inference_steps` shift-spaced points from it down to 0, or with "
            "`refine_sigmas` when passed, and re-noises the generated video rows to it. Needs every audio "
            "row held (`hold_audio`). Does nothing without `refine_strength`."
        )

    @property
    def inputs(self):
        return [
            InputParam(
                name=REFINE_STRENGTH_INPUT,
                type_hint=float,
                default=None,
                description=(
                    "The sigma in (0, 1) to re-denoise a passed `latents` from - an upscaled take refined at "
                    "about 0.2 - or in (0, 1] for a `source_video` regional edit, where 1.0 regenerates the "
                    "masked region from noise. Runs num_inference_steps - 1 evaluations."
                ),
            ),
            InputParam(
                name=REFINE_SIGMAS_INPUT,
                type_hint=list,
                default=None,
                description=(
                    "An explicit refine schedule in place of the shift-spaced one: strictly decreasing sigma "
                    "points from `refine_strength` down to 0, one per `num_inference_steps`, used verbatim "
                    "for the video and audio schedules. Needs `refine_strength`."
                ),
            ),
            InputParam(
                name=REFINE_TILES_INPUT,
                type_hint=dict,
                default=None,
                description=(
                    "{width, height, overlap} in pixels: refine a `latents` canvas past H3's own size as "
                    "overlapping tiles. dw's tiled refine handles it before the call, one call per tile; "
                    "this block never reads it."
                ),
            ),
            InputParam(
                name=REFINE_NOISE,
                type_hint=torch.Tensor,
                default=None,
                description=(
                    "Internal: noise shaped like `latents`, drawn once for the whole canvas and cropped per "
                    "tile, so tiles that overlap start from the same noise. Used in place of a draw of its own."
                ),
            ),
            InputParam(name="num_inference_steps", type_hint=int, default=50),
            InputParam.template("generator"),
            InputParam(name="latents", type_hint=torch.Tensor, required=True),
            InputParam(name="audio_latents", type_hint=torch.Tensor, required=True),
            InputParam(name="video_indices", type_hint=torch.Tensor, required=True),
            InputParam(name="audio_indices", type_hint=torch.Tensor, required=True),
            InputParam(name="text_indices", type_hint=torch.Tensor, required=True),
            InputParam(name="num_condition_video_rows", type_hint=int, default=0),
            InputParam(name="num_condition_audio_rows", type_hint=int, default=0),
        ]

    @property
    def intermediate_outputs(self):
        return [
            OutputParam("latents", type_hint=torch.Tensor),
            OutputParam("timesteps", type_hint=torch.Tensor),
            OutputParam("audio_timesteps", type_hint=torch.Tensor),
            OutputParam("row_timestep_plan", type_hint=list),
            # The packed re-noise, for a regional edit's kept rows (h3_mask.py)
            OutputParam(REFINE_ROW_NOISE, type_hint=torch.Tensor),
        ]

    @torch.no_grad()
    def __call__(self, components, state):
        block_state = self.get_block_state(state)
        strength = block_state.refine_strength
        if strength is None:
            # Leaves the state as set_timesteps left it: the timesteps are
            # outputs here, not inputs, so set_block_state would refuse them
            return components, state

        audio_rows = block_state.audio_latents.shape[0]
        held = block_state.num_condition_audio_rows or 0
        if held != audio_rows:
            raise ValueError(
                f"refine_strength re-denoises the video only, and {audio_rows - held} of "
                f"{audio_rows} audio rows are not held - pass hold_audio with it"
            )

        device = components._execution_device
        explicit = getattr(block_state, REFINE_SIGMAS_INPUT, None)
        if explicit is not None:
            sigmas = explicit_sigmas(explicit, strength)
        else:
            sigmas = refine_sigmas(
                strength, block_state.num_inference_steps, components.scheduler.shift
            )
        # Verbatim: the list is a finished schedule, never shifted. The audio
        # schedule only has to match the video's for the loop's audio step,
        # which steps no row when every one is held
        set_verbatim_sigmas(components.scheduler, sigmas, device)
        set_verbatim_sigmas(components.audio_scheduler, sigmas, device)
        block_state.timesteps = components.scheduler.timesteps
        block_state.audio_timesteps = components.audio_scheduler.timesteps
        block_state.row_timestep_plan = row_timestep_plan(
            block_state,
            device,
            lambda timestep: max(timestep, components.keyframe_noise_aug),
        )

        # Only the generated rows: FL2VA and Ref2VA conditioning rows lead
        latents = block_state.latents
        start = block_state.num_condition_video_rows or 0
        clean = latents[start:]
        supplied = getattr(block_state, REFINE_NOISE, None)
        if supplied is None:
            noise = randn_tensor(
                clean.shape,
                generator=block_state.generator,
                device=clean.device,
                dtype=clean.dtype,
            )
        else:
            # Packed the way `latents` reached its rows
            noise = patchify_video_latents(
                supplied.to(clean.device, torch.float32), components.patch_size
            ).to(clean.dtype)
            if noise.shape != clean.shape:
                raise ValueError(
                    f"{REFINE_NOISE} packs to {tuple(noise.shape)}, but the rows "
                    f"to re-noise are {tuple(clean.shape)}"
                )
        # The scheduler's own forward process, in H3's t = 1 - σ convention
        block_state.latents = torch.cat(
            [
                latents[:start],
                components.scheduler.scale_noise(clean, 1 - strength, noise),
            ]
        )
        setattr(block_state, REFINE_ROW_NOISE, noise)

        logger.info(
            f"Refining from sigma {strength} over {len(block_state.timesteps)} steps"
            + (f" on refine_sigmas {list(explicit)}" if explicit is not None else "")
        )
        self.set_block_state(state, block_state)
        return components, state


class DwH3ReleaseAudioStep(ModularPipelineBlocks):
    model_name = "minimax-h3"

    @property
    def description(self):
        return (
            "dw: restores `num_condition_audio_rows` to what it was before the hold, so the held rows decode "
            "as the generated soundtrack."
        )

    @property
    def inputs(self):
        return [
            InputParam(name="num_condition_audio_rows", type_hint=int, default=0),
            InputParam(name=HELD_ROWS, type_hint=int, default=0),
        ]

    @property
    def intermediate_outputs(self):
        return [
            OutputParam("num_condition_audio_rows", type_hint=int),
            OutputParam(HELD_ROWS, type_hint=int),
        ]

    @torch.no_grad()
    def __call__(self, components, state):
        block_state = self.get_block_state(state)
        held = block_state.dw_held_audio_rows or 0
        if held:
            block_state.num_condition_audio_rows -= held
            block_state.dw_held_audio_rows = 0
        self.set_block_state(state, block_state)
        return components, state


# The long decode: a piece of the take at a time (the windowed refine's;
# h3_windows swaps the block in and re-exports these names)

# VAE clips per decode piece: 8 clips are 136 frames, about 0.85 GB of float32
# pixels at 960x544 and 1.7 GB at 1344x768
DECODE_PIECE_CLIPS = 8


def streamed_decode(vae, z, finish, piece_clips=DECODE_PIECE_CLIPS):
    """Decode H3 video latents `z` a piece at a time, handing each run of
    finished pixel frames to `finish` in order. The runs, concatenated in
    time, equal `vae.decode(z)` exactly.

    The stock decode keeps every decoded clip on the device and concatenates
    them, then the decode block converts the whole take to float32: about
    9 + 9 + 18 GB for 120 s at 960x544, past a 24 GB card. A take that long
    exists only through the windowed refine.

    Each piece is `vae.decode` of `piece_clips` whole clips' latents plus the
    `token_overlap` latents the last clip also reads, so `decode` decodes
    exactly those clips: the same latents the whole decode gives each clip,
    and through `decode`, so on-demand placement and offload hooks still run.
    `decode` leaves a piece's last clip's overlap frames raw at its end, and
    the whole decode cross-fades them into the next clip's first frames. That
    tail is held back and blended into the next piece with the VAE's own
    `_blend`, which is how `_decode` joins two clips. The last piece runs to
    the end of `z`, so `decode` pads and trims the end as the whole decode
    does: the padding depends only on the latent count modulo the clip, and
    every piece starts on a clip.

    A VAE with `token_drop` 0 has no overlap to join: it decodes whole.

    Raises:
        ValueError: If `piece_clips` is not a whole number of 1 or more
    """
    if isinstance(piece_clips, bool) or not isinstance(piece_clips, int):
        raise ValueError(f"piece_clips is a whole number, got {piece_clips!r}")
    if piece_clips < 1:
        raise ValueError(f"piece_clips is 1 or more, got {piece_clips}")
    clip = vae.tokens_chunk_size
    overlap = vae.token_overlap
    if overlap < 1:
        # No `token_drop`: clips do not overlap, so there is no tail to hold
        # back and the stock whole decode is already the right one
        finish(vae.decode(z, return_dict=False)[0])
        return
    # Frames each clip contributes before the next clip's cross-fade
    clip_frames = clip * vae.temporal_compression_ratio - vae.frame_pre_padding
    total = z.shape[2]
    piece = piece_clips * clip
    tail = None
    start = 0
    while True:
        # A piece is not the last while one more clip reads past it: then the
        # whole decode blends this piece's tail into that clip
        last = start + piece + overlap >= total
        stop = total if last else start + piece + overlap
        pixels = vae.decode(z[:, :, start:stop], return_dict=False)[0]
        if tail is not None:
            pixels = vae._blend(tail, pixels, vae.frame_overlap, dim=-3)
        if last:
            finish(pixels)
            return
        kept = piece_clips * clip_frames
        tail = pixels[:, :, kept:]
        finish(pixels[:, :, :kept])
        del pixels
        start += piece


def _channel_stat(values, device):
    """A per-channel statistic (the VAE's latent or the pipeline's pixel mean
    or std) shaped to broadcast over (B, C, T, H, W)."""
    return torch.tensor(values, device=device).view(1, -1, 1, 1, 1)


def denormalized_latents(components, latents):
    """The denoiser's normalized video latents as the VAE decodes them, as
    the stock video decode step scales them."""
    config = components.vae.config
    device = components._execution_device
    return latents * _channel_stat(config.latents_std, device) + _channel_stat(
        config.latents_mean, device
    )


def decoded_pixels(components, video):
    """The VAE's decoded video in 0..1, as the stock video decode step scales
    and clamps it before the post-processing."""
    device = components._execution_device
    return (
        video.float() * _channel_stat(components.pixel_std, device)
        + _channel_stat(components.pixel_mean, device)
    ).clamp(0, 1)


def decode_first_frame(components, latents):
    """One latent frame, (1, C, 1, h, w) as the denoiser holds it, as the
    take's first frame: an (H, W, 3) RGB uint8 picture.

    The public `vae.decode` chunks by clips and has no chunk for a lone
    latent frame (with `token_drop` it decodes none), so this decodes it as
    one clip with the VAE's clip decoder and keeps the frame past the causal
    padding, running the offload hook `decode` would. The decoder is causal
    in time, so this is the stock decode's frame 0 of any clip that begins
    with this latent, to float rounding: tests/test_h3_latent_encode.py pins
    it against `MiniMaxH3VideoDecodeStep`."""
    vae = components.vae
    latents = denormalized_latents(components, latents.to(components._execution_device))
    hook = getattr(vae, "_hf_hook", None)
    if hook is not None and hasattr(hook, "pre_forward"):
        hook.pre_forward(vae)
    # `_decode_clip` is not an entry point on-demand placement wraps, so an
    # on-demand VAE would still rest in system memory here (#1785's first
    # real take: "Input type CUDA and weight type CPU")
    with held_on_device(vae):
        clip = vae._decode_clip(latents.to(get_parameter_dtype(vae.post_quant_conv)))
    video = clip[:, :, vae.frame_pre_padding : vae.frame_pre_padding + 1]
    picture = decoded_pixels(components, video)[0, :, 0].permute(1, 2, 0)
    return (picture * 255).round().to(torch.uint8).cpu().numpy()


class DwH3StreamedVideoDecodeStep(MiniMaxH3VideoDecodeStep):
    """H3's video decode, a piece of the take at a time (`streamed_decode`).

    The frames are the stock block's exactly. Each piece is denormalized,
    clamped and post-processed to the output type as it is decoded, so the
    device holds one piece's pixels rather than the whole take's. A `pt`
    output goes through the stock block."""

    piece_clips = DECODE_PIECE_CLIPS

    @property
    def description(self):
        return (
            "dw: decodes the video latents a piece of the take at a time, so a long take's pixels never sit on "
            "the device whole - the frames are the stock decode's. "
            + super().description
        )

    @torch.no_grad()
    def __call__(self, components, state):
        block_state = self.get_block_state(state)
        output_type = block_state.output_type
        if output_type not in ("pil", "np"):
            return super().__call__(components, state)
        latents = denormalized_latents(components, block_state.latents)
        pieces = []

        def finish(video):
            pieces.append(
                components.video_processor.postprocess_video(
                    decoded_pixels(components, video), output_type=output_type
                )
            )

        streamed_decode(components.vae, latents, finish, self.piece_clips)
        if output_type == "np":
            import numpy

            block_state.videos = numpy.concatenate(pieces, axis=1)
        else:
            block_state.videos = [
                [frame for piece in pieces for frame in piece[batch]]
                for batch in range(latents.shape[0])
            ]
        self.set_block_state(state, block_state)
        return components, state


def _video_decode_slots(block):
    """[(holder, key)] for every MiniMaxH3VideoDecodeStep under `block`."""
    slots = []
    for key, child in (getattr(block, "sub_blocks", None) or {}).items():
        if isinstance(child, MiniMaxH3VideoDecodeStep):
            slots.append((block.sub_blocks, key))
        else:
            slots.extend(_video_decode_slots(child))
    return slots


def video_decode_steps(pipeline):
    """The video decode blocks a pipeline runs."""
    return [
        holder[key]
        for holder, key in _video_decode_slots(getattr(pipeline, "_blocks", None))
    ]


class _LongTakeComponents:
    """`components` as the stock layout step reads them, with `max_duration`
    raised to one call's take. A view, not a change: the pipeline itself, and
    every other call, keep diffusers' ceiling."""

    def __init__(self, components, max_duration):
        self._components = components
        self.max_duration = max_duration

    def __getattr__(self, name):
        return getattr(self._components, name)


class DwH3LongRefineLayoutStep(MiniMaxH3PrepareLayoutStep):
    model_name = "minimax-h3"

    @property
    def description(self):
        return (
            super().description
            + " dw: a refine with `refine_windows` lays out a take longer than "
            "15 s; every other call keeps the ceiling."
        )

    @property
    def inputs(self):
        return super().inputs + [
            InputParam(name=REFINE_WINDOWS_INPUT, type_hint=dict, default=None),
            InputParam(name=REFINE_STRENGTH_INPUT, default=None),
            InputParam(name=HYBRID_WINDOWS_INPUT, type_hint=dict, default=None),
        ]

    def __call__(self, components, state):
        block_state = self.get_block_state(state)
        windowed = lifts_duration_ceiling(
            {
                name: getattr(block_state, name, None)
                for name in (
                    REFINE_WINDOWS_INPUT,
                    REFINE_STRENGTH_INPUT,
                    HYBRID_WINDOWS_INPUT,
                )
            }
        )
        if not windowed or block_state.num_frames is None:
            return super().__call__(components, state)
        aligned = align_num_frames(
            block_state.num_frames,
            components.vae_frames_per_chunk,
            components.vae_latents_per_chunk,
        )
        ceiling = max(components.max_duration, aligned / components.fps)
        if ceiling > components.max_duration:
            logger.info(
                f"Windowed refine: laying out {aligned} frames "
                f"({aligned / components.fps:.2f}s), past H3's "
                f"{components.max_duration:g}s ceiling"
            )
        super().__call__(_LongTakeComponents(components, ceiling), state)
        return components, state


# One window of the packed sequence (dw/pipeline_processors/h3_windows.py)


def window_rows(
    fields, video_rows, num_condition_video_rows, num_latent_frames, window
):
    """`(video, audio, sequence)` for one window `(start, stop)`: the local
    rows of `latents` and `audio_latents` it covers, and their packed sequence
    positions with every text row, sorted - the global order, kept.

    The video rows are frame-major after the conditioning ones. The audio rows
    are the ones whose rotary time lies in the window's span of the shared
    clock: from its first frame's time to the next window frame's, or to the
    end for the last frame of the take."""
    start, stop = window
    position_ids = fields["position_ids"]
    video_indices = fields["video_indices"]
    audio_indices = fields["audio_indices"]
    generated = video_rows - num_condition_video_rows
    if generated % num_latent_frames:
        raise ValueError(
            f"{generated} generated video rows do not split into "
            f"{num_latent_frames} latent frames"
        )
    per_frame = generated // num_latent_frames
    first = num_condition_video_rows
    video = torch.arange(
        first + start * per_frame, first + stop * per_frame, device=video_indices.device
    )
    times = position_ids[:, 0]
    begin = times[video_indices[video[0]]]
    audio_times = times[audio_indices]
    inside = audio_times >= begin
    if stop < num_latent_frames:
        end = times[video_indices[first + stop * per_frame]]
        inside &= audio_times < end
    audio = inside.nonzero().squeeze(1)
    sequence = (
        torch.cat([fields["text_indices"], audio_indices[audio], video_indices[video]])
        .sort()
        .values
    )
    return video, audio, sequence


def window_inputs(fields, plan_entry, window_rows_, rebase_from=None):
    """The transformer's layout kwargs for one window's sub-sequence:
    `position_ids`, `token_tags`, `timestep_indices` gathered at its packed
    positions, and the three index tensors renumbered into it. With
    `rebase_from` (the take's first generated video time), every media row's
    time is shifted so the window's first frame lands there."""
    video, audio, sequence = window_rows_
    unique_timesteps, timestep_indices = plan_entry
    position_ids = fields["position_ids"][sequence]
    local = {
        name: torch.searchsorted(sequence, indices)
        for name, indices in (
            ("video_indices", fields["video_indices"][video]),
            ("audio_indices", fields["audio_indices"][audio]),
            ("text_indices", fields["text_indices"]),
        )
    }
    if rebase_from is not None:
        offset = position_ids[local["video_indices"][0], 0] - rebase_from
        media = torch.cat([local["audio_indices"], local["video_indices"]])
        position_ids = position_ids.clone()
        position_ids[media, 0] -= offset
    return {
        "position_ids": position_ids,
        "token_tags": fields["token_tags"][sequence],
        **local,
    }, (unique_timesteps, timestep_indices[sequence])


def clean_timesteps(plan_entry, positions):
    """A window's `(unique_timesteps, timestep_indices)` with the sequence
    rows `positions` at the clean timestep, t = 1 - a row the forward reads as
    finished, the way it reads a held audio row. The clean value is reused when
    the step already has it (a held track always does), else appended."""
    unique, indices = plan_entry
    clean = (unique == 1.0).nonzero()
    if clean.numel():
        index = clean[0, 0]
    else:
        unique = torch.cat([unique, unique.new_ones(1)])
        index = unique.numel() - 1
    indices = indices.clone()
    indices[positions] = index
    return unique, indices


# 4. The late capstone's gate (#1187, #1199 Task 14 Step 4): EXPERIMENTAL.
# A guide row marked `enter_below_sigma` is held out of the forward while the
# step's sigma is at or above its gate - the sequence is the rest, as a window
# is - and joins it once sigma falls below. H3's timesteps are 1 - sigma.


def gated_out_rows(gates, t, device=None):
    """The `latents` rows a step leaves out of its forward - every gated
    guide's rows while the step's sigma (1 - t) is at or above its gate - or
    None when it leaves none out."""
    sigma = 1.0 - float(t)
    rows = [
        torch.arange(start, start + count, device=device)
        for start, count, gate in gates or ()
        if sigma >= gate
    ]
    return torch.cat(rows) if rows else None


def without_rows(fields, num_video_rows, num_audio_rows, rows):
    """`window_rows`' `(video, audio, sequence)` for the whole packed
    sequence less the video rows `rows`."""
    device = fields["video_indices"].device
    keep = torch.ones(num_video_rows, dtype=torch.bool, device=device)
    keep[rows] = False
    sequence = torch.ones(
        fields["position_ids"].shape[0], dtype=torch.bool, device=device
    )
    sequence[fields["video_indices"][rows]] = False
    return (
        keep.nonzero().squeeze(1),
        torch.arange(num_audio_rows, device=device),
        sequence.nonzero().squeeze(1),
    )
