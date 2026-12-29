"""MiniMax-H3 tiled refine (#1043): `refine_tiles` on a `refine_strength` step.

A refine canvas can be bigger than H3 can denoise in one call - 1920x1088
against a 1344x768 limit. The step therefore refines it as overlapping tiles
(`h3_rules.tile_plan`), each a normal call of the pipeline on a crop of
`latents`, then blends the denoised tiles in latent space and decodes the
canvas once.

Four things make the seams disappear, and each is here:

- The noise is drawn once for the whole canvas from the step's own generator
  and cropped per tile (`canvas_noise`, `crop`), handed to the refine block as
  `dw_refine_noise`. Two tiles start from identical noise where they overlap,
  so what they denoise differs only by what each one can see.
- Each tile runs the graph with every decode block removed
  (`decode_free_blocks`), so what comes back is the denoised latents, never
  pixels: pixels would blend visibly, latents blend before the one decode.
  The prompt is encoded once, by the graph's `text_encoder` alone, and every
  tile is handed the embeddings.
- The blend is a linear feather across each overlap (`feather_weights`), the
  way the VAE's own `_blend` joins its tiles, accumulated and divided by the
  weight sum so it normalizes to 1 everywhere.
- The canvas decodes once, through the loaded pipeline's own video decode
  block - the same colours and VAE a plain call has, whose spatial tiling is
  on by default.

The held soundtrack is the hold block's own output, taken from the first tile:
every tile holds the same track, and none of them decodes audio. The track is
encoded once, too: the first tile is asked for the block's encode of it
(`h3_hold.HELD_LATENTS_OUTPUT`) and every later tile is handed a `hold_audio`
carrying it (`h3_hold.encoded_hold_audio`), which the block writes in place of
running the audio VAE again - the per-tile call still runs every non-decode
block, so the hold is hoisted through the block rather than around it.

Imports diffusers only inside the functions that need it, like the rest of the
H3 modules, so validation never loads a modular pipeline.
"""

import contextlib

import torch

from ..events import emit_log, emit_phase, get_context
from ..media_types import rated_videos
from .h3_hold import core_denoise_sequences, encoded_hold_audio
from .h3_rules import HELD_LATENTS_OUTPUT
from .h3_rules import (
    HELD_AUDIO_OUTPUT,
    HELD_AUDIO_RATE_OUTPUT,
    HOLD_AUDIO_INPUT,
    H3_FPS,
    LATENT_SCALE,
    REFINE_NOISE,
    REFINE_STRENGTH_INPUT,
    REFINE_TILES_INPUT,
    tile_plan,
)
from .modular_arguments import without_none
from .progress import decoded_later, reported_blocks

TEXT_BLOCK = "text_encoder"
TEXT_OUTPUTS = ["prompt_embeds", "text_token_tags"]
TILE_BLOCKS = "_dw_tile_blocks"
TEXT_BLOCKS = "_dw_text_blocks"
VIDEO_DECODE = "_dw_video_decode"


def _is_decode(name):
    return name == "decode" or name.startswith("decode.")


def _find_video_decode(block):
    """The MiniMaxH3VideoDecodeStep somewhere under `block`, or None."""
    from diffusers.modular_pipelines.minimax_h3.decoders import (
        MiniMaxH3VideoDecodeStep,
    )

    if isinstance(block, MiniMaxH3VideoDecodeStep):
        return block
    for child in (getattr(block, "sub_blocks", None) or {}).values():
        found = _find_video_decode(child)
        if found is not None:
            return found
    return None


def decode_free_blocks(pipeline):
    """`(tile_blocks, text_blocks, video_decode)` built from a pipeline's own
    graph, sharing its block instances so dw's hold, refine and release blocks
    stay in; (None, None, None) when there is no decode block to drop or no
    video decoder among them.

    `tile_blocks` is the graph with every top-level decode block removed, and
    the text encoder too when it has one - a tile takes `prompt_embeds`
    instead. `text_blocks` is that encoder alone, run once.
    """
    from diffusers.modular_pipelines import SequentialPipelineBlocks

    blocks = getattr(pipeline, "_blocks", None)
    sub_blocks = getattr(blocks, "sub_blocks", None)
    if not hasattr(sub_blocks, "items"):
        return None, None, None
    dropped = {name: block for name, block in sub_blocks.items() if _is_decode(name)}
    decoder = next(
        (found for found in map(_find_video_decode, dropped.values()) if found),
        None,
    )
    if decoder is None:
        return None, None, None
    text = sub_blocks.get(TEXT_BLOCK)
    kept = {
        name: block
        for name, block in sub_blocks.items()
        if name not in dropped and name != TEXT_BLOCK
    }
    tile_blocks = SequentialPipelineBlocks.from_blocks_dict(kept)
    text_blocks = (
        None
        if text is None
        else SequentialPipelineBlocks.from_blocks_dict({TEXT_BLOCK: text})
    )
    return tile_blocks, text_blocks, decoder


def _input_names(blocks):
    return {param.name for param in blocks.inputs}


def attach_tile_blocks(pipeline):
    """Build the tiled-refine variants and keep them on the pipeline (None for
    a graph that cannot run tiled)."""
    tile_blocks, text_blocks, decoder = decode_free_blocks(pipeline)
    setattr(pipeline, TILE_BLOCKS, tile_blocks)
    setattr(pipeline, TEXT_BLOCKS, text_blocks)
    setattr(pipeline, VIDEO_DECODE, decoder)


def _axis_ramps(spans, scale):
    """Per tile along one axis, `(before, after)` overlaps with its neighbours
    in latent cells - the span is `(start, length)` in pixels, sorted by start."""
    ramps = {}
    for index, (start, length) in enumerate(spans):
        before = after = 0
        if index > 0:
            earlier = spans[index - 1]
            before = max(0, earlier[0] + earlier[1] - start) // scale
        if index + 1 < len(spans):
            after = max(0, start + length - spans[index + 1][0]) // scale
        ramps[(start, length)] = (before, after)
    return ramps


def _axis_weights(length, before, after):
    """`length` cell weights: rising over `before` cells, falling over `after`,
    1 between. A ramp of n cells runs (1..n)/(n+1), so no cell is 0 and the
    rise of one tile and the fall of its neighbour sum to 1."""
    weights = torch.ones(length, dtype=torch.float32)
    if before:
        weights[:before] *= (torch.arange(before, dtype=torch.float32) + 1) / (
            before + 1
        )
    if after:
        weights[length - after :] *= torch.arange(after, 0, -1, dtype=torch.float32) / (
            after + 1
        )
    return weights


def feather_weights(plan, tile, scale=LATENT_SCALE):
    """The `(h, w)` latent-cell weights of one tile of `plan` (x, y, w, h in
    pixels): a separable ramp rising linearly over the overlap it shares with a
    neighbour on each side, 1 elsewhere and on the canvas edges."""
    x, y, width, height = tile
    columns = _axis_ramps(sorted({(px, pw) for px, _, pw, _ in plan}), scale)
    rows = _axis_ramps(sorted({(py, ph) for _, py, _, ph in plan}), scale)
    left, right = columns[(x, width)]
    top, bottom = rows[(y, height)]
    return (
        _axis_weights(height // scale, top, bottom)[:, None]
        * _axis_weights(width // scale, left, right)[None, :]
    )


def canvas_noise(latents, generator):
    """Float32 noise shaped like the whole `latents` canvas, drawn once on the
    generator's device and returned on the latents'. They differ for a stored
    or upscaled latent, which is on the CPU, and diffusers refuses to draw a
    CPU tensor from a CUDA generator (#2295)."""
    from diffusers.utils.torch_utils import randn_tensor

    return randn_tensor(
        latents.shape,
        generator=generator,
        device=getattr(generator, "device", latents.device),
        dtype=torch.float32,
    ).to(latents.device)


def crop(canvas, tile, scale=LATENT_SCALE):
    """The `(x, y, w, h)` pixel tile of a `(..., H, W)` latent canvas."""
    x, y, width, height = tile
    return canvas[
        ..., y // scale : (y + height) // scale, x // scale : (x + width) // scale
    ]


def blend(tiles, plan, shape):
    """The latent canvas of `shape` from denoised `tiles` (one tensor per entry
    of `plan`): each weighted by its feather, summed, divided by the weights'
    sum. Float32 on the CPU, whatever the tiles came in on.

    Raises:
        ValueError: If a pixel of the canvas is in no tile
    """
    total = torch.zeros(shape, dtype=torch.float32)
    weight_sum = torch.zeros(shape[-2:], dtype=torch.float32)
    for tile, latents in zip(plan, tiles):
        weights = feather_weights(plan, tile)
        x, y, width, height = tile
        rows = slice(y // LATENT_SCALE, (y + height) // LATENT_SCALE)
        columns = slice(x // LATENT_SCALE, (x + width) // LATENT_SCALE)
        total[..., rows, columns] += latents.detach().float().cpu() * weights
        weight_sum[rows, columns] += weights
    if bool((weight_sum <= 0).any()):
        raise ValueError("refine_tiles leaves part of the canvas uncovered")
    return total / weight_sum


@contextlib.contextmanager
def swapped_blocks(pipeline, blocks):
    """Run `pipeline` on `blocks` for the duration, restoring its own."""
    original = pipeline._blocks
    pipeline._blocks = blocks
    try:
        yield
    finally:
        pipeline._blocks = original


def decode_canvas(pipeline, canvas):
    """Frames of a latent canvas, decoded once by the pipeline's own video
    decode block, as the one-video list a plain call's `videos` is."""
    from diffusers.modular_pipelines.modular_pipeline import PipelineState

    state = PipelineState()
    state.set(
        "latents",
        canvas.to(device=pipeline._execution_device, dtype=torch.float32),
    )
    state.set("output_type", "pil")
    getattr(pipeline, VIDEO_DECODE)(pipeline, state)
    return state.get("videos")


def _refine_tiles(pipeline, arguments, plan, noise, label):
    """One call of `pipeline` (its tile blocks in place) per tile of `plan`:
    `(tiles, held)`, the denoised latents in plan order and the held-audio
    outputs of the first tile. The first tile is asked for the hold block's
    encode of the track as well, and every later tile is handed a `hold_audio`
    carrying it, so the audio VAE encodes the track once per refine."""
    context = get_context()
    latents = arguments["latents"]
    holding = arguments.get(HOLD_AUDIO_INPUT) is not None
    tiles, held = [], {}
    for index, tile in enumerate(plan):
        context.check_cancelled()
        x, y, width, height = tile
        emit_log(
            f"Refining tile {index + 1}/{len(plan)} ({x},{y} {width}x{height})",
            tile=index + 1,
            tiles=len(plan),
            x=x,
            y=y,
            width=width,
            height=height,
        )
        names = ["latents"]
        if index == 0:
            names += [HELD_AUDIO_OUTPUT, HELD_AUDIO_RATE_OUTPUT]
            if holding:
                names.append(HELD_LATENTS_OUTPUT)
        with reported_blocks(pipeline, f"{label} tile {index + 1}/{len(plan)}"):
            result = pipeline(
                **{
                    **arguments,
                    "width": width,
                    "height": height,
                    "latents": crop(latents, tile),
                    REFINE_NOISE: crop(noise, tile),
                    "output": names,
                }
            )
        tiles.append(result["latents"])
        if index == 0:
            held = {k: result.get(k) for k in names[1:3]}
            encoded = result.get(HELD_LATENTS_OUTPUT)
            if holding and encoded is not None:
                arguments = {
                    **arguments,
                    HOLD_AUDIO_INPUT: encoded_hold_audio(
                        arguments[HOLD_AUDIO_INPUT], encoded
                    ),
                }
    return tiles, held


def run_tiled_refine(pipeline, arguments, label, decode=None):
    """Refine `arguments["latents"]` as the tiles of `arguments["refine_tiles"]`
    and return what a plain call returns for the step's `output`: a dict of
    `videos`, `latents` (the blended canvas, 5D on the CPU) and the held audio
    keys, narrowed to the names `output` lists (all of them when it lists none,
    a bare value when it is one name).

    Args:
        pipeline: The loaded H3 modular pipeline
        arguments: The step's call arguments, `refine_tiles` and `latents` among them
        label: What the progress narration calls the step
        decode: `decode(canvas) -> videos`, the pipeline's own decode when None

    Raises:
        ValueError: If the pipeline's graph cannot drop its decode blocks
    """
    tile_blocks = getattr(pipeline, TILE_BLOCKS, None)
    if tile_blocks is None:
        raise ValueError(
            f"{REFINE_TILES_INPUT} needs a MiniMax-H3 graph with a decode "
            f"block to leave out, and {type(pipeline).__name__} has none"
        )
    settings = arguments[REFINE_TILES_INPUT]
    # Every call below is modular: a None argument is absent, not None (the
    # None rule, dw/pipeline_processors/modular_arguments.py)
    arguments = without_none(
        {k: v for k, v in arguments.items() if k != REFINE_TILES_INPUT}
    )
    latents = arguments["latents"]
    canvas_width = latents.shape[-1] * LATENT_SCALE
    canvas_height = latents.shape[-2] * LATENT_SCALE
    plan = tile_plan(
        canvas_width,
        canvas_height,
        settings["width"],
        settings["height"],
        settings["overlap"],
    )
    requested = arguments.pop("output", None)
    noise = canvas_noise(latents, arguments.get("generator"))

    text_blocks = getattr(pipeline, TEXT_BLOCKS, None)
    if text_blocks is not None:
        takes = _input_names(text_blocks)
        with swapped_blocks(pipeline, text_blocks):
            encoded = pipeline(
                **{k: v for k, v in arguments.items() if k in takes},
                output=TEXT_OUTPUTS,
            )
        # What the tiles take instead of the prompt itself
        kept = _input_names(tile_blocks)
        arguments = {k: v for k, v in arguments.items() if k not in takes or k in kept}
        arguments = without_none({**arguments, **encoded})

    with swapped_blocks(pipeline, tile_blocks), decoded_later():
        tiles, held = _refine_tiles(pipeline, arguments, plan, noise, label)

    canvas = blend(tiles, plan, tuple(latents.shape))
    emit_phase("decoding")
    videos = (decode or (lambda value: decode_canvas(pipeline, value)))(canvas)
    # Bare frame lists carry no rate, and pair_audio or the writer would play
    # them at 8 fps: say they are H3's 24
    videos = rated_videos(videos, H3_FPS)
    outputs = {"videos": videos, "latents": canvas, **held}
    if requested is None:
        return outputs
    if isinstance(requested, str):
        return outputs.get(requested)
    return {name: outputs[name] for name in requested if name in outputs}


# A refine that leaves out decoded media it doesn't ask for (#1377): the
# stage-A windowed refine hands its latents to `decode_h3_latents`, and the
# step's own call decoding the video first doubled the decode and its minutes.
# A refine asking for `audio` but not `videos` still decodes its soundtrack


def _block_outputs(block):
    return {param.name for param in block.intermediate_outputs}


def _trimmed(name, block, requested, dropped):
    """`block` with every leaf that writes nothing in `requested` left out,
    each one's dotted name appended to `dropped`: the block itself when none
    is, None when every leaf is, else a new sequence of the kept children
    (the same instances)."""
    from diffusers.modular_pipelines import SequentialPipelineBlocks

    children = getattr(block, "sub_blocks", None)
    if not children:
        if _block_outputs(block) & requested:
            return block
        dropped.append(name)
        return None
    kept = {}
    for key, child in children.items():
        trimmed = _trimmed(f"{name}.{key}", child, requested, dropped)
        if trimmed is not None:
            kept[key] = trimmed
    if not kept:
        return None
    if all(kept.get(key) is child for key, child in children.items()):
        return block
    return SequentialPipelineBlocks.from_blocks_dict(kept)


def _requested(arguments):
    requested = arguments.get("output")
    if not requested:
        return None
    return {requested} if isinstance(requested, str) else set(requested)


def _decode_plan(pipeline, arguments):
    """`(kept, dropped)`: the top-level graph with each decode block trimmed
    to the leaves `output` asks for, and the names of the decode leaves left
    out. None when the call can't take the route."""
    if arguments.get(REFINE_TILES_INPUT) is not None:
        return None
    if arguments.get(REFINE_STRENGTH_INPUT) is None:
        return None
    requested = _requested(arguments)
    if requested is None or not core_denoise_sequences(pipeline):
        return None
    sub_blocks = getattr(getattr(pipeline, "_blocks", None), "sub_blocks", None)
    if not hasattr(sub_blocks, "items"):
        return None
    kept, dropped = {}, []
    for name, block in sub_blocks.items():
        if not _is_decode(name):
            kept[name] = block
            continue
        trimmed = _trimmed(name, block, requested, dropped)
        if trimmed is not None:
            kept[name] = trimmed
    return (kept, dropped) if dropped else None


def skips_decode(pipeline, arguments):
    """Whether a call can leave a decode block out: an H3 refine
    (`refine_strength`, not tiled) whose `output` names something and leaves
    out what some decode block writes - `videos` for the video decode,
    `audio`/`sampling_rate` for the audio one. An absent `output` means every
    output, decoded ones too."""
    return _decode_plan(pipeline, arguments) is not None


def run_without_decode(pipeline, arguments, label):
    """Call `pipeline` with the decode blocks `output` doesn't ask for left
    out and return what the call returns for `arguments["output"]`.

    The graph is built from the pipeline's current blocks at call time, not
    taken from the tiled refine's (`attach_tile_blocks` runs before the
    loader's later swaps, `h3_windows.insert_refine_windows` among them), and
    shares their instances, so every dw block stays in. The text encoder is
    kept: one call, the prompt encoded inside it as a plain call does. A
    decode block that still runs (the audio's, for a refine asking for
    `audio`) reports its "decoding" phase as a plain call does.
    """
    from diffusers.modular_pipelines import SequentialPipelineBlocks

    kept, dropped = _decode_plan(pipeline, arguments)
    blocks = SequentialPipelineBlocks.from_blocks_dict(kept)
    decodes = any(_is_decode(name) for name in kept)
    emit_log(
        f"{label}: decode skipped ({', '.join(dropped)}) - output asks for "
        f"{', '.join(sorted(_requested(arguments)))}",
        decode_skipped=dropped,
    )
    phase = contextlib.nullcontext() if decodes else decoded_later()
    with swapped_blocks(pipeline, blocks), phase:
        with reported_blocks(pipeline, label):
            return pipeline(**arguments)
