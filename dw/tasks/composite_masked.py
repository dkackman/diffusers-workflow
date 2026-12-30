"""
Put an inpainter's output back into its source through the mask (#1856).

A prompted inpainter (FluxFillPipeline, ZImageInpaintPipeline) re-encodes the
whole frame: pixels outside the mask come back close to the source but not
equal to it, and at the pipeline's own size. `composite_masked` takes the
masked region from the generated image and everything else from the source,
so outside the grown mask and its feather the result is the source's own
bytes, at the source's size.

The mask is read as `remove_object` reads it (`prepare_mask`: binarized at
128, resized nearest, grown by `dilate`), so a `segment` mask chains with no
`invert`. The weight of the generated image is 1 inside the grown mask and
falls to 0 over `feather` pixels outside it.

An editing model can bring the whole picture back slightly off in tone, which
leaves a band at the join. `match_tone` (#2347) measures that offset where both
images show the original picture, outside the grown mask, and takes it out of
the generated image before the paste (`tone_field`). It is an offset, added:
a gain (an exposure change) moves bright and dark areas by different amounts,
and the mask gets the amount measured on the picture beside it.
"""

import logging

import numpy
from PIL import Image

from ..events import emit_log, emit_warning
from ..references import DEFERRED, is_ref
from ..task_domains import NON_NEGATIVE, check_arguments, whole_number
from .registry import register_command
from .remove_object import mask_is_empty, prepare_mask

logger = logging.getLogger("dw")

DEFAULT_FEATHER = 8
DEFAULT_DILATE = 0
EMPTY_MASK_WARNING = (
    "composite_masked: the mask is all black, so nothing of the generated "
    "image is kept; the source image is returned unchanged."
)

NO_TONE_WARNING = (
    "composite_masked: 'match_tone' found nothing outside the mask where the "
    "generated image matches the source, so its tone was not corrected."
)

# tone_field: a difference this far (0-255) from the median is content that
# moved, not tone; the blur's sigma as a share of the shorter side, and its
# floor; the wider blur's multiple of it, and the weight under which it takes over
TONE_MOVED = 24.0
TONE_SIGMA_SIDE = 0.04
TONE_SIGMA_MIN = 4.0
TONE_WIDER = 4
TONE_THIN = 0.02


def match_tone_problems(match_tone=None):
    """[(argument, message)] for a `match_tone` that is not true or false. A
    string "false" would read as on; it is refused rather than guessed at."""
    if match_tone is None or isinstance(match_tone, bool):
        return []
    return [
        (
            "match_tone",
            f"composite_masked needs 'match_tone' as true or false, got {match_tone!r}",
        )
    ]


def composite_masked_errors(arguments):
    """[(argument, message)] for the rules a literal workflow can break before
    it runs, past the registration's domains (`match_tone_problems`)."""
    match_tone = arguments.get("match_tone")
    if is_ref(DEFERRED, match_tone):
        return []
    return match_tone_problems(match_tone)


def _as_image(value, name):
    """`value` as a PIL image - a path, URL or {"location": ...} is loaded."""
    if isinstance(value, Image.Image):
        return value
    from ..argument_media import fetch_image

    loaded = fetch_image(value)
    if not isinstance(loaded, Image.Image):
        raise ValueError(
            f"composite_masked needs '{name}' as one image, got {type(loaded).__name__}"
        )
    return loaded


def mask_weights(mask, feather):
    """The generated image's weight per pixel, a float array in [0, 1]: 1
    inside `mask` (an L image of 0/255), falling linearly to 0 at `feather`
    pixels outside it, 0 beyond. `feather=0` is a hard edge."""
    inside = numpy.asarray(mask) > 0
    if not feather:
        return inside.astype(numpy.float32)
    from scipy.ndimage import distance_transform_edt

    # Distance of every outside pixel to the nearest inside pixel
    distance = distance_transform_edt(~inside)
    # Past `feather` pixels the weight is 0 exactly, so that pixel is the
    # source's own; within it the ramp never reaches 0
    weights = numpy.where(distance > feather, 0.0, 1.0 - distance / (feather + 1))
    return weights.astype(numpy.float32)


def tone_field(generated, source, known):
    """The smooth per-channel offset (float, 0-255) that takes `generated` to
    the tone of `source`, over the whole frame, or None when nothing matches.

    Both are RGB arrays of one size; `known` is True where both show the
    original picture. There, source minus generated is the tone offset, except
    where it is more than TONE_MOVED from its median in any channel: content
    that moved. The rest is blurred, weighted by what was kept. Where a blur
    finds little to average (deep in the mask, inside a left-out patch) one
    TONE_WIDER times as wide takes over, and past that the mean."""
    import cv2

    diff = source.astype(numpy.float32) - generated.astype(numpy.float32)
    if not known.any():
        return None
    moved = numpy.abs(diff - numpy.median(diff[known], axis=0)).max(axis=2)
    kept = known & (moved <= TONE_MOVED)
    if not kept.any():
        return None
    weight = kept.astype(numpy.float32)
    offset = diff * weight[..., None]

    sigma = max(TONE_SIGMA_MIN, TONE_SIGMA_SIDE * min(kept.shape))
    field = numpy.broadcast_to(diff[kept].mean(axis=0), diff.shape)
    for width in (sigma * TONE_WIDER, sigma):
        total, seen = (
            cv2.GaussianBlur(part, (0, 0), width, borderType=cv2.BORDER_CONSTANT)
            for part in (offset, weight)
        )
        field = (total + TONE_THIN * field) / (seen + TONE_THIN)[..., None]
    return field


def add_field(pixels, field):
    """`pixels` (RGB uint8) with a `tone_field` added, rounded and clipped."""
    corrected = numpy.rint(pixels.astype(numpy.float32) + field)
    return corrected.clip(0, 255).astype(numpy.uint8)


def composite_masked(
    image,
    generated,
    mask,
    feather=DEFAULT_FEATHER,
    dilate=DEFAULT_DILATE,
    match_tone=False,
):
    """Keep the source outside a mask and the generated image inside it.

    Args:
        image: The source image - what the inpainter was given
        generated: The inpainter's output - an earlier step's image, or an
            asset:/output: reference. Resized (Lanczos) to the source's size
        mask: White where the generated image is kept, black where the source
            is - the polarity `segment` returns and an inpainter reads.
            Binarized at 128 and resized (nearest) to the source's size
        feather: Pixels of blend outside the grown mask, a whole number 0 or
            above (default 8); 0 is a hard edge
        dilate: Pixels to grow the mask by before the feather, a whole number
            0 or above (default 0)
        match_tone: True corrects the generated image's tone to the source's
            before the paste, measured outside the grown mask, where both show
            the original picture (default False). Where nothing there matches,
            it warns and pastes uncorrected

    Returns:
        RGB PIL Image the source's size; every pixel beyond the grown mask
        and its feather is the source's own
    """
    feather = whole_number(feather, "feather", "composite_masked")
    dilate = whole_number(dilate, "dilate", "composite_masked")
    feather = DEFAULT_FEATHER if feather is None else feather
    dilate = DEFAULT_DILATE if dilate is None else dilate
    check_arguments("composite_masked", feather=feather, dilate=dilate)
    for _, message in match_tone_problems(match_tone):
        raise ValueError(message)

    source = _as_image(image, "image").convert("RGB")
    mask_image = _as_image(mask, "mask")
    if mask_is_empty(mask_image):
        emit_warning(EMPTY_MASK_WARNING)
        return source

    generated = _as_image(generated, "generated").convert("RGB")
    if generated.size != source.size:
        generated = generated.resize(source.size, Image.LANCZOS)
    grown = prepare_mask(mask_image, source.size, dilate)
    weights = mask_weights(grown, feather)[..., None]

    source_pixels = numpy.asarray(source)
    generated_pixels = numpy.asarray(generated)
    if match_tone:
        known = numpy.asarray(grown) == 0
        field = tone_field(generated_pixels, source_pixels, known)
        if field is None:
            emit_warning(NO_TONE_WARNING)
        else:
            generated_pixels = add_field(generated_pixels, field)
    blended = numpy.rint(
        generated_pixels * weights + source_pixels * (1.0 - weights)
    ).astype(numpy.uint8)
    # Weight 0 is the source's own bytes, weight 1 the generated image's
    out = numpy.where(weights == 0, source_pixels, blended)
    out = numpy.where(weights == 1, generated_pixels, out)
    emit_log(
        f"composite_masked: kept the generated image inside the mask of a "
        f"{source.width}x{source.height} source (feather {feather}, dilate {dilate})"
    )
    return Image.fromarray(out, "RGB")


@register_command(
    "composite_masked",
    implementation="dw.tasks.composite_masked.composite_masked",
    summary=(
        "Put an inpainter's output back into its source through the mask: the "
        "generated image inside the (grown) mask, feathered at its edge, and "
        "the source's own pixels, at the source's size, everywhere else."
    ),
    parameter_descriptions={
        "image": "The source image - what the inpainter was given.",
        "generated": (
            "The inpainter's output - an earlier step's image, or an asset:/"
            "output: reference. Resized (Lanczos) to the source's size."
        ),
        "mask": (
            "White where the generated image is kept, black where the source "
            "is - segment's polarity. Binarized at 128 and resized to the "
            "source. An all-black mask returns the source unchanged, with a "
            "warning."
        ),
        "feather": (
            "Pixels of blend outside the grown mask, a whole number 0 or "
            "above, default 8; 0 is a hard edge."
        ),
        "dilate": (
            "Pixels to grow the mask by before the feather, a whole number 0 "
            "or above, default 0."
        ),
        "match_tone": (
            "True corrects the generated image's tone to the source's before "
            "the paste, so a slightly different brightness or colour leaves no "
            "band at the join: for an outpaint, or a model that repaints the "
            "whole picture. Measured outside the mask; where nothing there "
            "matches, it warns and pastes uncorrected. It adds the difference "
            "measured beside the join, so an exposure or contrast change is "
            "only partly undone. Default false."
        ),
    },
    domains={"feather": NON_NEGATIVE, "dilate": NON_NEGATIVE},
    whole_numbers=("feather", "dilate"),
    static_check=composite_masked_errors,
    media_arguments=("generated", "mask"),
    still_arguments=("generated", "mask"),
    cost={"fixed_seconds": 1, "per_input_second": 0},
)
def _handle_composite_masked(task, arguments, previous_pipelines):
    """Keep the source outside a mask and the generated image inside it"""
    logger.debug("Compositing an inpaint back into its source")
    return composite_masked(**arguments)
