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
"""

import logging

import numpy
from PIL import Image

from ..events import emit_log, emit_warning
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


def composite_masked(
    image, generated, mask, feather=DEFAULT_FEATHER, dilate=DEFAULT_DILATE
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

    Returns:
        RGB PIL Image the source's size; every pixel beyond the grown mask
        and its feather is the source's own
    """
    feather = whole_number(feather, "feather", "composite_masked")
    dilate = whole_number(dilate, "dilate", "composite_masked")
    feather = DEFAULT_FEATHER if feather is None else feather
    dilate = DEFAULT_DILATE if dilate is None else dilate
    check_arguments("composite_masked", feather=feather, dilate=dilate)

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
    },
    domains={"feather": NON_NEGATIVE, "dilate": NON_NEGATIVE},
    whole_numbers=("feather", "dilate"),
    media_arguments=("generated", "mask"),
    still_arguments=("generated", "mask"),
    cost={"fixed_seconds": 1, "per_input_second": 0},
)
def _handle_composite_masked(task, arguments, previous_pipelines):
    """Keep the source outside a mask and the generated image inside it"""
    logger.debug("Compositing an inpaint back into its source")
    return composite_masked(**arguments)
