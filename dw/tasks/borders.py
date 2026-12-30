"""
Outpaint canvases: a picture on a larger canvas, and the mask of what to paint.

`add_border_and_mask` extends each side by a fraction of the picture, grows the
canvas to an aspect ratio, or both; `add_border_and_mask_with_size` fits the
picture inside a given size. Every canvas side is rounded UP to a multiple of
`CANVAS_MULTIPLE`, so a canvas never cuts into its picture (#2347).
"""

import re

from PIL import Image

from ..references import DEFERRED, is_ref
from ..task_domains import choice_errors

COMMAND = "add_border_and_mask"
CANVAS_MULTIPLE = 16
FILLS = {"black": (0, 0, 0), "grey": (128, 128, 128)}


def _round_up(size):
    """The next whole multiple of CANVAS_MULTIPLE at or above `size`."""
    return -int(-size // CANVAS_MULTIPLE) * CANVAS_MULTIPLE


def parse_aspect(aspect):
    """(width, height) of an `aspect` such as "16:9", None for none (empty or
    None), or ValueError worded as the command's refusal. The one parse, shared
    by the static check and the run."""
    if aspect is None or aspect == "":
        return None
    match = isinstance(aspect, str) and re.fullmatch(
        r"\s*([0-9]+)\s*:\s*([0-9]+)\s*", aspect
    )
    ratio = (int(match[1]), int(match[2])) if match else (0, 0)
    if 0 in ratio:
        raise ValueError(
            f"{COMMAND} needs 'aspect' as two whole numbers above 0 joined by a "
            f"colon, like 16:9, or empty for none, got {aspect!r}"
        )
    return ratio


def border_errors(arguments):
    """[(argument, message)] for the add_border_and_mask rules a literal
    workflow can break before it runs: `fill` outside its choices, and an
    `aspect` that is not a ratio."""
    errors = choice_errors(COMMAND, arguments)
    aspect = arguments.get("aspect")
    if not is_ref(DEFERRED, aspect):
        try:
            parse_aspect(aspect)
        except ValueError as error:
            errors.append(("aspect", str(error)))
    return errors


def _grown_to(width, height, ratio):
    """The smallest size of shape `ratio` that holds width x height. Whole
    number arithmetic, so an exact shape grows by nothing."""
    across, down = ratio
    if width * down < height * across:
        return -(-height * across // down), height
    return width, -(-width * down // across)


def add_border_and_mask(
    image,
    zoom_all=1.0,
    zoom_left=0,
    zoom_right=0,
    zoom_up=0,
    zoom_down=0,
    overlap=0,
    fill="black",
    aspect="",
):
    """Put a picture, unscaled, on a larger canvas, each side rounded up to a
    multiple of 16 so the picture is never cut, with the mask of the border.

    The rounding's remainder goes to the right and bottom, or is split evenly
    when `aspect` is given.

    Args:
        image: The picture to extend
        zoom_all: Total size relative to the picture, added evenly to all
            sides: 2.0 is twice as wide and high (default 1.0, nothing)
        zoom_left: Border on the left, as a fraction of the picture's width
        zoom_right: Border on the right, as a fraction of the picture's width
        zoom_up: Border on top, as a fraction of the picture's height
        zoom_down: Border at the bottom, as a fraction of the picture's height
        overlap: How far the mask reaches into the picture from each edge, as
            a fraction of its size
        fill: The border's colour: 'black' (default) or 'grey' (#808080)
        aspect: Grow the canvas to this shape, like 16:9 or 9:16: the smallest
            one that holds the picture, centred. Empty (default) for none.
            With zoom_* too, those are added first. On its own, a picture that
            already has the shape is an error: there is nothing to extend

    Returns:
        Dictionary with 'bordered_image' and 'mask' (white over the border)
    """
    if fill not in FILLS:
        raise ValueError(
            f"{COMMAND} needs 'fill' as one of {list(FILLS)}, got {fill!r}"
        )
    ratio = parse_aspect(aspect)
    orig_width, orig_height = image.size

    # Calculate padding for each side (in pixels)
    left_pad = int(orig_width * zoom_left)
    right_pad = int(orig_width * zoom_right)
    top_pad = int(orig_height * zoom_up)
    bottom_pad = int(orig_height * zoom_down)

    # Calculate overlap in pixels
    overlap_left = int(orig_width * overlap)
    overlap_right = int(orig_width * overlap)
    overlap_top = int(orig_height * overlap)
    overlap_bottom = int(orig_height * overlap)

    # If using the all-sides zoom, add it to each side
    if zoom_all > 1.0:
        extra_each_side = (zoom_all - 1.0) / 2
        left_pad += int(orig_width * extra_each_side)
        right_pad += int(orig_width * extra_each_side)
        top_pad += int(orig_height * extra_each_side)
        bottom_pad += int(orig_height * extra_each_side)

    width = orig_width + left_pad + right_pad
    height = orig_height + top_pad + bottom_pad
    paste_x, paste_y = left_pad, top_pad
    if ratio is None:
        new_width, new_height = _round_up(width), _round_up(height)
    else:
        grown = _grown_to(width, height, ratio)
        # A pixel or less is the ratio's own rounding (1366x768 is 16:9)
        if (width, height) == image.size and (
            grown[0] - width <= 1 and grown[1] - height <= 1
        ):
            raise ValueError(
                f"{COMMAND}: the picture is {width}x{height}, already "
                f"{aspect.strip()}, so there is nothing to extend - give another "
                "'aspect', or extend a side with zoom_left, zoom_right, zoom_up "
                "or zoom_down"
            )
        new_width, new_height = _round_up(grown[0]), _round_up(grown[1])
        paste_x += (new_width - width) // 2
        paste_y += (new_height - height) // 2

    bordered_image = Image.new("RGB", (new_width, new_height), FILLS[fill])
    bordered_image.paste(image, (paste_x, paste_y))

    # Create mask (white where the border is, black where the original image was)
    mask = Image.new("L", (new_width, new_height), 255)  # White background
    # Paste black rectangle with overlap adjustment
    mask.paste(
        0,
        (
            paste_x + overlap_left,  # Left edge moves right
            paste_y + overlap_top,  # Top edge moves down
            paste_x + orig_width - overlap_right,  # Right edge moves left
            paste_y + orig_height - overlap_bottom,  # Bottom edge moves up
        ),
    )

    return {"bordered_image": bordered_image, "mask": mask}


def add_border_and_mask_with_size(image, width, height, overlap=0):
    """
    Resizes the original image to fit within the target dimensions while maintaining
    its aspect ratio, then adds black borders as needed to reach the target size,
    each side rounded up to a multiple of 16.

    Args:
        image: PIL Image object
        width: Target width in pixels
        height: Target height in pixels
        overlap: Mask overlap parameter (0-1 range)

    Returns:
        Dictionary with 'bordered_image' and 'mask'
    """
    width = _round_up(width)
    height = _round_up(height)

    # Get original dimensions
    orig_width, orig_height = image.size
    orig_aspect = orig_width / orig_height
    target_aspect = width / height

    # Resize image to fit within target dimensions while maintaining aspect ratio
    if orig_aspect > target_aspect:
        # Original is wider than target - fit width
        new_width = width
        new_height = int(width / orig_aspect)
        resized_image = image.resize((new_width, new_height), Image.LANCZOS)
    else:
        # Original is taller than target - fit height
        new_height = height
        new_width = int(height * orig_aspect)
        resized_image = image.resize((new_width, new_height), Image.LANCZOS)

    # Now calculate padding to reach target dimensions
    left_pad = (width - new_width) // 2
    right_pad = width - new_width - left_pad
    top_pad = (height - new_height) // 2
    bottom_pad = height - new_height - top_pad

    # Convert padding to zoom factors (relative to resized dimensions)
    zoom_left = left_pad / new_width if new_width > 0 else 0
    zoom_right = right_pad / new_width if new_width > 0 else 0
    zoom_up = top_pad / new_height if new_height > 0 else 0
    zoom_down = bottom_pad / new_height if new_height > 0 else 0

    # Call the original function with calculated zoom parameters
    return add_border_and_mask(
        resized_image,
        zoom_all=1.0,
        zoom_left=zoom_left,
        zoom_right=zoom_right,
        zoom_up=zoom_up,
        zoom_down=zoom_down,
        overlap=overlap,
    )
