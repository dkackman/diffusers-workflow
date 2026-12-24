"""`text_overlay`: one block of text over a still or a whole clip (#2189).

The text - and, with `band`, a plain band behind it - is drawn once on a
transparent layer and blended into the picture, or into every frame of a
clip through `per_frame`, so what comes back is the same kind and size as
`media`, with its frame count, frame rate, shots and audio. A pixel the layer
does not touch does not change, and the source's own frames are never drawn
on. Colours, the `font` file and the layout are `dw/tasks/text_layout.py`'s,
shared with `text_card`.

Where the text goes is a region: a third of the frame less `margin`, or a
`position` box in fractions of the frame. `align` puts the block on that side
of its region as well as lining up its lines. `font_size` omitted is the
largest that fits the region; a size whose block overflows fails the run,
because clipped text is never saved.
"""

import logging
import math
from dataclasses import dataclass

from . import text_layout
from .finish_handlers import MEDIA_DESCRIPTION, load_media
from .image_ops import per_frame
from .registry import register_command
from .text_layout import TEXT_ALIGNS
from ..references import DEFERRED, is_ref
from ..task_domains import (
    FIT_BOX_KEYS,
    POSITIVE,
    UNIT,
    as_number,
    check_arguments,
    choice_errors,
    domain_error,
    number_problem,
    real_number,
)

logger = logging.getLogger("dw")

COMMAND = "text_overlay"
# Each named position: the third of the frame it uses, from the top, and
# where the block sits in what `margin` leaves of it (0 top, 0.5 middle, 1
# bottom)
POSITIONS = {
    "top": (0, 0.0),
    "center": (1, 0.5),
    "bottom": (2, 1.0),
    "lower_third": (2, 0.5),
}
BAND_WIDTHS = ("text", "frame")
BAND_DEFAULTS = {"color": "black", "opacity": 0.6, "padding": 0.02, "width": "text"}
# How far x + w may pass 1 before a box is off the frame: float noise only
_EDGE = 1e-6


def _literal(value):
    return not is_ref(DEFERRED, value)


def _box_problem(box):
    """The refusal for a `position` box that is not four fractions of the
    frame lying inside it, or None. An entry still a reference is left to
    the run."""
    if set(box) != set(FIT_BOX_KEYS):
        return (
            f"{COMMAND} needs a 'position' box to have exactly the keys "
            f"{list(FIT_BOX_KEYS)}, got {sorted(map(str, box))}"
        )
    for key in FIT_BOX_KEYS:
        value = box[key]
        if value is None:
            return f"{COMMAND} needs a number for 'position.{key}', got None"
        problem = number_problem(value, f"position.{key}", COMMAND)
        if problem:
            return problem
        number = as_number(value)
        if number is None:
            continue
        if not 0 <= number <= 1 or (key in ("w", "h") and number == 0):
            return (
                f"{COMMAND} needs 'position.{key}' as a fraction of the frame, "
                f"{'above 0' if key in ('w', 'h') else 'from 0'} up to 1 and "
                f"not in pixels, got {value!r}"
            )
    for start, size in (("x", "w"), ("y", "h")):
        first, length = as_number(box[start]), as_number(box[size])
        if first is not None and length is not None and first + length > 1 + _EDGE:
            return (
                f"{COMMAND}: the 'position' box runs off the frame - "
                f"{start} + {size} is {first + length:g}, and the frame ends at 1"
            )
    return None


def _position_problem(position):
    if isinstance(position, dict):
        return _box_problem(position)
    if isinstance(position, str) and position in POSITIONS:
        return None
    return (
        f"{COMMAND} needs 'position' as one of {list(POSITIONS)}, or a box "
        f"{{x, y, w, h}} in fractions of the frame, got {position!r}"
    )


def _margin_problem(margin, position):
    """The refusal for a margin that leaves the named position's region
    empty, or None. A box takes no margin."""
    if not isinstance(position, str) or position not in POSITIONS:
        return None
    limit = 0.5 if position == "center" else 1 / 3
    if margin < limit:
        return None
    return (
        f"{COMMAND} needs 'margin' below {limit:.2g} with position "
        f"{position!r}, so {margin} leaves no room for the text"
    )


def _band_problem(band):
    """The refusal for a `band` the command cannot draw, or None."""
    if not isinstance(band, dict):
        return (
            f"{COMMAND} needs 'band' as an object of {list(BAND_DEFAULTS)}, "
            f"{{}} for the defaults, got {band!r}"
        )
    unknown = sorted(str(key) for key in band if key not in BAND_DEFAULTS)
    if unknown:
        return (
            f"{COMMAND} takes {list(BAND_DEFAULTS)} in 'band', got unknown "
            f"{', '.join(map(repr, unknown))}"
        )
    given = {
        key: value
        for key, value in band.items()
        if value is not None and _literal(value)
    }
    if "color" in given:
        problem = text_layout.colour_problem(COMMAND, given["color"], "band.color")
        if problem:
            return problem
    for key in ("opacity", "padding"):
        if key in given:
            problem = number_problem(
                given[key], f"band.{key}", COMMAND
            ) or domain_error(COMMAND, f"band.{key}", given[key], UNIT)
            if problem:
                return problem
    if "width" in given and given["width"] not in BAND_WIDTHS:
        return (
            f"{COMMAND} needs 'band.width' as one of {list(BAND_WIDTHS)}, got "
            f"{given['width']!r}"
        )
    return None


def text_overlay_errors(arguments):
    """[(argument, message)] for the text_overlay rules a literal workflow
    can break before it runs. A reference is left to the run, which asks
    this again of the values it was handed."""
    errors = choice_errors(COMMAND, arguments)
    text = arguments.get("text")
    if "text" in arguments and (not isinstance(text, str) or not text.strip()):
        errors.append(
            ("text", f"{COMMAND} needs 'text' to draw, as a string, got {text!r}")
        )
    if "color" in arguments and _literal(arguments["color"]):
        problem = text_layout.colour_problem(COMMAND, arguments["color"], "color")
        if problem:
            errors.append(("color", problem))
    errors.extend(text_layout.font_errors(COMMAND, arguments))
    position = arguments.get("position", "lower_third")
    if _literal(position):
        problem = _position_problem(position)
        if problem:
            errors.append(("position", problem))
        margin = as_number(arguments.get("margin"))
        # Past UNIT the declared domain has already refused it
        if margin is not None and margin <= 1:
            problem = _margin_problem(margin, position)
        else:
            problem = None
        if problem:
            errors.append(("margin", problem))
    band = arguments.get("band")
    if band is not None and _literal(band):
        problem = _band_problem(band)
        if problem:
            errors.append(("band", problem))
    return errors


def _region(position, margin, size):
    """((left, top, right, bottom), where) in pixels: the part of the frame
    the block goes in, and where it sits between its top and bottom."""
    width, height = size
    if isinstance(position, dict):
        x, y, w, h = (
            real_number(position[key], f"position.{key}", COMMAND, required=True)
            for key in FIT_BOX_KEYS
        )
        return (
            x * width,
            y * height,
            min(x + w, 1) * width,
            min(y + h, 1) * height,
        ), 0.5
    third, where = POSITIONS[position]
    top = max(third / 3, margin) * height
    bottom = min((third + 1) / 3, 1 - margin) * height
    return (margin * width, top, (1 - margin) * width, bottom), where


@dataclass(frozen=True)
class _Style:
    """What to draw, read and checked once for a whole clip."""

    text: str
    make_font: object
    font_size: int | None
    ink: tuple
    position: object
    align: str
    margin: float
    line_spacing: float
    band: dict | None


def _read_band(band):
    if band is None:
        return None
    band = {
        **BAND_DEFAULTS,
        **{key: value for key, value in band.items() if value is not None},
    }
    red, green, blue, alpha = text_layout.read_colour(
        COMMAND, band["color"], "band.color", "RGBA"
    )
    opacity = real_number(band["opacity"], "band.opacity", COMMAND)
    return {
        "fill": (red, green, blue, round(alpha * opacity)),
        "padding": real_number(band["padding"], "band.padding", COMMAND),
        "width": band["width"],
    }


def _set_text(style, draw, region, pad):
    """(font, bbox, spacing) of the block, fitted to the region less the
    band's padding, or ValueError when it does not fit."""
    room = (
        max(0, region[2] - region[0] - 2 * pad[0]),
        max(0, region[3] - region[1] - 2 * pad[1]),
    )
    where = "box" if isinstance(style.position, dict) else f"{style.position!r} region"
    has_room = (
        f"its {where} has room for {math.floor(room[0])}x{math.floor(room[1])} px"
        + (" inside the band's padding" if style.band else "")
    )
    size = style.font_size
    if size is None:
        size = text_layout.fitted_size(
            draw, style.text, style.make_font, style.line_spacing, style.align, room
        )
        if not size:
            raise ValueError(
                f"{COMMAND}: the text does not fit even at size 1 - {has_room}. "
                f"Shorten it, or give it a larger region"
            )
    font = style.make_font(size)
    bbox, spacing = text_layout.layout(
        draw, style.text, font, style.line_spacing, style.align
    )
    if not text_layout.fits(bbox, room):
        raise ValueError(
            f"{COMMAND}: at font_size {size} the text block is "
            f"{math.ceil(bbox[2] - bbox[0])}x{math.ceil(bbox[3] - bbox[1])} px, "
            f"and {has_room} - lower font_size, or omit it to fit"
        )
    return font, bbox, spacing


def _draw_layer(style, size):
    """(layer, (x, y)): the band and text on a transparent RGBA layer cut to
    what they cover, and where its corner goes on a frame of `size`."""
    from PIL import Image, ImageDraw

    width, height = size
    region, where = _region(style.position, style.margin, size)
    pad_y = round(style.band["padding"] * height) if style.band else 0
    edge_to_edge = bool(style.band) and style.band["width"] == "frame"
    # An edge-to-edge band has no side of its own to keep the text off
    pad = (0 if edge_to_edge else pad_y, pad_y)

    # The text is drawn as a mask and filled with its colour after, so an
    # antialiased edge keeps the colour rather than darkening towards the
    # transparent layer's black
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    font, bbox, spacing = _set_text(style, draw, region, pad)

    block = (bbox[2] - bbox[0] + 2 * pad[0], bbox[3] - bbox[1] + 2 * pad[1])
    side = {"left": 0.0, "center": 0.5, "right": 1.0}[style.align]
    left = round(region[0] + side * (region[2] - region[0] - block[0]))
    top = round(region[1] + where * (region[3] - region[1] - block[1]))
    draw.multiline_text(
        (left + pad[0] - bbox[0], top + pad[1] - bbox[1]),
        style.text,
        fill=255,
        font=font,
        spacing=spacing,
        align=style.align,
    )
    red, green, blue, alpha = style.ink
    layer = Image.new("RGBA", size, (red, green, blue, 0))
    layer.putalpha(mask.point([round(level * alpha / 255) for level in range(256)]))
    if style.band:
        under = Image.new("RGBA", size, (0, 0, 0, 0))
        across = (0, width) if edge_to_edge else (left, left + math.ceil(block[0]))
        under.paste(
            style.band["fill"],
            (across[0], top, across[1], top + math.ceil(block[1])),
        )
        layer = Image.alpha_composite(under, layer)
    covered = layer.getchannel("A").getbbox() or (0, 0, 1, 1)
    logger.debug(f"{COMMAND}: {width}x{height}, drawn over {covered}")
    return layer.crop(covered), covered[:2]


def _blend(image, layer, corner):
    """A copy of `image` with the layer over it: RGB, or RGBA when the image
    has transparency, which the pixels outside the layer keep."""
    if image.has_transparency_data:
        result = image.convert("RGBA")
        if result is image:
            result = image.copy()
        result.alpha_composite(layer, corner)
        return result
    result = image.copy() if image.mode == "RGB" else image.convert("RGB")
    result.paste(layer.convert("RGB"), corner, layer.getchannel("A"))
    return result


def text_overlay(
    media,
    text,
    font=None,
    font_size=None,
    color="white",
    position="lower_third",
    align="center",
    margin=0.05,
    line_spacing=1.2,
    band=None,
):
    """Draw one block of text over a still or a whole clip: a title, a lower
    third or a label.

    The result is the same kind and size as `media`; a clip keeps its frame
    count, frame rate and audio. Text that does not fit its place fails the
    run rather than being clipped.

    Args:
        media: The still or clip to draw on
        text: The words; newlines start new lines. Empty text is refused
        font: A .ttf/.otf file - an asset: reference to an uploaded font, or
            a path. Omitted, Pillow's bundled face. Never a system font name
        font_size: Pixels per em; omitted, the largest size that fits its
            place. A size whose text overflows fails the run
        color: The text colour - a name such as 'white' or a #hex, with
            alpha as in '#ffffff80'
        position: top, center, bottom or lower_third, or a box {x, y, w, h}
            in fractions of the frame
        align: left, center or right: lines the lines up with each other and
            puts the block on that side of its place
        margin: The fraction of the frame kept clear at its edges. Not
            applied to a position box
        line_spacing: Each line's pitch as a multiple of the face's height
        band: A band behind the text: {color, opacity, padding, width}, {}
            for black at 0.6, padded by 0.02 of the frame's height; width
            'text' hugs the text, 'frame' runs edge to edge

    Returns:
        The still as a PIL image, or the clip as a video
    """
    given = {
        "text": text,
        "font": font,
        "font_size": font_size,
        "color": color,
        "position": position,
        "align": align,
        "margin": margin,
        "line_spacing": line_spacing,
        "band": band,
    }
    # A value from a variable or an earlier step never met the static pass
    real_number(margin, "margin", COMMAND, required=True)
    real_number(line_spacing, "line_spacing", COMMAND, required=True)
    check_arguments(COMMAND, margin=margin, line_spacing=line_spacing)
    if font_size is not None:
        check_arguments(COMMAND, font_size=font_size)
    for _, problem in text_overlay_errors(given):
        raise ValueError(problem)
    style = _Style(
        text=text,
        make_font=text_layout.font_maker(COMMAND, font),
        font_size=font_size,
        ink=text_layout.read_colour(COMMAND, color, "color", "RGBA"),
        position=position,
        align=align,
        margin=margin,
        line_spacing=line_spacing,
        band=_read_band(band),
    )
    # Drawn once for the clip, not once per frame
    layers = {}

    def overlay(frame):
        if frame.size not in layers:
            layers[frame.size] = _draw_layer(style, frame.size)
        return _blend(frame, *layers[frame.size])

    return per_frame(media, overlay)


@register_command(
    COMMAND,
    implementation="dw.tasks.text_overlay.text_overlay",
    parameter_descriptions={"media": MEDIA_DESCRIPTION},
    domains={
        "font_size": POSITIVE,
        "line_spacing": POSITIVE,
        "margin": UNIT,
    },
    whole_numbers=("font_size",),
    choices={"align": TEXT_ALIGNS},
    static_check=text_overlay_errors,
    media_arguments=("media", "font"),
    cost={"fixed_seconds": 2, "per_input_second": 0.5},
)
def _handle_text_overlay(task, arguments, previous_pipelines):
    """Draw text over a still or a clip"""
    return text_overlay(load_media(arguments.pop("media")), **arguments)
