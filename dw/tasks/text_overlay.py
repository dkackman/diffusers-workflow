"""`text_overlay`: one block of text over a still or a clip (#2189, #2190), or
a list of timed captions over a clip (#2282).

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

On a clip, `start_seconds` and `end_seconds` bound the frames that carry the
text and `fade_seconds` ramps its strength at both ends of that window. A
frame outside the window is passed through as it came, not copied.

`captions` in place of `text` draws a list of timed lines, or a transcript, one
at a time: which lines, their size and their frames are
`dw/tasks/text_captions.py`'s, and each is then drawn like any other text.
"""

import logging
import math
from dataclasses import dataclass, replace

from . import text_captions, text_layout
from .finish_handlers import MEDIA_DESCRIPTION, load_media
from .image_ops import per_frame
from .registry import register_command
from .text_layout import TEXT_ALIGNS
from .video_utils import frames_of, is_video
from ..references import DEFERRED, is_ref
from ..task_domains import (
    FIT_BOX_KEYS,
    NON_NEGATIVE,
    POSITIVE,
    UNIT,
    as_number,
    check_arguments,
    choice_errors,
    domain_error,
    in_domain,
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
TIMING_DOMAINS = {
    "start_seconds": NON_NEGATIVE,
    "end_seconds": POSITIVE,
    "fade_seconds": NON_NEGATIVE,
}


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


def _window_problem(start, end, fade, clip_seconds=None):
    """(argument, refusal) for a window that is empty or too short for its two
    fades, or None. Validation asks it without `clip_seconds`, and `end` None
    is then unknown; the run asks again with the clip's own length."""
    if clip_seconds is not None:
        if start >= clip_seconds - _EDGE:
            return "start_seconds", (
                f"{COMMAND} needs 'start_seconds' before the clip's end: it is "
                f"{start:g}, and the clip is {clip_seconds:g} s long"
            )
        end = clip_seconds if end is None else min(end, clip_seconds)
    if end is None:
        return None
    if end <= start:
        return "end_seconds", (
            f"{COMMAND} needs 'end_seconds' after 'start_seconds', got "
            f"{end:g} and {start:g}"
        )
    if 2 * fade > end - start + _EDGE:
        return "fade_seconds", (
            f"{COMMAND} fades in and out inside its window, so 'fade_seconds' "
            f"can be at most {(end - start) / 2:g} in the {end - start:g} s from "
            f"{start:g} to {end:g}, got {fade:g}"
        )
    return None


def _timing_errors(arguments):
    """The window rules a literal workflow can break. A value its domain has
    already refused, or one still a reference, is not measured here."""
    given = {name: arguments.get(name) for name in TIMING_DOMAINS}
    numbers = {name: as_number(value) for name, value in given.items()}
    for name, domain in TIMING_DOMAINS.items():
        unread = given[name] is not None and numbers[name] is None
        if unread or not in_domain(numbers[name], domain):
            return []
    problem = _window_problem(
        numbers["start_seconds"] or 0,
        numbers["end_seconds"],
        numbers["fade_seconds"] or 0,
    )
    return [problem] if problem else []


def _source_errors(arguments):
    """What `text` and `captions` can break: exactly one of them is given, the
    one given can be read, and `captions` comes without the arguments that
    time a `text`."""
    text, captions = arguments.get("text"), arguments.get("captions")
    if captions is None:
        if text is None:
            wanted = "or 'captions' to time over a clip, got neither"
            return [("text", f"{COMMAND} needs 'text' to draw, as a string, {wanted}")]
        if isinstance(text, str) and text.strip():
            return []
        return [("text", f"{COMMAND} needs 'text' to draw, as a string, got {text!r}")]
    if text is not None:
        return [
            (
                "captions",
                f"{COMMAND} takes exactly one of 'text' (one block of text) or "
                f"'captions' (a list of timed ones), got both",
            )
        ]
    errors = []
    if _literal(captions):
        problem = text_captions.captions_problem(COMMAND, captions)
        if problem:
            errors.append(("captions", problem))
    for name in TIMING_DOMAINS:
        value = arguments.get(name)
        no_fade = name == "fade_seconds" and as_number(value) == 0
        if value is not None and _literal(value) and not no_fade:
            errors.append(
                (
                    name,
                    f"{COMMAND} takes no '{name}' with 'captions': each caption "
                    f"has its own 'start' and 'end'",
                )
            )
    return errors


def text_overlay_errors(arguments):
    """[(argument, message)] for the text_overlay rules a literal workflow
    can break before it runs. A reference is left to the run, which asks
    this again of the values it was handed."""
    errors = choice_errors(COMMAND, arguments)
    errors.extend(_source_errors(arguments))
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
        problem = None if margin is None else _margin_problem(margin, position)
        if problem:
            errors.append(("margin", problem))
    band = arguments.get("band")
    if band is not None and _literal(band):
        problem = _band_problem(band)
        if problem:
            errors.append(("band", problem))
    if arguments.get("captions") is None:
        errors.extend(_timing_errors(arguments))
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

    text: str | None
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


def _padding(band, height):
    """The pixels a band keeps round the text, (across, up and down)."""
    pad_y = round(band["padding"] * height) if band else 0
    # An edge-to-edge band has no side of its own to keep the text off
    return (0 if band and band["width"] == "frame" else pad_y, pad_y)


def _room(style, region, pad):
    """((width, height), how a refusal says it): what the region leaves the
    text inside the band's padding."""
    room = (
        max(0, region[2] - region[0] - 2 * pad[0]),
        max(0, region[3] - region[1] - 2 * pad[1]),
    )
    where = "box" if isinstance(style.position, dict) else f"{style.position!r} region"
    has_room = (
        f"its {where} has room for {math.floor(room[0])}x{math.floor(room[1])} px"
        + (" inside the band's padding" if style.band else "")
    )
    return room, has_room


def _set_text(style, draw, region, pad):
    """(font, bbox, spacing) of the block, fitted to the region less the
    band's padding, or ValueError when it does not fit."""
    room, has_room = _room(style, region, pad)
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
    pad = _padding(style.band, height)
    edge_to_edge = bool(style.band) and style.band["width"] == "frame"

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


@dataclass(frozen=True)
class _Window:
    """The frames that carry the text, `first` up to but not including
    `stop`, and how many frames each fade lasts."""

    first: int
    stop: int
    fade: float

    def strength(self, index):
        """How much of the text frame `index` shows: 0 outside the window, 1
        inside it, and between them in a fade. Measured at the middle of the
        frame, so the two fades mirror each other and no frame of the window
        is empty."""
        if not self.first <= index < self.stop:
            return 0.0
        if not self.fade:
            return 1.0
        inside = min(index - self.first, self.stop - 1 - index) + 0.5
        return min(1.0, inside / self.fade)


def _clip_rate(media, timing, instead):
    """(frame rate, frame count) of the clip that `timing` - the arguments, as
    a refusal names them - needs `media` to be."""
    if not is_video(media):
        raise ValueError(
            f"{COMMAND} takes {timing} only over a clip, and 'media' is a still - "
            f"{instead}, or make it a clip with stills_to_video first"
        )
    fps = getattr(media, "fps", None)
    if not fps:
        raise ValueError(
            f"{COMMAND} cannot time the text: the frames in 'media' carry no "
            f"frame rate - pass a video file or a step's video, or {instead}"
        )
    return float(fps), len(frames_of(media))


def _read_window(media, start, end, fade):
    """The `_Window` the timing arguments ask of this clip, or None when none
    was given and the text is on every frame."""
    start = real_number(start, "start_seconds", COMMAND)
    end = real_number(end, "end_seconds", COMMAND)
    fade = real_number(fade, "fade_seconds", COMMAND) or 0
    if start is None and end is None and not fade:
        return None
    timing = "'start_seconds', 'end_seconds' and 'fade_seconds'"
    fps, count = _clip_rate(media, timing, f"leave out {timing}")
    start = start or 0
    problem = _window_problem(start, end, fade, count / fps)
    if problem:
        raise ValueError(problem[1])
    first = text_captions.first_frame(start, fps)
    stop = count if end is None else min(count, text_captions.first_frame(end, fps))
    if first >= stop:
        raise ValueError(
            f"{COMMAND}: no frame of the clip starts between 'start_seconds' "
            f"{start:g} and the end of the window, so the text would never "
            f"show - at {fps:g} fps a frame lasts {1 / fps:.3g} s"
        )
    return _Window(first, stop, fade * fps)


def _caption_styles(style, captions, fps, count, size):
    """{frame index: the `_Style` to draw on it} for captions over frames of
    `size`, every one of them at one font size."""
    from PIL import Image, ImageDraw

    draw = ImageDraw.Draw(Image.new("L", (1, 1)))
    region, _ = _region(style.position, style.margin, size)
    room, has_room = _room(style, region, _padding(style.band, size[1]))
    fonts = {}

    def fits(text, font_size):
        if font_size not in fonts:
            fonts[font_size] = style.make_font(font_size)
        bbox, _ = text_layout.layout(
            draw, text, fonts[font_size], style.line_spacing, style.align
        )
        return text_layout.fits(bbox, room)

    font_size = text_captions.caption_size(
        COMMAND, fits, captions, style.font_size, size, has_room
    )

    def wrap(text):
        return text_layout.wrapped(
            text, fonts[font_size], room[0], lambda block: fits(block, font_size)
        )

    frames = text_captions.caption_frames(COMMAND, captions, wrap, fps, count)
    return {
        index: replace(style, text=lines, font_size=font_size)
        for index, lines in frames.items()
    }


def _faded(layer, strength):
    """The layer at `strength`, text and band alike; the layer itself at 1."""
    if strength >= 1:
        return layer
    layer = layer.copy()
    alpha = layer.getchannel("A")
    layer.putalpha(alpha.point([round(level * strength) for level in range(256)]))
    return layer


def _untouched(frame):
    """A frame outside the window: itself, uncopied, unless its mode is one
    `_blend` would have changed - a clip's frames must share one mode."""
    mode = "RGBA" if frame.has_transparency_data else "RGB"
    return frame if frame.mode == mode else frame.convert(mode)


def text_overlay(
    media,
    text=None,
    font=None,
    font_size=None,
    color="white",
    position="lower_third",
    align="center",
    margin=0.05,
    line_spacing=1.2,
    band=None,
    start_seconds=None,
    end_seconds=None,
    fade_seconds=0,
    captions=None,
):
    """Draw text over a still or a clip: one block - a title, a lower third or
    a label, for the whole clip or part of it - or a clip's timed captions.

    The result is the same kind and size as `media`; a clip keeps its frame
    count, frame rate and audio. Text that does not fit its place fails the
    run rather than being clipped.

    Args:
        media: The still or clip to draw on
        text: The words of one block; newlines start new lines. Empty text is
            refused. Exactly one of text and captions is given
        font: A .ttf/.otf file - an asset: reference to an uploaded font, or
            a path. Omitted, Pillow's bundled face. Never a system font name
        font_size: Pixels per em; omitted, the largest size that fits its
            place, or for captions 5% of the frame's shorter side, less if a
            word needs it. A size whose text overflows fails the run
        color: The text colour - a name such as 'white' or a #hex, with
            alpha as in '#ffffff80'
        position: top, center, bottom or lower_third, or a box {x, y, w, h}
            in fractions of the frame
        align: left, center or right: lines the lines up with each other and
            puts the block on that side of its place
        margin: The fraction of the frame kept clear at its edges: below 1/3,
            or below 0.5 with position center. Not applied to a position box
        line_spacing: Each line's pitch as a multiple of the face's height
        band: A band behind the text: {color, opacity, padding, width}, {}
            for black at 0.6, padded by 0.02 of the frame's height; width
            'text' hugs the text, 'frame' runs edge to edge
        start_seconds: When the text appears, in seconds into the clip;
            omitted, at its start. Refused on a still, as are the two below
        end_seconds: When the text is gone; omitted or past the clip's end,
            it stays to the end
        fade_seconds: How long the text and its band take to fade in, and
            again to fade out, inside the window: at most half of it. This
            and the two above are for text, and refused with captions
        captions: Timed captions over a clip, in place of text: a list of
            {text, start, end} in seconds, or a transcribe_audio result. Each
            is wrapped to at most two lines, all at one size, and a longer one
            is split into several in a row. A transcript's suspect chunks are
            left out, except 'long' ones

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
        "start_seconds": start_seconds,
        "end_seconds": end_seconds,
        "fade_seconds": fade_seconds,
        "captions": captions,
    }
    # A value from a variable or an earlier step never met the static pass
    real_number(margin, "margin", COMMAND, required=True)
    real_number(line_spacing, "line_spacing", COMMAND, required=True)
    check_arguments(COMMAND, margin=margin, line_spacing=line_spacing)
    if font_size is not None:
        check_arguments(COMMAND, font_size=font_size)
    check_arguments(COMMAND, **{name: given[name] for name in TIMING_DOMAINS})
    for _, problem in text_overlay_errors(given):
        raise ValueError(problem)
    window = _read_window(media, start_seconds, end_seconds, fade_seconds)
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
    if captions is not None:
        fps, count = _clip_rate(media, "'captions'", "use 'text'")
        shown = text_captions.shown_captions(COMMAND, captions, fps, count)
    # Each block is drawn once, not once per frame, and only the latest kept:
    # a caption is done with when the next one starts
    layers = {}
    styles = {}

    def style_at(index, size):
        if captions is None:
            return style
        if size not in styles:
            styles[size] = _caption_styles(style, shown, fps, count, size)
        return styles[size].get(index)

    def overlay(frame, index):
        strength = window.strength(index) if window else 1.0
        drawn = style_at(index, frame.size)
        if not strength or drawn is None:
            return _untouched(frame)
        key = (frame.size, drawn.text)
        if key not in layers:
            layers.clear()
            layers[key] = _draw_layer(drawn, frame.size)
        layer, corner = layers[key]
        return _blend(frame, _faded(layer, strength), corner)

    return per_frame(media, overlay, indexed=True)


@register_command(
    COMMAND,
    implementation="dw.tasks.text_overlay.text_overlay",
    parameter_descriptions={"media": MEDIA_DESCRIPTION},
    domains={
        "font_size": POSITIVE,
        "line_spacing": POSITIVE,
        # Its upper limit depends on `position`: `_margin_problem`
        "margin": NON_NEGATIVE,
        **TIMING_DOMAINS,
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
