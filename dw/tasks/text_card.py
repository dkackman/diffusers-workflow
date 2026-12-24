"""`text_card`: a title card, an end card or a cut to black, drawn from text.

The one image-from-nothing task besides `qr_code` (#2054). It draws `text`
with Pillow on a plain `background` frame of exactly `width` x `height` and
hands the picture on, so a card reaches a cut as `text_card` ->
`stills_to_video` -> `concat_videos` with no audio of its own: the still's
clip carries silence by design and the join reconciles it.

The colours, the `font` file and the layout are read by
`dw/tasks/text_layout.py`, which `text_overlay` shares.

`font_size` omitted fits the text: the largest size whose block lies inside
the frame less `margin` on each side. A given size whose block does not fit
fails the run - a clipped card is never saved.
"""

import logging

from .registry import register_command
from . import text_layout
from .text_layout import TEXT_ALIGNS
from ..references import DEFERRED, is_ref
from ..task_domains import POSITIVE, UNIT, choice_errors

logger = logging.getLogger("dw")

COMMAND = "text_card"
# The widest margin that leaves any room: a margin is kept on both sides
MAX_MARGIN = 0.5


def pixel_problem(width, height):
    """The refusal for a frame over the most pixels dw decodes an image at
    (`MAX_DECODE_PIXELS`, the ceiling a still read back by
    `stills_to_video` meets), or None."""
    from .. import security

    limit = security.MAX_DECODE_PIXELS
    if width * height <= limit:
        return None
    return (
        f"{COMMAND} needs 'width' x 'height' at most {limit:,} pixels, got "
        f"{width} x {height} = {width * height:,}"
    )


def _literal_number(value):
    from ..task_domains import as_number

    return None if is_ref(DEFERRED, value) else as_number(value)


def text_card_errors(arguments):
    """[(argument, message)] for the text_card rules a literal workflow can
    break before it runs: an unknown `align`, a colour Pillow cannot read, a
    `font` that is not a font file, a `margin` that leaves no room and a
    frame over the pixel ceiling. A reference is left to the run."""
    errors = choice_errors(COMMAND, arguments)
    for name in ("color", "background"):
        value = arguments.get(name)
        if isinstance(value, str) and not is_ref(DEFERRED, value):
            problem = text_layout.colour_problem(COMMAND, value, name)
            if problem:
                errors.append((name, problem))
    errors.extend(text_layout.font_errors(COMMAND, arguments))
    margin = _literal_number(arguments.get("margin"))
    if margin is not None and margin >= MAX_MARGIN:
        errors.append(("margin", _margin_problem(margin)))
    width = _literal_number(arguments.get("width", 1280))
    height = _literal_number(arguments.get("height", 720))
    if width and height and width > 0 and height > 0:
        problem = pixel_problem(width, height)
        if problem:
            errors.append(("width", problem))
    return errors


def _margin_problem(margin):
    return (
        f"{COMMAND} needs 'margin' below {MAX_MARGIN} - it is kept on both "
        f"sides of the frame, so {margin} leaves no room for the text"
    )


def load_font_path(font):
    """`text_layout.load_font_path` for this command."""
    return text_layout.load_font_path(COMMAND, font)


def _check(width, height, font_size, line_spacing, margin, align):
    """The run-time refusals: the static pass never saw a value from a
    variable or an earlier step."""
    from ..task_domains import check_arguments

    check_arguments(
        COMMAND,
        width=width,
        height=height,
        line_spacing=line_spacing,
        margin=margin,
    )
    if font_size is not None:
        check_arguments(COMMAND, font_size=font_size)
    if margin >= MAX_MARGIN:
        raise ValueError(_margin_problem(margin))
    if align not in TEXT_ALIGNS:
        raise ValueError(
            f"{COMMAND} needs 'align' as one of {list(TEXT_ALIGNS)}, got {align!r}"
        )
    problem = pixel_problem(width, height)
    if problem:
        raise ValueError(problem)


def text_card(
    text="",
    width=1280,
    height=720,
    font_size=None,
    font=None,
    color="white",
    background="black",
    align="center",
    line_spacing=1.2,
    margin=0.1,
):
    """Draw a title or end card: text on a plain frame, one RGB image.

    Lines are kept as written and lined up with each other by `align`; the
    block as a whole is centred in the frame. Empty text is a plain
    `background` frame - a cut to black. Chain it into `stills_to_video` for
    a silent clip a cut can join; save it as PNG, which keeps the lettering
    clean where JPEG fringes it.

    Args:
        text: The words on the card; newlines start new lines
        width: The card's width in pixels - the cut's, to join it
        height: The card's height in pixels
        font_size: Pixels per em; omitted, the largest size that fits inside
            the margins. A size whose text overflows fails the run
        font: A .ttf/.otf file - an asset: reference to an uploaded font, or
            a path. Omitted, Pillow's bundled face. Never a system font name
        color: The text colour - a name such as 'white' or a #hex
        background: The frame colour
        align: How the lines line up with each other: left, center or right
        line_spacing: Each line's pitch as a multiple of the face's height
        margin: The fraction of the frame kept clear on each side, below 0.5

    Returns:
        PIL.Image.Image: an RGB image of exactly width x height
    """
    from PIL import Image, ImageDraw

    _check(width, height, font_size, line_spacing, margin, align)
    ink = text_layout.read_colour(COMMAND, color, "color")
    fill = text_layout.read_colour(COMMAND, background, "background")
    image = Image.new("RGB", (width, height), fill)
    # Before the empty-text return: a bad font is refused for any text
    make_font = text_layout.font_maker(COMMAND, font)
    if not isinstance(text, str) or not text.strip():
        return image

    draw = ImageDraw.Draw(image)
    room = (width * (1 - 2 * margin), height * (1 - 2 * margin))
    if font_size is None:
        font_size = text_layout.fitted_size(
            draw, text, make_font, line_spacing, align, room
        )
        if not font_size:
            raise ValueError(
                f"{COMMAND}: the text does not fit the "
                f"{room[0]:.0f}x{room[1]:.0f} px inside the margins even at size "
                f"1 - shorten it, lower 'margin' or make the frame larger"
            )
    face = make_font(font_size)
    bbox, spacing = text_layout.layout(draw, text, face, line_spacing, align)
    if not text_layout.fits(bbox, room):
        raise ValueError(
            f"{COMMAND}: at font_size {font_size} the text block is "
            f"{bbox[2] - bbox[0]}x{bbox[3] - bbox[1]} px, and the "
            f"{width}x{height} frame leaves {room[0]:.0f}x{room[1]:.0f} px "
            f"inside its margins - lower font_size, or omit it to fit"
        )
    origin = (
        (width - (bbox[2] - bbox[0])) / 2 - bbox[0],
        (height - (bbox[3] - bbox[1])) / 2 - bbox[1],
    )
    draw.multiline_text(origin, text, fill=ink, font=face, spacing=spacing, align=align)
    logger.debug(f"{COMMAND}: {width}x{height} at font_size {font_size}")
    return image


@register_command(
    COMMAND,
    implementation="dw.tasks.text_card.text_card",
    domains={
        "width": POSITIVE,
        "height": POSITIVE,
        "font_size": POSITIVE,
        "line_spacing": POSITIVE,
        "margin": UNIT,
    },
    whole_numbers=("width", "height", "font_size"),
    choices={"align": TEXT_ALIGNS},
    static_check=text_card_errors,
    media_arguments=("font",),
    result_kind="image",
    cost={"fixed_seconds": 1, "per_input_second": 0},
)
def _handle_text_card(task, arguments, previous_pipelines):
    """Draw a title or end card"""
    return text_card(**arguments)
