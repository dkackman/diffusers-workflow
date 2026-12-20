"""`text_card`: a title card, an end card or a cut to black, drawn from text.

The one image-from-nothing task besides `qr_code` (#2054). It draws `text`
with Pillow on a plain `background` frame of exactly `width` x `height` and
hands the picture on, so a card reaches a cut as `text_card` ->
`stills_to_video` -> `concat_videos` with no audio of its own: the still's
clip carries silence by design and the join reconciles it.

With no `font` the face is Pillow's bundled one (`ImageFont.load_default`),
so a card renders the same on every host. A `font` is a `.ttf`/`.otf` file
on the server - an `asset:` reference to an uploaded `font` asset, or a
path - read the way `apply_lut` reads its `.cube` (`dw/tasks/lut.py`):
confined to the media roots by `validate_media_path`, the CodeQL-modelled
sanitizer, and extension-checked. A bare font name is refused: Pillow would
search the system for it, past every check.

`font_size` omitted fits the text: the largest size whose block lies inside
the frame less `margin` on each side. A given size whose block does not fit
fails the run - a clipped card is never saved.
"""

import logging
import os

from .registry import register_command
from ..references import BUILTIN, CONSTANT, DEFERRED, PROMPT, UNRESOLVED, is_ref
from ..task_domains import POSITIVE, UNIT, choice_errors

logger = logging.getLogger("dw")

COMMAND = "text_card"
TEXT_CARD_ALIGNS = ("left", "center", "right")
# The widest margin that leaves any room: a margin is kept on both sides
MAX_MARGIN = 0.5
# The references whose text is not yet a file name: a font named by one is
# judged at the run
NAMES_NO_FILE = UNRESOLVED + (PROMPT, CONSTANT, BUILTIN)


def _security():
    from .. import security

    return security


def card_colour(value, name):
    """The RGB tuple a `color`/`background` names, or ValueError worded as
    the command's refusal. The one parse, shared by the static check and the
    run."""
    from PIL import ImageColor

    try:
        return ImageColor.getcolor(value, "RGB")
    except (ValueError, AttributeError, TypeError):
        raise ValueError(
            f"{COMMAND} needs '{name}' as a colour Pillow reads - a name such "
            f"as 'white' or a #hex such as '#101010' - got {value!r}"
        )


def font_extension_problem(font):
    """The refusal for a `font` that names no .ttf/.otf file - a bare
    system name such as 'Arial' included - or None."""
    extensions = sorted(_security().ALLOWED_FONT_EXTENSIONS)
    extension = os.path.splitext(str(font))[1].lower()
    if extension in extensions:
        return None
    named = f"a {extension} file" if extension else "a bare name"
    return (
        f"{COMMAND} needs 'font' as a {'/'.join(extensions)} font file - an "
        f"'asset:' reference to a font uploaded with upload_asset, or a path "
        f"- not {named} ({font!r}). A font is never looked up by system name"
    )


def pixel_problem(width, height):
    """The refusal for a frame over the most pixels dw decodes an image at
    (`MAX_DECODE_PIXELS`, the ceiling a still read back by
    `stills_to_video` meets), or None."""
    limit = _security().MAX_DECODE_PIXELS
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
            try:
                card_colour(value, name)
            except ValueError as error:
                errors.append((name, str(error)))
    # An asset: or output: reference names its file, extension and all
    font = arguments.get("font")
    if isinstance(font, str) and not is_ref(NAMES_NO_FILE, font):
        problem = font_extension_problem(font)
        if problem:
            errors.append(("font", problem))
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
    """The validated path of the font file a `font` argument names.

    An asset:/output: reference reaches here already resolved to a path; a
    literal path arrives raw. Either way it is confined to the media roots
    and must be a .ttf/.otf, the load_lut precedent. No refusal names an
    absolute path the caller did not write.
    """
    from ..locations import refuse_url_for_local_file, validate_media_path
    from ..security import InvalidInputError

    if not isinstance(font, str):
        raise ValueError(
            f"{COMMAND}: 'font' is a .ttf/.otf file - an asset: reference or "
            f"a path - not {type(font).__name__}"
        )
    refuse_url_for_local_file(font, "a font")
    path = validate_media_path(font, None, "a font", require_exists=False)
    problem = font_extension_problem(os.path.basename(path))
    if problem:
        raise InvalidInputError(problem)
    if not os.path.isfile(path):
        raise InvalidInputError(
            f"{COMMAND}: no font file at {os.path.basename(path)!r}"
        )
    return path


def _font_maker(font_path):
    """`size -> font`: the validated file at each size, or Pillow's bundled
    face when no file was named."""
    from PIL import ImageFont

    if font_path is None:
        return lambda size: ImageFont.load_default(size=size)

    def make(size):
        try:
            return ImageFont.truetype(font_path, size)
        except OSError:
            raise ValueError(
                f"{COMMAND}: {os.path.basename(font_path)!r} is not a font "
                f"file FreeType can read"
            )

    return make


def _layout(draw, text, font, line_spacing, align):
    """(bbox, spacing) of the text block set in `font` at the origin:
    `spacing` is the extra pixels between lines that make each line's pitch
    `line_spacing` times the face's height."""
    ascent, descent = font.getmetrics()
    pitch = line_spacing * (ascent + descent)
    spacing = round(pitch - font.getbbox("A")[3])
    bbox = draw.multiline_textbbox(
        (0, 0), text, font=font, spacing=spacing, align=align
    )
    return bbox, spacing


def _fits(bbox, room):
    return bbox[2] - bbox[0] <= room[0] and bbox[3] - bbox[1] <= room[1]


def _fitted_size(draw, text, make_font, line_spacing, align, room):
    """The largest whole font size whose block fits `room`, by bisection."""
    low, high = 0, max(1, int(room[1]))
    while low < high:
        size = (low + high + 1) // 2
        bbox, _ = _layout(draw, text, make_font(size), line_spacing, align)
        if _fits(bbox, room):
            low = size
        else:
            high = size - 1
    if low == 0:
        raise ValueError(
            f"{COMMAND}: the text does not fit the "
            f"{room[0]:.0f}x{room[1]:.0f} px inside the margins even at size "
            f"1 - shorten it, lower 'margin' or make the frame larger"
        )
    return low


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
    if align not in TEXT_CARD_ALIGNS:
        raise ValueError(
            f"{COMMAND} needs 'align' as one of {list(TEXT_CARD_ALIGNS)}, got {align!r}"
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
    ink = card_colour(color, "color")
    image = Image.new("RGB", (width, height), card_colour(background, "background"))
    font_path = None if font is None else load_font_path(font)
    if not isinstance(text, str) or not text.strip():
        return image

    draw = ImageDraw.Draw(image)
    make_font = _font_maker(font_path)
    room = (width * (1 - 2 * margin), height * (1 - 2 * margin))
    if font_size is None:
        font_size = _fitted_size(draw, text, make_font, line_spacing, align, room)
    face = make_font(font_size)
    bbox, spacing = _layout(draw, text, face, line_spacing, align)
    if not _fits(bbox, room):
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
    choices={"align": TEXT_CARD_ALIGNS},
    static_check=text_card_errors,
    media_arguments=("font",),
    result_kind="image",
)
def _handle_text_card(task, arguments, previous_pipelines):
    """Draw a title or end card"""
    return text_card(**arguments)
