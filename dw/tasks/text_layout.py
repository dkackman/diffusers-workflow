"""Setting a block of text with Pillow, shared by `text_card` and
`text_overlay`: reading a colour, reading a font file, measuring a block and
fitting it to the room it has (#2189), and wrapping a caption (#2282).

Every helper that can refuse takes the `command` it refuses for, so the
message names what the author wrote.

With no `font` the face is Pillow's bundled one (`ImageFont.load_default`),
so text renders the same on every host. A `font` is a `.ttf`/`.otf` file on
the server - an `asset:` reference to an uploaded `font` asset, or a path -
read the way `apply_lut` reads its `.cube` (`dw/tasks/lut.py`): confined to
the media roots by `validate_media_path`, the CodeQL-modelled sanitizer, and
extension-checked. A bare font name is refused: Pillow would search the
system for it, past every check.
"""

import os

from ..references import NAMES_NO_FILE, is_ref

TEXT_ALIGNS = ("left", "center", "right")


def _security():
    from .. import security

    return security


def read_colour(command, value, name, mode="RGB"):
    """The tuple a colour argument names, in `mode` (RGB or RGBA), or
    ValueError worded as the command's refusal. The one parse, shared by the
    static check and the run."""
    from PIL import ImageColor

    try:
        return ImageColor.getcolor(value, mode)
    except (ValueError, AttributeError, TypeError):
        raise ValueError(
            f"{command} needs '{name}' as a colour Pillow reads - a name such "
            f"as 'white' or a #hex such as '#101010' - got {value!r}"
        )


def colour_problem(command, value, name):
    """The refusal for a colour Pillow cannot read, or None."""
    try:
        read_colour(command, value, name)
    except ValueError as error:
        return str(error)
    return None


def font_extension_problem(command, font, is_path=None):
    """The refusal for a `font` that names no .ttf/.otf file - a bare
    system name such as 'Arial' included - or None. `is_path` says whether
    the caller wrote a path, when `font` is only its file name."""
    extensions = sorted(_security().ALLOWED_FONT_EXTENSIONS)
    extension = os.path.splitext(str(font))[1].lower()
    if extension in extensions:
        return None
    if is_path is None:
        is_path = bool(os.path.dirname(str(font)))
    if extension:
        named = f"a {extension} file"
    else:
        named = "a file with no extension" if is_path else "a bare name"
    return (
        f"{command} needs 'font' as a {'/'.join(extensions)} font file - an "
        f"'asset:' reference to a font uploaded with upload_asset, or a path "
        f"- not {named} ({font!r}). A font is never looked up by system name"
    )


def font_errors(command, arguments):
    """[(argument, message)] for a literal `font` that is not a font file.
    An asset: or output: reference names its file, extension and all, so it
    is checked; any other reference is left to the run."""
    font = arguments.get("font")
    if not isinstance(font, str) or is_ref(NAMES_NO_FILE, font):
        return []
    problem = font_extension_problem(command, font)
    return [("font", problem)] if problem else []


def load_font_path(command, font):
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
            f"{command}: 'font' is a .ttf/.otf file - an asset: reference or "
            f"a path - not {type(font).__name__}"
        )
    refuse_url_for_local_file(font, "a font")
    path = validate_media_path(font, None, "a font", require_exists=False)
    problem = font_extension_problem(
        command, os.path.basename(path), is_path=bool(os.path.dirname(font))
    )
    if problem:
        raise InvalidInputError(problem)
    if not os.path.isfile(path):
        raise InvalidInputError(
            f"{command}: no font file at {os.path.basename(path)!r}. "
            f"{_security().FONT_RULE}."
        )
    return path


def font_maker(command, font):
    """`size -> font` for a `font` argument: the validated file at each
    size, or Pillow's bundled face when none was named."""
    from PIL import ImageFont

    if font is None:
        return lambda size: ImageFont.load_default(size=size)
    path = load_font_path(command, font)

    def make(size):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            raise ValueError(
                f"{command}: {os.path.basename(path)!r} is not a font "
                f"file FreeType can read"
            )

    return make


def layout(draw, text, font, line_spacing, align):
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


def fits(bbox, room):
    return bbox[2] - bbox[0] <= room[0] and bbox[3] - bbox[1] <= room[1]


def fitted_size(draw, text, make_font, line_spacing, align, room):
    """The largest whole font size, up to the room's height, whose block fits
    `room`, by bisection - 0 when none does."""
    low, high = 0, max(1, int(room[1]))
    while low < high:
        size = (low + high + 1) // 2
        bbox, _ = layout(draw, text, make_font(size), line_spacing, align)
        if fits(bbox, room):
            low = size
        else:
            high = size - 1
    return low


class _InkFont:
    """A font measured as `fits` measures a block: by the width of its ink.
    `ImageText.Text.wrap` reads a line's right edge from the origin, so an
    italic that starts left of the origin would overfill the room."""

    def __init__(self, font):
        self.font = font

    def getbbox(self, *args):
        left, top, right, bottom = self.font.getbbox(*args)
        return 0, top, right - left, bottom


def wrapped(text, font, width, fits_room):
    """The text broken between words into blocks of two lines, or of one where
    two do not pass `fits_room(block)`. Pillow breaks the lines, each as full
    as `width` allows; it has no limit on their number, so they are paired up
    here. A block is a string with its line break in it. Pillow raises
    ValueError for a word wider than `width`: whether every word fits is the
    caller's to check first."""
    from PIL import ImageText

    setting = ImageText.Text(" ".join(text.split()), _InkFont(font))
    setting.wrap(width)
    lines, blocks = setting.text.split("\n"), []
    while lines:
        if not fits_room(lines[0]):
            # Too tall together, as a room shorter than the face makes "Ag"
            lines[:1] = lines[0].split()
        count = 2 if fits_room("\n".join(lines[:2])) else 1
        blocks.append("\n".join(lines[:count]))
        lines = lines[count:]
    return blocks
