"""
Security utilities for input validation and safe file operations.
"""

import os
import re
import logging
import unicodedata
from pathlib import Path
from urllib.parse import urlparse
from typing import Union, List, Optional

from .references import VARIABLE_NAME_CHARACTERS

logger = logging.getLogger("dw")

# Security constants
MAX_PATH_LENGTH = 4096
MAX_FILENAME_LENGTH = 255
MAX_JSON_SIZE = 50 * 1024 * 1024  # 50MB
MAX_VARIABLE_NAME_LENGTH = 100
# A stored prompt resolved into a sub-workflow's argument (the H3 Context-IR system
# prompt, about 11k characters) passes through this guard, so it sits above that with
# headroom.
MAX_VARIABLE_VALUE_LENGTH = 20000
MAX_CONSTANT_NAME_LENGTH = 200
DEFAULT_MAX_STRING_LENGTH = 1000
MAX_FILE_PATH_LENGTH = 1000
ALLOWED_JSON_EXTENSIONS = {".json"}
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".webm"}
ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg"}
# A 3D colour lookup table apply_lut reads (dw/tasks/lut.py)
ALLOWED_LUT_EXTENSIONS = {".cube"}
# A font file the text tasks draw with (dw/tasks/text_layout.py), parsed by FreeType
ALLOWED_FONT_EXTENSIONS = {".ttf", ".otf"}
# What a `font` argument may be, said by every refusal of one
FONT_RULE = (
    f"A font is a {'/'.join(sorted(ALLOWED_FONT_EXTENSIONS))} font file - an "
    "'asset:' reference to a font uploaded with upload_asset, or a path - and "
    "is never looked up by system name"
)
# The most pixels an image a caller names is decoded at. A PNG header can claim
# any size, and Pillow only warns below twice its own MAX_IMAGE_PIXELS, so this
# is checked after Image.open and before anything decodes. An 8K frame is 33M.
# dw_mcp keeps its own copy (it cannot import dw), pinned equal by a test.
MAX_DECODE_PIXELS = 50_000_000

# Dangerous path patterns (handle both Unix and Windows paths)
DANGEROUS_PATTERNS = [
    r"(^|/)\.\.(/|$)",  # A parent-directory segment ('..' inside a name is fine)
    r"~[\\/]",  # Home directory expansion
    r"^/dev/",  # Device files (Unix)
    r"^/proc/",  # Process files (Unix)
    r"^/sys/",  # System files (Unix)
]


class SecurityError(Exception):
    """Base exception for security-related errors."""

    pass


class PathTraversalError(SecurityError):
    """Raised when path traversal attempt is detected."""

    pass


class InvalidInputError(SecurityError):
    """Raised when input validation fails."""

    pass


class UntrustedWorkflowError(SecurityError):
    """Raised when an untrusted workflow reaches the code-execution surface.

    Loading a workflow JSON file is not a passive data-load: pre_load_modules,
    a dotted '*_type'/'*_dtype'/'dtype'/'config_type' value, and a 'constant:'
    reference all run importlib.import_module() on a name the file supplies,
    which executes that module's top-level code. See docs/SECURITY.md's Trust
    model section. Untrusted here means "not explicitly vouched for by
    --trust-workflows" - the default - not "known malicious".
    """

    pass


def validate_path(
    path: Union[str, Path], base_dir: Optional[str] = None, allow_create: bool = True
) -> str:
    """
    Validate and sanitize file paths to prevent path traversal attacks.

    Args:
        path: The path to validate
        base_dir: Optional base directory to restrict access to
        allow_create: Whether to allow creation of non-existent paths

    Returns:
        Absolute, sanitized path

    Raises:
        PathTraversalError: If path contains dangerous patterns
        InvalidInputError: If path is invalid or too long
    """
    if not path:
        raise InvalidInputError("Path cannot be empty")

    path_str = str(path)

    # Check path length
    if len(path_str) > MAX_PATH_LENGTH:
        raise InvalidInputError(f"Path too long: {len(path_str)} > {MAX_PATH_LENGTH}")

    # Check for null bytes
    if "\x00" in path_str:
        raise InvalidInputError("Path contains null bytes")

    # Normalize path separators for consistent checking across platforms
    normalized_path = path_str.replace("\\", "/")

    # Check for dangerous patterns
    for pattern in DANGEROUS_PATTERNS:
        if re.search(pattern, normalized_path, re.IGNORECASE):
            raise PathTraversalError(
                f"Path contains dangerous pattern matching {pattern}"
            )

    # Convert to absolute path and resolve. normpath after realpath is a
    # no-op for correctness but keeps the value in the normalized shape
    # security scanners recognize as sanitized
    try:
        abs_path = os.path.abspath(os.path.expanduser(path_str))
        resolved_path = os.path.normpath(os.path.realpath(abs_path))
    except (OSError, ValueError) as e:
        raise InvalidInputError(f"Invalid path: {e}")

    # Check if path is within base directory if specified
    if base_dir:
        try:
            base_abs = os.path.abspath(os.path.expanduser(base_dir))
            base_real = os.path.normpath(os.path.realpath(base_abs))
        except (OSError, ValueError) as e:
            raise InvalidInputError(f"Invalid base directory: {e}")

        # Containment on the fully resolved paths: equal to the base, or a
        # descendant of it. The os.sep suffix stops a sibling with the base
        # as a name prefix (/base-evil vs /base); realpath above already
        # collapsed symlinks and '..' on both sides, which also makes a
        # different-drive Windows path fail the prefix test
        if resolved_path != base_real and not resolved_path.startswith(
            base_real + os.sep
        ):
            # By its name as asked for: the text reaches HTTP and MCP callers,
            # and the resolved path says where on the server a link leads
            logger.debug(f"Refused path: {path_str} -> {resolved_path}")
            raise PathTraversalError(
                f"Path outside allowed directory: {os.path.basename(normalized_path.rstrip('/'))!r}"
            )

    # Check filename length
    filename = os.path.basename(resolved_path)
    if len(filename) > MAX_FILENAME_LENGTH:
        raise InvalidInputError(
            f"Filename too long: {len(filename)} > {MAX_FILENAME_LENGTH}"
        )

    # Check if path exists or creation is allowed
    if not os.path.exists(resolved_path) and not allow_create:
        raise InvalidInputError(f"Path does not exist: {resolved_path}")

    logger.debug(f"Validated path: {path_str} -> {resolved_path}")
    return resolved_path


def failure_reason(error: Exception) -> str:
    """An exception's message for a client. The text of a failed file
    operation ends with the file's absolute path, so that one is answered
    with its reason and the file's own name."""
    if isinstance(error, OSError) and error.filename is not None and error.strerror:
        return f"{error.strerror}: {os.path.basename(str(error.filename))!r}"
    return str(error)


def contained(path: Union[str, Path], root: Union[str, Path]) -> bool:
    """Whether path, symlinks resolved, lies inside root, symlinks resolved.

    For a listing that walks a directory with os.walk: a file symlink shows
    up among the names like any other file, and naming it would carry the
    target's name, size or content out of the root. Both sides are resolved,
    so a root that is itself a link (a data volume) still contains its own
    files, while a link inside it pointing elsewhere does not.
    """
    real_root = os.path.realpath(root)
    real = os.path.realpath(path)
    return real == real_root or real.startswith(real_root.rstrip(os.sep) + os.sep)


def validate_file_extension(path: str, allowed_extensions: set) -> str:
    """
    Validate file extension against allowed list.

    Args:
        path: File path to validate
        allowed_extensions: Set of allowed extensions (with dots)

    Returns:
        The validated path

    Raises:
        InvalidInputError: If extension is not allowed
    """
    ext = os.path.splitext(path)[1].lower()
    if ext not in allowed_extensions:
        raise InvalidInputError(f"File extension not allowed: {ext}")
    return path


def validate_workflow_path(path: str, workflow_dir: str = None) -> str:
    """Validate workflow file paths."""
    validated = validate_path(path, workflow_dir, allow_create=False)
    return validate_file_extension(validated, ALLOWED_JSON_EXTENSIONS)


def validate_prompt_path(path: str, prompt_dir: str) -> str:
    """Validate stored prompt file paths, confined to the prompt directory."""
    validated = validate_path(path, prompt_dir, allow_create=False)
    return validate_file_extension(validated, ALLOWED_JSON_EXTENSIONS)


def validate_lora_path(path: str, lora_dir: str) -> str:
    """Validate LoRA catalog entry paths, confined to the LoRA library."""
    validated = validate_path(path, lora_dir, allow_create=False)
    return validate_file_extension(validated, ALLOWED_JSON_EXTENSIONS)


def validate_output_path(path: str, output_dir: str) -> str:
    """Validate output file paths."""
    return validate_path(path, output_dir, allow_create=True)


def validate_url(url: str) -> str:
    """
    Validate URL format and scheme.

    Args:
        url: URL to validate

    Returns:
        The validated URL

    Raises:
        InvalidInputError: If URL is invalid or uses dangerous scheme
    """
    if not url:
        raise InvalidInputError("URL cannot be empty")

    # urllib.parse and urllib3 disagree on where a backslash ends the host:
    # 'http://169.254.169.254\@example.com/' is example.com to the check and
    # 169.254.169.254 to the request. No valid URL needs one, so refuse it
    # rather than pick a parser
    if "\\" in url:
        raise InvalidInputError(
            f"Invalid URL: '{url}' contains a backslash, which parsers read "
            f"differently - percent-encode it as %5C if it belongs in the path"
        )

    try:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"}:
            raise InvalidInputError(f"URL scheme not allowed: {parsed.scheme}")
        if not parsed.netloc:
            raise InvalidInputError("URL must have a valid domain")
        return url
    except Exception as e:
        raise InvalidInputError(f"Invalid URL: {e}")


def sanitize_command_args(args: List[str]) -> List[str]:
    """
    Sanitize command arguments for subprocess execution with shell=False.

    When using subprocess with a list of arguments and shell=False, Python
    handles argument separation safely without shell interpretation. This
    function validates that arguments don't contain shell metacharacters
    that could be dangerous if shell=True were accidentally used.

    Args:
        args: List of command arguments

    Returns:
        List of validated arguments (no modification needed for shell=False)

    Raises:
        InvalidInputError: If arguments contain dangerous content
    """
    sanitized = []

    for arg in args:
        if not isinstance(arg, str):
            arg = str(arg)

        # Check for dangerous characters that would be problematic with shell=True
        # Even though we use shell=False, this prevents accidental security issues
        if any(char in arg for char in ["`", "$", "|", "&", ";", ">", "<", "\n", "\r"]):
            raise InvalidInputError(f"Argument contains dangerous characters: {arg}")

        # With shell=False, we don't need shlex.quote() - Python handles it safely
        # Just validate and pass through
        sanitized.append(arg)

    return sanitized


def validate_variable_name(name: str) -> str:
    """
    Validate variable names to prevent injection attacks.

    Args:
        name: Variable name to validate

    Returns:
        The validated variable name

    Raises:
        InvalidInputError: If name is invalid
    """
    if not name:
        raise InvalidInputError("Variable name cannot be empty")

    # Allow only alphanumeric characters, underscores, and hyphens
    if not re.match(rf"^[a-zA-Z_][{re.escape(VARIABLE_NAME_CHARACTERS)}]*\Z", name):
        raise InvalidInputError(f"Invalid variable name: {name}")

    if len(name) > MAX_VARIABLE_NAME_LENGTH:
        raise InvalidInputError(
            f"Variable name too long: {len(name)} > {MAX_VARIABLE_NAME_LENGTH}"
        )

    return name


# A stored prompt's name: a file name, optionally under one folder. Each
# segment starts with a word character, which precludes '..', hidden files,
# and absolute paths without a second scan. Anchored with \Z, not $ - $ also
# matches before a trailing newline, which would admit names no listing can
# round-trip (the same reason the variable and constant patterns use \Z)
PROMPT_REFERENCE_CHARACTERS = r"[\w.-]"
PROMPT_REFERENCE_PATTERN = r"^[\w][\w.-]*(/[\w][\w.-]*)?\Z"
MAX_PROMPT_REFERENCE_LENGTH = 200


def _name_fault(name: str, allowed: str) -> str:
    """Which part of `name` the pattern objected to, as a clause, or ''.

    A name that fails one of these patterns used to be echoed back beside a
    description of a *valid* name and nothing else, so a caller who had
    passed a name the server itself produced had to bisect it character by
    character to find the objection (#162). Naming the character turns that
    into a one-line fix.
    """
    if not allowed:
        return ""
    for position, character in enumerate(name):
        if character == "/":
            continue
        if not re.fullmatch(allowed, character):
            return (
                f" - {character!r} (position {position}) is not a character "
                f"this kind of name may contain"
            )
    for position, segment in enumerate(name.split("/")):
        if not segment:
            return f" - segment {position + 1} is empty"
        if not re.fullmatch(r"\w", segment[0]):
            return (
                f" - segment {segment!r} starts with {segment[0]!r}, and every "
                f"segment must start with a letter, digit or underscore"
            )
    return ""


def _validate_name(
    name: str,
    pattern: str,
    max_length: int,
    what: str,
    hint: str,
    allowed: str = "",
) -> str:
    """Shared body of the reference/name validators below: an empty check, a
    length check, then the pattern - length before pattern so a name that
    fails both reports the shorter, cheaper-to-fix complaint first, matching
    what each validator already reported on its own.

    Args:
        name: The value to validate
        pattern: Regex the name must fully match
        max_length: Longest allowed length
        what: Short label for the messages ('Prompt name', 'Asset name', ...)
        hint: The rest of the "invalid" message, describing what a valid one
            looks like

    Raises:
        InvalidInputError: If name is invalid
    """
    if not name:
        raise InvalidInputError(f"{what} cannot be empty")

    if len(name) > max_length:
        raise InvalidInputError(f"{what} too long: {len(name)} > {max_length}")

    if not re.match(pattern, name):
        raise InvalidInputError(
            f"Invalid {what.lower()}: {name}{_name_fault(name, allowed)} - {hint}"
        )

    return name


def validate_prompt_reference(name: str) -> str:
    """
    Validate the name a 'prompt:' reference points at.

    The name is joined onto the prompt directory to find the file, so it is
    checked before anything touches the filesystem - a plain name or one
    folder deep, matching how the prompt library is organized.

    Args:
        name: Prompt name to validate

    Returns:
        The validated name

    Raises:
        InvalidInputError: If name is invalid
    """
    return _validate_name(
        name,
        PROMPT_REFERENCE_PATTERN,
        MAX_PROMPT_REFERENCE_LENGTH,
        "Prompt name",
        "a prompt is named by its file under the prompt directory, at most "
        "one folder deep, like 'scenic_landscape' or 'minimax/fox_dawn'",
        allowed=PROMPT_REFERENCE_CHARACTERS,
    )


def validate_lora_name(name: str) -> str:
    """Validate a LoRA catalog entry's name before it is joined onto a
    library root: a plain name or one family folder deep."""
    return _validate_name(
        name,
        PROMPT_REFERENCE_PATTERN,
        MAX_PROMPT_REFERENCE_LENGTH,
        "LoRA name",
        "a catalog entry is named by its file under the LoRA library, at most "
        "one folder deep, like 'qwen-image/voxel-style'",
        allowed=PROMPT_REFERENCE_CHARACTERS,
    )


# A stored asset's name: a file name with its extension, optionally under
# folders. Each segment starts with a word character, which precludes '..',
# hidden files and absolute paths; the depth cap keeps a name a name. A prompt
# is named without its extension and lives at most one folder deep - an asset
# carries its extension, because which file it is depends on it, and media
# libraries nest deeper than prompt libraries do
# '@' for the same reason OUTPUT_REFERENCE_PATTERN carries it: keeping a
# `for_each` member's file as an asset defaults its name to that file's
# base name, which carries the '@' the engine wrote (#162)
ASSET_REFERENCE_CHARACTERS = r"[\w.@-]"
ASSET_REFERENCE_PATTERN = r"^[\w][\w.@-]*(/[\w][\w.@-]*){0,4}\Z"
MAX_ASSET_REFERENCE_LENGTH = 400


def validate_asset_reference(name: str) -> str:
    """
    Validate the name an 'asset:' reference points at.

    The name is joined onto the asset directory to find the file, so it is
    checked before anything touches the filesystem. Containment in the
    library is checked separately, by the validate_path call that joins it.

    Args:
        name: Asset name to validate

    Returns:
        The validated name

    Raises:
        InvalidInputError: If name is invalid
    """
    return _validate_name(
        name,
        ASSET_REFERENCE_PATTERN,
        MAX_ASSET_REFERENCE_LENGTH,
        "Asset name",
        "an asset is named by its file under the asset directory, with its "
        "extension and at most four folders deep, like 'iris.jpg' or "
        "'gyre/frames/iris.jpg'",
        allowed=ASSET_REFERENCE_CHARACTERS,
    )


# A generated output's name: the workflow's identity, the run, and the file -
# deeper than an asset name because the identity itself can nest, and the run
# id is a segment of its own.
#
# '@' is here because the engine writes it: a `for_each` member is named
# '<group>@<entry>' and its files carry that in their base name, so a whole
# class of files the server named could not be named back to it (#162). It
# is safe in a path - not a separator, not '..', and containment is still
# checked by the validate_path that joins the name onto the output root -
# and a name still may not *start* with it.
OUTPUT_REFERENCE_CHARACTERS = r"[\w.@-]"
_OUTPUT_SEGMENT = r"[\w][\w.@-]*"
OUTPUT_REFERENCE_PATTERN = rf"^{_OUTPUT_SEGMENT}(/{_OUTPUT_SEGMENT}){{1,6}}\Z"
MAX_OUTPUT_REFERENCE_LENGTH = 500
# A run, or every run of one workflow: an output name cut short of its
# file, so whatever a copy between workspaces takes can be named after it
OUTPUT_PREFIX_PATTERN = rf"^{_OUTPUT_SEGMENT}(/{_OUTPUT_SEGMENT}){{0,6}}\Z"


def validate_output_reference(name: str) -> str:
    """
    Validate the name an 'output:' reference points at.

    The name is joined onto the output directory to find the file, so it is
    checked before anything touches the filesystem. Containment is checked
    separately, by the validate_path call that joins it - after any 'latest'
    segment has been expanded, so what is checked is the real path.

    Args:
        name: Output name to validate

    Returns:
        The validated name

    Raises:
        InvalidInputError: If name is invalid
    """
    return _validate_name(
        name,
        OUTPUT_REFERENCE_PATTERN,
        MAX_OUTPUT_REFERENCE_LENGTH,
        "Output name",
        "an output is named by the workflow that made it, the run, and the "
        "file, like 'ltx2/Gyre/latest/Gyre-still.0-0.0.png'",
        allowed=OUTPUT_REFERENCE_CHARACTERS,
    )


def validate_output_prefix(name: str) -> str:
    """
    Validate the leading segments of an output name: `<workflow>/<run id>`
    or a bare `<workflow>`, as a copy between workspaces names runs. The
    segment rule is validate_output_reference's; containment is checked by
    the validate_path that joins the name.

    Raises:
        InvalidInputError: If name is invalid
    """
    return _validate_name(
        name,
        OUTPUT_PREFIX_PATTERN,
        MAX_OUTPUT_REFERENCE_LENGTH,
        "Run name",
        "name a run as '<workflow>/<run id>', as the gallery lists it, or a "
        "bare '<workflow>' for all its runs",
        allowed=OUTPUT_REFERENCE_CHARACTERS,
    )


# A step's result 'subfolder': a relative path under the run directory. The
# segment rule is OUTPUT_REFERENCE_PATTERN's, so every subfolder the engine
# writes is one a later workflow can name with 'output:'. It also refuses a
# backslash, which DANGEROUS_PATTERNS does not - '"final\\x"' would be one
# directory on POSIX and two on Windows
SUBFOLDER_PATTERN = r"^[\w][\w.-]*(/[\w][\w.-]*)*\Z"
MAX_SUBFOLDER_LENGTH = 200


def validate_subfolder(name: str) -> str:
    """
    Validate the shape of a result 'subfolder'.

    Containment is checked separately, by the validate_output_path call
    that joins it onto the run directory.

    Args:
        name: The subfolder as written in the workflow

    Returns:
        The validated name

    Raises:
        InvalidInputError: If the name is not a valid subfolder
    """
    return _validate_name(
        name,
        SUBFOLDER_PATTERN,
        MAX_SUBFOLDER_LENGTH,
        "Subfolder",
        "a subfolder is one or more path segments under the run directory, "
        "each starting with a letter, digit or underscore, like 'final' or "
        "'shots/act-1'",
    )


def validate_file_base_name(name: str) -> str:
    """
    Validate a result 'file_base_name': a name, never a path.

    A separator here used to pass validation and then fail at open() because
    the directory did not exist. Placement is what 'subfolder' is for.

    Raises:
        InvalidInputError: If the name carries a path separator
    """
    if "/" in name or "\\" in name:
        raise InvalidInputError(
            f"Invalid file_base_name: {name} - a file_base_name is a name, not "
            f"a path; to write into a subfolder of the run directory set "
            f"'subfolder' on the result instead"
        )
    # The file is named back with 'output:', so its base name must be made of
    # what an output name segment may hold (#1249) - same per-character message
    if not name:
        raise InvalidInputError("Invalid file_base_name: cannot be empty")
    if not re.fullmatch(_OUTPUT_SEGMENT, name):
        raise InvalidInputError(
            f"Invalid file_base_name: {name}{_name_fault(name, OUTPUT_REFERENCE_CHARACTERS)}"
            f" - a file_base_name is one name of letters, digits, '_', '.', '@' "
            f"and '-', starting with a letter, digit or underscore, so the file "
            f"it names can be referenced with 'output:'"
        )
    return name


def validate_content_type(value: str) -> str:
    """
    Validate a result 'content_type': a MIME type, never a bare word.

    A bare word like 'video' passed here clean and then failed deep inside
    a writer, in a traceback naming neither the field nor the value - the
    writer's own dispatch matches 'video' as a startswith prefix of
    'video/mp4' and takes that branch anyway, then fails for lack of a real
    extension to write. This only checks the shape; which MIME types this
    engine actually has a writer for is the caller's business.

    Raises:
        InvalidInputError: If the value is not a string, or not shaped like
            a MIME type
    """
    if not isinstance(value, str):
        raise InvalidInputError(f"Invalid content_type: {value!r} - expected a string")
    if value.count("/") != 1 or "" in value.split("/"):
        raise InvalidInputError(
            f"Invalid content_type: {value!r} - content_type wants a MIME "
            f"type like 'video/mp4' or 'image/png', not a bare word"
        )
    return value


# A workspace's name: one path segment, starting with a word character, so
# '..', hidden names and anything with a separator in it are all excluded
# before the name is joined onto the workspace root
WORKSPACE_NAME_PATTERN = r"^[\w][\w.-]*\Z"
MAX_WORKSPACE_NAME_LENGTH = 100


def workspace_name_key(name: str) -> str:
    """What two workspace names are compared by: equal keys are one entry on
    a case-insensitive, normalising filesystem (macOS, Windows), so
    `Requests.json` is `requests.json` there. Compatibility forms fold too
    (a full-width letter), which is stricter than any filesystem and keeps
    look-alikes of the root's own names out."""
    return unicodedata.normalize("NFKC", name).casefold()


def validate_workspace_name(name: str, *, reserved) -> str:
    """
    Validate a workspace name.

    Args:
        name: Workspace name to validate
        reserved: The workspace root's own folder and file names, which no
            workspace may take in any letter case (`workspace_name_key`;
            workspace.RESERVED_WORKSPACE_NAMES). Required, with no
            default - a validator must not quietly do less when a caller
            forgets it - and passed in because security sits below workspace

    Returns:
        The validated name

    Raises:
        InvalidInputError: If the name is not one a workspace can take
    """
    _validate_name(
        name,
        WORKSPACE_NAME_PATTERN,
        MAX_WORKSPACE_NAME_LENGTH,
        "Workspace name",
        "a workspace is one folder under the workspace root, named with "
        "letters, numbers, dot, dash or underscore",
    )

    key = workspace_name_key(name)
    if any(key == workspace_name_key(taken) for taken in reserved):
        raise InvalidInputError(
            f"'{name}' is one of the workspace root's own names "
            f"({', '.join(reserved)}, in any letter case) and cannot name a "
            "workspace"
        )

    return name


# A request id or item key in the requests ledger (dw/ledger.py): lowercase
# letters, digits and dash, starting with a letter or digit, at most 64 - so
# no separator, dot or traversal can reach a path or a URL segment
LEDGER_KEY_PATTERN = r"^[a-z0-9][a-z0-9-]{0,63}\Z"
MAX_LEDGER_KEY_LENGTH = 64


def validate_ledger_key(key: str, what: str = "Ledger key") -> str:
    """
    Validate a requests-ledger id or item key.

    Raises:
        InvalidInputError: If the key is not 1-64 of a-z, 0-9 and dash,
            starting with a letter or digit
    """
    if not isinstance(key, str):
        raise InvalidInputError(f"{what} must be a string")
    return _validate_name(
        key,
        LEDGER_KEY_PATTERN,
        MAX_LEDGER_KEY_LENGTH,
        what,
        "use 1-64 lowercase letters, digits or dashes, starting with a letter or digit",
    )


# A dotted python name: identifiers separated by dots, and nothing else
CONSTANT_NAME_PATTERN = r"^[a-zA-Z_][a-zA-Z0-9_]*(\.[a-zA-Z_][a-zA-Z0-9_]*)*\Z"


def validate_constant_name(name: str) -> str:
    """
    Validate the dotted name of a python constant a workflow references.

    Resolving a name imports the module it lives in, which runs that module's
    code, so the name is checked before anything is imported - identifiers and
    dots only, no relative paths and nothing to evaluate.

    Args:
        name: Dotted name to validate

    Returns:
        The validated name

    Raises:
        InvalidInputError: If name is invalid
    """
    if not name:
        raise InvalidInputError("Constant name cannot be empty")

    if not re.match(CONSTANT_NAME_PATTERN, name):
        raise InvalidInputError(
            f"Invalid constant name: {name} - a constant is named by its module "
            f"and the attribute to read from it, like "
            f"'diffusers.pipelines.ltx2.utils.DISTILLED_SIGMA_VALUES'"
        )

    if len(name) > MAX_CONSTANT_NAME_LENGTH:
        raise InvalidInputError(
            f"Constant name too long: {len(name)} > {MAX_CONSTANT_NAME_LENGTH}"
        )

    return name


# A git commit: hex digits only, short (7) to full (40) SHA-1 length. Used
# to pin the diffusers updater's "git+URL@<commit>" install target - a git
# ref grammar accepts far more than a hash would (branch names, shell-
# adjacent punctuation), so this is deliberately narrower than "anything
# git allows"
COMMIT_HASH_PATTERN = r"^[0-9a-fA-F]{7,40}\Z"


def validate_commit_hash(commit: str) -> str:
    """
    Validate a git commit hash before it is interpolated into a
    'git+<url>@<commit>' pip install target.

    Args:
        commit: Commit hash to validate

    Returns:
        The validated commit hash

    Raises:
        InvalidInputError: If the hash is not 7-40 hex characters
    """
    if not commit:
        raise InvalidInputError("Commit hash cannot be empty")

    if not re.match(COMMIT_HASH_PATTERN, commit):
        raise InvalidInputError(
            f"Invalid commit hash: {commit} - expected 7 to 40 hex characters"
        )

    return commit


def validate_weight_name(name, suffixes=None, what="weight_name", subfolders=True):
    """A file name inside a Hub repo: relative, and never climbing out of it.

    `hf_hub_download(filename=...)` joins the name onto the local cache
    directory, so a name shaped like a path is a path on this machine. A
    subfolder is legitimate where `subfolders` allows one (an IP adapter's
    lives under one); an absolute path, a backslash, a drive, an empty segment or a '.'/'..'
    segment is not. The refusal names only what the caller wrote, never a
    directory on the server.

    Here rather than in `dw/locations.py` with the other Hub-name policy:
    `dw/tasks/weights.py` reads it on every validate and must stay a leaf
    of the package (see its docstring).

    Args:
        name: The file name the workflow supplied
        suffixes: The file endings allowed, or None for any
        what: Short phrase naming the argument, for the error message
        subfolders: Whether the name may hold a '/' at all

    Raises:
        PathTraversalError: On a name that is not a plain relative path
        InvalidInputError: On an empty name, or one with a refused ending
    """
    if not isinstance(name, str) or not name.strip():
        raise InvalidInputError(f"Refusing an empty {what}.")
    if "\x00" in name:
        raise InvalidInputError(f"Refusing a {what} containing a null byte.")
    if name.startswith(("/", "~")) or "\\" in name or ":" in name:
        raise PathTraversalError(
            f"Refusing a {what} of '{name}': it names a file inside the model "
            f"repo, so it must be a relative path - no leading '/' or '~', no "
            f"backslash, no drive."
        )
    if any(segment in ("", ".", "..") for segment in name.split("/")):
        raise PathTraversalError(
            f"Refusing a {what} of '{name}': it has an empty, '.' or '..' "
            f"path segment, so it does not name a file inside the model repo."
        )
    if not subfolders and "/" in name:
        raise PathTraversalError(
            f"Refusing a {what} of '{name}': it is a file name, not a path - no '/'."
        )
    if suffixes and not name.lower().endswith(tuple(suffixes)):
        raise InvalidInputError(
            f"Refusing a {what} of '{name}': only "
            f"{', '.join(repr(suffix) for suffix in suffixes)} weights are "
            f"read here."
        )
    return name


def validate_json_size(file_path: str) -> None:
    """
    Validate JSON file size before loading.

    Args:
        file_path: Path to JSON file

    Raises:
        InvalidInputError: If file is too large
    """
    try:
        size = os.path.getsize(file_path)
        if size > MAX_JSON_SIZE:
            raise InvalidInputError(f"JSON file too large: {size} > {MAX_JSON_SIZE}")
    except OSError as e:
        raise InvalidInputError(f"Cannot check file size: {e}")


def validate_string_input(
    value: str, max_length: int = DEFAULT_MAX_STRING_LENGTH, allow_empty: bool = False
) -> str:
    """
    Validate string input for basic safety.

    Args:
        value: String to validate
        max_length: Maximum allowed length
        allow_empty: Whether empty strings are allowed

    Returns:
        The validated string

    Raises:
        InvalidInputError: If string is invalid
    """
    if not allow_empty and not value:
        raise InvalidInputError("String cannot be empty")

    if len(value) > max_length:
        raise InvalidInputError(f"String too long: {len(value)} > {max_length}")

    # Check for null bytes and control characters
    if "\x00" in value or any(ord(c) < 32 for c in value if c not in "\t\n\r"):
        raise InvalidInputError("String contains invalid characters")

    return value


def safe_join_path(*parts: str) -> str:
    """
    Safely join path components with validation.

    Args:
        *parts: Path components to join

    Returns:
        Safely joined path

    Raises:
        InvalidInputError: If any component is invalid
    """
    # Validate each component
    for part in parts:
        if not part:
            continue
        validate_string_input(part, MAX_FILENAME_LENGTH)
        if ".." in part or "/" in part or "\\" in part:
            raise InvalidInputError(
                f"Path component contains invalid characters: {part}"
            )

    return os.path.join(*parts)
