import os
import copy
import logging
from . import references
from .type_helpers import (
    NON_TYPE_KEYS,
    load_type_from_name,
    load_constant_from_name,
)
from .prompts import fetch_prompt
from .assets import fetch_asset, is_asset_reference
from .runs import fetch_output, is_output_reference
from .pipeline_processors.chain_rules import CHAIN_RESUME_FROM
from .argument_media import (
    is_media_reference,
    fetch_media,
    fetch_image_with_context,
    fetch_video,
    fetch_video_with_context,
)
from .security import (
    validate_constant_name,
    SecurityError,
    ALLOWED_VIDEO_EXTENSIONS,
)
from .locations import validate_media_path
from .argument_objects import (  # noqa: F401 - re-exported
    OMITTED,
    ALLOWED_FROM_FILE_EXTENSIONS,
    MEDIA_KINDS,
    object_type_key,
    names_no_media,
    realize_object,
    split_from_file_arguments,
    apply_field_overrides,
    validate_deferred_object,
    validate_constructed_object,
    names_a_previous_result,
    construct_object,
    build_objects,
    object_from_result,
    media_arguments,
    validate_media_location,
    resolve_relative_path,
)

logger = logging.getLogger("dw")

# A scheduler's constructor options. Its values are literal config (a string
# option such as algorithm_type: "dpmsolver++"), so the '*_type' key convention
# does not apply inside it (#1491)
FROM_CONFIG_ARGS_KEY = "from_config_args"


class EscapedString(str):
    """A string whose {} escape has already been consumed.

    Arguments are realized twice - once for the workflow's variables, and again for
    the steps the variables are substituted into. A variable's own name can look
    like a type reference ("weights_dtype": "{int4}"), so the first pass strips the
    braces and the second would load the bare name as a type. Marking the stripped
    value keeps the second pass from touching it, while it stays an ordinary string
    everywhere else.
    """


def is_escaped(value):
    """Whether a value is a type reference escaped with {} braces"""
    return isinstance(value, str) and value.startswith("{") and value.endswith("}")


# Helper functions for processing and loading workflow arguments
def realize_args(arg, base_dir=None, apply_key_conventions=True):
    """
    Recursively processes workflow arguments to:
    1. Convert type references into actual Python types
    2. Load images from file paths/URLs
    3. Load videos from file paths/URLs
    4. Construct objects that name a type and the file to build it from

    Args:
        arg: The arguments to process, modified in place
        base_dir: Directory relative file paths are resolved against - the
            workflow file's directory. Defaults to the process working directory
        apply_key_conventions: Whether a bare value loads by what its key looks
            like (an 'image'/'video'/'_type' name). Explicit references
            (asset:, output:, constant:, prompt:, a {media_type, location}
            dict) always resolve regardless of this flag - only the fallback
            that guesses from the key name is gated. The top-level variables
            dict is realized with this off (dw/workflow_run.py): a variable's own
            name is not the argument it will end up filling, so 'image' guessed
            a variable named that way into a PIL Image before the step that
            actually names its argument 'video' ever saw the value (#365).
            Off holds at every depth: a field of a variable's entry - the
            'video' of a for_each list of {name, video} objects - is no more
            the argument it fills than the variable's own name is, and loading
            it here handed 'item:video' a silent frame list rather than the
            file trim_video reads with its soundtrack (#1199). Objects are
            built by the steps pass too, once their '_type' has loaded
    """
    if isinstance(arg, dict):
        logger.debug(f"Processing dictionary arguments: {list(arg.keys())}")
        for k, v in arg.items():
            if k == CHAIN_RESUME_FROM and is_output_reference(v):
                # By key name, at any depth. A variable that a resume_from
                # names is held out of the variables pass by its caller,
                # whatever it is called (chain_rules.resume_variables).
                # A chain's resume_from stays the reference: the resume
                # resolves it itself, against the run ids that started before
                # this run, and refuses a resolved path as a location
                continue
            v, handled = _realize_explicit_reference(v, base_dir)
            arg[k] = v
            if handled:
                continue
            if k == FROM_CONFIG_ARGS_KEY and isinstance(v, dict):
                _realize_literal_options(v, base_dir)
                continue
            # Handle image loading for keys ending in '_image' or exactly 'image'
            if apply_key_conventions and (k.endswith("_image") or k == "image"):
                logger.debug(f"Loading image for key: {k}")
                arg[k] = fetch_image_with_context(v, base_dir, k)
            # get_frame/get_first_frame/get_last_frame only ever need one frame
            # out of their 'video' - loading the ordinary way decodes the whole
            # clip to throw all but one frame away, which is what OOM-killed a
            # long clip (#367). Recognized by the sibling 'command' on this same
            # task object, since that is the only place the command name and
            # this argument meet before a task handler runs
            elif (
                apply_key_conventions
                and k == "arguments"
                and arg.get("command") in _LAZY_FRAME_COMMANDS
            ):
                _realize_lazy_frame_arguments(v, base_dir)
            # Commands that use the file's own soundtrack: a file 'video'
            # loads with its audio, where the ordinary load reads frames alone
            elif (
                apply_key_conventions
                and k == "arguments"
                and isinstance(v, dict)
                and _reads_soundtrack(arg.get("command"), v)
            ):
                _realize_soundtrack_video_arguments(v, base_dir)
            # Handle video loading for keys ending in '_video' or exactly 'video'
            elif apply_key_conventions and (k.endswith("_video") or k == "video"):
                logger.debug(f"Loading video for key: {k}")
                # A guide holding its soundtrack (#649) needs the file's audio too
                arg[k] = fetch_video_with_context(
                    v, base_dir, k, with_audio=arg.get("audio") is True
                )
            # Handle type references, and the keys that only look like one
            elif apply_key_conventions and (
                k.endswith("_type") or k.endswith("_dtype") or k == "dtype"
            ):
                _realize_type_reference(arg, k, v)
            else:
                _realize_nested(arg, k, v, base_dir, apply_key_conventions)

    # Recursively process lists
    elif isinstance(arg, list):
        _realize_list(arg, base_dir, apply_key_conventions)


def _realize_literal_options(options, base_dir):
    """Realize a from_config_args dict: explicit references resolve, but no key
    is read by its name, so a string stays a string. A {} escape is still
    consumed, as it is under any '*_type' key."""
    realize_args(options, base_dir, apply_key_conventions=False)
    for key, value in options.items():
        if is_escaped(value) and not isinstance(value, EscapedString):
            options[key] = EscapedString(value.strip("{}"))


def _realize_explicit_reference(value, base_dir, containers=True):
    """Resolve the references that name their own value, whatever the argument
    is called, in the order they apply.

    Returns (value, handled). A path reference ('asset:'/'output:'), or a list
    or dict that may hold one, resolves first and always: what it stands for
    is a path, so everything after - the media conventions, an object's
    'from_file' - then handles it as the path it always was. That alone is not
    'handled': the caller carries the resolved value on to the conventions.
    A constant resolves before the conventions - what it holds is the value,
    not a file to load - and a stored prompt the same way, to its text, before
    the media conventions could mistake it for a file (the workflow's
    directory anchors prompt-library discovery). An explicit media reference
    loads under any argument name, since the key conventions only cover
    arguments named like their media. Those three are handled.

    `containers` is whether a list or dict value resolves too: a dict
    argument's values do, a list's items resolve as strings only - a list
    item that is a container is realized by the recursion instead."""
    if is_path_reference(value) or (containers and isinstance(value, (list, dict))):
        value = resolve_path_references(value, base_dir)
    if is_constant_reference(value):
        return fetch_constant(value), True
    if is_prompt_reference(value):
        return fetch_prompt(value, base_dir=base_dir), True
    if is_media_reference(value):
        return fetch_media(value, base_dir), True
    return value, False


def _realize_type_reference(arg, k, v):
    """Realize the value of a '*_type'/'*_dtype'/'dtype' key: a type name
    loads as the type, and the keys that only look like one stay strings."""
    if isinstance(v, EscapedString):
        # An earlier pass already consumed this value's escape
        return
    if k in NON_TYPE_KEYS:
        # The value stays a string, but the {} escape is still honored
        # so both the escaped and the bare spelling name the category
        if is_escaped(v):
            arg[k] = EscapedString(v.strip("{}"))
        return
    logger.debug(f"Processing type reference for key: {k}")
    # Allow escaping type references using {} brackets
    # this is for instances when the argument name is "something_type" but it is
    # not a reference to a python type, but rather a category or something else
    if isinstance(v, str):
        if is_escaped(v):
            arg[k] = EscapedString(v.strip("{}"))
        else:
            arg[k] = load_type_from_name(v, k)
    elif isinstance(v, type):
        # the value already a type
        arg[k] = v
    elif isinstance(v, dict) and k == PER_COMPONENT_DTYPE_KEY:
        arg[k] = realize_per_component_dtype(v, k)


# The key whose dict form names a dtype per pipeline component - diffusers'
# own {"default": ..., "<component>": ...} form of from_pretrained's torch_dtype
PER_COMPONENT_DTYPE_KEY = "torch_dtype"


def realize_per_component_dtype(value, key=PER_COMPONENT_DTYPE_KEY):
    """Realize a per-component torch_dtype dict: every value loads as a dtype.

    The keys are the pipeline's component names (plus 'default', which diffusers
    applies to every component the dict does not name - and without which those
    load as float32). Nothing here knows a model's components: any name passes
    through to diffusers. A value has to be a dtype name; a {} escape means
    "keep this a string", which no component can load as, so it is refused
    rather than handed on as a string diffusers would reject far from here. A
    value an earlier realize pass already loaded is kept."""
    realized = {}
    for component, dtype in value.items():
        if isinstance(dtype, EscapedString) or is_escaped(dtype):
            raise ValueError(
                f"{key} for component '{component}' is {{}}-escaped ({dtype!r}): "
                "a per-component dtype has to name a dtype, such as torch.float32"
            )
        if isinstance(dtype, str):
            try:
                realized[component] = load_type_from_name(dtype, key)
            except (ImportError, AttributeError, ValueError) as e:
                raise ValueError(
                    f"{key} for component '{component}' names an unknown dtype "
                    f"{dtype!r}: {e}"
                ) from e
        elif _is_dtype(dtype):
            realized[component] = dtype
        else:
            raise ValueError(
                f"{key} for component '{component}' has to be a dtype name such "
                f"as torch.float32, not {type(dtype).__name__} {dtype!r}"
            )
    return realized


def _is_dtype(value):
    """Whether a value is an already-loaded torch dtype"""
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a hard dependency
        return False
    return isinstance(value, torch.dtype)


def _realize_nested(arg, k, v, base_dir, apply_key_conventions=True):
    """Recursively process a nested value, then build any object it
    describes - the type reference it names is realized by the recursion."""
    realize_args(v, base_dir, apply_key_conventions)
    if not apply_key_conventions:
        # The type an object names has not loaded; the steps pass builds it
        return
    realized = realize_object(v, base_dir)
    if realized is OMITTED:
        raise ValueError(
            f"'{k}' names an object to build but the media it "
            f"would be built from is null. An optional one belongs "
            f"in a list, where it can be left out; on its own "
            f"there is nothing to leave it out of"
        )
    arg[k] = realized


def _realize_list(arg, base_dir, apply_key_conventions=True):
    """Realize a list in place: each entry resolves as an explicit reference
    or is processed and built as an object."""
    logger.debug("Processing list arguments")
    for i, item in enumerate(arg):
        item, handled = _realize_explicit_reference(item, base_dir, containers=False)
        arg[i] = item
        if handled:
            continue
        try:
            realize_args(item, base_dir, apply_key_conventions)
        except ValueError as error:
            if isinstance(item, dict) and "name" in item:
                raise ValueError(f"{error} (step '{item['name']}')") from error
            raise
        if apply_key_conventions:
            arg[i] = realize_object(item, base_dir)
    # An optional entry whose media is null leaves the list rather than
    # reaching the pipeline as a reference with nothing in it
    if any(item is OMITTED for item in arg):
        kept = [item for item in arg if item is not OMITTED]
        arg[:] = kept


def is_path_reference(value):
    """Whether a value is a reference that stands for a file's path - a
    stored asset, or something an earlier run wrote."""
    return is_asset_reference(value) or is_output_reference(value)


def resolve_path_references(value, base_dir=None):
    """Replace any reference that stands for a path with the path itself.

    A list is walked in place, because an 'image' argument may be a list of
    references and the key conventions hand the whole list to the loader at
    once - by then it is too late for a reference to be recognized.
    A {"location": ...} dict is walked the same way, for the same reason: the
    media conventions hand the whole dict to the loader, which reads the
    location out of it and joins it onto the workflow directory - so
    {"location": "asset:x.png"} passed validation (which sees every string)
    and then failed the run on a path that was never resolved. Other
    dictionaries are left alone: realize_args recurses into those itself,
    and each of their values reaches this on the way through.
    """
    if is_asset_reference(value):
        return fetch_asset(value, base_dir=base_dir)
    if is_output_reference(value):
        return fetch_output(value)
    if isinstance(value, list):
        for index, item in enumerate(value):
            value[index] = resolve_path_references(item, base_dir)
    elif isinstance(value, dict) and is_path_reference(value.get("location")):
        value["location"] = resolve_path_references(value["location"], base_dir)
    return value


def is_constant_reference(value):
    """Whether a value references a constant declared in python."""
    return references.is_ref(references.CONSTANT, value)


def is_prompt_reference(value):
    """Whether a value references a stored prompt in the prompt library."""
    return references.is_ref(references.PROMPT, value)


def fetch_constant(reference):
    """Read the value a 'constant:' reference names.

    A constant is data - a schedule, a default prompt, a token budget - so what the
    name resolves to has to be data too. Anything callable is refused: a type is
    named with a '_type' key and constructed there, and a workflow that could reach
    a function through this would be evaluating python rather than referencing it.

    Mutable values are copied. The workflow holds the module's own object otherwise,
    and a pipeline that consumes its sigmas in place would edit the library's
    constant for every later run in the process - the server's persistent worker
    keeps one alive for a whole session.

    Args:
        reference: The 'constant:dotted.NAME' string

    Returns:
        The value the name refers to

    Raises:
        ValueError: If the name resolves to nothing, or to something callable
        InvalidInputError: If the name is not a dotted python name
    """
    name = references.ref_name(references.CONSTANT, reference)
    if name is None:
        # A bare name reads as written: callers guard with is_constant_reference,
        # a direct caller need not
        name = reference
    name = validate_constant_name(name.strip())

    try:
        value = load_constant_from_name(name)
    except (ImportError, AttributeError) as error:
        raise ValueError(
            f"No constant named '{name}' - a constant reference names the module "
            f"it is declared in and the attribute to read from it ({error})"
        ) from error

    if callable(value):
        raise ValueError(
            f"'{name}' is a {type(value).__name__}, not a constant - "
            f"'constant:' reads a value, and a type is named with a "
            f"'_type' argument instead"
        )

    logger.info(f"Reading constant {name}")
    return copy.deepcopy(value) if isinstance(value, (list, dict, set)) else value


def realize_constants(arg):
    """Resolve every constant reference in a structure, and nothing else.

    Variables are declared before they are set: a value passed in is converted to
    the type of the declared default, so a default that is still the string naming
    a constant would type a schedule as text. Resolving them first makes the
    constant the declared value, which is what it is meant to be.

    Args:
        arg: The structure to resolve, modified in place
    """
    if isinstance(arg, dict):
        for k, v in arg.items():
            if is_constant_reference(v):
                arg[k] = fetch_constant(v)
            else:
                realize_constants(v)
    elif isinstance(arg, list):
        for i, item in enumerate(arg):
            if is_constant_reference(item):
                arg[i] = fetch_constant(item)
            else:
                realize_constants(item)


# get_frame and its two fixed-index siblings, and the assessment probes
# (dw/tasks/assess.py), which stream the file themselves - decoding it to a
# frame list first dropped the soundtrack they measure and failed every probe
# on an asset:/output: video (#387) - and window_video, which cuts the
# source's soundtrack with its frames and so reads the file with its audio
# (#601) - and trim_video, which cuts a soundtrack the same way (#627) - and
# generate_sound_effects, which samples the file at its own rates (#1133) - and
# detect_cuts, whose cuts report the file's fps and sample spans (#1373) - and
# track_people, which reads the file's fps and shots itself (#1375) - and
# matte_video, which streams the file a frame at a time (#2052) - and
# replace_cuts, whose result keeps the take's own soundtrack - see
# _realize_lazy_frame_arguments
_LAZY_FRAME_COMMANDS = frozenset(
    {
        "get_frame",
        "get_first_frame",
        "get_last_frame",
        "analyze_shots",
        "analyze_seams",
        "analyze_sync_drift",
        "analyze_held_frames",
        "analyze_face_drift",
        "export_timeline",
        "window_video",
        "trim_video",
        "generate_sound_effects",
        "detect_cuts",
        "track_people",
        "matte_video",
        "replace_cuts",
    }
)


def _reads_soundtrack(command, arguments):
    """Whether a task's 'video' loads with its soundtrack - see
    _realize_soundtrack_video_arguments. measure_lip_sync holds the mouth to
    the video's own track (#2216); interpolate_frames' refill keeps the take's
    frame count, so its soundtrack stays in sync and comes through (#1527)."""
    if command == "measure_lip_sync":
        return True
    return command == "interpolate_frames" and arguments.get("refill") is not None


def _realize_soundtrack_video_arguments(arguments, base_dir):
    """Realize a step's arguments with a file-based 'video' read as an
    AudioVideo, soundtrack and all (load_audio_video), rather than the
    frames-only load. A deferred reference stays deferred - an earlier
    step's AudioVideo carries its own audio - and everything but 'video' is
    realized the ordinary way. An 'asset:'/'output:' video resolves to its
    path first: this dict's values are read here, not by the realize_args
    loop that resolves them on the way through (#1553)."""
    if "video" in arguments:
        video = arguments["video"]
        if is_path_reference(video) or isinstance(video, (list, dict)):
            video = resolve_path_references(video, base_dir)
        arguments["video"] = fetch_video_with_context(
            video, base_dir, "video", with_audio=True
        )
    for k, v in list(arguments.items()):
        if k == "video":
            continue
        single = {k: v}
        realize_args(single, base_dir)
        arguments[k] = single[k]


def _realize_lazy_frame_arguments(arguments, base_dir):
    """Realize a get_frame/get_first_frame/get_last_frame or probe step's
    arguments, reading a file-based 'video' by reference rather than decoding
    it (#367, #387).

    Everything but 'video' is realized the ordinary way. A 'video' naming a
    real file or an asset/output path becomes a VideoFileReference the task
    reads one frame out of by seeking, or a probe streams; a 'previous_result:'/'variable:'
    reference is still deferred, and a URL still goes through the ordinary
    eager fetch_video, since a seek needs a local, seekable file.
    """
    from .tasks.video_utils import VideoFileReference

    if "video" in arguments:
        video = arguments["video"]
        if is_path_reference(video) or isinstance(video, (list, dict)):
            video = resolve_path_references(video, base_dir)
        deferred = references.is_ref(references.LAZY_MEDIA, video)
        url = isinstance(video, str) and (
            video.startswith("http://") or video.startswith("https://")
        )
        if isinstance(video, str) and not deferred and not url:
            validated_path = validate_media_path(video, base_dir, "a video argument")
            ext = os.path.splitext(validated_path)[1].lower()
            if ext not in ALLOWED_VIDEO_EXTENSIONS:
                raise SecurityError(f"Video file extension not allowed: {ext}")
            arguments["video"] = VideoFileReference(validated_path)
        elif video is not None:
            arguments["video"] = fetch_video(video, base_dir)

    for k, v in list(arguments.items()):
        if k == "video":
            continue
        single = {k: v}
        realize_args(single, base_dir)
        arguments[k] = single[k]
