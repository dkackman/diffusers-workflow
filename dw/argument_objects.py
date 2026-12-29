"""Building the objects a step's arguments describe: recognizing a type key,
constructing it, checking what it names (media paths and URLs included), and
rebuilding it from a previous result.

dw/arguments.py `realize_args` walks a step's arguments and calls in here; it
re-exports these names. This module never imports dw.arguments.
"""

import os
import logging
from . import references
from .references import (
    FROM_ARGUMENTS_KEY,
    FROM_FILE_KEY,
    FROM_PREVIOUS_RESULT_KEY,
)
from .type_helpers import (
    NON_TYPE_KEYS,
    has_method,
)
from .argument_media import (
    fetch_computed_urls,
    local_media_file,
)
from .location_checks import refuse_constructor_paths
from .locations import validate_media_path
from .trust import (
    require_trusted_call_arguments,
    require_trusted_from_pretrained_arguments,
    workflows_are_trusted,
)
from PIL import Image
from .security import (
    validate_url,
    validate_file_extension,
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_VIDEO_EXTENSIONS,
    ALLOWED_AUDIO_EXTENSIONS,
)

logger = logging.getLogger("dw")


class _Omitted:
    """An object description whose media is null - it is left out entirely.

    An optional reference (a character's voice, a style image) is written as
    a normal entry in a 'references' list with its source a variable, and the
    variable declared null means "this run has none". Dropping the entry is
    the only thing that can mean, since there is no object to build: a
    pipeline handed a reference with no media in it fails, and a workflow
    that had to carry two spellings of its references - one with the entry,
    one without - is the copy a variable exists to avoid.
    """

    def __repr__(self):
        return "<omitted>"


OMITTED = _Omitted()


# The media such an object may be built from - it opens the file itself, so the
# extension is all that is checked here
ALLOWED_FROM_FILE_EXTENSIONS = (
    ALLOWED_IMAGE_EXTENSIONS | ALLOWED_VIDEO_EXTENSIONS | ALLOWED_AUDIO_EXTENSIONS
)


# The media kinds an object built from a previous step's output can carry. A type
# declares which one it is with a 'kind' attribute, the way MiniMax-H3's reference
# classes do, and that is what says which of its fields the media goes into
MEDIA_KINDS = ("image", "video", "audio")


def object_type_key(value, from_key):
    """The '*_type' key of an object description, or None if it is not one.

    The type to construct is named by a '*_type' key, matching the convention
    realize_args resolves. Without one the dict is not an object description - it
    is left for whatever consumes it, exactly as it was before this feature.

    Args:
        value: The dict to inspect
        from_key: The key that marked it as an object description, named in errors

    Returns:
        The name of the key holding the type, or None

    Raises:
        ValueError: If the dict names more than one type
    """
    type_keys = [k for k in value if k.endswith("_type") and k not in NON_TYPE_KEYS]
    if not type_keys:
        return None
    if len(type_keys) > 1:
        raise ValueError(
            f"'{from_key}' needs exactly one '_type' argument naming the type to "
            f"construct, got {type_keys}"
        )
    return type_keys[0]


def names_no_media(value):
    """Whether a dict is an object description whose media came out null.

    It has to name a type, the way every object description does, and the
    key saying where its media comes from has to be there and be null -
    which is what a `variable:` source resolves to when the variable is
    declared null. A dict missing the source key altogether is not this: it
    is whatever it always was, and is left alone.
    """
    for from_key in (FROM_FILE_KEY, FROM_PREVIOUS_RESULT_KEY, FROM_ARGUMENTS_KEY):
        if value.get(from_key, False) is None:
            return object_type_key(value, from_key) is not None
    return False


def realize_object(value, base_dir=None):
    """Construct an argument that names a type and the media to build it from.

    Some pipelines take arguments that are objects rather than plain media - MiniMax-H3's
    references, which carry the frame rate or the sample rate of the media they hold.
    Those are written as a type and where the media comes from, either a file:

        { "reference_type": "...MiniMaxH3ImageReference", "from_file": "subject.png" }

    built by the type's own from_file(), since only it knows what to bring along with
    the media, or an earlier step of the workflow:

        { "reference_type": "...MiniMaxH3ImageReference", "from_previous_result": "draw_subject" }

    which is built by build_objects() instead, once the step it names has run. Only the
    from_file form is constructed here - the other names media that does not exist yet.
    Any other keys are arguments to from_file() where it takes them, and fields set on
    the object it returns where it does not.

    A type that has no from_file() of its own - LTX-2's conditions, which are plain
    dataclasses holding frames the caller already loaded - is written as the arguments
    to construct it with instead:

        { "condition_type": "...LTX2VideoCondition",
          "from_arguments": { "frames": { "media_type": "image", "location": "last.png" },
                              "index": -1, "strength": 1.0 } }

    Those arguments are ordinary arguments: the media in them is loaded by the recursion
    that reaches this, and one naming an earlier step ("previous_result:draw_subject")
    waits for build_objects() the same way the from_previous_result form does.

    Args:
        value: An already realized argument - anything but a dict naming a '_type'
            and a 'from_file' is returned unchanged
        base_dir: Directory a relative 'from_file' path is resolved against

    Returns:
        The constructed object, or value unchanged

    Raises:
        ValueError: If the dict names more than one type, a type that cannot be built
            from a file, or a file location that cannot be resolved
        SecurityError: If the file it names fails validation
    """
    if isinstance(value, dict) and names_no_media(value):
        # An optional reference this run was given nothing for
        return OMITTED

    if isinstance(value, dict) and FROM_PREVIOUS_RESULT_KEY in value:
        # Validated now and built later - a type that cannot hold the step's output
        # is a workflow error worth raising before any of it runs
        validate_deferred_object(value)
        return value

    if isinstance(value, dict) and FROM_ARGUMENTS_KEY in value:
        object_type, arguments = validate_constructed_object(value)
        if names_a_previous_result(arguments):
            # One of its arguments is a step's output, which does not exist yet -
            # build_objects constructs it once that step has run
            return value
        return construct_object(object_type, arguments, base_dir)

    if not isinstance(value, dict) or FROM_FILE_KEY not in value:
        return value

    type_key = object_type_key(value, FROM_FILE_KEY)
    if type_key is None:
        return value
    type_keys = [type_key]

    object_type = value[type_keys[0]]
    if not isinstance(object_type, type):
        raise ValueError(
            f"'{type_keys[0]}' must name a type to construct, got {object_type!r}"
        )
    if not has_method(object_type, FROM_FILE_KEY):
        raise ValueError(
            f"{object_type.__name__} cannot be constructed from a file - "
            f"it has no {FROM_FILE_KEY}()"
        )

    location = value[FROM_FILE_KEY]
    if isinstance(location, str):
        # These resolve per step iteration, after objects are already built -
        # a clear error here beats a path-validation failure naming the wrong cause
        if references.is_ref(references.PREVIOUS_RESULT, location):
            raise ValueError(
                f"'{FROM_FILE_KEY}' cannot reference a previous step's result - "
                f"it names a file the object is constructed from. Use "
                f"'{FROM_PREVIOUS_RESULT_KEY}' to build it from what a step "
                f"generated instead"
            )
        if references.is_ref(references.VARIABLE, location):
            raise ValueError(
                f"'{FROM_FILE_KEY}' references {location!r} but no such "
                f"variable is defined"
            )

    location = validate_media_location(location, base_dir)
    logger.info(f"Constructing {object_type.__name__} from {location}")

    arguments = {
        k: v for k, v in value.items() if k not in (FROM_FILE_KEY, type_keys[0])
    }
    refuse_constructor_paths(arguments, base_dir)
    accepted, overrides = split_from_file_arguments(object_type, arguments)
    # A URL is fetched here, through the host policy, and the type handed a
    # path: diffusers' from_file downloads a URL with requests itself
    with local_media_file(location, f"'{FROM_FILE_KEY}' media") as path:
        built = object_type.from_file(path, **accepted)
    return apply_field_overrides(built, overrides, object_type)


def split_from_file_arguments(object_type, arguments):
    """Split the keys of a from_file description by where the type can take them.

    A from_file() that takes keyword arguments is handed all of them - that is the
    generic case, where the type decodes the media and the arguments say how. One that
    takes the media and nothing else, which is what MiniMax-H3's references do, gets
    only what its signature names, and the rest are set on the object it returns. That
    is the way diffusers documents correcting a reference whose container lied about
    its frame rate, and without it there is no way to say so from a workflow.

    Args:
        object_type: The type being constructed
        arguments: The description's keys, minus the type and the location

    Returns:
        (arguments for from_file, fields to set on the result)
    """
    named = references.named_from_file_parameters(object_type)
    if named is None:
        return arguments, {}

    accepted = {k: v for k, v in arguments.items() if k in named}
    return accepted, {k: v for k, v in arguments.items() if k not in named}


def apply_field_overrides(constructed, overrides, object_type):
    """Set the fields a description names on the object that was built from its media.

    Args:
        constructed: The object from_file() returned
        overrides: The keys from_file() could not take
        object_type: The type, named in errors

    Returns:
        The object, with the fields set

    Raises:
        ValueError: If it has no field by one of those names
    """
    for name, value in overrides.items():
        if not references.has_field(constructed, name):
            raise ValueError(references.no_field_message(object_type, name))
        logger.debug(f"Setting {object_type.__name__}.{name} from the workflow")
        setattr(constructed, name, value)

    return constructed


def validate_deferred_object(description):
    """Check an object description built from a previous step, at load time.

    The media it names does not exist until the step it references has run, so the
    construction itself waits. What can be checked now is checked now: a workflow
    that names a type it cannot build should say so before the first model loads.

    Args:
        description: The dict naming a '_type' and a 'from_previous_result'

    Raises:
        ValueError: If it names no type, more than one, something that is not a type,
            or a type that declares no media kind
    """
    type_key = object_type_key(description, FROM_PREVIOUS_RESULT_KEY)
    if type_key is None:
        raise ValueError(
            f"'{FROM_PREVIOUS_RESULT_KEY}' needs a '_type' argument naming the type "
            f"to construct from the step's output"
        )

    object_type = description[type_key]
    if not isinstance(object_type, type):
        raise ValueError(
            f"'{type_key}' must name a type to construct, got {object_type!r}"
        )

    kind = getattr(object_type, "kind", None)
    if kind not in MEDIA_KINDS:
        raise ValueError(
            f"{object_type.__name__} cannot be constructed from a step's output - "
            f"a type built this way declares which media it holds with a 'kind' of "
            f"{', '.join(MEDIA_KINDS)}, and this one declares {kind!r}"
        )


def validate_constructed_object(description):
    """Check an object description built from the arguments it names, at load time.

    Args:
        description: The dict naming a '_type' and a 'from_arguments'

    Returns:
        (the type to construct, the arguments to construct it with)

    Raises:
        ValueError: If it names no type, more than one, something that is not a type,
            carries keys beside the two, or arguments that are not a dict
    """
    type_key = object_type_key(description, FROM_ARGUMENTS_KEY)
    if type_key is None:
        raise ValueError(
            f"'{FROM_ARGUMENTS_KEY}' needs a '_type' argument naming the type to "
            f"construct from the arguments it holds"
        )

    object_type = description[type_key]
    if not isinstance(object_type, type):
        raise ValueError(
            f"'{type_key}' must name a type to construct, got {object_type!r}"
        )

    arguments = description[FROM_ARGUMENTS_KEY]
    if not isinstance(arguments, dict):
        raise ValueError(
            f"'{FROM_ARGUMENTS_KEY}' must hold the arguments {object_type.__name__} "
            f"is constructed with, got {type(arguments).__name__}"
        )

    extra = set(description) - {type_key, FROM_ARGUMENTS_KEY}
    if extra:
        raise ValueError(
            f"'{FROM_ARGUMENTS_KEY}' holds every argument {object_type.__name__} is "
            f"constructed with - move {', '.join(sorted(extra))} inside it"
        )

    return object_type, arguments


def names_a_previous_result(value):
    """Whether anything in an argument structure references an earlier step."""
    if isinstance(value, dict):
        return any(names_a_previous_result(item) for item in value.values())
    if isinstance(value, list):
        return any(names_a_previous_result(item) for item in value)
    return references.is_ref(references.PREVIOUS_RESULT, value)


def construct_object(object_type, arguments, base_dir=None):
    """Build one object from the arguments its description named.

    Args:
        object_type: The type to construct
        arguments: The arguments to construct it with, with any reference to an
            earlier step already substituted for what it named
        base_dir: The workflow file's directory

    Returns:
        The constructed object

    Raises:
        ValueError: If the type cannot be constructed from those arguments
        PathTraversalError: If one names a path outside what a workflow may read
    """
    require_trusted_call_arguments(arguments, object_type.__name__)
    require_trusted_from_pretrained_arguments(
        arguments, object_type.__name__, FROM_ARGUMENTS_KEY
    )
    refuse_constructor_paths(arguments, base_dir)
    arguments = fetch_computed_urls(arguments, videos=True)
    logger.info(f"Constructing {object_type.__name__} from {', '.join(arguments)}")
    try:
        return object_type(**arguments)
    except TypeError as error:
        fields = getattr(object_type, "__dataclass_fields__", None)
        takes = f" - it takes {', '.join(fields)}" if fields else ""
        raise ValueError(
            f"Cannot construct {object_type.__name__} from "
            f"{', '.join(arguments) or 'no arguments'}{takes}: {error}"
        ) from error


def build_objects(arguments, base_dir=None):
    """Construct the objects whose media came from an earlier step.

    Runs after previous_results has substituted each 'from_previous_result' with the
    artifact it named, which is the earliest the media exists. The same goes for a
    'from_arguments' description one of whose arguments named a step - realize_object
    left it standing, and by now the reference inside it holds what the step produced.
    Containers are rebuilt rather than mutated, and only where something below them
    changed - the arguments of one iteration share their nested values with every
    other iteration, so an in-place edit here would reach into all of them.

    Args:
        arguments: One iteration's arguments, with previous results substituted
        base_dir: The workflow file's directory

    Returns:
        The arguments with every object description replaced by the built object -
        the same object where there was nothing to build
    """
    if isinstance(arguments, dict):
        if FROM_PREVIOUS_RESULT_KEY in arguments:
            return object_from_result(arguments, base_dir)
        if FROM_ARGUMENTS_KEY in arguments:
            # Its own arguments may hold descriptions too - a condition built from a
            # reference built from a step - so they are built before it is
            object_type, described = validate_constructed_object(arguments)
            return construct_object(
                object_type, build_objects(described, base_dir), base_dir
            )
        built = {k: build_objects(v, base_dir) for k, v in arguments.items()}
        return (
            built if any(built[k] is not v for k, v in arguments.items()) else arguments
        )

    if isinstance(arguments, list):
        built = [build_objects(item, base_dir) for item in arguments]
        return (
            built
            if any(new is not old for new, old in zip(built, arguments))
            else arguments
        )

    return arguments


def object_from_result(description, base_dir=None):
    """Build one object from the step output substituted into its description.

    The media is already in memory and already at the rates the step produced it at,
    so it is handed to the constructor field by field rather than through from_file().
    Which field it lands in comes from the type's own 'kind' - the convention
    MiniMax-H3's reference classes follow, and the same one the segment chain reads
    when it carries a generated segment back in as a reference.

    Args:
        description: The dict naming a '_type', with 'from_previous_result' now
            holding the artifact rather than the step name
        base_dir: The workflow file's directory

    Returns:
        The constructed object

    Raises:
        ValueError: If the artifact is not the media the type's kind calls for
    """
    validate_deferred_object(description)
    type_key = object_type_key(description, FROM_PREVIOUS_RESULT_KEY)
    object_type = description[type_key]
    artifact = description[FROM_PREVIOUS_RESULT_KEY]

    # A workflow can still name a field itself - the frame rate of a step that
    # generated at something other than the consuming pipeline's own, say - and
    # what it names wins over what the artifact carried
    overrides = {
        k: v
        for k, v in description.items()
        if k not in (FROM_PREVIOUS_RESULT_KEY, type_key)
    }
    refuse_constructor_paths(overrides, base_dir)
    arguments = media_arguments(object_type, artifact)
    arguments.update(overrides)

    logger.info(
        f"Constructing {object_type.__name__} from a previous result "
        f"({', '.join(arguments)})"
    )
    return object_type(**arguments)


def _carried_audio(artifact, torch, as_channels_samples):
    """The (waveform tensor, rate) an artifact carries as '.audio'/'.sample_rate'
    - an AudioVideo or an AudioTrack - or (None, None) for anything else."""
    if getattr(artifact, "audio", None) is None:
        return None, None
    audio = torch.as_tensor(as_channels_samples(artifact.audio))
    return audio, getattr(artifact, "sample_rate", None)


def media_arguments(object_type, artifact):
    """The constructor arguments a step's artifact makes, for a type's media kind.

    Imported here rather than at module scope - these pull in the result and task
    helpers, which is a heavier import than an argument file needs for the path
    that never builds one of these.

    Args:
        object_type: The type being constructed, declaring its 'kind'
        artifact: One artifact of the step the description named

    Returns:
        Dict of constructor arguments

    Raises:
        ValueError: If the artifact is not the media the kind calls for
    """
    import torch

    from .dsp import as_channels_samples
    from .tasks.video_utils import frames_as_pil_list

    kind = object_type.kind

    if kind == "image":
        if not isinstance(artifact, Image.Image):
            raise ValueError(
                f"{object_type.__name__} holds an image, but the step it names "
                f"produced a {type(artifact).__name__} - reference a step that "
                f"generates images, or its 'images' property"
            )
        return {"image": artifact}

    if kind == "video":
        # Frames first: an audio-only artifact has none, and that is the thing
        # to say rather than whatever the frame helper raises about it
        if (
            not hasattr(artifact, "frames")
            and not isinstance(artifact, (list, tuple))
            and not hasattr(artifact, "ndim")
        ):
            raise ValueError(
                f"{object_type.__name__} holds a video, but the step it names "
                f"produced a {type(artifact).__name__} - reference a step that "
                f"generates video"
            )
        frames = frames_as_pil_list(artifact)
        if not frames:
            raise ValueError(
                f"{object_type.__name__} holds a video, but the step it names "
                f"produced no frames"
            )
        arguments = {"frames": frames}
        audio, sample_rate = _carried_audio(artifact, torch, as_channels_samples)
        if audio is not None:
            arguments["audio"] = audio
            arguments["sample_rate"] = sample_rate
        return arguments

    audio, sample_rate = _carried_audio(artifact, torch, as_channels_samples)
    if audio is None and hasattr(artifact, "ndim") and artifact.ndim <= 3:
        # A step that generates audio alone - a music pipeline, a slice_audio
        # task - produces the waveform itself rather than an AudioVideo. It
        # carries no rate of its own, so the reference declares 'sample_rate'
        # alongside 'from_previous_result'
        audio = torch.as_tensor(as_channels_samples(artifact))

    if audio is None:
        raise ValueError(
            f"{object_type.__name__} holds audio, but the step it names produced "
            f"none - reference a step that generates a soundtrack"
        )
    arguments = {"audio": audio}
    if sample_rate is not None:
        arguments["sample_rate"] = sample_rate
    return arguments


def validate_media_location(location, base_dir=None):
    """Validate the media file an argument object is constructed from.

    The object decodes the file itself, so only where it comes from is checked here.

    Args:
        location: Path or URL of the media file
        base_dir: Directory a relative path is resolved against - the workflow
            file's directory. Defaults to the process working directory

    Returns:
        The validated path or URL

    Raises:
        ValueError: If the location is not a string
        SecurityError: If the path is outside the directories a workflow may
            read, or the URL or file extension is not allowed
    """
    if not isinstance(location, str):
        raise ValueError(
            f"'{FROM_FILE_KEY}' must be a path or a URL, got {type(location)}"
        )

    if location.startswith("http://") or location.startswith("https://"):
        return validate_url(location)

    if workflows_are_trusted():
        # An operator's own file may start at '~'. Never expanded for an
        # untrusted one: the refusal quotes the location
        location = os.path.expanduser(location)
    # Confined here as well as at validation, which never sees a location a
    # parent workflow computed and handed to this one
    validated_path = validate_media_path(location, base_dir, f"'{FROM_FILE_KEY}' media")
    return validate_file_extension(validated_path, ALLOWED_FROM_FILE_EXTENSIONS)
