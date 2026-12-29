"""The byte-level writes behind `Result`: where a file goes, how pixels,
frames and waveforms are shaped for the encoder, and the image metadata pair.

None of this knows about a step or a result definition - it is what
`Result.save_artifact` calls once it has decided what to write. The video
writes (`export_to_video`, `encode_video`) stay in `Result`, where their
patch targets are looked up.
"""

import gc
import json
import logging
import os
from collections.abc import Sequence
from fractions import Fraction

import numpy
import soundfile
import torch

from .events import emit_warning
from .output_integrity import refuse_non_finite
from .security import MAX_DECODE_PIXELS, validate_output_path

logger = logging.getLogger("dw")


def exact_frame_rate(fps):
    """`fps` as the exact rational a container stores.

    A float read back from a 29.97 file (29.97002997...), or a typed 29.97,
    snaps to 30000/1001; 23.976 to 24000/1001; a whole rate stays whole. Any
    other fraction is the nearest one with a denominator up to 1001.
    """
    if isinstance(fps, Fraction):
        return fps
    if float(fps) == int(fps):
        return Fraction(int(fps))
    # The NTSC family (24000/1001, 30000/1001, 60000/1001): a rounded 29.97
    # is within a hair of one, and 2997/100 would drift against its audio
    numerator = round(fps * 1001)
    if numerator > 0 and numerator % 1000 == 0 and abs(numerator / 1001 - fps) < 0.005:
        return Fraction(numerator, 1001)
    rate = Fraction(fps).limit_denominator(1001)
    return rate if rate > 0 else Fraction(fps)


class _ExactRateContainer:
    """An output container whose video stream is opened at the exact rate -
    diffusers' `encode_video` passes `rate=int(fps)`, which floors 29.97 to 29."""

    def __init__(self, container, rate):
        self._container = container
        self._rate = rate

    def add_stream(self, codec, rate=None, **kwargs):
        if codec == "libx264" and rate is not None:
            rate = self._rate
        return self._container.add_stream(codec, rate=rate, **kwargs)

    def __getattr__(self, name):
        return getattr(self._container, name)


class _ExactRateAv:
    def __init__(self, av, rate):
        self._av = av
        self._rate = rate

    def open(self, *args, **kwargs):
        container = self._av.open(*args, **kwargs)
        if kwargs.get("mode", args[1] if len(args) > 1 else "r") != "w":
            return container
        return _ExactRateContainer(container, self._rate)

    def __getattr__(self, name):
        return getattr(self._av, name)


def _pad_chunk_even(chunk):
    """A (frames, height, width, channels) tensor or array with an odd side
    grown by one pixel, its last row or column repeated."""
    _, height, width, _ = chunk.shape
    if height % 2:
        chunk = chunk[:, [*range(height), height - 1]]
    if width % 2:
        chunk = chunk[:, :, [*range(width), width - 1]]
    return chunk


def _even_sides(video):
    """`video`, in any form diffusers' `encode_video` takes, at even sides.

    It opens libx264 at the frames' own size, and yuv420p refuses an odd one
    with a bare avcodec_open2 error (#2328). The video-only writer grows an
    odd side the same way (`macro_block_size`, dw/result.py).
    """
    from PIL import Image

    if isinstance(video, (numpy.ndarray, torch.Tensor)):
        return _pad_chunk_even(video) if video.ndim == 4 else video
    if isinstance(video, list):
        if video and isinstance(video[0], Image.Image):
            if video[0].width % 2 or video[0].height % 2:
                frames = numpy.stack([numpy.array(frame) for frame in video])
                return torch.from_numpy(_pad_chunk_even(frames))
        return video
    # An iterator of chunks: a chained step's segments streamed from disk
    return (_pad_chunk_even(chunk) for chunk in video)


def encode_video(video, fps, *args, **kwargs):
    """diffusers' `encode_video`, writing a fractional `fps` exactly and an
    odd-sized frame one pixel larger.

    The stream gets 30000/1001 for a 29.97 source rather than 29, so a
    carried phone-clip rate keeps picture and audio in step. The audio path
    is untouched: only the video stream's `rate` is replaced.
    """
    from diffusers.utils import export_utils

    rate = exact_frame_rate(fps)
    original = export_utils._import_av
    export_utils._import_av = lambda: _ExactRateAv(original(), rate)
    try:
        return export_utils.encode_video(_even_sides(video), int(fps), *args, **kwargs)
    finally:
        export_utils._import_av = original
        # diffusers' audio path leaves the encoder in a reference cycle, and
        # libx264's worker threads live until it is collected: ~65 native
        # threads per video, enough to exhaust a long-lived process (a test
        # worker, a persistent job worker) before the cyclic GC next runs.
        gc.collect()


def _artifact_size(artifact):
    """How much there is to write, said the way the thing itself counts -
    frames for a video, samples for a waveform. Best effort: it is narration
    beside a file name, so anything it cannot measure it does not mention."""
    try:
        frames = getattr(artifact, "frames", None)
        if frames is not None:
            # Segment-backed frames: len() counts files, not frames
            counted = getattr(frames, "frame_count", None)
            if counted is not None:
                return f"{counted} frames"
            return f"{len(frames)} frames"
        if hasattr(artifact, "__len__") and not isinstance(artifact, (str, bytes)):
            return f"{len(artifact)} frames"
    except Exception:
        pass
    return ""


def _file_size_mb(path):
    try:
        return os.path.getsize(path) / (1024 * 1024)
    except OSError:
        return 0.0


# Image formats that carry an alpha channel; every other image content type
# takes the picture flattened over white
ALPHA_CONTENT_TYPES = {"image/png", "image/webp", "image/gif", "image/tiff"}


def flatten_alpha_for(image, content_type, file_name):
    """The image as the content type can carry it: unchanged when it has no
    alpha channel or the format keeps one, otherwise composited over white
    and said out loud.

    Pillow refuses to write mode RGBA as JPEG, and it refused after the whole
    generation had run - Qwen-Image-2.1 decodes an alpha channel natively,
    and every image template in the catalog asked for image/jpeg. A warning
    rather than an error, because the run did what was asked and the file
    is usable; the warning names the format that would have kept the alpha.
    """
    mode = getattr(image, "mode", None)
    if mode not in ("RGBA", "LA", "PA") or content_type in ALPHA_CONTENT_TYPES:
        return image
    from PIL import Image as PILImage

    rgba = image.convert("RGBA")
    flattened = PILImage.new("RGB", rgba.size, (255, 255, 255))
    flattened.paste(rgba, mask=rgba.getchannel("A"))
    if getattr(image, "info", None):
        flattened.info.update(image.info)
    emit_warning(
        f"The image written to {file_name} had an alpha channel that "
        f"{content_type} cannot carry - it was flattened over white. Set "
        f"the step's result 'content_type' to 'image/png' to keep the "
        f"transparency.",
        kind="alpha_discarded",
        file=file_name,
        content_type=content_type,
    )
    return flattened


def frames_for_encoding(frames):
    """Generated frames in the form `encode_video` encodes without first
    inspecting them.

    A pipeline that returns `output_type="np"` hands back float frames in
    [0, 1], and diffusers' `encode_video` establishes that range with three
    full-size temporaries - `np.zeros_like`, `np.ones_like` and the bool
    mask - before converting. On a 121-frame 960x544 clip that is ~3 GB of
    allocation and 16 s of wall clock on an idle box, against 2.4 s for the
    encode itself, and it is the bulk of a 'saving' phase that ran for 53 s
    with nothing else in it (#97, measured on lem 2026-09-14).

    Converting here is a pass and a half and hands back a torch tensor,
    which `encode_video` takes as given - so the check never runs. Frames
    outside [0, 1] are left exactly as they were: that is the branch where
    diffusers warns and treats them as pixel values already, and it is not
    a path any pipeline here produces or that this can be tested against.

    The source array is never written to - a later step may still read this
    result through a `previous_result:` reference, and the step cache
    retains it.
    """
    if isinstance(frames, Sequence) and not isinstance(frames, (list, str)):
        # A lazy frame sequence (a saved chain read back): encode_video only
        # takes a real list of images, a tensor or an iterator of chunks
        return list(frames)
    if not isinstance(frames, numpy.ndarray) or frames.size == 0:
        return frames
    if frames.dtype == numpy.uint8:
        # Pixel values already (join_windows' output, #695). Handed over as
        # an array, encode_video would take one whose every value is 0 or 1
        # - a black clip - for floats in [0, 1] and scale it by 255
        return torch.from_numpy(frames)
    if not numpy.issubdtype(frames.dtype, numpy.floating):
        return frames
    # NaN makes min/max NaN, which used to fail the range test and hand the
    # frames over untouched for diffusers to cast to undefined bytes (#2018)
    refuse_non_finite(frames, component="video frames", context={})
    if float(frames.min()) < 0.0 or float(frames.max()) > 1.0:
        return frames
    denormalized = numpy.empty(frames.shape, dtype=numpy.uint8)
    # Frame by frame: the whole-array form allocates another copy the size
    # of the video, which is the cost this exists to avoid
    for index in range(frames.shape[0]):
        denormalized[index] = numpy.round(frames[index] * 255.0)
    return torch.from_numpy(denormalized)


def output_file_path(output_dir, file_name):
    """The path a result file is written to, confined to the output directory.

    Every part of the name is workflow-supplied - the workflow id, the step
    name, a result's file_base_name, and the keys of a dict artifact - and
    they are concatenated into a file name. Without this a name carrying a
    path separator would write outside the output directory, so the joined
    path goes through the same validator every other path in the engine does.

    A rerun that would otherwise produce a name already on disk gets a
    '-2', '-3', ... counter instead of silently overwriting it - the same
    guarantee ComfyUI's SaveImage node makes by scanning its output
    directory before every write.
    """
    candidate = validate_output_path(os.path.join(output_dir, file_name), output_dir)
    return _dedupe_existing_path(candidate)


def _dedupe_existing_path(path):
    """Append an incrementing counter before the extension until `path` is free."""
    if not os.path.exists(path):
        return path

    base, ext = os.path.splitext(path)
    counter = 2
    while True:
        candidate = f"{base}-{counter}{ext}"
        if not os.path.exists(candidate):
            return candidate
        counter += 1


# Audio is written in chunks of this many frames - see write_audio
AUDIO_WRITE_CHUNK_FRAMES = 1 << 20


def write_audio(output_path, waveform, sample_rate, **write_arguments):
    """Write a single waveform to disk.

    soundfile.write() hands the whole waveform to libsndfile in one call, whose vorbis
    encoder segfaults past 2**21 frames - about 48 seconds of 44.1kHz audio. Writing in
    chunks avoids that and bounds the encoder's working set for long audio.

    Args:
        output_path: Path of the file to write
        waveform: Numpy array shaped (samples,) or (samples, channels)
        sample_rate: Sample rate to record in the file
        write_arguments: Container and encoding arguments for soundfile
    """
    channels = 1 if waveform.ndim == 1 else waveform.shape[1]

    with soundfile.SoundFile(
        output_path,
        "w",
        samplerate=sample_rate,
        channels=channels,
        **write_arguments,
    ) as audio_file:
        for start in range(0, len(waveform), AUDIO_WRITE_CHUNK_FRAMES):
            audio_file.write(waveform[start : start + AUDIO_WRITE_CHUNK_FRAMES])


def normalize_audio(artifact):
    """Convert an audio artifact into waveforms soundfile can write.

    Pipelines return audio as torch tensors or numpy arrays, channels first and
    optionally batched. soundfile wants samples first, one waveform at a time.

    Args:
        artifact: Audio waveform(s) as a torch tensor or numpy array, or anything
            carrying one as '.audio' - an AudioTrack, or a video whose soundtrack
            is what is being saved

    Returns:
        List of numpy arrays shaped (samples,) or (samples, channels)
    """
    if hasattr(artifact, "audio"):
        if artifact.audio is None:
            raise ValueError(
                f"Cannot save a {type(artifact).__name__} as audio - it carries no audio track"
            )
        artifact = artifact.audio

    # Torch tensors may be on the GPU and in a dtype numpy does not understand
    if hasattr(artifact, "detach"):
        artifact = artifact.detach().float().cpu().numpy()

    waveform = numpy.asarray(artifact)

    if waveform.ndim == 1:
        return [waveform]

    if waveform.ndim == 2:
        # Channels first - a waveform always has far more samples than channels
        if waveform.shape[0] < waveform.shape[1]:
            waveform = waveform.T
        return [waveform]

    if waveform.ndim == 3:
        # (batch, channels, samples) - one waveform per batch item
        return [item.T for item in waveform]

    raise ValueError(f"Cannot save audio with shape {waveform.shape}")


def as_audio_track(audio, quiet=False):
    """Convert a generated waveform into the tensor encode_video expects.

    encode_video wants a float torch tensor on the CPU shaped (channels, samples) -
    pipelines hand back bfloat16 tensors that are still on the GPU, or numpy arrays.

    A mono track is duplicated into two channels, because the mp4 audio stream
    takes nothing else: diffusers' _write_audio refuses any other channel count
    with a raw tensor shape, and a mono voice track paired onto a picture is the
    ordinary case, not an edge one (#106). Duplicating one channel is lossless,
    but it is a change to what was handed in, so it warns.

    Args:
        audio: Waveform as a torch tensor or numpy array
        quiet: Skip the duplication warning, for a track the engine itself
            made mono (stills_to_video's silent one, #1161)

    Returns:
        Float CPU torch tensor holding the waveform, with at least 2 channels
    """
    if not isinstance(audio, torch.Tensor):
        audio = torch.from_numpy(numpy.asarray(audio))

    audio = audio.detach().float().cpu()
    return _as_stereo(audio, quiet)


def _as_stereo(audio, quiet=False):
    """Duplicate a mono waveform into two channels, leaving anything else alone.

    Orientation is read the way encode_video reads it: (samples,) and (1, samples)
    are mono, and so is (samples, 1) - a lone channel laid out samples-first.
    A 2-channel waveform in either orientation is already what the encoder takes
    and is handed back untouched, so a short stereo track is never mistaken for
    many channels of one sample.
    """
    if audio.ndim == 2:
        if audio.shape[0] == 2 or audio.shape[1] == 2:
            return audio
        if audio.shape[0] == 1:
            audio = audio[0]
        elif audio.shape[1] == 1:
            audio = audio[:, 0]
        else:
            return audio
    elif audio.ndim != 1:
        return audio

    if not quiet:
        emit_warning(
            f"Duplicating a mono audio track of {audio.shape[0]} samples into two "
            f"channels - an mp4 audio stream takes stereo and nothing else"
        )
    return audio.unsqueeze(0).repeat(2, 1)


# The container tag a saved video's generation record goes in (#1879): a
# custom key, kept by the mov muxer's `use_metadata_tags` (dw.media.faststart)
VIDEO_METADATA_TAG = "dw"
VIDEO_METADATA_EXTENSIONS = (".mp4", ".mov")
EMBEDDABLE_VIDEO_CONTENT_TYPES = ("video/mp4", "video/quicktime")
# A tag bigger than this is not read: an uploaded asset is untrusted input
MAX_VIDEO_METADATA_BYTES = 1024 * 1024


# C0 controls and DEL, tab and newline excepted: a container tag is a C
# string, so a NUL ends the comment at it, and the rest have no business
# in a line a viewer shows (#1899)
_COMMENT_CONTROLS = {c: None for c in (*range(32), 127) if c not in (9, 10)}


def generation_summary(metadata):
    """One readable line for a viewer's comment field, not JSON:
    `<prompt> Negative prompt: <neg> Steps: N, Seed: S, Model: M`, each
    part left out when the metadata lacks it. '' when it has none. Control
    characters other than tab and newline are left out (_COMMENT_CONTROLS)."""
    arguments = metadata.get("arguments") or {}
    if not isinstance(arguments, dict):
        arguments = {}
    parts = []
    prompt = arguments.get("prompt")
    if isinstance(prompt, str) and prompt:
        parts.append(prompt)
    negative = arguments.get("negative_prompt")
    if isinstance(negative, str) and negative:
        parts.append(f"Negative prompt: {negative}")
    settings = [
        f"{label}: {value}"
        for label, value in (
            ("Steps", arguments.get("num_inference_steps")),
            ("Seed", metadata.get("seed")),
            ("Model", metadata.get("model_name")),
        )
        if value is not None and not isinstance(value, (dict, list))
    ]
    if settings:
        parts.append(", ".join(settings))
    return " ".join(parts).translate(_COMMENT_CONTROLS)


def _video_metadata_record(metadata):
    """The JSON the VIDEO_METADATA_TAG carries, kept to the size the reader
    accepts: over MAX_VIDEO_METADATA_BYTES the `workflow` block goes first
    (the step's own arguments and seed stay), and a record still over it is
    not written at all - None. Either way the job is warned, since a tag the
    reader refuses would read as a file saved without one (#1899)."""
    text = json.dumps(metadata, default=str)
    size = len(text.encode("utf-8"))
    if size <= MAX_VIDEO_METADATA_BYTES:
        return text
    over = (
        f"The generation metadata for this video is {size} bytes, over the "
        f"{MAX_VIDEO_METADATA_BYTES} a saved video's metadata is read back at"
    )
    if "workflow" in metadata:
        slim = {k: v for k, v in metadata.items() if k != "workflow"}
        text = json.dumps(slim, default=str)
        if len(text.encode("utf-8")) <= MAX_VIDEO_METADATA_BYTES:
            emit_warning(
                f"{over} - embedded without its workflow block (the step's "
                f"arguments and seed are kept)"
            )
            return text
    emit_warning(f"{over} - not embedded, so the file carries no generation metadata")
    return None


def video_metadata_tags(metadata):
    """The container tags a saved video carries for `metadata`: the
    round-trip record under VIDEO_METADATA_TAG (the JSON an image embeds,
    within MAX_VIDEO_METADATA_BYTES - `_video_metadata_record`) and the
    readable `comment` line."""
    tags = {}
    record = _video_metadata_record(metadata)
    if record is not None:
        tags[VIDEO_METADATA_TAG] = record
    summary = generation_summary(metadata)
    if summary:
        tags["comment"] = summary
    return tags


def _read_video_metadata(path):
    """The record a saved video's VIDEO_METADATA_TAG holds, or None."""
    from .media import container_tag

    text = container_tag(path, VIDEO_METADATA_TAG)
    if text is None or len(text.encode("utf-8")) > MAX_VIDEO_METADATA_BYTES:
        return None
    return text


def read_embedded_metadata(path):
    """The generation metadata a saved image or video carries, or None.

    The read-side mirror of embed_image_metadata and video_metadata_tags:
    the 'parameters' PNG text chunk, the EXIF UserComment for JPEG/WebP,
    or an .mp4/.mov's VIDEO_METADATA_TAG container tag (one over
    MAX_VIDEO_METADATA_BYTES is ignored). Returns the parsed dict, or
    None when the file has no metadata this writer produced. Never raises.
    """
    try:
        if os.path.splitext(path)[1].lower() in VIDEO_METADATA_EXTENSIONS:
            text = _read_video_metadata(path)
            if text is None:
                return None
            parsed = json.loads(text)
            return parsed if isinstance(parsed, dict) else None
        from PIL import Image

        with Image.open(path) as image:
            # image.text would load() the whole image to reach chunks after
            # IDAT; the writer puts its chunk before IDAT, where info holds it
            if image.width * image.height > MAX_DECODE_PIXELS:
                return None
            text = image.info.get("parameters")
            if text is None and "exif" in getattr(image, "info", {}):
                import piexif
                import piexif.helper

                exif = piexif.load(image.info["exif"])
                comment = exif.get("Exif", {}).get(piexif.ExifIFD.UserComment)
                if comment:
                    text = piexif.helper.UserComment.load(comment)
        if text is None:
            return None
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except Exception as e:
        logger.debug(f"No readable metadata in {path}: {e}")
        return None


def embed_image_metadata(image, output_path, content_type, metadata):
    """Save an image with embedded generation metadata.

    Args:
        image: PIL Image to save
        output_path: Path to save the image to
        content_type: MIME type of the image
        metadata: The generation parameters to embed
    """
    metadata_json = json.dumps(metadata, default=str)

    if content_type == "image/png":
        from PIL.PngImagePlugin import PngInfo

        png_info = PngInfo()
        png_info.add_text("parameters", metadata_json)
        image.save(output_path, pnginfo=png_info)
        logger.debug(f"Embedded PNG metadata in {output_path}")
    elif content_type in ("image/jpeg", "image/webp"):
        try:
            import piexif
            import piexif.helper

            exif_dict = {"0th": {}, "Exif": {}, "GPS": {}, "1st": {}}
            if hasattr(image, "info") and "exif" in image.info:
                exif_dict = piexif.load(image.info["exif"])
            exif_dict["Exif"][piexif.ExifIFD.UserComment] = (
                piexif.helper.UserComment.dump(metadata_json)
            )
            exif_bytes = piexif.dump(exif_dict)
            image.save(output_path, exif=exif_bytes)
            logger.debug(f"Embedded EXIF metadata in {output_path}")
        except ImportError:
            logger.warning(
                "piexif not installed - saving without metadata. "
                "Install with: pip install piexif"
            )
            image.save(output_path)
    else:
        image.save(output_path)


def write_json_file(artifact, output_path):
    with open(output_path, "w") as file:
        file.write(json.dumps(artifact, indent=4))


def write_text_file(artifact, output_path, file_base_name, content_type):
    if not isinstance(artifact, str):
        # Static validation (dw/scalar_result_validation.py, #498)
        # catches a literal transcribe_audio(timestamps=...)
        # against the wrong content_type before the queue, but a
        # 'timestamps' reached through a 'variable:' is literal
        # only at run time - this names the same mismatch for
        # the one path that can still get here (a
        # transcribe_audio 'chunks' list, in practice), instead
        # of a bare write() TypeError after the step already ran
        raise ValueError(
            f"'{file_base_name}' is a {type(artifact).__name__}, not "
            "text - a command whose result is JSON-shaped (for "
            "example transcribe_audio with timestamps set) needs "
            "'result.content_type' set to 'application/json', not "
            f"{content_type!r}"
        )
    with open(output_path, "w") as file:
        file.write(artifact)
