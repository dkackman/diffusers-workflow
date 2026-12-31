"""The model-backed task commands' handlers.

Split from `dw/tasks/task.py` (#790), which had grown past the module-size
ceiling with every handler in one file. Each of these loads a model - an
upscaler, a face restorer, a captioner, a speech or text model, the H3 latent
upscaler and VAE, a voice or stem separator - so each registers with
`consumes_device=True` and asks `task.device_for(arguments)` which
accelerator to run on.

Their implementations are imported inside the handlers: at module scope the
transformers/model imports add seconds to every startup for workflows that
never run these tasks. `dw/tasks/task.py` imports this module, which is what
registers its commands (`docs/TASKS.md` *Adding a task*).
"""

import logging

from .image_ops import per_frame
from .registry import register_command
from ..task_domains import NON_NEGATIVE, POSITIVE, UNIT
from ..task_problems import script_lines_errors

logger = logging.getLogger("dw")


def _voices_argument_errors(arguments):
    """attribute_voices' static check, imported on use: its module loads torch."""
    from .voice_attribution import voices_argument_errors

    return voices_argument_errors(arguments)


@register_command(
    "attribute_voices",
    implementation="dw.tasks.voice_attribution.attribute_voices",
    required_weights="dw.tasks.voice_attribution.required_weights",
    consumes_device=True,
    returns="json",
    domains={"window_seconds": POSITIVE, "min_reference_seconds": POSITIVE},
    static_check=_voices_argument_errors,
    outputs=(
        "voices",
        "separated",
        "duration_seconds",
        "voiced_floor_dbfs",
        "lines",
        "windows",
        "reference_similarity",
        "warnings",
        "thresholds",
    ),
)
def _handle_attribute_voices(task, arguments, previous_pipelines):
    """Say which reference voice sings each line of a song, by timbre"""
    from .voice_attribution import attribute_voices

    return attribute_voices(device=task.device_for(arguments), **arguments)


@register_command(
    "check_script",
    implementation="dw.tasks.script_check.check_script",
    required_weights="dw.tasks.audio_transcription.required_weights",
    consumes_device=True,
    returns="json",
    domains={"similarity": UNIT},
    static_check=script_lines_errors,
    outputs=(
        "findings",
        "lines",
        "discarded",
        "unmatched",
        "shots",
        "shots_source",
        "rules_applied",
        "rules_skipped",
        "transcription_pass",
        "transcription_note (only when the whole-cut transcript looped)",
        "transcript",
        "model_name",
        "thresholds",
    ),
)
def _handle_check_script(task, arguments, previous_pipelines):
    """Check that a take speaks its script, line by line"""
    from ..media_types import Checked
    from .script_check import check_script
    from .script_summary import line_summary

    # The answer is the step's file; its summary is the manifest's `check`
    answer = check_script(device=task.device_for(arguments), **arguments)
    return Checked(answer, line_summary(answer))


@register_command(
    "separate_stems",
    implementation="dw.tasks.voice_attribution.separate_stems",
    consumes_device=True,
    outputs=("vocals", "drums", "bass", "other"),
)
def _handle_separate_stems(task, arguments, previous_pipelines):
    """Split a mix into vocals, drums, bass and other stems, one audio result each"""
    from .voice_attribution import separate_stems

    return separate_stems(device=task.device_for(arguments), **arguments)


@register_command(
    "upscale",
    implementation="dw.tasks.upscale.upscale_image",
    consumes_device=True,
    required_weights="dw.tasks.upscale.required_weights",
    weight_file_arguments=("filename",),
)
def _handle_upscale(task, arguments, previous_pipelines):
    """Upscale an image using a spandrel-compatible super-resolution model"""
    logger.debug("Upscaling image")
    image = arguments.pop("image")
    model_name = arguments.pop("model_name")
    from .upscale import upscale_image

    device = task.device_for(arguments)
    return per_frame(
        image,
        lambda frame: upscale_image(frame, model_name, device=device, **arguments),
    )


@register_command(
    "diffusion_upscale",
    implementation="dw.tasks.diffusion_upscale.diffusion_upscale",
    required_weights="dw.tasks.diffusion_upscale.required_weights",
    consumes_device=True,
)
def _handle_diffusion_upscale(task, arguments, previous_pipelines):
    """Upscale an image using a diffusion-based upscale pipeline"""
    logger.debug("Diffusion upscaling image")
    image = arguments.pop("image")
    from .diffusion_upscale import diffusion_upscale

    device = task.device_for(arguments)
    return per_frame(
        image, lambda frame: diffusion_upscale(frame, device=device, **arguments)
    )


@register_command(
    "restore_faces",
    implementation="dw.tasks.restore_faces.restore_faces",
    consumes_device=True,
    required_weights="dw.tasks.restore_faces.required_weights",
    weight_file_arguments=("filename",),
)
def _handle_restore_faces(task, arguments, previous_pipelines):
    """Restore faces in an image using a spandrel-compatible face restoration model"""
    logger.debug("Restoring faces")
    image = arguments.pop("image")
    model_name = arguments.pop("model_name")
    from .restore_faces import restore_faces
    from .video_utils import is_video

    if is_video(image) and arguments.get("upsample_img") is not None:
        raise ValueError(
            "restore_faces: 'upsample_img' is a single background image and "
            "cannot be used with a video input (it would be pasted under "
            "every frame). Remove 'upsample_img' or pass a single image."
        )

    device = task.device_for(arguments)
    return per_frame(
        image,
        lambda frame: restore_faces(frame, model_name, device=device, **arguments),
    )


@register_command(
    "segment",
    implementation="dw.tasks.segment.segment_image",
    required_weights="dw.tasks.segment.required_weights",
    consumes_device=True,
)
def _handle_segment(task, arguments, previous_pipelines):
    """Segment objects in an image using text prompt"""
    logger.debug("Segmenting image")
    image = arguments.pop("image")
    prompt = arguments.pop("prompt")
    from .segment import report_matches, segment_with_record

    device = task.device_for(arguments)
    records = []

    def mask_of(frame):
        mask, record = segment_with_record(frame, prompt, device=device, **arguments)
        records.append(record)
        return mask

    masks = per_frame(image, mask_of)
    report_matches(prompt, records)
    return masks


@register_command(
    "remove_object",
    implementation="dw.tasks.remove_object.remove_object",
    consumes_device=True,
    required_weights="dw.tasks.remove_object.required_weights",
    summary=(
        "Erase what a mask covers and fill the hole from the surrounding "
        "texture, with no prompt (LaMa). Suits small to medium objects (a mask "
        "over a quarter of the frame warns); an image or video frames, one "
        "still mask applied to every frame."
    ),
    parameter_descriptions={
        "image": (
            "The image to clean, or video frames (e.g. from video_frames): the "
            "one mask applies to every frame, and fps and audio are kept."
        ),
        "mask_image": (
            "White where to erase, black where to keep - segment's polarity, "
            "so its mask chains with no invert. Binarized at 128 and resized "
            "to the image if it differs. An all-black mask returns the image "
            "unchanged, with a warning."
        ),
        "dilate": (
            "Pixels to grow the mask by before the fill, a whole number 0 or "
            "above (default 8). LaMa fills cleanly only past the object's "
            "edge; raise it for a soft or tight mask."
        ),
        "model_name": (
            "Hugging Face repo id holding the LaMa weights, never a path "
            "(default michaelgold/big-lama, read at a pinned revision)."
        ),
        "weight_name": (
            "The safetensors file within model_name, a bare file name "
            "(default big-lama.safetensors); a .pt/.ckpt is refused."
        ),
    },
    domains={"dilate": NON_NEGATIVE},
    whole_numbers=("dilate",),
)
def _handle_remove_object(task, arguments, previous_pipelines):
    """Erase a masked region and fill it from the surroundings"""
    logger.debug("Removing object")
    image = arguments.pop("image")
    mask_image = arguments.pop("mask_image")
    from ..events import emit_warning
    from .remove_object import (
        DEFAULT_DILATE,
        EMPTY_MASK_WARNING,
        mask_is_empty,
        remove_object,
        warn_large_mask,
    )

    if mask_is_empty(mask_image):
        # Checked once here, so a video warns once rather than per frame
        emit_warning(EMPTY_MASK_WARNING)
        return per_frame(image, lambda frame: frame)

    device = task.device_for(arguments)
    dilate = arguments.get("dilate", DEFAULT_DILATE)

    def clean(frame, index):
        # Judged on the first frame's size, so a video warns once
        if index == 0:
            warn_large_mask(mask_image, frame.size, dilate)
        return remove_object(frame, mask_image, device=device, **arguments)

    return per_frame(image, clean, indexed=True)


def _interpolate_exclusive_errors(arguments):
    """A `refill` outside its modes, and `refill` with `multiplier`, refused
    at validate in the words the run refuses them in"""
    from ..task_domains import choice_errors
    from .interpolate_frames import exclusive_argument_errors

    return choice_errors("interpolate_frames", arguments) + exclusive_argument_errors(
        arguments
    )


@register_command(
    "interpolate_frames",
    implementation="dw.tasks.interpolate_frames.interpolate_frames",
    consumes_device=True,
    required_weights="dw.tasks.interpolate_frames.required_weights",
    weight_file_arguments=("filename",),
    parameter_descriptions={
        "multiplier": (
            "Frame count multiplier: 2, 4 or 8 (default 2). The output's fps "
            "is the source's times the multiplier and its audio is dropped "
            "(pair_audio puts it back). No frame is blended across a hard "
            "cut: that gap repeats the nearer real frame. Exclusive with refill."
        ),
        "refill": (
            "'held': keep the frame count, fps, audio and shots, and replace "
            "only the frames analyze_held_frames flags as held, each run "
            "interpolated between the distinct frames either side of it. A "
            "run that meets a cut or the clip's end is left held. The step's "
            "log event reports held_before and held_after. Exclusive with "
            "multiplier."
        ),
    },
    choices={"refill": ("held",)},
    static_check=_interpolate_exclusive_errors,
)
def _handle_interpolate_frames(task, arguments, previous_pipelines):
    """Interpolate video frames to increase frame rate"""
    logger.debug("Interpolating frames")
    video = arguments.pop("video")
    from .interpolate_frames import interpolate_frames

    return interpolate_frames(video, device=task.device_for(arguments), **arguments)


def _upscale_size_errors(arguments):
    """The literal width/height upscale_h3_latents refuses at the run, refused
    at validate in the same words"""
    from .h3_latent_upscale import target_size_problems

    return target_size_problems(arguments.get("width"), arguments.get("height"))


@register_command(
    "upscale_h3_latents",
    implementation="dw.tasks.h3_latent_upscale.upscale_h3_latents",
    consumes_device=True,
    required_weights="dw.tasks.h3_latent_upscale.required_weights",
    summary=(
        "Resize MiniMax-H3 video latents to a larger plate (e.g. a 960x544 "
        "take to 1920x1088) without denoising again; decode_h3_latents turns "
        "the result into frames. The plate is for a tiled refine_tiles "
        "refine (denoised in tiles of at most 1344x768); upscale-only above "
        "768p it is soft. The whole promoting workflow is "
        "get_guide('workflows', section='upscale_h3_latents')."
    ),
    parameter_descriptions={
        "latents": (
            "H3 video latents, (batch, 24, frames, height, width) - a MiniMax-H3 "
            "pipeline step's 'latents' output, e.g. 'previous_result:base.latents' "
            "from a step whose output lists 'latents'."
        ),
        "width": (
            "Target width in pixels: a multiple of 16, 1x to 4x the latents' "
            "own width, up to 1920x1088 (1088x1920 portrait)."
        ),
        "height": (
            "Target height in pixels: a multiple of 16, 1x to 4x the latents' "
            "own height, up to 1920x1088 (1088x1920 portrait)."
        ),
        "model_name": (
            "Hugging Face repo id holding the upscaler, never a path (default "
            "LBH-123-AI/Minimax_h3_latent_Upscaler, read at a pinned revision)."
        ),
        "weight_name": (
            "The safetensors file within model_name, a bare file name - no "
            "'/' (default: the bf16 v1 checkpoint; in the default repo it is "
            "read from the v1 checkpoint folder)."
        ),
    },
    domains={"width": POSITIVE, "height": POSITIVE},
    static_check=_upscale_size_errors,
)
def _handle_upscale_h3_latents(task, arguments, previous_pipelines):
    """Resize MiniMax-H3 video latents to a larger canvas"""
    logger.debug("Upscaling H3 latents")
    latents = arguments.pop("latents")
    from .h3_latent_upscale import upscale_h3_latents

    return upscale_h3_latents(latents, device=task.device_for(arguments), **arguments)


@register_command(
    "decode_h3_latents",
    implementation="dw.tasks.h3_latent_upscale.decode_h3_latents",
    consumes_device=True,
    summary=(
        "Decode MiniMax-H3 video latents into frames with the H3 video VAE, "
        "through diffusers' own H3 decode block. Returns video only, at 24 fps; "
        "pair_audio puts a soundtrack back under it. The whole promoting "
        "workflow is get_guide('workflows', section='upscale_h3_latents')."
    ),
    parameter_descriptions={
        "latents": (
            "H3 video latents, (batch, 24, frames, height, width) - a pipeline "
            "step's 'latents' output or an upscale_h3_latents result."
        ),
        "model_name": (
            "The MiniMax-H3 repo whose 'vae' subfolder decodes (default "
            "MiniMaxAI/MiniMax-H3)."
        ),
        "num_frames": (
            "Keep only the first this many frames - an encode_h3_latents "
            "step's 'source_frames', so a padded take comes back at its length."
        ),
    },
    domains={"num_frames": POSITIVE},
    whole_numbers=("num_frames",),
)
def _handle_decode_h3_latents(task, arguments, previous_pipelines):
    """Decode MiniMax-H3 video latents into frames"""
    logger.debug("Decoding H3 latents")
    latents = arguments.pop("latents")
    from .h3_latent_upscale import decode_h3_latents

    return decode_h3_latents(latents, device=task.device_for(arguments), **arguments)


def _encode_h3_latents_errors(arguments):
    from .h3_latent_upscale import encode_h3_latents_errors

    return encode_h3_latents_errors(arguments)


@register_command(
    "encode_h3_latents",
    implementation="dw.tasks.h3_latent_upscale.encode_h3_latents",
    consumes_device=True,
    summary=(
        "Experimental: encode a finished 24 fps take into one MiniMax-H3 video "
        "latent, a 17-frame VAE clip at a time (exactly the whole-take "
        "encode), for a refine longer than a source_video can hold. The "
        "refine takes its latents and num_frames, decode_h3_latents takes "
        "source_frames (the take's own length), and width and height are its "
        "canvas for the refine's."
    ),
    parameter_descriptions={
        "source": (
            "The take: an 'output:'/'asset:' video file, read a clip's range at "
            "a time, or an earlier step's video. 24 fps, sides a multiple of 32."
        ),
        "model_name": (
            "The MiniMax-H3 repo whose 'vae' subfolder encodes (default "
            "MiniMaxAI/MiniMax-H3)."
        ),
    },
    media_arguments=("source",),
    static_check=_encode_h3_latents_errors,
    outputs=("latents", "num_frames", "source_frames", "width", "height"),
)
def _handle_encode_h3_latents(task, arguments, previous_pipelines):
    """Encode a finished take into one MiniMax-H3 video latent, clip by clip"""
    logger.debug("Encoding a take into H3 latents")
    source = arguments.pop("source")
    from .h3_latent_upscale import encode_h3_latents

    return encode_h3_latents(source, device=task.device_for(arguments), **arguments)


@register_command(
    "image_to_text",
    implementation="dw.tasks.image_to_text.image_to_text",
    required_weights="dw.tasks.image_to_text.required_weights",
    consumes_device=True,
)
def _handle_image_to_text(task, arguments, previous_pipelines):
    """Generate text caption from an image"""
    logger.debug("Captioning image")
    image = arguments.pop("image")
    from .image_to_text import image_to_text

    return image_to_text(image, device=task.device_for(arguments), **arguments)


@register_command(
    "judge",
    implementation="dw.tasks.judge.judge",
    required_weights="dw.tasks.judge.required_weights",
    consumes_device=True,
    returns="scalar",
)
def _handle_judge(task, arguments, previous_pipelines):
    """Score an image against a rubric with a vision-language model"""
    logger.debug("Judging")
    image = arguments.pop("image")
    from .judge import judge

    return judge(image, device=task.device_for(arguments), **arguments)


@register_command(
    "transcribe_audio",
    implementation="dw.tasks.audio_transcription.transcribe_audio",
    required_weights="dw.tasks.audio_transcription.required_weights",
    consumes_device=True,
    outputs=(
        "text (with timestamps 'segment' or 'word'; else the result is the plain string)",
        "chunks (same condition)",
    ),
)
def _handle_transcribe_audio(task, arguments, previous_pipelines):
    """Transcribe spoken audio to text"""
    logger.debug("Transcribing audio")
    audio = arguments.pop("audio")
    from .audio_transcription import transcribe_audio

    return transcribe_audio(audio, device=task.device_for(arguments), **arguments)


@register_command(
    "text_generation",
    implementation="dw.tasks.text_generation.generate_text",
    required_weights="dw.tasks.text_generation.required_weights",
    consumes_device=True,
)
def _handle_text_generation(task, arguments, previous_pipelines):
    """Generate text from a prompt using a local LLM"""
    logger.debug("Generating text")
    prompt = arguments.pop("prompt")
    from .text_generation import generate_text

    return generate_text(prompt, device=task.device_for(arguments), **arguments)


@register_command(
    "generate_speech",
    implementation="dw.tasks.speech_generation.generate_speech",
    required_weights="dw.tasks.speech_generation.required_weights",
    consumes_device=True,
)
def _handle_speech_generation(task, arguments, previous_pipelines):
    """Speak a line of text with a local text-to-speech model (Bark, MMS/VITS
    or SpeechT5)"""
    logger.debug("Generating speech")
    if ("text" in arguments) == ("messages" in arguments):
        raise ValueError(
            "generate_speech needs exactly one of 'text' (the line to speak) "
            "or 'messages' (chat-templated input for a model such as VibeVoice)"
        )
    text = arguments.pop("text", None)
    from .speech_generation import generate_speech

    return generate_speech(
        text,
        device=task.device_for(arguments),
        seed=task.seed_for(arguments),
        **arguments,
    )


@register_command(
    "generate_sound_effects",
    implementation="dw.tasks.sound_effects.generate_sound_effects",
    consumes_device=True,
    required_weights="dw.tasks.sound_effects.required_weights",
    license_terms="dw.tasks.sound_effects.license_terms",
    summary=(
        "Sound effects (MMAudio large 44.1 kHz v2) for a video clip, a text "
        "prompt, or both, as a 44.1 kHz mono track; pair_audio muxes it back "
        "under the clip. Video-only is the weaker mode: give a prompt naming "
        "the on-screen sound sources. Licences: the MMAudio weights are "
        "CC-BY-NC 4.0 (non-commercial); the DFN5B CLIP encoder is under the "
        "Apple Machine Learning Research Model License (research only) - "
        "Apple Machine Learning Research Model is licensed under the Apple "
        "Machine Learning Research Model License Agreement. Its output runs "
        "7-25 dB hot: level it with loop_audio's rms_dbfs before mixing, or "
        "lay it under a finished shot with templates/room-bed. A result "
        "that measures noise-like (spectral flatness >= 0.3 and centroid >= "
        "8 kHz, usually hiss) gets a warning naming both values; the run "
        "still succeeds. Events name each model's repo and pinned revision "
        "as it downloads and loads."
    ),
    parameter_descriptions={
        "video": (
            "The clip to score - asset:, output:, a path, or an earlier step's "
            "video. Optional when 'prompt' is given."
        ),
        "prompt": (
            "What should be heard - name the on-screen sound sources "
            "('footsteps on gravel, a door slams'). Optional when 'video' is "
            "given, but recommended: video-only is the weaker mode."
        ),
        "negative_prompt": "What should not be heard (e.g. 'music, speech').",
        "duration": (
            "Seconds of audio, at most 20 and at most the clip's length "
            "(default: the clip's whole length, or 8 s text-only). The model "
            "was trained around 8 s; outside 4-12 s a warning is noted."
        ),
        "steps": "Euler flow-matching steps (default 25).",
        "guidance_scale": "Classifier-free guidance strength (default 4.5).",
    },
    domains={"duration": POSITIVE, "steps": POSITIVE, "guidance_scale": POSITIVE},
    whole_numbers=("steps",),
)
def _handle_generate_sound_effects(task, arguments, previous_pipelines):
    """MMAudio sound effects for a clip and/or a prompt"""
    from .sound_effects import generate_sound_effects

    return generate_sound_effects(
        device=task.device_for(arguments),
        seed=task.seed_for(arguments),
        **arguments,
    )
