"""
Image segmentation via GroundingDINO + SAM2.

Takes an image and a text prompt, detects objects matching the prompt,
and returns a binary mask image (white = detected object).
"""

import logging
import re
import torch
import numpy as np
from PIL import Image, ImageOps
from ..events import emit_log, emit_warning
from .model_cache import cached_model
from .remove_object import mask_share
from .weights import argument_or_default, repo_entries

logger = logging.getLogger("dw")


class TransformersClass:
    """A `transformers` class resolved on its first attribute read rather
    than at module top: the plan's `required_weights` lookup imports this
    module on every validate of a segment step, and transformers costs a
    second-plus the server need not pay. Module-level names so the tests
    patch them as such (`patch("dw.tasks.segment.Sam2Model")`)."""

    def __init__(self, name):
        self._name = name

    def __getattr__(self, attribute):
        import transformers

        return getattr(getattr(transformers, self._name), attribute)


AutoProcessor = TransformersClass("AutoProcessor")
AutoModelForZeroShotObjectDetection = TransformersClass(
    "AutoModelForZeroShotObjectDetection"
)
Sam2Model = TransformersClass("Sam2Model")
Sam2Processor = TransformersClass("Sam2Processor")

# The detector and segmenter repos; track_people (person_track.py) uses both
DEFAULT_DINO_MODEL = "IDEA-Research/grounding-dino-base"
DEFAULT_SAM_MODEL = "facebook/sam2-hiera-large"
# A best score under this is reported as a weak match. The default threshold
# is 0.3, and a real cat scored 0.40
WEAK_SCORE = 0.35
ARTICLES = frozenset({"a", "an", "the"})


def model_sources(arguments):
    """The (detector, segmenter) repos a segment or track_people step loads -
    `model_name` and `sam_model_name` over the defaults."""
    return (
        argument_or_default(arguments, "model_name", DEFAULT_DINO_MODEL),
        argument_or_default(arguments, "sam_model_name", DEFAULT_SAM_MODEL),
    )


def required_weights(arguments):
    """The detector and segmenter repos, for the plan (dw/tasks/weights.py)."""
    return repo_entries(*model_sources(arguments))


def grounding_query(prompt):
    """A prompt in the form GroundingDINO scores: lowercase, each phrase ending
    in a period. 'cat' scored 0.20 against a photo of a cat - under the 0.3
    threshold, so segment returned an empty mask - where 'cat.' scored 0.40."""
    query = prompt.strip().lower()
    return query if query.endswith(".") else f"{query}."


def detect_boxes(image, prompt, threshold, model_name, device):
    """Grounding-DINO's answer for a text prompt on one image: the dict
    `post_process_grounded_object_detection` returns ("boxes" xyxy in pixels,
    "scores", "labels"). The one owner of the detector's load, cache key and
    query form - `segment` and `track_people` (person_track.py) both call it,
    so a workflow running both holds one copy of the model."""

    def load():
        logger.info(f"Loading GroundingDINO from {model_name}")
        processor = AutoProcessor.from_pretrained(model_name)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(model_name).to(
            device
        )
        return processor, model

    processor, model = cached_model(("segment_dino", model_name, str(device)), load)
    width, height = image.size
    inputs = processor(
        images=image, text=grounding_query(prompt), return_tensors="pt"
    ).to(device)
    with torch.inference_mode():
        outputs = model(**inputs)
    return processor.post_process_grounded_object_detection(
        outputs,
        inputs["input_ids"],
        threshold=threshold,
        target_sizes=[(height, width)],
    )[0]


def segment_image(image, prompt, device="cpu", **kwargs):
    """Segment objects matching a text prompt, returning a binary mask.

    Args:
        image: PIL Image to segment
        prompt: Text description of object(s) to detect (e.g., "dog")
        device: Target device ("cuda", "mps", "cpu")
        **kwargs:
            model_name: GroundingDINO model ID
            sam_model_name: SAM2 model ID
            threshold: Detection confidence threshold (default: 0.3)
            invert: Invert the output mask (default: False)

    Returns:
        PIL Image in mode "L" — white (255) for detected objects, black (0) for background.
        The command also logs what matched (label, score, mask share) to the
        job's events, and warns when the match is weak or covers only part of
        the prompt.
    """
    return segment_with_record(image, prompt, device=device, **kwargs)[0]


def segment_with_record(image, prompt, device="cpu", **kwargs):
    """`segment_image`'s mask and the record of what it matched: `detections`
    (each box's label, score and xyxy box) and `mask_share`, the returned
    mask's share of the frame."""
    model_name, sam_model_name = model_sources(kwargs)
    threshold = kwargs.get("threshold", 0.3)
    invert = kwargs.get("invert", False)

    width, height = image.size

    found = detect_boxes(image, prompt, threshold, model_name, device)
    boxes = found["boxes"]
    scores = found["scores"]
    labels = found["labels"]

    logger.info(f"Detected {len(boxes)} objects: {labels} (scores: {scores.tolist()})")

    detections = [
        {
            "label": label,
            "score": round(float(score), 3),
            "box": [round(float(v)) for v in box],
        }
        for label, score, box in zip(labels, scores.tolist(), boxes.tolist())
    ]

    def recorded(mask_image):
        record = {"detections": detections, "mask_share": mask_share(mask_image)}
        return mask_image, record

    if len(boxes) == 0:
        mask_image = Image.new("L", (width, height), 0)
        if invert:
            mask_image = ImageOps.invert(mask_image)
        return recorded(mask_image)

    def load_sam():
        logger.info(f"Loading SAM2 from {sam_model_name}")
        processor = Sam2Processor.from_pretrained(sam_model_name)
        model = Sam2Model.from_pretrained(sam_model_name).to(device)
        return processor, model

    sam_processor, sam_model = cached_model(
        ("segment_sam", sam_model_name, str(device)), load_sam
    )

    input_boxes = [boxes.cpu().tolist()]

    sam_inputs = sam_processor(
        images=image,
        input_boxes=input_boxes,
        return_tensors="pt",
    ).to(device)

    with torch.inference_mode():
        sam_outputs = sam_model(**sam_inputs)

    # SAM2's processor takes the original sizes alone - the third positional
    # argument is mask_threshold, and the SAM v1 'reshaped_input_sizes' key this
    # used to pass does not exist in SAM2's inputs at all
    masks = sam_processor.post_process_masks(
        sam_outputs.pred_masks, sam_inputs["original_sizes"]
    )

    # SAM2 answers each box with three candidate masks and rates each in
    # iou_scores. Take each box's best-rated one: the first is often a part of
    # the object - on the docs cup it was the body alone, missing the lid and
    # with a hole where the logo is, so remove_object left the cup (#974)
    best = sam_outputs.iou_scores[0].argmax(dim=-1).cpu()
    combined = masks[0][torch.arange(len(best)), best].sum(dim=0).clamp(0, 1)
    mask_array = (combined.cpu().numpy() * 255).astype(np.uint8)

    mask_image = Image.fromarray(mask_array, mode="L")

    if invert:
        mask_image = ImageOps.invert(mask_image)

    logger.info(f"Generated segmentation mask {width}x{height}")
    return recorded(mask_image)


def _words(text):
    """A phrase's words, lowercase and without articles or punctuation."""
    return [w for w in re.findall(r"[^\W_]+", text.lower()) if w not in ARTICLES]


def _whole_phrase(label, prompt):
    """True when the label holds every word of one of the prompt's phrases.
    Spaces are ignored: the detector decodes 't-shirt' as 't - shirt'."""
    joined = "".join(_words(label))
    return any(
        words and all(word in joined for word in words)
        for words in map(_words, prompt.split("."))
    )


def report_matches(prompt, records):
    """Say what a `segment` step matched: one log event for the whole image or
    video, and a warning when the best match is weak or no label covers a whole
    phrase of the prompt. `records` is `segment_with_record`'s, one per frame."""
    by_label = {}
    for record in records:
        for found in record["detections"]:
            entry = by_label.setdefault(found["label"], {**found, "count": 0})
            entry["count"] += 1
            if found["score"] > entry["score"]:
                entry.update(score=found["score"], box=found["box"])
    detections = sorted(by_label.values(), key=lambda d: d["score"], reverse=True)
    frames = len(records)
    matched = sum(bool(record["detections"]) for record in records)
    boxes = sum(len(record["detections"]) for record in records)
    share = round(max((r["mask_share"] for r in records), default=0.0), 4)

    found = ", ".join(f"'{d['label']}' {d['score']:.2f}" for d in detections)
    over = "" if frames == 1 else f" in {matched} of {frames} frames"
    largest = "" if frames == 1 else " at most"
    emit_log(
        f"segment: {boxes} box(es) for '{prompt}'{over}"
        + (f" ({found})" if found else "")
        + f"; the mask covers{largest} {share:.0%} of the frame",
        command="segment",
        prompt=prompt,
        frames=frames,
        frames_matched=matched,
        boxes=boxes,
        detections=detections,
        mask_share=share,
    )
    if not detections:
        return
    reasons = []
    if detections[0]["score"] < WEAK_SCORE:
        reasons.append(f"the best score is only {detections[0]['score']:.2f}")
    if not any(_whole_phrase(d["label"], prompt) for d in detections):
        reasons.append("no label covers the whole prompt")
    if reasons:
        emit_warning(
            f"segment: the match for '{prompt}' is doubtful ({found}): "
            f"{' and '.join(reasons)}. Look at the mask before using it.",
            kind="doubtful_match",
            command="segment",
        )
