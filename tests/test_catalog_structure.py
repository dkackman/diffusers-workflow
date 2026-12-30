"""The catalog's two trees, and the invariant each carries.

templates/ teaches a pattern and models/ records a hardware fact. The
distinction is only useful if it is legible from outside the file, so a
template must describe itself and a model config must name the template it
configures.
"""

import glob
import json
import os
import re

import pytest

from dw.server.catalog import (
    attach_observed,
    listed_definitions,
    workflow_details,
)
from dw.server.catalog_shape import (
    SUMMARY_LIMIT,
    derive_catalog_metadata,
    project_listing,
)
from dw.library import library_path
from tests.test_examples import BUILTIN_DIR, REPO_ROOT, get_example_files

TEMPLATES = [f for f in get_example_files() if f.startswith("workflows/templates/")]
MODEL_CONFIGS = [f for f in get_example_files() if f.startswith("workflows/models/")]


def test_there_are_templates():
    assert TEMPLATES


@pytest.mark.parametrize("path", TEMPLATES)
def test_every_template_describes_itself(path):
    """A template is read before it is run - by a person choosing one and by an
    agent matching a request's shape. An undescribed template is invisible to
    both, whatever its filename says."""
    definition = json.load(open(os.path.join(REPO_ROOT, path), encoding="utf-8"))

    assert definition.get("description", "").strip(), f"{path} has no description"


def test_there_are_model_configs():
    assert MODEL_CONFIGS


@pytest.mark.parametrize("path", MODEL_CONFIGS)
def test_every_model_config_names_the_template_it_configures(path):
    """A model config is a tuned instance of a pattern. Without the pointer it
    is just another entry in the list, which is the problem this restructure
    exists to fix."""
    definition = json.load(open(os.path.join(REPO_ROOT, path), encoding="utf-8"))
    configures = definition.get("configures", "")

    assert configures, f"{path} has no 'configures'"
    target = os.path.join(REPO_ROOT, "workflows", f"{configures}.json")
    assert os.path.isfile(target), (
        f"{path} configures '{configures}', which is not a workflow ({target})"
    )


def load(path):
    return json.load(open(os.path.join(REPO_ROOT, path), encoding="utf-8"))


# The regression net for the derivation rules: real templates whose shape
# is subtle enough that a rule change should have to answer to them.
EXPECTED_SHAPES = {
    "workflows/templates/text-to-image.json": ("image", []),
    # #1424: MiniMax-H3-Image; the edit's `images` list makes it an edit
    "workflows/templates/minimax-h3-image/text-to-image.json": ("image", []),
    "workflows/templates/minimax-h3-image/multi-reference.json": (
        "image-edit",
        ["needs-input-media"],
    ),
    # #1722: its portraits compose portrait_workflow (preference:text_to_image)
    "workflows/templates/minimax/storyboard.json": (
        "shot",
        ["composes-workflows", "has-audio", "identity-referenced"],
    ),
    # #1078: the take it edits is input media, and its soundtrack is held
    "workflows/templates/minimax/regional-edit.json": (
        "shot",
        ["has-audio", "needs-input-media"],
    ),
    # #1192: the clip it sounds is input media, though 'source_video' is its
    # only media argument (regional-edit also has a 'mask_image')
    "workflows/templates/minimax/add-sound.json": (
        "shot",
        ["has-audio", "needs-input-media"],
    ),
    # #1722: its portraits compose portrait_workflow (preference:text_to_image)
    "workflows/templates/minimax/dialogue-short.json": (
        "sequence",
        ["composes-workflows", "has-audio", "identity-referenced"],
    ),
    # #1722: its portraits compose portrait_workflow (preference:text_to_image)
    "workflows/templates/minimax/music-video.json": (
        "sequence",
        ["composes-workflows", "has-audio", "identity-referenced"],
    ),
    # #1374: the take it recasts is input media, and its soundtrack is paired back
    "workflows/templates/minimax/replace-performer.json": (
        "sequence",
        ["has-audio", "identity-referenced", "needs-input-media"],
    ),
    # #1378: the take it smooths is input media (its soundtrack is paired back
    # under 'audio'), though 'source' itself is not a media argument name
    "workflows/templates/minimax/h3-seam-pass.json": ("shot", ["needs-input-media"]),
    # #2288: the take it repairs and the cast picture are both input media, and
    # the take's own soundtrack is held
    "workflows/templates/minimax/face-repair-ref.json": (
        "shot",
        ["has-audio", "identity-referenced", "needs-input-media"],
    ),
    "workflows/templates/minimax/chained-segments.json": (
        "shot",
        ["chained", "has-audio", "image-conditioned", "needs-input-media"],
    ),
    "workflows/templates/ltx2/chained-segments.json": (
        "shot",
        ["chained", "has-audio", "image-conditioned", "needs-input-media"],
    ),
    "workflows/templates/ltx2/keyframes.json": (
        "shot",
        ["has-audio", "image-conditioned", "needs-input-media"],
    ),
    "workflows/templates/image-variation.json": ("image-edit", ["needs-input-media"]),
    "workflows/templates/segment-and-inpaint.json": (
        "image-edit",
        ["needs-input-media"],
    ),
    # Task-only, so the rules read them as utilities; they declare image-edit
    # because an erase is an edit of the image it was handed (#974)
    "workflows/templates/remove-object.json": ("image-edit", ["needs-input-media"]),
    "workflows/templates/segment-and-remove.json": (
        "image-edit",
        ["needs-input-media"],
    ),
    "workflows/templates/describe-and-regenerate.json": (
        "image-set",
        ["composes-workflows", "needs-input-media"],
    ),
    "workflows/templates/compose-workflows.json": (
        "shot",
        ["composes-workflows", "image-conditioned"],
    ),
    "workflows/templates/generate-speech.json": ("audio", ["has-audio"]),
    "workflows/templates/voice-clone.json": (
        "audio",
        ["has-audio", "needs-input-media"],
    ),
    "workflows/templates/assemble-and-score.json": ("sequence", ["needs-input-media"]),
    "workflows/templates/image-processors.json": ("utility", []),
    # #2077: keep a shot's voice, lay a generated room bed under it
    "workflows/templates/room-bed.json": (
        "shot",
        ["has-audio", "needs-input-media"],
    ),
}

# Templates that genuinely are utilities - processing with no generation.
# Anything else that derives 'utility' is a rule that missed.
UTILITIES = {
    "workflows/templates/animatic.json",
    "workflows/templates/attribute-lines.json",
    "workflows/templates/audio-trim-fade.json",
    "workflows/templates/camera-shake.json",
    "workflows/templates/change-speed.json",
    "workflows/templates/check-script.json",
    "workflows/templates/check-narration.json",
    "workflows/templates/composite-video.json",
    "workflows/templates/split-takes.json",
    "workflows/templates/face-drift-check.json",
    "workflows/templates/image-processors.json",
    "workflows/templates/interpolate-frames.json",
    "workflows/templates/layer-sounds.json",
    "workflows/templates/matte-video.json",
    "workflows/templates/minimax/music-video-cuts.json",
    "workflows/templates/minimax/replace-performer-cuts.json",
    "workflows/templates/mute-region.json",
    "workflows/templates/punch-in.json",
    "workflows/templates/recenter-crop.json",
    "workflows/templates/relevel-clip.json",
    "workflows/templates/reverse-clip.json",
    "workflows/templates/segment.json",
    "workflows/templates/transcribe-audio.json",
    "workflows/templates/upscale-spandrel.json",
}


@pytest.mark.parametrize("path, expected", sorted(EXPECTED_SHAPES.items()))
def test_the_rules_read_these_templates_as_expected(path, expected):
    meta = derive_catalog_metadata(load(path))
    assert (meta["shape"], meta["traits"]) == expected


@pytest.mark.parametrize("path", TEMPLATES)
def test_no_template_falls_through_to_utility(path):
    meta = derive_catalog_metadata(load(path))
    if meta["shape"] == "utility":
        assert path in UTILITIES, (
            f"{path} derived 'utility' - a rule missed it, or add it to UTILITIES"
        )
    else:
        assert path not in UTILITIES, (
            f"{path} is listed as a utility but derives {meta['shape']}"
        )


# Declarations that repeat the derivation on purpose. Each is a shape a
# recipe names an agent to list by, so it must not move if a rule changes.
# `narration-long` derives `audio` today; the passages recipe's step 1 sends
# the agent to `list_workflows(shape="audio")` for it (#1311 plan v2, Q6).
PINNED_DECLARATIONS = {
    "workflows/templates/narration-long.json": {"shape"},
}


@pytest.mark.parametrize("path", TEMPLATES + MODEL_CONFIGS)
def test_a_declaration_must_differ_from_the_derivation(path):
    """An override that repeats the rules is noise that will rot when the
    rules or the file change. Declare only what derivation gets wrong, or
    what a recipe pins (`PINNED_DECLARATIONS`)."""
    pinned = PINNED_DECLARATIONS.get(path, set())
    definition = load(path)
    meta = derive_catalog_metadata(definition)
    stripped = {
        k: v for k, v in definition.items() if k not in ("shape", "traits", "summary")
    }
    derived = derive_catalog_metadata(stripped)
    for key in meta["declared"]:
        if key in pinned:
            continue
        assert meta[key] != derived[key], (
            f"{path} declares {key}={meta[key]!r}, which derivation already produces"
        )


@pytest.mark.parametrize("path", TEMPLATES)
def test_every_template_has_a_summary_that_fits(path):
    meta = derive_catalog_metadata(load(path))
    assert meta["summary"], f"{path}: description has no first sentence"
    assert len(meta["summary"]) <= SUMMARY_LIMIT
    assert not meta["summary_truncated"], (
        f"{path}: first sentence runs past {SUMMARY_LIMIT} chars - shorten it or declare 'summary': {meta['summary']!r}"
    )


BUILTINS = sorted(
    os.path.relpath(os.path.join(BUILTIN_DIR, name), REPO_ROOT)
    for name in os.listdir(BUILTIN_DIR)
    if name.endswith(".json")
)


def test_workflow_ids_are_unique_across_the_catalog():
    """A duplicate id is a step-cache collision waiting to happen, and it
    makes job history ambiguous about which workflow ran."""
    seen = {}
    for path in TEMPLATES + MODEL_CONFIGS + BUILTINS:
        identity = load(path).get("id")
        assert identity, f"{path} has no id"
        assert identity not in seen, (
            f"{path} and {seen[identity]} share id {identity!r}"
        )
        seen[identity] = path


@pytest.mark.parametrize("path", TEMPLATES + MODEL_CONFIGS)
def test_a_declared_cost_is_well_formed(path):
    cost = load(path).get("cost")
    if cost is None:
        return
    assert isinstance(cost, list) and cost, (
        f"{path}: cost must be a non-empty list or absent"
    )
    for entry in cost:
        assert entry["device"] in ("cuda", "mps", "cpu"), path
        assert isinstance(entry["vram_gb"], (int, float)) and entry["vram_gb"] >= 0, (
            path
        )
        assert isinstance(entry["minutes"], (int, float)) and entry["minutes"] >= 0, (
            path
        )


def per_entry_problems(definition):
    """The checks a per_entry cost has to satisfy: its 'variable' is a
    for_each list this definition actually reads, and 'entries' is that
    list's default length - a stale figure left behind by an edited
    default is otherwise invisible until the wrong minutes gets quoted."""
    from dw.for_each import list_fields

    problems = []
    for entry in definition.get("cost") or []:
        per_entry = entry.get("per_entry")
        if per_entry is None:
            continue
        lists = list_fields(definition)
        variable = per_entry["variable"]
        if variable not in lists:
            problems.append(f"{variable} is not a for_each list")
            continue
        default = (definition.get("variables") or {}).get(variable)
        if not (isinstance(default, list) and len(default) == per_entry["entries"]):
            problems.append(
                f"entries={per_entry['entries']} does not match the default "
                f"list's length ({default!r})"
            )
    return problems


@pytest.mark.parametrize("path", TEMPLATES + MODEL_CONFIGS)
def test_a_per_entry_cost_names_a_list_the_steps_read(path):
    """per_entry is measured over the default list, so the variable it
    names must be one a for_each expands and `entries` must be that
    list's length - an edited default that forgot the cost block fails
    here."""
    definition = load(path)
    problems = per_entry_problems(definition)
    assert not problems, f"{path}: {problems}"


def test_per_entry_problems_reports_a_mismatched_entries_count():
    """Synthetic case so the check above is not vacuous while no bundled
    template carries a per_entry cost yet."""
    definition = {
        "variables": {"shots": [{"name": "a"}, {"name": "b"}]},
        "steps": [
            {
                "name": "shot",
                "for_each": "variable:shots",
                "pipeline": {
                    "configuration": {"component_type": "{Fake}"},
                    "from_pretrained_arguments": {"model_name": "m"},
                    "arguments": {"name": "item:name"},
                },
                "result": {"content_type": "image/jpeg"},
            }
        ],
        "cost": [
            {
                "device": "cuda",
                "vram_gb": 24,
                "minutes": 10,
                "per_entry": {"variable": "shots", "minutes": 5, "entries": 5},
            }
        ],
    }
    problems = per_entry_problems(definition)
    assert problems and "entries=5" in problems[0]


# The catalog's descriptions quote identifiers in single quotes, not
# backticks - JSON strings, where a backtick reads as a stray character.
QUOTED = re.compile(r"'([a-z_][a-z0-9_]*)'")

# Mentions that are deliberately not this workflow's variables: a
# sub-workflow's argument, a step argument, a chain field or a result field.
# One line per entry saying what the name actually is.
LEGITIMATE_MENTIONS = {
    # the name of its one step, not a variable (reverse-clip has one)
    "workflows/templates/minimax/add-sound.json": {"sound"},
    # pair_audio's fit value 'video', not a variable; and the per-entry
    # 'start_frame' and 'num_frames' of a shot, which the cut step reads (#2070)
    "workflows/templates/assemble-and-score.json": {
        "num_frames",
        "start_frame",
        "video",
    },
    # the name of the sub-workflow step that makes the clip
    "workflows/templates/best-of-n-to-video.json": {"video"},
    # attribute_voices' argument, fed the transcript rather than passed; and
    # 'segment', a value of 'timestamps' (repair-segment's variable)
    "workflows/templates/attribute-lines.json": {"lines", "segment"},
    # the argument the composed image-to-video workflow receives
    "workflows/templates/compose-workflows.json": {"image"},
    # a 'result' field, and the point is that this workflow omits it
    "workflows/templates/generate-speech.json": {"sample_rate"},
    # arguments of the image_to_text step, edited into the file rather than passed
    "workflows/templates/image-to-text.json": {"model_name", "prompt"},
    # recenter_crop's own arguments, written inline (punch-in declares the
    # centre as variables)
    "workflows/templates/recenter-crop.json": {"fill", "center_x", "center_y"},
    # a field of the step's 'chain' block, which this workflow writes inline
    "workflows/templates/minimax/chain-matched-and-aligned.json": {"prompts"},
    # a field of the step's 'chain' block
    "workflows/templates/minimax/chained-segments.json": {"trim_frames", "look_hold"},
    # fields of a 'shots' list entry, not this workflow's own variables
    # and 'references', the argument of the identity workflow it composes
    # (replace-performer declares a variable of that name since #1374)
    "workflows/templates/minimax/dialogue-short.json": {
        "prompt",
        "num_frames",
        "references",
    },
    # 'references', the sub-workflow's argument (replace-performer declares a
    # variable of that name since #1374)
    "workflows/templates/minimax/chain-matched-to-audio.json": {"references"},
    "workflows/templates/minimax/reference-to-video.json": {"references"},
    # replace-performer's own variables, which this workflow's results feed
    # (#1374)
    "workflows/templates/minimax/replace-performer-cuts.json": {
        "cuts",
        "mask_video",
    },
    # the fl2va sub-workflow's argument, named to say this one leaves it unset
    "workflows/templates/minimax/last-frame-only.json": {"image"},
    # a 'result' field the modular pipeline needs declared
    "workflows/templates/minimax/music.json": {"sample_rate"},
    # fields of a 'sections' list entry, not this workflow's own variables
    "workflows/templates/minimax/music-long.json": {"audio_duration", "lyrics"},
    # pair_audio's 'fit' argument and its value 'video', and the per-entry
    # 'num_frames' of a shot
    "workflows/templates/minimax/music-video.json": {
        "fit",
        "num_frames",
        "start_frame",
        "video",
    },
    # fields of the plan's entries, which music-video's shots then take; and
    # 'segment', a value of 'timestamps' (repair-segment's variable)
    "workflows/templates/minimax/music-video-cuts.json": {
        "num_frames",
        "prompt",
        "segment",
    },
    # fields of a 'layers' entry
    "workflows/templates/layer-sounds.json": {
        "audio",
        "duration_seconds",
        "start_seconds",
    },
    # a field of the chain block the repaired take was run with, and the
    # render step's own 'hold_audio' argument (the narration it holds)
    "workflows/templates/minimax/repair-segment.json": {
        "keep_segments",
        "hold_audio",
    },
    # the pipeline's 'cache' block it writes inline, not the H3 templates'
    # variable of that name
    "workflows/templates/step-caching.json": {"cache"},
}


def _variable_names_in_catalog():
    names = set()
    for path in TEMPLATES + MODEL_CONFIGS:
        names |= set((load(path).get("variables") or {}).keys())
    return names


def _mentioned(definition):
    return set(QUOTED.findall(definition.get("description", "")))


@pytest.mark.parametrize("path", TEMPLATES + MODEL_CONFIGS)
def test_a_description_names_only_variables_the_workflow_declares(path):
    """A description that says 'num_frames' for a workflow with no such
    variable sends an agent to pass an argument nothing reads. Restricted
    to identifiers that are variable names somewhere in the catalog, so a
    quoted task or type name is not a false positive, and to the mentions
    LEGITIMATE_MENTIONS does not account for."""
    definition = load(path)
    declared = set((definition.get("variables") or {}).keys())
    catalog_variables = _variable_names_in_catalog()
    allowed = LEGITIMATE_MENTIONS.get(path, set())
    undeclared = (_mentioned(definition) & catalog_variables) - declared - allowed
    assert not undeclared, (
        f"{path} describes {sorted(undeclared)} but declares no such variable"
    )


def test_the_drift_check_actually_matches_something():
    """The quoting convention is the whole test: match backticks instead and
    every set is empty and every assertion passes for nothing."""
    matched = [
        path
        for path in TEMPLATES
        if _mentioned(load(path)) & _variable_names_in_catalog()
    ]
    assert matched, (
        "no template description quotes a catalog variable name - the pattern is wrong"
    )


def test_no_stale_entry_in_the_allowlist():
    for path, names in LEGITIMATE_MENTIONS.items():
        assert path in TEMPLATES + MODEL_CONFIGS, (
            f"{path} is allowlisted but not in the catalog"
        )
        assert names <= _mentioned(load(path)), (
            f"{path} no longer mentions {sorted(names - _mentioned(load(path)))}"
        )


IMAGE_TO_VIDEO = "workflows/templates/minimax/image-to-video.json"


def test_image_to_video_holds_an_optional_soundtrack():
    """#2063 stage 1 (#2076): the locked-frame lip-sync shot is the catalog
    template with `hold_audio` set, not a hand-edited copy. Null by default,
    so the default run is unchanged (a null argument is dropped), and routed
    to the fl2va step, the only one that holds."""
    definition = load(IMAGE_TO_VIDEO)
    assert "hold_audio" in definition["variables"]
    assert definition["variables"]["hold_audio"] is None
    assert "'hold_audio'" in definition["description"]
    (step,) = [
        step
        for step in definition["steps"]
        if step.get("pipeline", {}).get("from_pretrained_arguments", {}).get("workflow")
        == "fl2va"
    ]
    assert step["pipeline"]["arguments"]["hold_audio"] == "variable:hold_audio"


@pytest.mark.parametrize(
    "value, refused",
    [(None, False), ("asset:line.wav", False), ("asset:board.png", True)],
)
def test_image_to_video_validates_its_hold_audio_variable(value, refused):
    """The variable reaches the hold_audio validator through substitution:
    the default and an audio file pass, an image is refused by name."""
    from dw.workflow import Workflow

    definition = load(IMAGE_TO_VIDEO)
    definition["variables"]["hold_audio"] = value
    errors = Workflow(
        definition, REPO_ROOT, os.path.join(REPO_ROOT, IMAGE_TO_VIDEO)
    ).validation_errors()
    held = [error for error in errors if "hold_audio" in str(error)]
    assert bool(held) == refused, errors


# Spec targets, as chars / 4. The listing is the first thing an agent reads;
# these are the ceilings that keep it readable rather than skimmed.
# was 5_500, then 6_000 with the informative MiniMax/LTX-2 summaries;
# raised to 6_400 for the declared variable constraints (#96), which are what
# stop a consumer picking a frame count the model refuses two minutes into a
# run - carried terse (`17*n+5, 124-345, rounds up`), the reason only in the
# full listing; then to 7_100 for `observed_minutes`/`observed_runs` (#93),
# two keys per workflow this box has actually run. Measured 6_276 with no
# history, 6_381 against a real server's (34 named workflows, 106 runs), and
# 7_056 here, where every one of the 65 compact entries carries a figure -
# which is the ceiling the budget has to hold, and why the measurement below
# attaches one. A budget checked against an empty jobs table would pass while
# the running server overran it. Two numeric keys rather than one terse
# phrase (the shape `constraints` uses) costs 179 tokens and is worth them:
# an agent quoting a price should read a number, not parse a sentence, and
# the curated `cost` beside it is structured too. Then to 7_600 for the H3
# checkpoint knobs (#147/#148/#149), measured at 7_484 here: `video_shift`,
# `audio_shift` and `lora_alpha` across seventeen templates, the five adapter
# names the six reference templates gained with the Ref2VA turbo LoRA, and the
# 768p entry. They earn it because they are what makes a checkpoint swap an
# argument rather than a new template - a 768p turbo LoRA on the 544p sigma
# schedule is a silent quality failure that costs a full run to discover, and
# the alpha is a knob a caller can reach when a file's own figure is wrong.
# Worth noting that variable *names* are now the largest single share of this
# listing; if it needs raising again, the question to ask first is whether
# every name belongs in the compact view or only the ones a caller is likely
# to set.
# Then to 7_650 for the bound a list entry's field carries (#145), measured
# at 7_611: `dialogue-short`'s `shots` entries are where a frame count is
# most likely typed by hand, and `17*n+5, 124-345, rounds up` beside
# `num_frames` in the `lists` block is the half of #96 that stops the next
# caller picking 61. It is the only such line in the catalog today, and a
# rule that reaches only an entry field is no longer repeated in the
# top-level `constraints` block of the compact view, so the net cost of the
# feature here is eleven tokens.
# Then to 8_100 for three new LTX-2.5 templates (#151, #152), measured at
# 8_026: `reference-sheet`, `restore-deblur` and `restore-decompression` at
# roughly 125 tokens each. This is the cost of catalog entries existing
# rather than of anything said about them - the listing is what an agent
# reads to find a shape, and before these the LTX-2.5 family had no
# reference or identity route at all and no restoration route that was not
# a re-render.
# Then to 8_250 for best-of-n-to-video, measured at 8_227: the select/judge
# reducer's first template, whose for_each `lists` entry and six variables
# (candidates, num_inference_steps, prompt, rubric, scale, video_prompt)
# cost about 128 tokens on their own.
# Then to 8_350 for the H3 shot templates' declared `cost` (#324), measured at
# 8_295: `cost` is a compact field, so the five newly-priced templates
# (enhance-prompt, reference-to-video, video-with-audio, video-with-audio-768p,
# storyboard) each add a `[{device, name, vram_gb, minutes}]` entry to the
# listing; `vram_estimate` beside it is not a compact field and costs nothing
# here.
# Then to 8_450 for the catalog-wide seed convention (#351): every generative
# entry now declares `seed` in `variables`, which is a compact field
# (`variable_names`), measured at 8_424.
# Then to 8_850 for the LTX-2.5 width/height divisibility rule (#505):
# `constraints` is a compact field, and the twelve LTX-2.5 templates that take
# a `width`/`height` pair each now carry a `32*n+0` entry for both, measured
# at 8_762 - the cost of a real diffusers refusal (not a floor like
# `num_frames`) being checked before the pipeline loads rather than 80s
# after it.
# Then to 9_000 for `templates/ltx2/upscale-clip` (#548), measured at 8_910:
# about 125 tokens, the same as each of its restore siblings - the only
# catalog route to a generative upscale of a clip the caller brings.
# Then to 9_150 for `templates/ltx2/refine-clip` (#543, 2026-09-28), measured
# at 9_052 before its curated `cost` (about 15 tokens more): the latent-refine
# route to 2x for a clip the caller brings, kept beside upscale-clip because
# the two trade differently (source latents vs. an IC-LoRA re-render).
# Then to 9_200 for `templates/attribute-lines` (#617, 2026-10-05), measured
# at 9_180: about 30 tokens, the transcribe -> attribute_voices chain a
# lip-sync target check starts from (#488).
# Then to 9_400 for `templates/minimax/music-video-cuts` (#600), measured at
# 9_296: about 115 tokens, the transcribe -> analyze_beats -> plan_cuts chain
# that plans a music video's shots from its lyrics.
# Then to 9_550 for `templates/ltx2/refine-in-place` (#639), measured at
# 9_460: about 65 tokens, the only same-size refine of a clip the caller
# brings, and the only LTX template with a strength knob (`strength` 0-4).
# Then to 9_700 for `templates/ltx2/restore-long` (#601, stage #630,
# 2026-10-06), measured at 9_638: about 180 tokens over 9_460 (its own
# description and summary, its `windows` list and `overlap`/`curve` as
# compact `variable_names`), the only catalog route through a source longer
# than one LTX-2.5 bucket.
# Then to 9_850 for `templates/minimax/upscale-refine` (#598, stage #621,
# 2026-10-06), measured at 9_823: about 185 tokens, more than the plan's 100,
# because it names a base and a refine checkpoint and so carries three
# `base_` variables beside the H3 template's usual eleven - the catalog's only
# route to 1344x768 through a 544p take, held behind its A/B.
# Then to 10_000 for `templates/ltx2/face-repair` (#599, stage #624,
# 2026-10-06), measured at 9_981: about 160 tokens, its tuned `padding` and
# `gate_full`/`gate_zero` exposed beside `strength` and `crop_size` - the
# catalog's only repair of one region of a clip, leaving the rest as it came.
# Then to 10_050 for `templates/ltx2/restore-long`'s measured `cost` (#601,
# stage #658, 2026-10-06), measured at 10_016: about 35 tokens, its total and
# a `per_entry` rate over `windows`, so a longer source is quoted per window.
# Then to 10_450 for `templates/kandinsky6/text-to-video`, `image-to-video`
# and `generate-and-upscale` (#663, 2026-10-06), measured at 10_407 with their
# curated `cost`: about 130 tokens each, a new family's first three templates -
# the catalog's only 3B video-with-audio route, and its only tiled
# super-resolution of a generated clip.
# Then to 10_550 for `templates/check-script` (#609, stage #645, 2026-10-07),
# measured at 10_498: about 50 tokens, the catalog's only check that a take
# speaks its script, replacing a transcribe-and-read-by-eye procedure.
# Then back to 10_400 when `templates/minimax/upscale-refine` was reverted
# (#598, stage #664, 2026-10-07): its gate came out no, so the 150 raised
# for it is given back.
# Then to 10_550 for the H3 templates' `width`/`height` multiple-of-32 rule
# (#789, 2026-10-08), measured at 10_543: about 143 tokens across the
# nineteen templates, the rule the pipeline otherwise raises on only after
# the weights have loaded.
# Then to 10_650 for the `relevel-clip` utility template (#794), measured at
# 10_632: a new catalog entry, the CPU-only fix for a rendered clip that
# clips, where the only other route was a full GPU re-render.
# Then to 10_700 for the `attention_backend` variable on the four MiniMax-H3
# family baselines (2026-10-10), measured at 10_676 with six: the knob behind the
# measured 28-33% per-step gain from sage_hub, null by default.
# Then to 10_800 for the same variable on every other MiniMax-H3 template (#865,
# stage #883, 2026-10-13), measured at 10_758: about 79 tokens across fifteen
# templates, so the cinema path's sage_hub is an argument on the shots, chains
# and episodes rather than a JSON edit.
# Then to 10_850 for the whole-object `cache` variable on the same nineteen H3
# templates (#865, stage #884, 2026-10-13), measured at 10_800: about 42
# tokens, so first_block on a long base-model schedule is an argument too.
# Then to 11_400 for the five FLUX 3 Klein templates (#930, 2026-10-15),
# measured at 11_256: a new family, its summaries already trimmed to the idea
# each template adds, with about 85 tokens held for its Task 9 cost blocks.
# Then to 11_650 for the `remove-object` and `segment-and-remove` templates
# (#956, stage #974, 2026-10-22), measured at 11_592: two new entries, the
# catalog's only prompt-free removal route, each with a cost block.
# Then to 11_850 for the `alpha-matte` template (#1064, stage #1079,
# 2026-10-31), measured at 11_788: one new entry, the catalog's only matte
# route, with its cost block.
# Then to 12_050 for the `minimax/regional-edit` template (#1062, stage #1078,
# 2026-10-31), measured at 11_983: one new entry, the catalog's only regional
# edit of a take, with its cost block.
# Then to 12_250 for the `minimax/face-repair` template (#1092, stage #1099,
# 2026-10-31), measured at 12_201: one new entry, the catalog's only face
# repair that holds an H3 take's soundtrack, with its cost block.
# Then to 12_400 for the `ltx2/restore-colorize` template (#1064, stage #1080,
# 2026-10-31), measured at 12_357: one new entry, the catalog's only
# colourisation of existing footage, with its cost block. Re-measured at
# 12_357 after its description grew (plan v10): the compact view carries the
# summary, not the description, so the budget stands.
# Re-measured at 12_357 after `ltx2/face-repair` and `ltx2/restore-long` took
# the source's frame rate (#1090, stage #1106, 2026-10-31): their summaries
# did not change, so the budget stands.
# Re-measured at 12_357 after `ltx2/upscale-clip`, `refine-clip` and
# `refine-in-place` took the source's frame rate (#1090, stage #1107,
# 2026-10-31): their summaries did not change, so the budget stands.
# Re-measured at 12_344 after `ltx2/restore-deblur` and `restore-decompression`
# took restore-colorize's fit shape (#1090, stage #1108, 2026-10-31): both
# summaries got shorter, so the budget stands.
# Re-measured at 12_344 after `ltx2/restore-colorize`'s description gained its
# low-rate/portrait colour limit (#1064, stage #1114, 2026-10-31): its summary
# did not change, so the budget stands.
# Then to 12_480 for the `voice-clone` template (#1112, stage #1121,
# 2026-11-01), measured at 12_436: one new entry, the catalog's only voice
# clone from a reference clip and its transcript, with no cost block yet.
# Then to 12_650 for `video-to-sound-effects` and `text-to-sound-effect`
# (#1124, stage #1133, 2026-11-01), measured at 12_609: two new entries, the
# catalog's only sound-effect generation (MMAudio), with no cost block yet.
# Then to 12_800 for `animatic` and `face-drift-check` (#1145/#1146,
# 2026-11-01), measured at 12_791: two new entries, the catalog's only timed
# stills-to-clip and its only per-shot identity check. `animatic` first
# shipped an unmeasured CUDA cost block; the final review (#1141) removed it,
# since the template loads no model and only encodes on the CPU, so neither
# entry carries a cost block now. Re-measured at 12_780 after that and
# face-drift-check's `samples_per_shot`, so the budget stands.
# Then to 13_150 for `narration-long`, `split-takes` and `minimax/music-long`
# (long-form media, task 22, 2026-11-03), measured at 13_112: three new
# entries, the catalog's only long narration, its text splitter and its
# multi-section music, with no cost blocks yet. Then to 13_250 (measured
# 13_236) for `narration-from-takes`: `narration-long` now takes plain text and
# the take-list template keeps its own entry. Then to 13_450 (measured
# 13_432) for `minimax/repair-segment` (#1169, task 14): the catalog's only
# in-place repair of one chain segment, 25 variables because it carries the
# chain's own settings by argument. Then to 13_500 (measured 13_476) for the
# #1169 review fixes: repair-segment's 'chain_take', and the 'keep_segments'
# variable four H3 chain templates take so a chain can be repaired later.
# Then to 13_550 (measured 13_514) for the Music 3 lyric rule (#1199 drill):
# `lyrics`/`song_lyrics` "non-empty" on the three Music 3 templates, since an
# empty lyric passed validation and failed after the model loaded.
# Then to 13_700 (measured 13_634, from 13_549) for the long-form cost rows
# (#1199): `minimax/repair-segment`'s measured 8.1 min, and
# `narration-from-takes`' per-take rows on CUDA and MPS, which
# `narration-long` now carries rolled up from its child.
# Then to 13_900 (measured 13_836) for `minimax/add-sound` (#1192, task 21):
# one new entry, the catalog's only audio pass over a finished picture (new
# sound under the clip's own frames), with its cost block.
# Then to 13_950 (measured 13_910) for the `reference_audio`/`reference_text`
# non-empty rules on `narration-long` and `narration-from-takes` (#1209).
# Then to 14_100 (measured 14_027) for `check-narration`: one new entry, the
# catalog's only narration-against-script check, with no cost block (a
# transcription only).
# Then to 14_250 (measured 14_142) for `narration-retime`: one new entry, the
# catalog's only retiming of a narration onto a chain's frame grid, with no
# cost block (CPU transcription and a resample only).
# Then to 14_450 (measured 14_425) for `minimax/narrated-take`: one new entry,
# the catalog's only long take held to a retimed narration, with no cost
# block until a per-segment figure is measured.
# Re-measured at 14_449.75 after `narration-retime` gained the
# `boundary_slack_seconds` variable its own description advises raising
# (#1311, stage #1336), so the budget stands, with no headroom left.
# Then to 14_850 (measured 14_819) for `minimax/replace-performer` and
# `minimax/replace-performer-cuts` (#1374): two new entries, the catalog's only
# swap of the performer in a take, cut by cut, and the cut list and person mask
# it starts from, with no cost blocks yet.
# Then to 15_000 (measured 14_981) for `minimax/h3-seam-pass` (#1230, stage
# #1378): one new entry, the catalog's only seam smoothing of a finished take,
# with its measured cost block.
# Then to 15_475 (measured 15_454) for `pika-h3/text-to-video`,
# `pika-h3/first-and-last-frame` and `pika-h3/reference-to-video` (#1316, stage
# #1343): three new entries, the catalog's only Pika H3 Flex family - MiniMax-H3's
# weights under Pika's adapter and fixed 6-pass schedule - with estimated cost
# blocks until a measured run replaces them.
# Then to 15_725 (measured 15_706) for `minimax-h3-image/text-to-image` and
# `minimax-h3-image/multi-reference` (#1317, stage #1424): two new entries, the
# catalog's only MiniMax-H3-Image family - a fixed 6-step image model at under
# 6 GB of VRAM and 64 GB of host RAM - with measured cost blocks.
# Then to 15_750 (measured 15_734) for `minimax/composable-references`'s new cost
# block (#1537): the template took a whole-clip video reference with none, so its
# estimate quoted ~4x low.
# (A 15_950 raise for `minimax/reframe`, #1542, was taken back when #1585
# withdrew the template.)
# Then to 15_775 (measured 15_752) for `templates/text-to-image`'s mps cost row
# (#1550, plan #1525 Q4): the measured Apple M4 Pro figure from the stage C walk,
# so a first run on a Mac has a cost to quote.
# Then to 15_875 (measured 15_850) for `qwen/transparent` (#1681, stage #1709):
# one new entry, the catalog's only transparent (RGBA) image, on the
# Qwen-Image-2.1 base, with no cost block until a run is measured.
# Then to 15_975 (measured 15_951) for `templates/preferred/text-to-image`
# (#1627 stage A, #1724): the one catalog entry that composes
# `preference:text_to_image`, so a request naming no model has a name to run.
# Then to 16_000 (measured 15_991) for #1626 stage C (#1722): four MiniMax
# templates draw their portraits through `portrait_workflow`, so each now
# carries the `composes-workflows` trait (summaries shortened to pay for part).
# Then to 16_055 (measured 16_030, 2026-11-26) for #1642 stage A (#1725): the
# composing templates hand their child's run-affecting values down as parent
# variables (image_workflow, video_width, video_height, num_frames, ...), and
# the compact listing carries every variable name.
# Then to 16_295 (measured 16_272, 2026-12-11) for #1645 S7 (#1888):
# `minimax/turn-away-reset`, one new entry, the narrated walk's hidden reset.
# Then to 16_425 (measured 16_413, 2026-12-13) for #1934 stage A (#1936):
# `kandinsky6/upscale-clip`, one new entry, a faithful 2x of the user's clip.
# Then to 16_550 (measured 16_527, 2026-12-13) for #1933 stage B (#1953):
# `ace-step/music`, one new entry, the fast own-style music model beside Music 3.
# Then to 16_650 (measured 16_625, 2026-12-13) for #1945 stage 1 (#1960):
# `flux3/typography`, one new entry, Klein for legible text, with no cost block.
# Then to 16_750 (measured 16_726, 2026-12-15) for #1966 stage 2 (#1973):
# `mute-region`, one new entry, unpriced, whose seven variable names cost more
# than its summary.
# Then to 16_825 (measured 16_803, 2026-12-19) for #2050 stage B (#2052):
# `matte-video`, one new entry, unpriced, BEN3's grey matte of a clip.
# Then to 16_935 (measured 16_912, 2026-12-20) for #2064 stage 1 (#2077):
# `room-bed`, one new entry, unpriced, whose six variable names cost more
# than its summary.
# Re-measured at 16_916 (2026-12-20) after `animatic` gained the `width` and
# `height` variables (#2065 stage 1, #2079), so the budget stands.
# Then to 17_110 (measured 17_087, 2026-12-25) for #2223 stage 1 (#2227):
# `layer-sounds`, one new entry, unpriced, whose eleven variable names cost
# more than its summary.
# Then to 17_240 (measured 17_215, 2026-12-27) for #2248 S3 (#2269):
# `composite-video`, one new entry, and cost blocks for it and `matte-video`.
# Then to 17_465 (measured 17_439, 2026-12-27) for #1320 stage 4 (#2288):
# `minimax/face-repair-ref`, one new entry with a cost block, whose
# twenty-six variable names cost more than its summary.
# Then to 17_805 (measured 17_782, 2026-12-27) for the four clip effects: `change-speed`,
# `reverse-clip`, `punch-in` and `camera-shake`, unpriced.
# Then to 17_920 (measured 17_894, 2026-12-30) for #2325 stage C (#2348):
# `flux3/outpaint`, one new entry, unpriced, whose eight variable names cost
# about as much as its summary.
# Then to 17_990 (measured 17_967, 2026-12-30) for #2334 stage D (#2341):
# `transformer_build` and `use_comfy_transformer` on six more H3 templates;
# the listing carries every variable name.
COMPACT_BUDGET = 17_990
# The shape=sequence listing to 1_650 (measured 1_642) for
# `minimax/replace-performer` (#1374), the catalog's only sequence that recasts
# a take.
# Then to 1_675 (measured 1_656) on 2026-11-26 for assemble-and-score's
# bed_start_seconds/bed_seconds/bed_gain (#1719): three variables in the
# sequence listing's variable names, the template's room-tone loop.
# Then to 1_700 (measured 1_686) on 2026-12-10 for narrated-take's anchor,
# anchor_strength and anchor_mode (#1814 S3, #1886): its 'dialogue' preset
# anchors, and the three-key off-switch needs the names listed.
# Then to 1_725 (measured 1_692) on 2026-12-14 for assemble-and-score's
# bed_audio and bed_dbfs (#1967 stage 1, #1974): an external bed, levelled.
# Then to 1_760 (measured 1_743) on 2026-12-30 for #2334 stage D (#2341):
# `transformer_build` and `use_comfy_transformer` on dialogue-short and
# music-video.
FILTERED_BUDGET = 1_760


def _tokens(payload):
    return len(json.dumps(payload)) / 4


class _every_workflow_observed:
    """An `ObservedCosts` that answers for every entry, so the budget is
    measured against the widest listing the server can produce rather than
    against the empty jobs table a test fixture has."""

    def __init__(self, details):
        self._names = set(details)

    def refresh(self):
        return True

    def observed(self, name, definition, arguments=None, *, fresh=True, workspace=None):
        if name not in self._names:
            return None
        return {
            "device": "cuda",
            "name": "NVIDIA GeForce RTX 3090",
            "runs": 10,
            "comparable": "drivers",
            "cold_minutes": 11.84,
            "cold_runs": 10,
            "cold_range_minutes": [10.03, 14.95],
        }


def test_the_compact_listing_drops_a_cost_entrys_scaling_rule():
    found, _shadowed = library_path(
        "workflows", None, primary=os.path.join(REPO_ROOT, "workflows")
    ).entries()
    details = workflow_details(found)
    assert details["templates/minimax/music"]["cost"][0]["scales_with"]

    compact = project_listing(details, view="compact")

    (entry, *_rest) = compact["templates/minimax/music"]["cost"]
    assert "scales_with" not in entry
    assert entry["minutes"] == 3.6


def test_the_compact_listing_fits_the_budget():
    found, _shadowed = library_path(
        "workflows", None, primary=os.path.join(REPO_ROOT, "workflows")
    ).entries()
    details = workflow_details(found)
    # As the server answers it: every workflow carrying the observed figures
    # it would carry on a box that had run them all
    attach_observed(
        details,
        _every_workflow_observed(details),
        definitions=listed_definitions(found),
    )

    compact = project_listing(details, view="compact")
    assert _tokens(compact) <= COMPACT_BUDGET, (
        f"compact listing is {_tokens(compact):.0f} tokens"
    )

    sequences = project_listing(details, view="compact", shape="sequence")
    assert sequences, "no template derives 'sequence'"
    assert _tokens(sequences) <= FILTERED_BUDGET, (
        f"shape=sequence is {_tokens(sequences):.0f} tokens"
    )


def test_the_narration_templates_list_under_audio():
    """#1311 stage #1338 (drill W1): the passages recipe's narration and
    retime templates both answer `list_workflows(shape="audio")`, and both
    declare it (Q6): retime derived `utility`, and narration-long's matching
    derivation is pinned so a rule change cannot move it."""
    found, _shadowed = library_path(
        "workflows", None, primary=os.path.join(REPO_ROOT, "workflows")
    ).entries()
    audio = project_listing(workflow_details(found), view="compact", shape="audio")
    for name in ("templates/narration-retime", "templates/narration-long"):
        assert name in audio, name
        assert load(f"workflows/{name}.json").get("shape") == "audio", name


def _walk(value):
    if isinstance(value, dict):
        for key, inner in value.items():
            yield key, inner
            yield from _walk(inner)
    elif isinstance(value, list):
        for inner in value:
            yield from _walk(inner)


REMOTE_CODE_KEYS = ("trust_remote_code", "custom_pipeline")


BUILTINS = sorted(
    os.path.relpath(os.path.join(BUILTIN_DIR, name), REPO_ROOT)
    for name in os.listdir(BUILTIN_DIR)
    if name.endswith(".json")
)


@pytest.mark.parametrize("path", TEMPLATES + MODEL_CONFIGS + BUILTINS)
def test_no_catalog_entry_needs_trust_workflows(path):
    """A server started without --trust-workflows refuses either key at load,
    after validation has passed. An entry that carries one runs only where an
    operator lowered that guard, and an agent has no way to find out whether
    this server did - so the catalog carries neither, nor do the packaged
    builtin: sub-workflows a template can compose, and a workflow that needs
    remote code is written elsewhere."""
    definition = load(path)

    found = [key for key, _ in _walk(definition) if key in REMOTE_CODE_KEYS]

    assert not found, f"{path} sets {', '.join(found)}, which needs --trust-workflows"


def test_the_remote_code_check_sees_nested_keys():
    definition = {
        "steps": [{"pipeline": {"from_pretrained_arguments": {"custom_pipeline": "x"}}}]
    }

    assert [k for k, _ in _walk(definition) if k in REMOTE_CODE_KEYS] == [
        "custom_pipeline"
    ]


H3_MODEL = "MiniMaxAI/MiniMax-H3"


def _h3_steps(definition):
    return [
        step
        for step in definition.get("steps", [])
        if (step.get("pipeline") or {})
        .get("from_pretrained_arguments", {})
        .get("model_name")
        == H3_MODEL
    ]


def _transformers(step):
    components = step["pipeline"]["configuration"].get("components", {})
    # t2va/fl2va load `transformer`, ref2va loads `transformer_ref`
    return {
        k: v for k, v in components.items() if k in ("transformer", "transformer_ref")
    }


H3_TEMPLATES = [path for path in TEMPLATES if _h3_steps(load(path))]


def test_there_are_h3_templates():
    assert len(H3_TEMPLATES) >= 19


@pytest.mark.parametrize("path", H3_TEMPLATES)
def test_every_h3_transformer_step_wires_attention_backend(path):
    """sage_hub is 23-33% faster per step and lossless on CUDA, and the only way
    to reach it from `arguments` is a template variable wired to the
    transformer (#865). Every H3 template exposes it; on mps
    and cpu the default falls back to dense; one that doesn't makes the cinema path
    a JSON edit again. The default is `sparse` since #931 (tests/
    test_h3_sparse_defaults.py pins it, `sparse_tau` and `sparse_topk`)."""
    definition = load(path)

    assert definition["variables"].get("attention_backend", "missing") == "sparse", (
        f"{path} declares no attention_backend variable defaulting to sparse"
    )
    for step in _h3_steps(definition):
        transformers = _transformers(step)
        assert transformers, f"{path} step '{step['name']}' configures no transformer"
        for name, component in transformers.items():
            assert component.get("attention_backend") == "variable:attention_backend", (
                f"{path} step '{step['name']}' does not wire {name}.attention_backend"
            )
            assert component.get("sparse_tau") == "variable:sparse_tau", (
                f"{path} step '{step['name']}' does not wire {name}.sparse_tau"
            )
            assert component.get("sparse_topk") == "variable:sparse_topk", (
                f"{path} step '{step['name']}' does not wire {name}.sparse_topk"
            )


def test_only_h3_steps_wire_attention_backend():
    """The Z-Image stills and the Music3 song beside an H3 shot keep the process
    default: the variable reaches the H3 transformer and nothing else."""
    for path in H3_TEMPLATES:
        definition = load(path)
        h3 = {step["name"] for step in _h3_steps(definition)}
        for step in definition["steps"]:
            if step["name"] in h3:
                continue
            assert "attention_backend" not in json.dumps(step), (
                f"{path} step '{step['name']}' is not H3 but sets attention_backend"
            )


@pytest.mark.parametrize("path", H3_TEMPLATES)
def test_every_h3_transformer_step_wires_cache(path):
    """first_block 0.05 is -22% at 30 base steps, and the only way to reach it
    from `arguments` is a whole-object `cache` variable on the H3 step (#865).
    Null by default: an installed hook changes the output even when it skips
    nothing, so null is the only off."""
    definition = load(path)

    assert definition["variables"].get("cache", "missing") is None, (
        f"{path} declares no cache variable defaulting to null"
    )
    for step in _h3_steps(definition):
        assert step["pipeline"]["configuration"].get("cache") == "variable:cache", (
            f"{path} step '{step['name']}' does not wire configuration.cache"
        )


def test_only_h3_steps_wire_cache():
    for path in H3_TEMPLATES:
        definition = load(path)
        h3 = {step["name"] for step in _h3_steps(definition)}
        for step in definition["steps"]:
            if step["name"] in h3:
                continue
            assert "variable:cache" not in json.dumps(step), (
                f"{path} step '{step['name']}' is not H3 but wires cache"
            )


def _dialogue_short_after_substitution(**overrides):
    from dw.variables import replace_variables

    definition = load(
        os.path.join(
            REPO_ROOT, "workflows", "templates", "minimax", "dialogue-short.json"
        )
    )
    variables = {**definition["variables"], **overrides}
    return {
        step["name"]: replace_variables(step, variables) for step in definition["steps"]
    }


def test_attention_backend_reaches_only_the_h3_shot():
    steps = _dialogue_short_after_substitution(attention_backend="sage_hub")

    shot = steps["shot"]["pipeline"]["configuration"]["components"]["transformer_ref"]
    assert shot["attention_backend"] == "sage_hub"
    for name, step in steps.items():
        if name != "shot":
            assert "sage_hub" not in json.dumps(step), name


def test_cache_reaches_only_the_h3_shot():
    cache = {"type": "first_block", "threshold": 0.05}
    steps = _dialogue_short_after_substitution(cache=cache)

    assert steps["shot"]["pipeline"]["configuration"]["cache"] == cache
    for name, step in steps.items():
        if name != "shot":
            assert "first_block" not in json.dumps(step), name


def test_a_default_cache_drops_the_key():
    steps = _dialogue_short_after_substitution()

    assert "cache" not in steps["shot"]["pipeline"]["configuration"]


def test_a_null_attention_backend_drops_the_key():
    steps = _dialogue_short_after_substitution(attention_backend=None)

    shot = steps["shot"]["pipeline"]["configuration"]["components"]["transformer_ref"]
    assert "attention_backend" not in shot


def _step(definition, name):
    return next(step for step in definition["steps"] if step["name"] == name)


class TestLtxTwoStage:
    """LTX-2.5's distilled two-stage flow is three moves: eight sigmas at half
    size, a 2x latent upsample, then renoise and three more sigmas at full size.
    The renoise scale is the first stage-two sigma, which no reference syntax can
    name, so the template carries the literal and this test ties it to the library."""

    def _definition(self):
        path = os.path.join(
            REPO_ROOT, "workflows", "templates", "ltx2", "two-stage.json"
        )
        return json.load(open(path, encoding="utf-8"))

    def test_the_renoise_scale_is_the_first_stage_two_sigma(self):
        from diffusers.pipelines.ltx2.utils import STAGE_2_DISTILLED_SIGMA_VALUES

        refine = _step(self._definition(), "refine")

        assert (
            refine["pipeline"]["arguments"]["noise_scale"]
            == STAGE_2_DISTILLED_SIGMA_VALUES[0]
        )

    def test_the_refine_pass_runs_the_stage_two_schedule_on_the_upsampled_latents(self):
        refine = _step(self._definition(), "refine")
        arguments = refine["pipeline"]["arguments"]

        assert (
            arguments["sigmas"]
            == "constant:diffusers.pipelines.ltx2.utils.STAGE_2_DISTILLED_SIGMA_VALUES"
        )
        assert arguments["latents"] == "previous_result:upscale.frames"
        assert arguments["audio_latents"] == "previous_result:base.audio"

    def test_the_base_and_refine_passes_share_one_pipeline(self):
        definition = self._definition()
        base = _step(definition, "base")["pipeline"]
        refine = _step(definition, "refine")["pipeline"]

        base_cache_key = {k: v for k, v in base.items() if k != "arguments"}
        refine_cache_key = {k: v for k, v in refine.items() if k != "arguments"}

        assert base_cache_key == refine_cache_key
        assert not _step(definition, "base").get("release_pipeline", False)


class TestLtxRefineInPlace:
    """refine-clip's route without the 2x: one `strength` index picks a
    preserve-to-reinterpret ladder of three-sigma schedules, and the source's
    own soundtrack is read first so a silent source fails before any load."""

    def _definition(self):
        path = os.path.join(
            REPO_ROOT, "workflows", "templates", "ltx2", "refine-in-place.json"
        )
        return json.load(open(path, encoding="utf-8"))

    def _ladder(self):
        step = _step(self._definition(), "ladder")
        assert step["task"]["command"] == "select"
        return step["task"]["arguments"]

    def test_the_ladder_is_an_index_select_over_the_strength_variable(self):
        arguments = self._ladder()

        assert arguments["rule"] == "index"
        assert arguments["index"] == "variable:strength"
        assert 3 <= len(arguments["candidates"]) <= 5
        assert len(arguments["scores"]) == len(arguments["candidates"])

    def test_each_rung_renoises_at_its_first_sigma_over_three_falling_sigmas(self):
        for rung in self._ladder()["candidates"]:
            sigmas = rung["sigmas"]

            assert rung["noise_scale"] == sigmas[0]
            assert len(sigmas) == 3
            assert all(s > 0 for s in sigmas)
            assert all(a > b for a, b in zip(sigmas, sigmas[1:]))

    def test_the_rungs_run_from_preserve_to_reinterpret(self):
        firsts = [rung["sigmas"][0] for rung in self._ladder()["candidates"]]

        assert all(a < b for a, b in zip(firsts, firsts[1:]))

    def test_strength_defaults_to_the_middle_rung(self):
        count = len(self._ladder()["candidates"])
        default = self._definition()["variables"]["strength"]

        assert isinstance(default, int) and not isinstance(default, bool)
        assert 0 <= default < count
        assert default == count // 2

    def test_the_refine_step_reads_the_fitted_clip_and_the_chosen_rung(self):
        refine = _step(self._definition(), "refine")
        arguments = refine["pipeline"]["arguments"]

        assert (
            refine["pipeline"]["configuration"]["component_type"]
            == "dw.community_pipelines.pipeline_ltx2_refine.LTX2RefinePipeline"
        )
        assert arguments["video"] == "previous_result:fitted.video"
        assert arguments["noise_scale"] == "previous_result:ladder.noise_scale"
        assert arguments["sigmas"] == "previous_result:ladder.sigmas"
        assert refine["result"]["subfolder"] == "intermediate"

    def test_the_source_soundtrack_is_read_before_the_pipeline_loads(self):
        steps = self._definition()["steps"]
        names = [step["name"] for step in steps]

        assert _step(self._definition(), "source_audio")["task"]["command"] == (
            "normalize_audio"
        )
        assert names.index("source_audio") < names.index("refine")

    def test_the_last_step_pairs_the_source_audio_into_final(self):
        last = self._definition()["steps"][-1]

        assert last["task"]["command"] == "pair_audio"
        assert last["result"]["subfolder"] == "final"


class TestLtxRefineClip:
    """two-stage's refine pass fed a clip dw did not make (#543): the latent
    upsampler encodes the source itself (its `video` argument, fitted to the
    working size first, #602), so the refine starts from the source's own
    latents, and the soundtrack is the source's, read first so a silent source
    fails before any pipeline loads."""

    def _definition(self):
        path = os.path.join(
            REPO_ROOT, "workflows", "templates", "ltx2", "refine-clip.json"
        )
        return json.load(open(path, encoding="utf-8"))

    def test_the_renoise_scale_is_the_first_stage_two_sigma(self):
        from diffusers.pipelines.ltx2.utils import STAGE_2_DISTILLED_SIGMA_VALUES

        refine = _step(self._definition(), "refine")

        assert (
            refine["pipeline"]["arguments"]["noise_scale"]
            == STAGE_2_DISTILLED_SIGMA_VALUES[0]
        )
        assert (
            refine["pipeline"]["arguments"]["sigmas"]
            == "constant:diffusers.pipelines.ltx2.utils.STAGE_2_DISTILLED_SIGMA_VALUES"
        )

    def test_the_upsampler_encodes_the_fitted_source_and_refine_reads_its_latents(
        self,
    ):
        definition = self._definition()
        upscale = _step(definition, "upscale")["pipeline"]
        refine = _step(definition, "refine")["pipeline"]

        fit = _step(definition, "fit")["task"]

        # The upsampler encodes every frame it is handed (num_frames is
        # overwritten by len(video)), so the source is fitted to the working
        # size and length first (#549, #602)
        assert fit["command"] == "fit_to_model"
        assert fit["arguments"] == {
            "video": "variable:source_video",
            "width": "variable:width",
            "height": "variable:height",
            "num_frames": "variable:num_frames",
            "mode": "variable:fit",
        }
        assert definition["variables"]["fit"] == "letterbox"
        assert upscale["arguments"]["video"] == "previous_result:fit.video"
        assert upscale["arguments"]["output_type"] == "{latent}"
        assert refine["arguments"]["latents"] == "previous_result:upscale.frames"
        # No audio latents: the source's track is paired back instead
        assert "audio_latents" not in refine["arguments"]
        assert upscale["configuration"]["shared_components"] == ["vae"]
        assert refine["configuration"]["reused_components"] == ["vae"]

    def test_the_fit_keeps_the_sources_opening_frames_in_order(self):
        # The short arm of #549's bounce: a 130-frame source asked for 97
        # must reach the upsampler as its first 97 frames, not all 130
        import numpy

        from dw.tasks.fit import fit_to_model

        source = numpy.arange(130, dtype=numpy.uint8)[:, None, None, None]
        source = numpy.broadcast_to(source, (130, 4, 4, 3)).copy()

        fitted = fit_to_model(source, 4, 4, 97, mode="stretch")["video"]

        assert fitted.shape == (97, 4, 4, 3)
        assert numpy.array_equal(
            (fitted[:, 0, 0, 0] * 255).round().astype(numpy.uint8),
            numpy.arange(97, dtype=numpy.uint8),
        )

    def test_the_source_track_is_read_first_and_paired_at_minus_three(self):
        definition = self._definition()
        first = definition["steps"][0]
        final = _step(definition, "with_source_audio")

        assert first["task"]["command"] == "normalize_audio"
        assert first["task"]["arguments"]["audio"] == "variable:source_video"
        assert first["task"]["arguments"]["peak_dbfs"] == -3.0
        assert final["task"]["command"] == "pair_audio"
        assert final["task"]["arguments"]["video"] == "previous_result:restore"
        assert final["task"]["arguments"]["audio"] == (
            f"previous_result:{first['name']}"
        )
        assert final["task"]["arguments"]["fit"] == "video"


LINK_PATTERN = re.compile(r"\]\(([^)]+)\)")
READMES = sorted(
    os.path.relpath(path, REPO_ROOT)
    for path in glob.glob(
        os.path.join(REPO_ROOT, "workflows", "templates", "**", "README.md"),
        recursive=True,
    )
)


@pytest.mark.parametrize("path", READMES)
def test_every_readme_link_resolves(path):
    """A README is a reading-order map over the templates beside it. The
    templates were renamed once and every link in the map broke; this keeps the
    map pointing at files that exist."""
    text = open(os.path.join(REPO_ROOT, path), encoding="utf-8").read()
    base = os.path.dirname(os.path.join(REPO_ROOT, path))

    for target in LINK_PATTERN.findall(text):
        if target.startswith(("http://", "https://", "#")):
            continue
        target = target.split("#", 1)[0]
        assert os.path.exists(os.path.join(base, target)), (
            f"{path} links to {target}, which does not exist"
        )


COSTED = {
    "workflows/templates/minimax/music-video.json": 35,
    "workflows/templates/minimax/dialogue-short.json": 21.2,
    "workflows/templates/assemble-and-score.json": 0.2,
    "workflows/templates/dissolve-between-shots.json": 0.2,
}


@pytest.mark.parametrize("path,minutes", sorted(COSTED.items()))
def test_the_cut_templates_quote_a_measured_cost(path, minutes):
    """Measured on an RTX 3090 (the cut templates 2026-09-10); without a
    figure an agent cannot quote a price before spending 40 minutes of GPU.

    composable-references (27.4 min) and reference-to-video (8.0) were
    measured at 20 steps against no adapter, and #149 put the Ref2VA turbo
    LoRA on those templates at 9 - so their figures went with the schedule
    they described rather than being scaled, `cost` being measured and never
    derived. The three here kept their step count and their canvas; only
    which adapter loads changed, at the same rank and file size.

    dialogue-short's 42 was measured at 1344x768, not its 960x544 defaults;
    a cost entry is measured at the variable defaults, so #866 re-priced it
    to 42 x 960*544 / (1344*768) = 21.2."""
    definition = json.load(open(os.path.join(REPO_ROOT, path), encoding="utf-8"))
    entry = definition["cost"][0]
    assert entry["name"] == "RTX 3090"
    assert entry["minutes"] == minutes


def _ltx2_chain_after_substitution(**overrides):
    """The ltx2 chained template's chain block, as the engine sees it after variables resolve."""
    import json
    from pathlib import Path

    from dw.variables import replace_variables

    path = (
        Path(__file__).parent.parent / "workflows/templates/ltx2/chained-segments.json"
    )
    workflow = json.loads(path.read_text())
    variables = {**workflow["variables"], **overrides}
    step = replace_variables(workflow["steps"][0], variables)
    return step["pipeline"]["chain"]


def test_ltx2_chained_segments_prompts_variable_reaches_the_chain():
    from dw.pipeline_processors.chain import ChainConfig

    lines = ["She says hello.", "She nods and leaves."]
    chain = _ltx2_chain_after_substitution(prompts=lines, segments=2)
    config = ChainConfig(chain, {"prompt": "x"})
    assert config.prompts == lines


def test_ltx2_chained_segments_prompts_absent_falls_back_to_prompt():
    from dw.pipeline_processors.chain import ChainConfig

    chain = _ltx2_chain_after_substitution(segments=2)
    config = ChainConfig(chain, {"prompt": "x"})
    assert not config.prompts


def test_ltx2_chained_segments_holds_the_look_by_default():
    # bench/records/ltx.md: look_hold won S5's seams on both seeds and left an
    # LTX orbit's motion alone, at no measurable cost
    from dw.pipeline_processors.chain import ChainConfig

    chain = _ltx2_chain_after_substitution(segments=2)
    assert chain["look_hold"] is True
    assert ChainConfig(chain, {"prompt": "x"}).look_hold


def test_ltx2_chained_segments_look_hold_false_is_the_plain_chain():
    from dw.pipeline_processors.chain import ChainConfig

    chain = _ltx2_chain_after_substitution(segments=2, look_hold=False)
    assert not ChainConfig(chain, {"prompt": "x"}).look_hold


def test_cost_drivers_show_the_default_preset_bundle_value(tmp_path):
    # a driver the default bundle sets is shown at the bundle's value (#1232)
    from dw.library import library_path

    (tmp_path / "w.json").write_text(
        json.dumps(
            {
                "variables": {"tier": "best", "steps": 10},
                "presets": {"tier": {"best": {"steps": 40}}},
                "cost_drivers": ["steps"],
                "steps": [],
            }
        )
    )
    found, _ = library_path("workflows", None, primary=str(tmp_path)).entries()
    assert workflow_details(found)["w"]["cost_drivers"] == {"steps": 40}


def test_the_qr_code_template_pairs_one_family():
    """#1757: its SD 2.1 base left the Hub. The base and the ControlNet are
    chosen together - an SD 1.5 base cannot take an SD 2.1 ControlNet."""
    definition = load(os.path.join("workflows", "templates", "qr-code.json"))
    pipeline = definition["steps"][-1]["pipeline"]
    assert pipeline["from_pretrained_arguments"]["model_name"] == (
        "stable-diffusion-v1-5/stable-diffusion-v1-5"
    )
    assert pipeline["controlnet"]["from_pretrained_arguments"]["model_name"] == (
        "DionTimmer/controlnet_qrcode-control_v1p_sd15"
    )


@pytest.mark.parametrize("path", TEMPLATES + MODEL_CONFIGS)
def test_a_cost_that_includes_steps_names_composing_steps(path):
    """#1773: a renamed step would be priced twice again with no other sign."""
    definition = load(path)
    composing = {s["name"] for s in definition.get("steps", []) if "workflow" in s}
    for entry in definition.get("cost") or []:
        for child, steps in (entry.get("includes") or {}).items():
            assert set(steps) <= composing, f"{path}: {steps} not composing steps"
            child_file = os.path.join(REPO_ROOT, "workflows", f"{child}.json")
            assert os.path.isfile(child_file), (path, child)


# #2077: MMAudio's output runs hot, and the advice used to be "match_levels
# before mixing" - but match_levels is a join's option (concat_videos,
# assemble-and-score), with nothing to match a lone track against. The
# level for a standalone track is loop_audio's rms_dbfs (or the room-bed
# template). The release notes and dated audits keep the old words as record.
_HOT_ADVICE_SKIP = {
    os.path.join("docs", "RELEASING.md"),
}


def _hot_advice_sources():
    roots = [
        "workflows",
        os.path.join("dw", "workflows"),
        os.path.join("plugins", "dw"),
    ]
    for root in roots:
        for dirpath, _dirs, files in os.walk(os.path.join(REPO_ROOT, root)):
            for name in files:
                if name.endswith((".json", ".md")):
                    yield os.path.join(dirpath, name)
    for name in os.listdir(os.path.join(REPO_ROOT, "docs")):
        if name.endswith(".md") and os.path.join("docs", name) not in _HOT_ADVICE_SKIP:
            yield os.path.join(REPO_ROOT, "docs", name)
    for name in os.listdir(os.path.join(REPO_ROOT, "dw", "tasks")):
        if name.endswith(".py"):
            yield os.path.join(REPO_ROOT, "dw", "tasks", name)


def test_no_text_advises_match_levels_on_a_hot_effect():
    """#2077: wherever a doc or description warns that a generated effect runs
    hot, the remedy it names in that sentence is not match_levels."""
    offenders = []
    for path in _hot_advice_sources():
        # Python sources split a sentence across string literals: join them
        text = open(path, encoding="utf-8").read()
        text = re.sub(r'"\s*\n\s*"', "", text)
        text = re.sub(r"\s+", " ", text)
        for match in re.finditer(r"dB hot[^.]*\.", text):
            if "match_levels" in match.group(0):
                offenders.append(
                    f"{os.path.relpath(path, REPO_ROOT)}: {match.group(0)}"
                )
    assert not offenders, "\n".join(offenders)


def test_the_sound_effect_templates_name_the_level_that_works():
    """#2077: the hot-output warning points at rms_dbfs and room-bed."""
    for name in ("text-to-sound-effect.json", "video-to-sound-effects.json"):
        path = os.path.join(REPO_ROOT, "workflows", "templates", name)
        description = json.load(open(path, encoding="utf-8"))["description"]
        assert "rms_dbfs" in description and "room-bed" in description, name


def test_a_timbre_reference_without_a_quoted_line_warns_of_replay():
    """A spoken recording given as a timbre reference gets spoken back when the
    prompt quotes no line (#2350), so such a template's description says so."""
    checked = []
    for path in sorted(
        glob.glob("workflows/templates/minimax/*.json", root_dir=REPO_ROOT)
    ):
        with open(os.path.join(REPO_ROOT, path), encoding="utf-8") as handle:
            definition = json.load(handle)
        prompt = definition.get("variables", {}).get("prompt")
        if not isinstance(prompt, str) or "voice timbre reference" not in prompt:
            continue
        if "<d>" in prompt:
            continue
        checked.append(os.path.basename(path))
        assert "the recording's own words" in definition["description"], path
    assert "chain-video-continuity.json" in checked
