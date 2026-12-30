"""A cost entry's declared `per_step` price (#1908, stage #1931): a run is
priced from steps, frames, references and canvas, through the real
`build_plan` and the real validation entry point."""

import copy
import json
import math
from pathlib import Path

import jsonschema
import pytest

from dw.step_passes import per_step_errors, step_seconds
from dw.plan import build_plan
from dw.plan_pricing import per_step_price
from dw.validation import workflow_errors
from dw.workflow import workflow_from_definition

from .test_plan import (
    observed,
    output_root,  # noqa: F401 - fixture
    plan,  # noqa: F401 - fixture
    prompt_library,  # noqa: F401 - fixture
)

ROOT = Path(__file__).resolve().parent.parent
REFERENCE = "workflows/templates/minimax/reference-to-video.json"
DIALOGUE = "workflows/templates/minimax/dialogue-short.json"
TEXT_TO_IMAGE = "workflows/templates/text-to-image.json"


def load(path):
    return json.loads((ROOT / path).read_text())


def with_references(spec, count):
    """The template's pipeline step carrying `count` references."""
    for step in spec["steps"]:
        arguments = step.get("pipeline", {}).get("arguments", {})
        if "references" in arguments:
            arguments["references"] = [
                {"reference_type": "x", "from_file": "variable:subject"}
                for _ in range(count)
            ]
    return spec


def quote(plan, spec, **arguments):  # noqa: F811
    return plan(spec, arguments=arguments or None)["estimate"]


def minutes(plan, spec, **arguments):  # noqa: F811
    return quote(plan, spec, **arguments)["minutes"]


HISTORY = lambda arguments: observed(minutes=3.0, runs=5)  # noqa: E731


class TestMonotone:
    def test_frames(self, plan):  # noqa: F811
        spec = load(REFERENCE)
        figures = [minutes(plan, spec, num_frames=f) for f in (124, 141, 175, 209)]
        assert figures == sorted(set(figures))

    def test_references(self, plan):  # noqa: F811
        figures = [
            minutes(plan, with_references(load(REFERENCE), n)) for n in (1, 2, 3)
        ]
        assert figures == sorted(set(figures))

    def test_steps_amortise_the_setup(self, plan):  # noqa: F811
        spec = load(REFERENCE)
        ten = minutes(plan, spec, num_inference_steps=10)
        thirty = minutes(plan, spec, num_inference_steps=30)
        sixty = minutes(plan, spec, num_inference_steps=60)
        assert ten < thirty < sixty < 2 * thirty

    def test_canvas(self, plan):  # noqa: F811
        spec = load(REFERENCE)
        small = minutes(plan, spec, width=960, height=544)
        large = minutes(plan, spec, width=1344, height=768)
        assert small < large


class TestBasis:
    @staticmethod
    def history_quote(plan, spec):  # noqa: F811
        return plan(spec, observed=HISTORY)["estimate"]

    def test_history_wins_without_per_step(self, plan):  # noqa: F811
        spec = load(REFERENCE)
        del spec["cost"][0]["per_step"]
        assert self.history_quote(plan, spec)["basis"] == "observed"

    def test_per_step_is_derived_and_says_what_it_scaled(self, plan):  # noqa: F811
        answer = quote(plan, load(REFERENCE))
        assert answer["basis"] == "derived"
        for word in ("frames", "references", "canvas"):
            assert word in answer["scaled"]

    def test_history_does_not_replace_it(self, plan):  # noqa: F811
        answer = self.history_quote(plan, load(REFERENCE))
        assert answer["basis"] == "derived"
        assert answer["minutes"] == pytest.approx(minutes(plan, load(REFERENCE)))
        for word in ("frames", "references", "canvas"):
            assert word in answer["scaled"]


class TestHistoryBesideThePrice:
    """#2340: the price stays the quote, and what this box measured at the
    run's own drivers is reported next to it."""

    BUILDS = {"sdnq": observed(minutes=3.0, runs=77), "comfy_int8": None}

    def planned(self, plan, history, spec=None, **arguments):  # noqa: F811
        def lookup(args):
            return history.get(args.get("transformer_build", "sdnq"))

        spec = spec or load(REFERENCE)
        return plan(spec, arguments=arguments, observed=lookup)["estimate"]

    def test_each_build_reports_its_own(self, plan):  # noqa: F811
        history = {**self.BUILDS, "comfy_int8": observed(minutes=3.4, runs=1)}
        comfy = self.planned(plan, history, transformer_build="comfy_int8")
        sdnq = self.planned(plan, history)
        assert (comfy["observed_minutes"], comfy["observed_runs"]) == (3.4, 1)
        assert (sdnq["observed_minutes"], sdnq["observed_runs"]) == (3.0, 77)

    def test_the_quote_is_unmoved(self, plan):  # noqa: F811
        answer = self.planned(plan, self.BUILDS)
        bare = quote(plan, load(REFERENCE))
        assert {
            key: value
            for key, value in answer.items()
            if key not in ("observed_minutes", "observed_runs")
        } == bare

    @pytest.mark.parametrize(
        "own", [None, observed(minutes=2.0, runs=4, warm=True), observed(device="mps")]
    )
    def test_no_cold_run_of_its_own_reports_nothing(self, plan, own):  # noqa: F811
        # The default build's 77 runs are never offered in its place
        history = {**self.BUILDS, "comfy_int8": own}
        answer = self.planned(
            plan, history, transformer_build="comfy_int8", num_inference_steps=20
        )
        assert "observed_minutes" not in answer
        assert "observed_runs" not in answer

    def test_inherited_history_is_not_its_own(self, plan):  # noqa: F811
        inherited = {**observed(), "inherited_from": "templates/x"}
        assert "observed_runs" not in self.planned(plan, {"sdnq": inherited})


class TestShotList:
    """The per_step part of a shot list is the sum of its entries priced
    alone, because setup is charged per entry. The z-image `draw_character`
    children are added on top of every quote, so the comparison goes through
    `per_step_price` directly, which prices the pipeline calls alone."""

    @staticmethod
    def priced(shots):
        spec = load(DIALOGUE)
        return per_step_price(spec, {"variables": {"shots": shots}}, "cuda")

    @staticmethod
    def shot(frames, references):
        return {
            "name": f"s{frames}",
            "prompt": "a",
            "num_frames": frames,
            "references": [{"reference_type": "x", "from_file": "f"}] * references,
        }

    def test_two_entries_are_the_sum_of_one_entry_lists(self):
        a, b = self.shot(175, 3), self.shot(124, 1)
        both = self.priced([a, b])
        assert both["minutes"] == pytest.approx(
            self.priced([a])["minutes"] + self.priced([b])["minutes"]
        )
        assert both["basis"] == "derived"
        assert "over 2 shots" in both["scaled"]

    def test_a_for_each_list_not_in_cost_drivers_is_priced_per_entry(self):
        # #1931 bounce 2: a workflow iterating `shots` with for_each but not
        # naming it in cost_drivers priced every entry at frames 0
        a, b = self.shot(175, 2), self.shot(124, 1)
        declared = self.priced([a, b])
        spec = load(DIALOGUE)
        spec["cost_drivers"] = [d for d in spec["cost_drivers"] if d != "shots"]
        bare = per_step_price(spec, {"variables": {"shots": [a, b]}}, "cuda")
        assert bare["minutes"] == pytest.approx(declared["minutes"])
        assert "frames 175+124" in bare["scaled"]
        assert "references 2+1" in bare["scaled"]
        del spec["cost_drivers"]
        assert per_step_price(spec, {"variables": {"shots": [a, b]}}, "cuda")[
            "minutes"
        ] == pytest.approx(declared["minutes"])

    def test_the_plan_adds_the_children_on_top(self, plan):  # noqa: F811
        a, b = self.shot(175, 3), self.shot(124, 1)
        spec = load(DIALOGUE)
        planned = [minutes(plan, spec, shots=shots) for shots in ([a], [b], [a, b])]
        own = self.priced([a, b])["minutes"]
        assert planned[2] > own
        # each plan carries the same children, so the extra is one constant
        # (the quote is rounded to a tenth of a minute)
        extra = planned[2] - own
        assert planned[0] == pytest.approx(
            self.priced([a])["minutes"] + extra, abs=0.15
        )
        assert planned[1] == pytest.approx(
            self.priced([b])["minutes"] + extra, abs=0.15
        )


H3 = "diffusers.modular_pipelines.minimax_h3."
IMAGE = {"reference_type": H3 + "MiniMaxH3ImageReference", "from_file": "a.png"}
VOICE = {"reference_type": H3 + "MiniMaxH3AudioReference", "from_file": "a.wav"}


class TestImageReferencesOnly:
    """#1959: `per_step` counts the image references the pipeline receives -
    not a voice, not an entry whose source is null - and still counts one
    whose type does not resolve, so it is priced high, never low."""

    @staticmethod
    def priced(references, **variables):
        spec = load(DIALOGUE)
        spec["variables"].update(variables)
        shot = {"name": "s", "prompt": "a", "num_frames": 175}
        shot["references"] = references
        return per_step_price(spec, {"variables": {"shots": [shot]}}, "cuda")

    def test_a_voice_is_not_counted(self):
        two = self.priced([IMAGE, IMAGE])
        voiced = self.priced([IMAGE, IMAGE, VOICE])
        assert voiced["minutes"] == pytest.approx(two["minutes"])
        assert "references 2," in voiced["scaled"]

    def test_a_null_source_is_not_counted(self):
        two = self.priced([IMAGE, IMAGE])
        for empty in (
            {**VOICE, "from_file": None},
            {"reference_type": VOICE["reference_type"]},
        ):
            assert self.priced([IMAGE, IMAGE, empty])["minutes"] == pytest.approx(
                two["minutes"]
            )
        unset_image = {"reference_type": IMAGE["reference_type"], "from_file": None}
        assert self.priced([IMAGE, IMAGE, unset_image])["minutes"] == pytest.approx(
            two["minutes"]
        )

    def test_variables_are_followed(self):
        # the template's own spelling: the type and the source through variables
        voice = {
            "reference_type": "variable:voice_reference_type",
            "from_file": "variable:character_a_voice",
        }
        image = {
            "reference_type": "variable:subject_reference_type",
            "from_file": "f.png",
        }
        two = self.priced([image, image])
        assert self.priced([image, image, voice])["minutes"] == pytest.approx(
            two["minutes"]
        )
        named = self.priced([image, image, voice], character_a_voice="asset:a.wav")
        assert named["minutes"] == pytest.approx(two["minutes"])
        assert "references 2," in named["scaled"]

    def test_an_unresolvable_type_still_counts(self):
        two = self.priced([IMAGE, IMAGE])
        three = self.priced([IMAGE, IMAGE, IMAGE])
        for kind in ("x", "nowhere.Missing", "variable:undeclared"):
            odd = {"reference_type": kind, "from_file": "f"}
            assert self.priced([IMAGE, IMAGE, odd])["minutes"] == pytest.approx(
                three["minutes"]
            )
        assert three["minutes"] - two["minutes"] == pytest.approx(
            9 * 40.0 * (960 * 544) / (1344 * 768) / 60
        )

    def test_reference_to_video_counts_its_image_not_its_voice(self, plan):  # noqa: F811
        answer = quote(plan, load(REFERENCE))
        assert "references 1," in answer["scaled"]

    def test_the_default_shot_list_leaves_the_voices_out(self, plan):  # noqa: F811
        # dialogue-short's five shots carry 7 image and 7 voice entries
        answer = quote(plan, load(DIALOGUE), character_a_voice="asset:a.wav")
        assert "references 2+1+1+1+2," in answer["scaled"]


BLOCK = {
    "setup_s": 150,
    "seconds_at": -67.2,
    "per_frame_s": 0.42,
    "per_reference_s": 40.0,
    "measured_at": {"width": 1344, "height": 768},
}


def definition(**changes):
    block = {**copy.deepcopy(BLOCK), **changes}
    block = {k: v for k, v in block.items() if v is not None}
    spec = load(REFERENCE)
    spec["cost"][0]["per_step"] = block
    return spec


MALFORMED = [
    ("per_frame_s", {"per_frame_s": -0.1}, "per_frame_s"),
    ("per_reference_s", {"per_reference_s": "40"}, "per_reference_s"),
    ("seconds_at", {"seconds_at": "-67"}, "seconds_at"),
    (
        "measured_at.width",
        {"measured_at": {"width": 0, "height": 768}},
        "measured_at.width",
    ),
    ("measured_at", {"measured_at": None}, "measured_at"),
    ("per_audio_s", {"per_audio_s": 1}, "per_audio_s"),
    ("per_refrence_s", {"per_refrence_s": 40}, "per_refrence_s"),
]


def test_the_schema_refuses_an_unknown_key():
    schema = json.loads((ROOT / "dw" / "workflow_schema.json").read_text())
    for changes in (
        {"per_audio_s": 1},
        {"measured_at": {"width": 1, "height": 1, "depth": 1}},
    ):
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(definition(**changes), schema)
    jsonschema.validate(definition(fit="#1908 TSV"), schema)


class TestMalformed:
    @pytest.mark.parametrize("key,changes,named", MALFORMED)
    def test_per_step_errors_name_the_key(self, key, changes, named):
        errors = per_step_errors(definition(**changes))
        assert [e["path"] for e in errors] == [f"cost[0].per_step.{key}"]
        assert named in errors[0]["message"]

    @pytest.mark.parametrize("key,changes,named", MALFORMED)
    def test_validation_refuses(self, key, changes, named, tmp_path):
        candidate = workflow_from_definition(
            definition(**changes), str(tmp_path), str(tmp_path), str(tmp_path)
        )
        found = [
            e
            for e in workflow_errors(candidate)
            if str(e.get("path", "")).startswith("cost[0].per_step")
        ]
        assert found, key
        assert any(named in e["message"] or named in e["path"] for e in found)

    def test_a_negative_seconds_at_is_accepted(self, tmp_path):
        spec = definition(seconds_at=-500)
        assert per_step_errors(spec) == []
        candidate = workflow_from_definition(
            spec, str(tmp_path), str(tmp_path), str(tmp_path)
        )
        assert not [
            e for e in workflow_errors(candidate) if "per_step" in str(e.get("path"))
        ]

    def test_the_check_is_registered(self):
        from dw.validation import ERROR_CHECKS

        assert "per_step" in [check.name for check in ERROR_CHECKS]

    def test_the_shipped_templates_are_clean(self):
        for path in (REFERENCE, DIALOGUE):
            assert per_step_errors(load(path)) == []


def estimate_before(minutes, basis, runs=None):
    """An estimate as the tree before #1931 (72bf288a) quoted it."""
    return {
        "basis": basis,
        "cached_minutes": minutes,
        "device": "cuda",
        "measured_on": "RTX 3090",
        "minutes": minutes,
        "partial": False,
        "runs": runs,
        "unpriced": [],
    }


class TestUnchangedWithoutPerStep:
    """Without `per_step`, a quote is the one the tree before #1931 gave:
    these figures were read off 72bf288a with the same fixture."""

    def test_text_to_image_is_identical(self, plan):  # noqa: F811
        spec = load(TEXT_TO_IMAGE)
        assert "per_step" not in json.dumps(spec)
        assert plan(spec)["estimate"] == estimate_before(0.2, "catalog")
        assert plan(spec, observed=HISTORY)["estimate"] == estimate_before(
            3.0, "observed", runs=5
        )

    def test_without_the_key_the_paths_are_untouched(self, plan):  # noqa: F811
        spec = load(REFERENCE)
        del spec["cost"][0]["per_step"]
        assert plan(spec)["estimate"] == estimate_before(7.9, "catalog")
        assert plan(spec, observed=HISTORY)["estimate"] == estimate_before(
            3.0, "observed", runs=5
        )

    def test_the_key_changes_a_declaring_template(self, plan):  # noqa: F811
        declared = plan(load(REFERENCE), observed=HISTORY)["estimate"]
        assert declared["basis"] == "derived"
        assert declared["minutes"] != 3.0


# #1908 TSV, lem RTX 3090, int8, sparse attention, 1344x768
# steps frames image_refs audio_refs actual_min load_s first_pass_s pass_s decode_s
TSV = """
12 209 2 0 25.2 110.0 474.0 79.8 61.6
12 192 2 0 27.7 39.3 486.9 102.0 57.7
12 175 3 0 34.6 41.9 542.8 137.2 53.1
30 209 2 0 43.8 49.6 80.8 81.5 61.0
30 192 2 0 50.3 41.7 104.1 99.7 59.6
30 175 3 0 71.3 39.9 137.8 141.7 59.6
30 192 1 0 35.5 39.3 390.6 56.8 65.3
30 209 2 0 48.4 39.3 97.2 94.3 67.1
30 141 2 0 34.8 39.3 360.9 56.7 44.5
30 158 3 0 54.9 39.2 485.0 93.6 46.8
30 175 3 0 71.5 40.2 139.0 142.0 56.7
30 209 2 0 61.8 39.8 523.4 107.3 65.8
30 124 1 0 24.7 39.2 285.5 38.3 38.9
30 175 3 0 71.2 39.6 145.6 140.7 51.6
30 209 1 0 37.9 39.8 418.7 60.7 66.4
30 141 2 0 35.2 42.4 69.3 68.0 46.0
30 192 1 0 29.9 39.7 59.4 56.7 60.2
30 175 2 1 48.6 42.1 428.3 83.4 59.1
30 175 2 0 47.3 41.1 453.5 79.4 56.5
"""


def less_first_step(actual, first_pass_s, pass_s):
    """The measured minutes less the first-step autotune #1910 pinned away:
    `first_pass_s - pass_s` where it was over a minute, else nothing."""
    extra = first_pass_s - pass_s
    return actual - (extra / 60 if extra > 60 else 0.0)


def test_the_tsv_setups_are_priced(capsys):
    """#1959: the quote counts image references only (a voice is not one),
    and the feature's bar (#1908 plan v3, Q3) holds against each time less
    the first-step autotune: every setup within +-30%, at least 14 of 19
    within +-20%, and the 19 together within +-5%."""
    block = load(REFERENCE)["cost"][0]["per_step"]
    rows = [[float(x) for x in line.split()] for line in TSV.strip().splitlines()]
    assert len(rows) == 19
    lines = [
        f"{'steps':>5} {'frames':>6} {'img':>3} {'aud':>3} "
        f"{'quote':>7} {'actual':>7} {'less1st':>7} {'ratio':>6}"
    ]
    quotes, targets, errors = [], [], []
    for steps, frames, images, audios, actual, _, first, each_pass, _ in rows:
        quoted = (
            block["setup_s"] + steps * step_seconds(block, frames, images, 1.0)
        ) / 60
        target = less_first_step(actual, first, each_pass)
        assert math.isfinite(quoted) and quoted > 0
        quotes.append(quoted)
        targets.append(target)
        errors.append(quoted / target - 1)
        lines.append(
            f"{int(steps):>5} {int(frames):>6} {int(images):>3} {int(audios):>3} "
            f"{quoted:>7.1f} {actual:>7.1f} {target:>7.1f} {quoted / target:>6.2f}"
        )
    with capsys.disabled():
        print("\n" + "\n".join(lines))
    # shot-14, the one row with a voice, priced as its two images alone
    voiced = rows.index(next(r for r in rows if r[3] == 1))
    assert abs(quotes[voiced] / rows[voiced][4] - 1) <= 0.20
    assert abs(errors[voiced]) <= 0.20
    assert all(abs(e) <= 0.30 for e in errors), errors
    assert sum(abs(e) <= 0.20 for e in errors) >= 14
    assert abs(sum(quotes) / sum(targets) - 1) <= 0.05


class TestSchema:
    @pytest.mark.parametrize("path", [REFERENCE, DIALOGUE])
    def test_the_cost_entries_validate(self, path):
        schema = json.loads((ROOT / "dw/workflow_schema.json").read_text())
        item = schema["properties"]["cost"]["items"]
        for entry in load(path)["cost"]:
            jsonschema.validate(entry, item)


def test_only_the_two_fitted_templates_declare_it():
    """The plan's scope (#1931): the fit is H3's, declared on the two
    templates it was measured for and no other catalog workflow."""
    carrying = sorted(
        str(path.relative_to(ROOT))
        for folder in ("workflows", "dw/workflows")
        for path in (ROOT / folder).rglob("*.json")
        if '"per_step"' in path.read_text()
    )
    assert carrying == sorted([DIALOGUE, REFERENCE])


def test_zero_reference_step_priced_as_one_reference_2004():
    from dw.step_passes import step_outside_fit

    block = {
        "seconds_at": -67.2,
        "per_frame_s": 0.42,
        "per_reference_s": 40,
    }
    assert step_outside_fit(block, 124, 0, 1.0)
    assert not step_outside_fit(block, 124, 1, 1.0)
    assert step_seconds(block, 124, 0, 1.0) == step_seconds(block, 124, 1, 1.0)


class TestUnpricedDrivers:
    """#2144: a driver the formula does not read is flagged when it moves."""

    @pytest.mark.parametrize(
        "name, value",
        [
            ("weights_dtype", "{int8}"),
            ("attention_backend", "native"),
            ("cache", {"type": "first_block", "threshold": 0.05}),
            ("lora_model_name", None),
        ],
    )
    def test_a_moved_driver_is_named(self, plan, name, value):  # noqa: F811
        answer = quote(plan, load(REFERENCE), num_inference_steps=30, **{name: value})
        assert answer["differs"] == [name]
        assert answer["low_confidence"] is True

    @pytest.mark.parametrize("path", [REFERENCE, DIALOGUE])
    def test_defaults_are_not_flagged(self, plan, path):  # noqa: F811
        answer = quote(plan, load(path))
        assert "differs" not in answer and "low_confidence" not in answer

    def test_priced_drivers_are_not_flagged(self, plan):  # noqa: F811
        answer = quote(
            plan,
            load(REFERENCE),
            num_frames=141,
            num_inference_steps=30,
            width=1344,
            height=768,
        )
        assert "differs" not in answer and "low_confidence" not in answer


@pytest.mark.parametrize("arguments", [{}, {"seed": 42}, {"tier": "standard"}])
def test_dialogue_short_at_its_defaults_carries_no_flag_2185(arguments):
    """The portraits pass Z-Image one image against its default of four: the
    model's cost row declares that count, so it is scaled, not flagged."""
    directory = ROOT / "workflows/templates/minimax"
    workflow = workflow_from_definition(
        load(DIALOGUE), "/tmp/outputs", str(directory), str(ROOT / "workflows")
    )
    estimate = build_plan(workflow, arguments, device="cuda", lookup_sizes=False)[
        "estimate"
    ]
    assert "differs" not in estimate
    assert "low_confidence" not in estimate
    assert "models/z-image" in estimate["scaled"]
    assert "num_images_per_prompt 1 vs 4" in estimate["scaled"]
