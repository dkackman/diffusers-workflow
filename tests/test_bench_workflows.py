"""The long-form bench's six scenes: every workflow validates, and every arm
and scene names files that exist (bench/driver.py loads them)."""

import json
import sys
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parent.parent / "bench"
sys.path.insert(0, str(BENCH))
import driver  # noqa: E402

WORKFLOWS = sorted((BENCH / "workflows").glob("s*.json"))
IDS = [
    "s1-static",
    "s2-arc",
    "s3-dialogue-walk",
    "s4-montage",
    "s5-ltx-action",
    "s6-narration",
]


def _errors(path):
    from dw.workflow import Workflow

    definition = json.loads(path.read_text(encoding="utf-8"))
    return Workflow(definition, None, str(path)).validation_errors({})


def test_the_six_scene_workflows_exist():
    # a scene's variants (s5-ltx-extend, ...) may sit beside it; each is
    # still validated below, but the six scenes themselves must all be here
    stems = {p.stem for p in WORKFLOWS}
    assert [i for i in IDS if i not in stems] == []


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.stem)
def test_every_bench_workflow_validates(path):
    assert _errors(path) == []


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.stem)
def test_chain_workflows_expose_the_arm_knobs(path):
    variables = json.loads(path.read_text(encoding="utf-8"))["variables"]
    assert "seed" in variables
    if path.stem in ("s1-static", "s2-arc", "s3-dialogue-walk"):
        for knob in (
            "continuity",
            "guide_frames",
            "segments",
            "anchor",
            "guide_noise",
            "width",
            "height",
            "num_inference_steps",
            "weights_dtype",
            "lora_model_name",
            "attention_backend",
        ):
            assert knob in variables, knob


def test_every_arm_names_a_scene_and_a_workflow_that_exist():
    arms = driver.load_arms(BENCH / "arms" / "baseline.json")
    scenes = driver.load_scenes(BENCH / "scenes.json")
    assert sorted(scenes) == IDS
    assert sorted(a.scene for a in arms) == IDS
    for arm in arms:
        assert arm.scene in scenes
        assert (BENCH / "workflows" / arm.workflow).is_file()
        assert arm.seed == 1166


def test_scenes_are_well_formed():
    for scene in driver.load_scenes(BENCH / "scenes.json").values():
        x, y, width, height = scene.crop  # the media routes' [x, y, w, h]
        assert x >= 0 and y >= 0 and width >= 128 and height >= 128
        assert len(scene.moments) == 3
        assert all(m.startswith("frame:") for m in scene.moments)
        frames = [int(m.split(":")[1]) for m in scene.moments]
        assert frames == sorted(frames)


def test_s2_reproduces_the_1175_arc_crop():
    scenes = driver.load_scenes(BENCH / "scenes.json")
    assert scenes["s2-arc"].crop == [0, 0, 240, 150]


def test_a_workflow_declaring_prompts_references_it():
    for path in sorted((BENCH / "workflows").glob("*.json")):
        definition = json.loads(path.read_text())
        if "prompts" in (definition.get("variables") or {}):
            steps = json.dumps(definition.get("steps"))
            assert "variable:prompts" in steps, path.name


ARM_FILES = sorted((BENCH / "arms").glob("*.json"))


@pytest.mark.parametrize("path", ARM_FILES, ids=lambda p: p.stem)
def test_every_arm_file_loads_and_each_arm_validates(path, monkeypatch, tmp_path):
    """Each arm names a scene and workflow that exist, passes only variables
    its workflow declares, and validates with those arguments - on the bench
    server's settings, which turn the experimental spikes' flags on and put
    the catalog on the search path (an arm composing a template by its
    catalog name resolves it there, and opens it under an output dir)."""
    from dw.library import LIBRARY_PATH_ENV_VARS, WORKFLOWS_KIND
    from dw.pipeline_processors.h3_rules import (
        HYBRID_WINDOWS_ENV_VAR,
        REFINE_WINDOWS_ENV_VAR,
    )
    from dw.workflow import Workflow

    monkeypatch.setenv(REFINE_WINDOWS_ENV_VAR, "1")
    monkeypatch.setenv(HYBRID_WINDOWS_ENV_VAR, "1")
    monkeypatch.setenv(
        LIBRARY_PATH_ENV_VARS[WORKFLOWS_KIND], str(BENCH.parent / "workflows")
    )
    # the bench card is 24 GB; a composed narrated-take projects 22.2 GB, past
    # a smaller test machine's card (the turn-away walk, #1862)
    monkeypatch.setattr("dw.validation.device_capacity_gb", lambda: 24.0)

    scenes = driver.load_scenes(BENCH / "scenes.json")
    arms = driver.load_arms(path)
    assert arms
    names = [a.name for a in arms]
    assert len(names) == len(set(names)), "arm names must be unique"
    for arm in arms:
        assert arm.scene in scenes, arm.name
        workflow_path = BENCH / "workflows" / arm.workflow
        definition = json.loads(workflow_path.read_text(encoding="utf-8"))
        undeclared = set(arm.arguments) - set(definition["variables"])
        assert not undeclared, (arm.name, sorted(undeclared))
        errors = Workflow(
            definition, str(tmp_path), str(workflow_path)
        ).validation_errors(arguments=dict(arm.arguments))
        assert errors == [], (arm.name, errors)


def test_the_counter_round_arms_exist():
    controls = driver.load_arms(BENCH / "arms" / "counters-controls.json")
    round1 = driver.load_arms(BENCH / "arms" / "counters-round1.json")
    assert {a.seed for a in controls} == {1166, 2}
    assert {a.arguments["continuity"] for a in controls} == {"guide", "last_frame"}
    assert all(a.arguments["segments"] == 6 for a in controls + round1)


H3_CHAINS = ["s1-static", "s2-arc", "s3-dialogue-walk", "lf-s1-static", "lf-s2-arc"]


def _chain_block(node):
    if isinstance(node, dict):
        if isinstance(node.get("chain"), dict):
            return node["chain"]
        node = list(node.values())
    if isinstance(node, list):
        for item in node:
            found = _chain_block(item)
            if found is not None:
                return found
    return None


@pytest.mark.parametrize("stem", H3_CHAINS)
def test_duration_seconds_is_an_off_by_default_chain_knob(stem):
    """A two-minute arm asks for seconds; left null, the chain keeps its
    segment count, so every earlier arm is unchanged."""
    definition = json.loads((BENCH / "workflows" / f"{stem}.json").read_text())
    assert definition["variables"]["duration_seconds"] is None
    chain = _chain_block(definition["steps"])
    assert chain["duration_seconds"] == "variable:duration_seconds"
    assert chain["segments"] == "variable:segments"


def _effective(arm):
    definition = json.loads((BENCH / "workflows" / arm.workflow).read_text())
    values = dict(definition["variables"])
    values.update(arm.arguments)
    values.pop("seed", None)
    return values


# Round 2: each arm, the control it is read against, and the only variables
# it may change from that control (seed aside: a seed-2 arm meets a seed-2
# control)
ROUND2 = {
    "counters-round2-confirm.json": {
        # the round-1 control again, past the step cache: the round-2
        # workflows gained a null knob, and the comparison needs the same
        # output from the same seed
        "ctl-guide-s1-s1166-rerun": ("ctl-guide-s1-s1166", set()),
        "r2-anchor25-s1-seed2": ("ctl-guide-s1-s2", {"anchor", "anchor_strength"}),
        "r2-anchor50-s1-seed2": ("ctl-guide-s1-s2", {"anchor", "anchor_strength"}),
        "r2-keystone-s1-seed2": ("ctl-guide-s1-s2", {"keystone"}),
        "r2-lf-lookhold-s1-seed2": ("ctl-lastframe-s1-s2", {"look_hold"}),
        "r2-lf-lookhold-s2-seed2": ("ctl-lastframe-s2-s2", {"look_hold"}),
    },
    "counters-round2-combos.json": {
        **{
            f"r2-anchor{s}-keystone-s1-{seed}": (
                f"ctl-guide-s1-{seed}",
                {"anchor", "anchor_strength", "keystone"},
            )
            for s in ("25", "50")
            for seed in ("s1166", "s2")
        },
        **{
            f"r2-lf-lookhold-anchor{s}-s1-{seed}": (
                f"ctl-lastframe-s1-{seed}",
                {"look_hold", "anchor", "anchor_strength"},
            )
            for s in ("25", "50")
            for seed in ("s1166", "s2")
        },
    },
    "counters-round2-long.json": {
        "ctl-guide-s1-120s": ("ctl-guide-s1-s1166", {"duration_seconds"}),
        "r2-anchor50-s1-120s": (
            "ctl-guide-s1-s1166",
            {"duration_seconds", "anchor", "anchor_strength"},
        ),
    },
}


@pytest.mark.parametrize("filename", sorted(ROUND2))
def test_round2_arms_differ_from_their_control_in_the_stated_counters_only(
    filename,
):
    controls = {
        a.name: a for a in driver.load_arms(BENCH / "arms" / "counters-controls.json")
    }
    arms = {a.name: a for a in driver.load_arms(BENCH / "arms" / filename)}
    assert set(arms) == set(ROUND2[filename])
    for name, (control_name, counters) in ROUND2[filename].items():
        arm, control = arms[name], controls[control_name]
        assert arm.scene == control.scene, name
        if "120s" not in name:
            assert arm.seed == control.seed, name
            assert arm.moments == control.moments, name
        mine, theirs = _effective(arm), _effective(control)
        changed = {k for k in set(mine) | set(theirs) if mine.get(k) != theirs.get(k)}
        assert changed == counters, (name, sorted(changed))


def test_round2_two_minute_arms_share_one_geometry():
    arms = driver.load_arms(BENCH / "arms" / "counters-round2-long.json")
    assert {a.arguments["duration_seconds"] for a in arms} == {120}
    assert len({tuple(a.moments) for a in arms}) == 1
    assert {a.seed for a in arms} == {1166}


TIERED_TEMPLATES = [
    "minimax/chained-segments",
    "minimax/chain-video-continuity",
    "minimax/chain-matched-to-audio",
    "minimax/chain-matched-and-aligned",
    "minimax/dialogue-short",
    "minimax/music-video",
]


@pytest.mark.parametrize("name", TIERED_TEMPLATES)
def test_a_templates_tier_bundles_name_declared_variables(name):
    """Task 20: the `tier` bundles the bench measured (bench/records/tiers.md)
    move only variables the template declares, and the bench's own arms ran
    those same values on the scene workflows."""
    path = BENCH.parent / "workflows" / "templates" / f"{name}.json"
    definition = json.loads(path.read_text(encoding="utf-8"))
    bundles = definition["presets"]["tier"]
    assert sorted(bundles) == ["best", "draft", "standard"]
    for tier, bundle in bundles.items():
        undeclared = set(bundle) - set(definition["variables"])
        assert not undeclared, (tier, sorted(undeclared))


def test_the_narrated_take_copy_is_the_template_plus_the_exposed_keys():
    """bench/workflows/narrated-take.json is templates/minimax/narrated-take
    with the experimental chain keys read from variables (whose defaults are
    the template's own chain) and the CP0 inputs as defaults - nothing else,
    so the control arm runs the template as shipped - but for the 'dialogue'
    shot preset, which the copy keeps unanchored as it was when its arms ran
    (#1886 put the contrast anchor in the template's), so a recorded arm
    reruns as recorded."""
    # keystone, keystone_slot and keyframes are the template's own (Task 11a);
    # anchor, anchor_strength and anchor_mode too since #1886
    exposed = {
        "experimental_latent_carry": False,
        "experimental_capstone": None,
        "anchor_every": None,
    }
    inputs = {"image", "narration", "script", "scene", "speaker", "soundscape"}
    template = json.loads(
        (
            BENCH.parent / "workflows" / "templates" / "minimax" / "narrated-take.json"
        ).read_text(encoding="utf-8")
    )
    copy = json.loads((BENCH / "workflows" / "narrated-take.json").read_text())
    variables = copy.pop("variables")
    assert {k: variables.pop(k) for k in exposed} == exposed
    assert {k: v for k, v in variables.items() if k not in inputs} == {
        k: v for k, v in template.pop("variables").items() if k not in inputs
    }
    chain = copy["steps"][1]["pipeline"]["chain"]
    for key in exposed:
        assert chain.pop(key) == f"variable:{key}"
    for key in ("id", "description"):
        template.pop(key)
        copy.pop(key)
    copy.pop("summary")
    assert copy["presets"]["shot"].pop("dialogue") == {"continuity": "guide"}
    assert template["presets"]["shot"].pop("dialogue") == {
        "continuity": "guide",
        "anchor": "segment_1",
        "anchor_strength": 0.7,
        "anchor_mode": "contrast",
    }
    # #1899: the template's unanchored shot is what the copy's own 'dialogue'
    # already is, spelled with the off values, so the copy carries no second one
    assert template["presets"]["shot"].pop("dialogue_unanchored") == {
        "continuity": "guide",
        "anchor": "none",
        "anchor_strength": None,
        "anchor_mode": None,
    }
    assert copy == template


FACE_FLOOR = sorted((BENCH / "workflows").glob("probe-1418-*.json"))


def test_the_face_encode_floor_probe_workflows_exist():
    assert sorted(p.stem for p in FACE_FLOOR) == [
        "probe-1418-face-encode-floor",
        "probe-1418-face-encode-floor-prep",
    ]


@pytest.mark.parametrize("path", FACE_FLOOR, ids=lambda p: p.stem)
def test_the_face_encode_floor_probe_validates(path):
    assert _errors(path) == []


REFRAME = sorted((BENCH / "workflows").glob("reframe-2087-*.json"))


def test_the_reframe_bench_workflows_exist():
    # #2096 (S2 of #2087): the ReFrame LoRA load check, alone and turbo-stacked;
    # #2097 (S3): the three arms, whose shape test_bench_reframe_2087.py pins
    assert [p.stem for p in REFRAME] == [
        "reframe-2087-a",
        "reframe-2087-b",
        "reframe-2087-c",
        "reframe-2087-load",
    ]


@pytest.mark.parametrize("path", REFRAME, ids=lambda p: p.stem)
def test_a_reframe_bench_workflow_validates(path):
    assert _errors(path) == []


def test_the_reframe_load_bench_workflow_stacks_turbo_before_reframe():
    (load,) = (p for p in REFRAME if p.stem == "reframe-2087-load")
    definition = json.loads(load.read_text(encoding="utf-8"))
    edit = next(s for s in definition["steps"] if s["name"] == "edit")
    assert edit["pipeline"]["from_pretrained_arguments"]["workflow"] == "ref2va"
    assert [lora["adapter_name"] for lora in edit["pipeline"]["loras"]] == [
        "turbo",
        "reframe",
    ]
    assert definition["variables"]["reframe_weight_name"] == (
        "ReFrameVideo-H3-LoRA-v1.safetensors"
    )


def test_the_face_encode_floor_record_floor_is_its_table():
    record = json.loads(
        (BENCH / "records" / "face-encode-floor.json").read_text(encoding="utf-8")
    )
    for pair, floor in record["floor"].items():
        for stat in ("median", "min"):
            assert floor[stat] == max(
                abs(clip["deltas"][pair][stat]) for clip in record["clips"]
            )
    assert record["median_floor_ge_0_02"] is (record["median_floor"] >= 0.02)


def test_the_face_encode_floor_pairs_share_a_shot_record():
    # #1420 bounce: a floor pair must differ only by the encode it measures.
    record = json.loads(
        (BENCH / "records" / "face-encode-floor.json").read_text(encoding="utf-8")
    )
    assert set(record["floor_pairs"]) == set(record["floor"])
    for clip in record["clips"]:
        arms = clip["arms"]
        for pair, (base, later) in record["floor_pairs"].items():
            assert clip["deltas"][pair] == {
                stat: round(arms[later][stat] - arms[base][stat], 3)
                for stat in ("median", "min")
            }
            for key in record["shot_record_keys"]:
                assert arms[base][key] == arms[later][key], (clip["clip"], pair, key)


TURN_AWAY = BENCH / "workflows" / "turn-away-reset.json"
TURN_AWAY_VARIABLES = {
    "image",
    "reference",
    "still",
    "still_workflow",
    "location_prompt",
    "turn_prompt",
    "hold_audio",
    "bridge_hold_audio",
    "level",
    "bridge_seed",
}
WALK = BENCH / "workflows" / "turn-away-walk.json"


def _bench_validation(monkeypatch):
    # #1853: the reset composes templates/flux3/image-edit by catalog name,
    # resolved on the bench server's library path and opened under an output
    # dir, as test_every_arm_file_loads_and_each_arm_validates runs it; the
    # walk composes narrated-take, which fits the 24 GB bench card (#1862)
    from dw.library import LIBRARY_PATH_ENV_VARS, WORKFLOWS_KIND

    monkeypatch.setenv(
        LIBRARY_PATH_ENV_VARS[WORKFLOWS_KIND], str(BENCH.parent / "workflows")
    )
    monkeypatch.setattr("dw.validation.device_capacity_gb", lambda: 24.0)


@pytest.mark.parametrize(
    "path",
    [
        TURN_AWAY,
        BENCH / "workflows" / "turn-away-probe.json",
        BENCH / "workflows" / "reset-still-klein.json",
        BENCH / "workflows" / "reset-still-given.json",
        WALK,
        BENCH / "workflows" / "locked-off-reframe.json",
    ],
    ids=lambda p: p.stem,
)
def test_the_turn_away_workflows_validate(path, monkeypatch, tmp_path):
    from dw.workflow import Workflow

    _bench_validation(monkeypatch)
    definition = json.loads(path.read_text(encoding="utf-8"))
    errors = Workflow(definition, str(tmp_path), str(path)).validation_errors({})
    assert errors == []


def test_the_reset_validates_with_a_given_still(monkeypatch, tmp_path):
    """Stage 2 skips Klein: the still is the speaker, scaled to the bridge's
    size (#1862)."""
    from dw.workflow import Workflow

    _bench_validation(monkeypatch)
    definition = json.loads(TURN_AWAY.read_text(encoding="utf-8"))
    arguments = {
        "still": "asset:bench/constitution-speaker.jpg",
        "still_workflow": "reset-still-given.json",
    }
    errors = Workflow(definition, str(tmp_path), str(TURN_AWAY)).validation_errors(
        arguments
    )
    assert errors == []


def test_the_turn_away_reset_declares_the_stage_variables():
    definition = json.loads(TURN_AWAY.read_text(encoding="utf-8"))
    variables = definition["variables"]
    assert TURN_AWAY_VARIABLES <= set(variables)
    # present but off until stage 2's level step, and no narration by default
    assert variables["level"] is False
    assert variables["hold_audio"] is None
    assert variables["bridge_hold_audio"] is None
    assert variables["still"] is None
    assert variables["still_workflow"] == "reset-still-klein.json"
    steps = [s["name"] for s in definition["steps"]]
    assert steps == [
        "turn_away",
        "turn_away_last",
        "location_still",
        "bridge",
        "bridge_last",
        "reset_clip",
    ]
    turn, still, bridge = (definition["steps"][i] for i in (0, 2, 3))
    # Klein loads whole onto the card; without the release the H3 bridge
    # after it ran out of memory on a 24 GB card (#1853 probe, 2026-12-05)
    assert still["workflow"]["path"] == "variable:still_workflow"
    assert still["release_pipeline"] is True
    assert "last_image" not in turn["pipeline"]["arguments"]
    assert turn["pipeline"]["arguments"]["hold_audio"] == "variable:hold_audio"
    assert bridge["pipeline"]["arguments"]["image"] == "previous_result:turn_away_last"
    assert bridge["pipeline"]["arguments"]["last_image"] == (
        "previous_result:location_still"
    )
    assert bridge["pipeline"]["arguments"]["hold_audio"] == (
        "variable:bridge_hold_audio"
    )
    # the bridge has its own seed, so a bridge with a cut re-renders at
    # seed + 1000 alone in intent (#1867); by default it is the reset's seed
    assert bridge["seed"] == "variable:bridge_seed"
    assert variables["bridge_seed"] == variables["seed"]
    # a composed workflow's result is its last step: the joined reset
    clip = definition["steps"][-1]["task"]
    assert clip["command"] == "concat_videos"
    assert clip["arguments"]["videos"] == [
        "previous_result:turn_away",
        "previous_result:bridge",
    ]
    assert (variables["width"], variables["height"], variables["num_frames"]) == (
        960,
        544,
        124,
    )


def test_the_walk_assembles_three_arms_from_one_chain():
    """A: segments 1-6; B: 1-4 then S3's opening; C: 1-4, the reset at
    -31 LUFS, the opening, with the narration paused under the reset
    (#1645 stage 4, #1867)."""
    definition = json.loads(WALK.read_text(encoding="utf-8"))
    steps = {s["name"]: s for s in definition["steps"]}
    variables = definition["variables"]
    seg = [f"variable:segment_{i}" for i in range(1, 7)]

    def join(name):
        assert steps[name]["task"]["command"] == "concat_videos"
        args = steps[name]["task"]["arguments"]
        assert args["trim_frames"] == 0 and args["fps"] == 24, name
        return args

    assert join("arm_a")["videos"] == seg
    assert join("arm_b")["videos"] == seg[:4] + ["variable:opening"]
    for name in ("arm_a", "arm_b", "arm_c_head", "opening_levelled"):
        assert join(name)["match_levels"] == "lufs", name
        assert "match_levels_lufs" not in join(name), name
    assert join("arm_c_head")["videos"] == seg[:4]
    assert join("opening_levelled")["videos"] == ["variable:opening"]
    bed = join("reset_bed")
    assert bed["videos"] == ["previous_result:reset"]
    assert bed["match_levels"] == "lufs"
    assert bed["match_levels_lufs"] == "variable:reset_lufs"
    # 15 LU under the narration, levelled at concat_videos' -16 default (Q16)
    assert variables["reset_lufs"] == -31
    arm_c = join("arm_c")
    assert arm_c["videos"] == [
        "previous_result:arm_c_head",
        "previous_result:reset_bed",
        "previous_result:opening_levelled",
    ]
    # levelled per piece above; levelling the join would lift the ambience
    assert arm_c["match_levels"] is None
    assert steps["arm_c"]["result"]["file_base_name"] == "arm-c-turn-away"

    reset = steps["reset"]["workflow"]["arguments"]
    assert reset["image"] == "previous_result:chain_last"
    assert reset["still_workflow"] == "reset-still-given.json"
    assert reset["bridge_seed"] == "variable:bridge_seed"
    # no narration under the reset: H3 makes its own ambience (Q10)
    assert "hold_audio" not in reset and "bridge_hold_audio" not in reset
    assert steps["chain_last"]["task"]["arguments"]["video"] == "variable:segment_4"
    # S4 renders no opening and slices no narration (#1867)
    assert set(steps) == {
        "chain_last",
        "reset",
        "arm_a",
        "arm_b",
        "arm_c_head",
        "reset_bed",
        "opening_levelled",
        "arm_c",
    }
    assert "narration" not in variables
    assert variables["opening"].startswith("output:BenchTurnAwayOpening-s1166-dot/")
    # the soundscape names no voice; the turn is one-sided, away then back
    turn, bridge = variables["turn_prompt"], variables["bridge_prompt"]
    for prompt in (turn, bridge):
        assert "under her voice" not in prompt
        assert "no voice and no speech" in prompt
        assert "orbit" in prompt
    assert "to her left" in turn and "falls silent" in turn
    assert "to her right" in bridge and "no cut" in bridge


WALK_ARMS = BENCH / "arms" / "turn-away-walk.json"
WALK_RERENDER = BENCH / "arms" / "turn-away-walk-rerender.json"
C07_RUNS = {
    1166: "BenchNarratedTake-av2n-c07/20261130-003648-afb691a3/",
    2: "BenchNarratedTake-av2n-c07/20261130-110506-964c9d5a/",
}


@pytest.mark.parametrize(
    "path, offset", [(WALK_ARMS, 0), (WALK_RERENDER, 1000)], ids=lambda p: str(p)
)
def test_the_walk_arms_are_the_c07_chains_with_s3s_dot_openings(path, offset):
    """Chain 1 under contrast 0.7 only, at seeds 1166 and 2, each with S3's
    '.' opening at its own seed (Q17); the re-render arms move only the
    bridge, to seed + 1000 (#1867)."""
    arms = driver.load_arms(path)
    assert sorted(a.seed for a in arms) == [2, 1166]
    for arm in arms:
        args = arm.arguments
        assert arm.workflow == WALK.name
        for i in range(1, 7):
            assert C07_RUNS[arm.seed] in args[f"segment_{i}"], (arm.name, i)
        assert args["opening"].startswith(
            f"output:BenchTurnAwayOpening-s{arm.seed}-dot/"
        )
        assert args["opening"].endswith("/final/opening-0.0.mp4")
        assert args["bridge_seed"] == arm.seed + offset
    assert len({a.workflow_id_suffix for a in arms}) == 2


OPENING = BENCH / "workflows" / "turn-away-opening.json"
OPENING_ARMS = BENCH / "arms" / "turn-away-opening.json"
# the 702 slice's own words, its first whole word to its last (#1866)
CUT_SCRIPT = (
    "Congress shall make no law respecting an establishment of religion, "
    "or prohibiting the free exercise"
)


def test_the_opening_probe_and_its_arms_validate(monkeypatch, tmp_path):
    """#1645 stage 3 (#1866): the opening alone, on its own and with each
    arm's arguments, on the 24 GB bench card."""
    from dw.workflow import Workflow

    _bench_validation(monkeypatch)
    definition = json.loads(OPENING.read_text(encoding="utf-8"))
    assert Workflow(definition, str(tmp_path), str(OPENING)).validation_errors({}) == []
    for arm in driver.load_arms(OPENING_ARMS):
        assert arm.workflow == OPENING.name
        errors = Workflow(definition, str(tmp_path), str(OPENING)).validation_errors(
            dict(arm.arguments)
        )
        assert errors == [], (arm.name, errors)


def test_the_opening_runs_at_tier_best_on_the_702_slice():
    definition = json.loads(OPENING.read_text(encoding="utf-8"))
    steps = {s["name"]: s for s in definition["steps"]}
    assert steps["opening_audio"]["task"]["command"] == "slice_audio"
    assert steps["opening_audio"]["task"]["arguments"] == {
        "audio": "variable:narration",
        "start_frame": 702,
        "num_frames": 192,
        "fps": 24,
    }
    opening = steps["opening"]["workflow"]
    assert opening["path"] == "narrated-take.json"
    args = opening["arguments"]
    assert args["narration"] == "previous_result:opening_audio"
    assert args["image"] == "variable:still"
    assert definition["variables"]["still"] == "asset:bench/constitution-speaker.jpg"
    assert (args["tier"], args["shot"], args["stop_after"]) == ("best", "dialogue", 1)
    assert args["script"] == "variable:script"
    assert "lora_model_name" not in args
    # tier best is 1344x768, int8, 20 steps, and narrated-take has no turbo
    take = json.loads((BENCH / "workflows" / "narrated-take.json").read_text())
    best = take["presets"]["tier"]["best"]
    assert (best["width"], best["height"], best["num_inference_steps"]) == (
        1344,
        768,
        20,
    )
    assert best["weights_dtype"] == "{int8}"
    assert take["variables"]["lora_model_name"] is None


def test_the_opening_arms_are_four_seeds_by_two_scripts():
    arms = driver.load_arms(OPENING_ARMS)
    assert len(arms) == 8
    seeds = {a.seed for a in arms}
    assert len(seeds) == 4 and {1166, 2} <= seeds
    for seed in seeds:
        scripts = sorted(a.arguments["script"] for a in arms if a.seed == seed)
        assert scripts == sorted([".", CUT_SCRIPT]), seed
    assert len({a.workflow_id_suffix for a in arms}) == 8


LOCKED_OFF = BENCH / "workflows" / "locked-off-reframe.json"
LOCKED_OFF_ARMS = BENCH / "arms" / "locked-off-take.json"


def test_the_locked_off_arms_validate(monkeypatch, tmp_path):
    """#1645 stage 5 (#1868): each arm's arguments on its own workflow."""
    from dw.workflow import Workflow

    _bench_validation(monkeypatch)
    for arm in driver.load_arms(LOCKED_OFF_ARMS):
        path = BENCH / "workflows" / arm.workflow
        definition = json.loads(path.read_text(encoding="utf-8"))
        errors = Workflow(definition, str(tmp_path), str(path)).validation_errors(
            dict(arm.arguments)
        )
        assert errors == [], (arm.name, errors)


def test_each_locked_off_take_is_c07_at_six_segments_with_no_walk():
    arms = driver.load_arms(LOCKED_OFF_ARMS)
    assert len(arms) == 3
    for arm in arms:
        args = arm.arguments
        assert arm.scene == "s3-dialogue-walk"
        assert (args["tier"], args["stop_after"]) == ("best", 6)
        assert (args["anchor"], args["anchor_mode"], args["anchor_strength"]) == (
            "segment_1",
            "contrast",
            0.7,
        )
        scene = args["scene"].lower()
        assert "walk" not in scene and "dolly" not in scene, arm.name
        assert "locked off" in scene and "stands in place" in scene
        assert "crunch" not in args["soundscape"] and "shoes" not in args["soundscape"]
    # the composed take passes the arm's take arguments through unchanged
    definition = json.loads(LOCKED_OFF.read_text(encoding="utf-8"))
    take = {s["name"]: s for s in definition["steps"]}["take"]["workflow"]
    assert take["path"] == "narrated-take.json"
    for key in ("tier", "shot", "scene", "soundscape", "stop_after", "anchor"):
        assert take["arguments"][key] == f"variable:{key}"
    assert take["arguments"]["anchor_mode"] == "variable:anchor_mode"
    assert take["arguments"]["anchor_strength"] == "variable:anchor_strength"
    assert take["arguments"]["image"] == "variable:image"
    assert definition["variables"]["image"] == "asset:bench/constitution-speaker.jpg"


def test_the_standing_arm_is_the_s1166_dialogue_arm_but_for_shot():
    arms = {a.name: a for a in driver.load_arms(LOCKED_OFF_ARMS)}
    dialogue = [a for a in arms.values() if a.arguments["shot"] == "dialogue"]
    assert sorted(a.seed for a in dialogue) == [2, 1166]
    standing = [a for a in arms.values() if a.arguments["shot"] == "standing"]
    assert len(standing) == 1 and standing[0].seed == 1166
    control = next(a for a in dialogue if a.seed == 1166)
    assert {**standing[0].arguments, "shot": "dialogue"} == dict(control.arguments)
    # the dialogue arms differ by seed only
    assert dialogue[0].arguments == dialogue[1].arguments
    assert all(a.workflow == LOCKED_OFF.name for a in dialogue)
    # standing gets no B': it runs the take alone
    assert standing[0].workflow == "narrated-take.json"


def test_b_prime_opens_on_the_702_slice_from_the_edited_still():
    definition = json.loads(LOCKED_OFF.read_text(encoding="utf-8"))
    assert not LOCKED_OFF.name.startswith("s")
    steps = {s["name"]: s for s in definition["steps"]}
    edit = steps["reframe_still"]["workflow"]
    assert edit["path"] == "templates/flux3/image-edit"
    assert edit["arguments"]["image"] == "variable:image"
    # one still for both seeds: the edit's seed is not the arm's
    assert edit["arguments"]["seed"] == "variable:reframe_seed"
    assert isinstance(definition["variables"]["reframe_seed"], int)
    assert "medium close-up" in definition["variables"]["reframe_prompt"]
    assert steps["opening_audio"]["task"]["arguments"] == {
        "audio": "variable:narration",
        "start_frame": 702,
        "num_frames": 192,
        "fps": 24,
    }
    opening = steps["opening"]["workflow"]
    assert opening["path"] == "narrated-take.json"
    args = opening["arguments"]
    assert args["image"] == "previous_result:reframe_still"
    assert args["narration"] == "previous_result:opening_audio"
    assert (args["tier"], args["shot"], args["stop_after"]) == ("best", "dialogue", 1)
    assert definition["variables"][args["script"].split(":", 1)[1]] == "."
    head = steps["take_head"]["task"]
    assert head["command"] == "trim_video"
    assert head["arguments"]["video"] == "previous_result:take"
    # segments 1-4: 192 + 3 x 170
    assert (head["arguments"]["start_frame"], head["arguments"]["num_frames"]) == (
        0,
        702,
    )
    cut = steps["b_prime"]["task"]
    assert cut["command"] == "concat_videos"
    assert cut["arguments"]["videos"] == [
        "previous_result:take_head",
        "previous_result:opening",
    ]
    assert (cut["arguments"]["trim_frames"], cut["arguments"]["match_levels"]) == (
        0,
        "lufs",
    )


WALK_V11 = BENCH / "workflows" / "turn-away-walk-v11.json"
WALK_V11_ARMS = BENCH / "arms" / "turn-away-walk-v11.json"


def test_the_v11_walk_and_its_arm_validate(monkeypatch, tmp_path):
    """#1645 stage 6 (#1885): the workflow alone and with the arm's arguments."""
    from dw.workflow import Workflow

    _bench_validation(monkeypatch)
    definition = json.loads(WALK_V11.read_text(encoding="utf-8"))
    assert (
        Workflow(definition, str(tmp_path), str(WALK_V11)).validation_errors({}) == []
    )
    arms = driver.load_arms(WALK_V11_ARMS)
    assert len(arms) == 1
    arm = arms[0]
    assert (arm.workflow, arm.seed, arm.scene) == (
        WALK_V11.name,
        1166,
        "s3-dialogue-walk",
    )
    errors = Workflow(definition, str(tmp_path), str(WALK_V11)).validation_errors(
        dict(arm.arguments)
    )
    assert errors == []
    for i in range(1, 5):
        assert C07_RUNS[1166] in arm.arguments[f"segment_{i}"], i
        assert C07_RUNS[1166] in definition["variables"][f"segment_{i}"], i


def test_the_v11_turn_away_is_already_silent():
    variables = json.loads(WALK_V11.read_text(encoding="utf-8"))["variables"]
    turn = variables["turn_prompt"]
    assert "finish" not in turn.lower()
    assert "talking" not in turn.lower()
    assert "to her left, once" in turn and "no voice and no speech" in turn
    # the bridge is S4's, unchanged
    s4 = json.loads(WALK.read_text(encoding="utf-8"))["variables"]
    assert variables["bridge_prompt"] == s4["bridge_prompt"]


def test_the_v11_still_feeds_the_bridge_and_the_opening():
    definition = json.loads(WALK_V11.read_text(encoding="utf-8"))
    steps = {s["name"]: s for s in definition["steps"]}
    order = [s["name"] for s in definition["steps"]]
    assert order[0] == "reset_still"
    still = steps["reset_still"]["workflow"]
    assert still["path"] == "reset-still-klein.json"
    assert still["arguments"]["reference"] == "variable:speaker"
    assert (still["arguments"]["width"], still["arguments"]["height"]) == (1344, 768)
    assert definition["variables"]["speaker"] == "asset:bench/constitution-speaker.jpg"
    assert steps["reset_still"]["release_models"] is True
    reset = steps["reset"]["workflow"]["arguments"]
    assert reset["still"] == "previous_result:reset_still"
    # Klein runs once: the reset lands on the given still
    assert reset["still_workflow"] == "reset-still-given.json"
    assert reset["image"] == "previous_result:chain_last"
    opening = steps["opening"]["workflow"]
    assert opening["path"] == "narrated-take.json"
    args = opening["arguments"]
    assert args["image"] == "previous_result:reset_still"
    assert args["narration"] == "previous_result:opening_audio"
    assert (args["tier"], args["shot"], args["stop_after"]) == ("best", "dialogue", 1)
    assert definition["variables"]["script"] == "."
    sliced = steps["opening_audio"]["task"]
    assert sliced["command"] == "slice_audio"
    assert (sliced["arguments"]["start_frame"], sliced["arguments"]["num_frames"]) == (
        702,
        192,
    )


def test_the_v11_reset_is_muted_over_its_first_2_8_s_then_faded_in():
    definition = json.loads(WALK_V11.read_text(encoding="utf-8"))
    steps = {s["name"]: s for s in definition["steps"]}
    order = [s["name"] for s in definition["steps"]]
    mute = steps["reset_mute"]["task"]
    assert mute["command"] == "gain_audio"
    assert mute["arguments"]["audio"] == "previous_result:reset"
    assert mute["arguments"]["gain_db"] <= -96
    assert (
        mute["arguments"]["start_seconds"],
        mute["arguments"]["duration_seconds"],
    ) == (
        0.0,
        2.8,
    )
    # the 1 s fade-in: contiguous gain_audio steps from 2.8 s, rising to 0 dB
    fades = [n for n in order if n.startswith("reset_fade_")]
    edge, previous, gains = 2.8, "reset_mute", []
    for name in fades:
        task = steps[name]["task"]
        assert task["command"] == "gain_audio"
        assert task["arguments"]["audio"] == f"previous_result:{previous}"
        assert task["arguments"]["start_seconds"] == pytest.approx(edge)
        edge += task["arguments"]["duration_seconds"]
        gains.append(task["arguments"]["gain_db"])
        previous = name
    assert edge == pytest.approx(3.8)
    assert gains == sorted(gains) and gains[-1] < 0
    paired = steps["reset_paired"]["task"]
    assert paired["command"] == "pair_audio"
    assert paired["arguments"] == {
        "video": "previous_result:reset",
        "audio": f"previous_result:{previous}",
        "fit": "video",
    }
    bed = steps["reset_bed"]["task"]["arguments"]
    assert bed["videos"] == ["previous_result:reset_paired"]
    assert bed["match_levels_lufs"] == "variable:reset_lufs"
    assert definition["variables"]["reset_lufs"] == -31
    assert order.index("reset_paired") < order.index("reset_bed")
    take = steps["take"]["task"]["arguments"]
    assert take["videos"] == [
        "previous_result:head",
        "previous_result:reset_bed",
        "previous_result:opening_levelled",
    ]
    assert take["match_levels"] is None
    assert order[-1] == "take"


ERNIE_PROBE = [
    BENCH / "workflows" / f"{stem}.json"
    for stem in (
        "ernie-image-turbo-t2i",
        "ernie-probe-klein-t2i",
        "ernie-probe-qwen-t2i",
    )
]


@pytest.mark.parametrize("path", ERNIE_PROBE, ids=lambda p: p.stem)
def test_every_ernie_probe_arm_validates(path):
    assert _errors(path) == []


def test_the_ernie_probe_arms_share_one_prompt_list():
    # the record compares the arms image for image (#2120)
    prompts = [
        json.loads(p.read_text(encoding="utf-8"))["variables"]["prompts"]
        for p in ERNIE_PROBE
    ]
    assert len(prompts[0]) == 14
    assert prompts[0] == prompts[1] == prompts[2]
