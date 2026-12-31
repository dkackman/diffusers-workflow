"""The plan's `licenses`: the catalog-declared `license` of a run's root and
every composed or preference-resolved child, each distinct string once (#2020).

`license` is a documentation key, so it never moves the fingerprint; the
schema accepts a non-empty string and refuses anything else. No GPU, no model
download, no network.
"""

import copy
import json
import os

import pytest

from dw import preferences
from dw.plan import build_plan
from dw.preferences import Host
from dw.tasks import background_remover, person_track, sound_effects
from dw.workflow import workflow_from_definition

from tests.test_examples import REPO_ROOT

WORKFLOWS = os.path.join(REPO_ROOT, "workflows")
H3_IMAGE_ENTRY = os.path.join(WORKFLOWS, "models", "minimax-h3-image.json")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    import dw.plan_downloads

    def refuse(*a, **k):
        raise RuntimeError("offline")

    monkeypatch.setattr(
        dw.plan_downloads, "scan_models", lambda cache_dir=None: {"repos": []}
    )
    monkeypatch.setattr(dw.plan_downloads, "model_info", refuse)


def plan(spec, tmp_path, base=None, arguments=None):
    candidate = workflow_from_definition(
        copy.deepcopy(spec), str(tmp_path), base or str(tmp_path), None
    )
    return build_plan(
        candidate,
        arguments or {},
        device="cuda",
        prompt_dir=str(tmp_path),
        lookup_sizes=False,
    )


def task_step(name="own"):
    return {"name": name, "task": {"command": "x", "arguments": {}}}


def workflow(id_, steps=None, **extra):
    return {"id": id_, "steps": steps or [task_step()], **extra}


def compose(*paths):
    return [
        {"name": f"child{i}", "workflow": {"path": path, "arguments": {}}}
        for i, path in enumerate(paths)
    ]


def write(tmp_path, name, definition):
    (tmp_path / name).write_text(json.dumps(definition))


class TestPlanLicenses:
    def test_absent_when_none_is_declared(self, tmp_path):
        write(tmp_path, "child.json", workflow("child"))
        answer = plan(workflow("root", compose("child.json")), tmp_path)
        assert "licenses" not in answer

    def test_the_roots_own(self, tmp_path):
        answer = plan(workflow("root", license="Root terms."), tmp_path)
        assert answer["licenses"] == ["Root terms."]

    def test_root_first_then_children_deduped(self, tmp_path):
        write(tmp_path, "a.json", workflow("a", license="A terms."))
        write(tmp_path, "b.json", workflow("b", license="Root terms."))
        write(tmp_path, "c.json", workflow("c", license="A terms."))
        write(tmp_path, "d.json", workflow("d"))
        spec = workflow(
            "root",
            [task_step(), *compose("a.json", "b.json", "c.json", "d.json")],
            license="Root terms.",
        )
        assert plan(spec, tmp_path)["licenses"] == ["Root terms.", "A terms."]

    def test_a_grandchilds_is_collected_depth_first(self, tmp_path):
        write(tmp_path, "leaf.json", workflow("leaf", license="Leaf terms."))
        write(tmp_path, "mid.json", workflow("mid", compose("leaf.json")))
        write(tmp_path, "other.json", workflow("other", license="Other terms."))
        spec = workflow("root", compose("mid.json", "other.json"))
        assert plan(spec, tmp_path)["licenses"] == ["Leaf terms.", "Other terms."]

    def test_a_child_only(self, tmp_path):
        write(tmp_path, "child.json", workflow("child", license="Child terms."))
        spec = workflow("root", compose("child.json"))
        assert plan(spec, tmp_path)["licenses"] == ["Child terms."]

    def test_the_fingerprint_ignores_it(self, tmp_path):
        write(tmp_path, "child.json", workflow("child"))
        spec = workflow("root", compose("child.json"))
        before = plan(spec, tmp_path)["fingerprint"]
        assert plan({**spec, "license": "Root."}, tmp_path)["fingerprint"] == before
        write(tmp_path, "child.json", workflow("child", license="Child."))
        assert plan(spec, tmp_path)["fingerprint"] == before
        write(tmp_path, "child.json", workflow("child", license="Edited."))
        assert plan(spec, tmp_path)["fingerprint"] == before


@pytest.fixture
def cuda_session(tmp_path):
    session = preferences.Session(
        host=Host(device_type="cuda", smallest_card_gb=48, host_ram_gb=128),
        store=preferences.load_preferences(overlay=str(tmp_path / "none.json")),
    )
    token = preferences.activate(session)
    yield session
    preferences.deactivate(token)


class TestPreferenceResolved:
    """The shipped ladder's `best` rung for text_to_image is the H3-Image
    model entry, which declares its licence; `draft` declares none."""

    def spec(self, tier, **extra):
        step = {
            "name": "gen",
            "workflow": {"path": "preference:text_to_image", "arguments": {}},
        }
        return {"id": "parent", "variables": {"tier": tier}, "steps": [step], **extra}

    def test_the_resolved_targets_license(self, tmp_path, cuda_session):
        with open(H3_IMAGE_ENTRY, encoding="utf-8") as f:
            declared = json.load(f)["license"]
        answer = plan(self.spec("best"), tmp_path, base=WORKFLOWS)
        assert (
            answer["preferences"][0]
            .split(" -> ")[1]
            .startswith("models/minimax-h3-image")
        )
        assert answer["licenses"] == [declared]

    def test_deduped_against_the_root(self, tmp_path, cuda_session):
        with open(H3_IMAGE_ENTRY, encoding="utf-8") as f:
            declared = json.load(f)["license"]
        spec = self.spec("best", license=declared)
        assert plan(spec, tmp_path, base=WORKFLOWS)["licenses"] == [declared]

    def test_an_unlicensed_target_adds_none(self, tmp_path, cuda_session):
        answer = plan(self.spec("draft"), tmp_path, base=WORKFLOWS)
        assert "licenses" not in answer


def license_errors(spec, tmp_path):
    """The validation errors that name `license` (the fixture's stand-in task
    command is refused on its own account, which is not this test's)."""
    candidate = workflow_from_definition(spec, str(tmp_path), str(tmp_path), None)
    return [
        e
        for e in candidate.validation_errors()
        if "license" in f"{e['path']} {e['message']}"
    ]


class TestSchema:
    def test_a_string_is_accepted(self, tmp_path):
        assert license_errors(workflow("w", license="Some terms."), tmp_path) == []

    @pytest.mark.parametrize("value", [42, "", ["terms"], None])
    def test_anything_else_is_refused(self, value, tmp_path):
        assert license_errors(workflow("w", license=value), tmp_path)


def command_step(name, command, arguments=None, save=True):
    step = {"name": name, "task": {"command": command, "arguments": arguments or {}}}
    if save:
        step["result"] = {"content_type": "video/mp4"}
    return step


class TestTaskCommandTerms:
    """A task step loads weights no workflow declares terms for (#2356)."""

    def lines(self, tmp_path, *steps, **extra):
        return plan(workflow("root", list(steps), **extra), tmp_path).get(
            "licenses", []
        )

    def test_sound_effects_in_a_multi_task_workflow(self, tmp_path):
        steps = (
            command_step(
                "sfx",
                "generate_sound_effects",
                {"video": "asset:clip.mp4", "prompt": "rain"},
            ),
            command_step("level", "normalize_audio", {"audio": "previous_result:sfx"}),
        )
        assert self.lines(tmp_path, *steps) == [sound_effects.LICENCE_NOTE]

    @pytest.mark.parametrize(
        "command, arguments, expected",
        [
            ("remove_background", {}, background_remover.BEN3_LICENSE),
            (
                "remove_background",
                {"model_name": "rmbg-2.0"},
                background_remover.RMBG_LICENSE,
            ),
            ("matte_video", {}, background_remover.BEN3_LICENSE),
            ("track_people", {"backend": "sam3"}, person_track.SAM3_LICENSE),
        ],
    )
    def test_each_command_by_its_arguments(
        self, tmp_path, command, arguments, expected
    ):
        step = command_step("own", command, arguments)
        assert self.lines(tmp_path, step) == [expected]

    @pytest.mark.parametrize("arguments", [{}, {"backend": "sam3", "max_people": 0}])
    def test_track_people_without_sam3_adds_none(self, tmp_path, arguments):
        step = command_step("own", "track_people", arguments)
        assert self.lines(tmp_path, step) == []

    def test_a_variable_picks_the_model(self, tmp_path):
        step = command_step(
            "cut", "remove_background", {"model_name": "variable:matting"}
        )
        spec = workflow("root", [step], variables={"matting": "ben3"})
        answer = plan(spec, tmp_path, arguments={"matting": "rmbg-2.0"})
        assert answer["licenses"] == [background_remover.RMBG_LICENSE]

    def test_a_childs_task_follows_the_roots_license_and_is_deduped(self, tmp_path):
        sfx = command_step("sfx", "generate_sound_effects", {"prompt": "rain"})
        write(tmp_path, "child.json", workflow("child", [sfx]))
        lines = self.lines(tmp_path, sfx, *compose("child.json"), license="Root terms.")
        assert lines == ["Root terms.", sound_effects.LICENCE_NOTE]

    def test_an_elided_step_adds_none(self, tmp_path):
        unread = command_step(
            "sfx", "generate_sound_effects", {"prompt": "rain"}, save=False
        )
        assert self.lines(tmp_path, unread, task_step("last")) == []
