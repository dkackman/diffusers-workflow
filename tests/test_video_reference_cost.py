"""#1429: a video reference's length is priced and VRAM-charged.

The three arms #1401 measured on the ref2va template (RTX 3090, 24 GB): a whole
124-frame reference at 1344x768 OOM'd (job e6ecb7df55ec), the same at 960x544
ran at about 4.4x the unreferenced cost, and a 22-frame trim_video window at
1344x768 ran at about 1.35x. Every test reads the real catalog template."""

import json
import re
from pathlib import Path

import pytest

import dw.media
import dw.probe_paths
from dw.cost_scaling import declared_reference_exponent, reference_scaling
from dw.plan_pricing import _own_price
from dw.reference_limits import video_reference_frames
from dw.vram_estimate import required_vram_gb, vram_estimate_errors
from dw.vram_inheritance import build_index, inherited_vram_warnings

pytest.importorskip("diffusers.modular_pipelines.minimax_h3")

TEMPLATE = (
    Path(__file__).resolve().parent.parent
    / "workflows/templates/minimax/reference-to-video.json"
)
VIDEO = "diffusers.modular_pipelines.minimax_h3.MiniMaxH3VideoReference"
IMAGE = "diffusers.modular_pipelines.minimax_h3.MiniMaxH3ImageReference"
CARD = 24


@pytest.fixture(autouse=True)
def readable_clips(monkeypatch):
    """Resolution is not under test: any string is a file, probed to the
    frame count its name carries (`clip124.mp4`) at 24 fps, or at the rate
    it names too (`clip310at60.mp4`)."""
    monkeypatch.setattr(
        dw.probe_paths,
        "resolve_probe_path",
        lambda value, base_dir, what="": value if isinstance(value, str) else None,
    )

    def probe(path):
        found = re.search(r"clip(\d+)(?:at(\d+))?", str(path))
        if not found:
            return None
        return {
            "kind": "video",
            "frame_count": int(found.group(1)),
            "fps": float(found.group(2) or 24),
        }

    monkeypatch.setattr(dw.media, "probe_metadata", probe)
    return probe


def template():
    return json.loads(TEMPLATE.read_text())


def with_video(*sources, width=960, height=544, frames=124, extra=()):
    definition = template()
    definition["variables"].update(width=width, height=height, num_frames=frames)
    arguments = definition["steps"][0]["pipeline"]["arguments"]
    # the VRAM projection reads the definition as it will run, substituted
    arguments.update(width=width, height=height, num_frames=frames)
    references = arguments["references"]
    references[:] = (
        [{"reference_type": VIDEO, "from_file": source} for source in sources]
        + list(extra)
        + references
    )
    return definition


def errors(definition, probe):
    return vram_estimate_errors(definition, probe=probe)


class TestVram:
    def test_a_whole_clip_at_the_big_canvas_is_flagged(self, readable_clips):
        found = errors(
            with_video("clip124.mp4", width=1344, height=768), readable_clips
        )
        assert found and "video reference 124 frames" in found[0]["message"]

    def test_a_whole_clip_at_the_small_canvas_passes(self, readable_clips):
        assert not errors(with_video("clip124.mp4"), readable_clips)

    def test_a_22_frame_window_at_the_big_canvas_passes(self, readable_clips):
        definition = with_video("clip22.mp4", width=1344, height=768)
        assert not errors(definition, readable_clips)

    def test_several_video_references_sum(self, readable_clips):
        one = required_vram_gb(with_video("clip22.mp4"), probe=readable_clips)[0]
        two = required_vram_gb(
            with_video("clip22.mp4", "clip22.mp4"), probe=readable_clips
        )[0]
        base = required_vram_gb(with_video(), probe=readable_clips)[0]
        assert two - base == pytest.approx(2 * (one - base))

    def test_an_unreadable_length_is_not_charged(self, readable_clips):
        definition = with_video(
            "previous_result:missing", width=1344, height=768, frames=124
        )
        for reference in definition["steps"][0]["pipeline"]["arguments"]["references"]:
            if reference.get("from_file") == "previous_result:missing":
                reference.pop("from_file")
                reference["from_previous_result"] = "missing"
        assert not errors(definition, readable_clips)

    def test_an_image_reference_is_not_charged_by_length(self, readable_clips):
        definition = with_video(width=1344, height=768)
        definition["steps"][0]["pipeline"]["arguments"]["references"].append(
            {"reference_type": IMAGE, "from_file": "still124.png"}
        )
        base = required_vram_gb(
            with_video(width=1344, height=768), probe=readable_clips
        )
        grown = required_vram_gb(definition, probe=readable_clips)
        assert grown[0] - base[0] == pytest.approx(1.0)

    def test_the_reader_lists_video_references_only(self, readable_clips):
        definition = with_video("clip22.mp4")
        step = definition["steps"][0]
        assert video_reference_frames(
            step["pipeline"], definition["steps"], None, readable_clips
        ) == [22]

    def test_a_60_fps_clip_is_charged_as_the_frames_h3_resamples_it_to(
        self, readable_clips
    ):
        """0.21.0 review: 5.17 s is 124 frames at the pipeline's 24 fps
        whatever rate the file carries; 310 raw frames were refused."""
        fast = with_video("clip310at60.mp4")
        assert not errors(fast, readable_clips)
        assert required_vram_gb(fast, probe=readable_clips) == required_vram_gb(
            with_video("clip124.mp4"), probe=readable_clips
        )

    def test_the_reader_counts_at_the_pipeline_rate(self, readable_clips):
        """0.21.0 review: a faster file counts fewer frames, a slower one more."""
        for source, counted in (("clip310at60.mp4", 124), ("clip62at12.mp4", 124)):
            definition = with_video(source)
            assert video_reference_frames(
                definition["steps"][0]["pipeline"],
                definition["steps"],
                None,
                readable_clips,
            ) == [counted]


def driven(per_step=False):
    """The template with its video reference a variable (null: no reference,
    as the figure was measured), the way a catalog template offers one.
    Without its `per_step` (#1908) unless asked: these pin the whole-job
    rule, which every other `video_reference_exponent` workflow is priced by."""
    definition = with_video("variable:clip")
    definition["variables"]["clip"] = None
    if not per_step:
        del definition["cost"][0]["per_step"]
    return definition


def quote(definition, clip=None):
    variables = {**definition["variables"], "clip": clip}
    return _own_price(definition, {"variables": variables}, {}, "cuda", {})


class TestCost:
    def test_the_template_declares_the_exponent(self):
        assert declared_reference_exponent(template()) == 2.0
        assert declared_reference_exponent({"cost": [{"minutes": 1}]}) is None

    def test_a_whole_clip_prices_near_the_measured_4_4x(self):
        plain = quote(driven())["minutes"]
        price = quote(driven(), "clip124.mp4")
        assert price["minutes"] / plain == pytest.approx(4.0, abs=0.1)
        assert "video reference 124 of 124 frames" in price["scaled"]

    def test_a_60_fps_clip_prices_as_the_same_seconds_at_24(self):
        """0.21.0 review: 310 frames at 60 fps quoted x12.25, not x4."""
        plain = quote(driven())["minutes"]
        price = quote(driven(), "clip310at60.mp4")
        assert price["minutes"] / plain == pytest.approx(4.0, abs=0.1)
        assert "video reference 124 of 124 frames" in price["scaled"]

    def test_a_22_frame_window_prices_near_the_measured_1_35x(self):
        plain = quote(driven())["minutes"]
        window = quote(driven(), "clip22.mp4")["minutes"]
        assert window / plain == pytest.approx(1.39, abs=0.05)

    def test_the_fixed_share_is_not_multiplied(self):
        definition = driven()
        definition["cost"][0]["fixed_minutes"] = 2.0
        plain = quote(definition)["minutes"]
        whole = quote(definition, "clip124.mp4")["minutes"]
        assert whole == pytest.approx(2.0 + (plain - 2.0) * 4.0, rel=0.03)

    def test_a_per_step_price_multiplies_its_passes_not_its_setup(self):
        """#1908: the declared per-step price was fitted without a video
        reference, so the clip's rule multiplies the passes, never setup_s.
        The unmultiplied baseline is the same clip with no exponent: a video
        reference is priced by the exponent alone, never as a counted
        reference (#2000)."""
        definition = driven(per_step=True)
        setup = definition["cost"][0]["per_step"]["setup_s"] / 60.0
        whole = quote(definition, "clip124.mp4")
        del definition["cost"][0]["video_reference_exponent"]
        plain = quote(definition, "clip124.mp4")
        assert plain["basis"] == whole["basis"] == "derived"
        assert whole["minutes"] - setup == pytest.approx(
            (plain["minutes"] - setup) * 4.0, rel=0.03
        )
        assert "video reference 124 of 124 frames" in whole["scaled"]

    def test_dropping_the_default_clip_labels_the_factor_applied(self):
        """#1958: x0.25 printed as x0.2, after a double space."""
        definition = driven()
        definition["variables"]["clip"] = "clip124.mp4"
        plain = quote(definition, "clip124.mp4")["minutes"]
        price = quote(definition, None)
        assert price["minutes"] / plain == pytest.approx(0.25, abs=0.01)
        assert "min: no video reference of known length (x0.25, " in price["scaled"]

    def test_without_a_declared_exponent_a_video_reference_is_not_priced(self):
        definition = driven()
        del definition["cost"][0]["video_reference_exponent"]
        assert quote(definition, "clip124.mp4")["minutes"] == pytest.approx(
            quote(definition)["minutes"]
        )

    def test_an_unreadable_clip_is_priced_as_the_template(self):
        definition = driven()
        assert quote(definition, "other.mp4")["minutes"] == pytest.approx(
            quote(definition)["minutes"]
        )

    def test_an_inline_copy_with_a_clip_is_priced_against_the_template(self):
        ratio, reason = reference_scaling(
            template(), None, with_video("clip124.mp4"), None, template()
        )
        assert ratio == pytest.approx(4.0, abs=0.1)
        assert "video reference" in reason
        none, _ = reference_scaling(template(), None, template(), None, template())
        assert none == 1.0


def with_trim_window(num_frames=22, source="clip124.mp4", **trim):
    """The inline copy `cuts.md` recommends: the reference is a `trim_video`
    task step's result, a step `pipeline_steps` does not list."""
    definition = with_video(source)
    pipeline = definition["steps"][0]
    reference = pipeline["pipeline"]["arguments"]["references"][0]
    del reference["from_file"]
    reference["from_previous_result"] = "window"
    definition["steps"].insert(
        0,
        {
            "name": "window",
            "task": {
                "command": "trim_video",
                "arguments": {
                    "video": source,
                    "start_frame": 0,
                    "num_frames": num_frames,
                    **trim,
                },
            },
        },
    )
    return definition


class TestTrimWindow:
    def test_a_trim_video_window_is_priced_by_its_length(self):
        ratio, reason = reference_scaling(
            template(), None, with_trim_window(22), None, template()
        )
        assert ratio == pytest.approx(1.39, abs=0.05)
        assert "22 of 124 frames" in reason

    def test_a_window_of_a_60_fps_file_is_priced_at_the_pipeline_rate(self):
        """0.21.0 review: 55 frames of a 60 fps file are 22 at 24 fps."""
        ratio, reason = reference_scaling(
            template(), None, with_trim_window(55, "clip310at60.mp4"), None, template()
        )
        assert ratio == pytest.approx(1.39, abs=0.05)
        assert "22 of 124 frames" in reason

    def test_the_trims_own_fps_is_the_rate_its_window_is_counted_at(self):
        """0.21.0 review: `trim_video`'s `fps` is the rate its result
        carries, whatever the source file says."""
        _, reason = reference_scaling(
            template(), None, with_trim_window(11, fps=12), None, template()
        )
        assert "22 of 124 frames" in reason

    def test_a_donor_without_its_own_exponent_is_priced_by_the_steps_donor(self):
        # replace-performer, the donor the 1344x768 canvas inherits from
        donor = json.loads((TEMPLATE.parent / "replace-performer.json").read_text())
        assert declared_reference_exponent(donor) == 2.0


class TestEveryH3TemplateWithAVideoReferenceDeclaresTheExponent:
    """#1537: composable-references took a whole-clip reference with no
    exponent, so its estimate quoted ~4x low."""

    ROOT = TEMPLATE.parent

    # reference-to-video takes its clip through a typed reference too, but
    # names none by default, so it is listed rather than found
    NAMED = {"reference-to-video.json"}

    def takes_video_reference(self, path):
        return path.name in self.NAMED or "MiniMaxH3VideoReference" in path.read_text()

    def test_the_pin_sees_the_templates_that_take_one(self):
        names = {
            p.name for p in self.ROOT.glob("*.json") if self.takes_video_reference(p)
        }
        assert {"reference-to-video.json", "composable-references.json"} <= names

    def test_each_declares_it(self):
        missing = [
            p.name
            for p in sorted(self.ROOT.glob("*.json"))
            if self.takes_video_reference(p)
            and declared_reference_exponent(json.loads(p.read_text())) is None
        ]
        assert not missing

    def test_composable_references_quotes_a_whole_clip_near_4x(self):
        definition = json.loads((self.ROOT / "composable-references.json").read_text())
        definition["variables"]["motion"] = None

        def price(clip):
            variables = {**definition["variables"], "motion": clip}
            return _own_price(definition, {"variables": variables}, {}, "cuda", {})

        ratio = price("clip124.mp4")["minutes"] / price(None)["minutes"]
        assert ratio == pytest.approx(4.0, abs=0.2)


class TestComposableReferencesVram:
    """#1798: the template that takes a video reference declared no per-voxel
    term for it, and it is also the ceiling an inline ref2va step inherits."""

    PATH = TEMPLATE.parent / "composable-references.json"

    def arguments(self, clip, width=1344, height=768):
        return {"motion": clip, "width": width, "height": height}

    def substituted(self, clip):
        definition = json.loads(self.PATH.read_text())
        definition["variables"].update(self.arguments(clip))
        step = definition["steps"][0]["pipeline"]["arguments"]
        step.update(width=1344, height=768, num_frames=124)
        step["references"][1]["from_file"] = clip
        return definition

    def test_the_template_flags_a_whole_clip_at_the_big_canvas(self, readable_clips):
        found = errors(self.substituted("clip124.mp4"), readable_clips)
        assert found and "video reference 124 frames" in found[0]["message"]

    def test_the_template_passes_a_22_frame_window(self, readable_clips):
        assert not errors(self.substituted("clip22.mp4"), readable_clips)

    def test_an_inline_step_inherits_the_term(self, readable_clips):
        root = TEMPLATE.parents[2]
        catalog = [
            (str(p.relative_to(root).with_suffix("")), json.loads(p.read_text()))
            for p in sorted((root / "templates").rglob("*.json"))
        ]
        index = build_index(catalog)

        def warnings(clip):
            inline = self.substituted(clip)
            del inline["vram_estimate"], inline["cost"]
            return inherited_vram_warnings(
                inline,
                index,
                device_type="cuda",
                capacity_gb=23.6,
                probe=readable_clips,
            )

        (warning,) = warnings("clip124.mp4")
        assert "video reference 124 frames" in warning
        assert not warnings("clip22.mp4")


class TestPricedReferences:
    def test_a_set_video_reference_is_not_a_counted_reference(self):
        """#2000: one image plus one video, both with a source, count 1."""
        from dw.plan_pricing import _priced_references

        entries = [
            {"reference_type": IMAGE, "from_file": "a.png"},
            {"reference_type": VIDEO, "from_file": "clip124.mp4"},
        ]
        assert _priced_references(entries, {}) == 1

    def test_an_unresolved_type_still_counts(self):
        from dw.plan_pricing import _priced_references

        entries = [{"reference_type": "no.such.Type", "from_file": "a.png"}]
        assert _priced_references(entries, {}) == 1
