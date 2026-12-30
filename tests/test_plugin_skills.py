"""The dw plugin: skills that teach an agent to compose a model family's
workflows, kept true by tests rather than by memory.

A skill quotes catalog names and states numeric rules. Each name has to
resolve to a file, each number has to come from the library that enforces
it, and the plugin's version has to be the engine's - an installed skill is
matched to the server it was written against by that number.
"""

import copy
import glob
import inspect
import json
import os
import re
import shutil
from unittest.mock import patch

import pytest

from dw.schema import load_schema, validate_data
from tests.test_examples import REPO_ROOT

PLUGIN_DIR = os.path.join(REPO_ROOT, "plugins", "dw")
# The skills-only plugin for a machine that reaches dw over HTTP (#1914): no
# MCP server, and dw's skills through a relative symlink
REMOTE_PLUGIN_DIR = os.path.join(REPO_ROOT, "plugins", "dw-remote")


def intents_evidence(family, row):
    """The evidence entry for one `intents.md` table line: the record behind a
    row is held in tests/intents_evidence.json, never in the shipped index
    (#1779)."""
    with open(
        os.path.join(REPO_ROOT, "tests", "intents_evidence.json"), encoding="utf-8"
    ) as handle:
        evidence = json.load(handle)
    return evidence[family][row.strip().strip("|").split("|")[0].strip()]


SKILLS = sorted(glob.glob(os.path.join(PLUGIN_DIR, "skills", "*", "SKILL.md")))
SKILL_SIZE_LIMIT = 12 * 1024

CATALOG_NAME = re.compile(r"`((?:templates|models)/[A-Za-z0-9_./-]+)`")
REFERENCE_LINK = re.compile(r"`(references/[A-Za-z0-9_.-]+\.md)`")


def skill_body(path):
    """SKILL.md alone - what loads whenever the skill triggers."""
    return open(path, encoding="utf-8").read()


def skill_references(path):
    """The files beside a skill that it sends an agent to read on demand."""
    folder = os.path.join(os.path.dirname(path), "references")
    return sorted(glob.glob(os.path.join(folder, "*.md")))


def skill_text(path):
    """A skill and its references, so a rule moved out of SKILL.md is still
    held to the library that enforces it."""
    parts = [skill_body(path)]
    parts += [open(ref, encoding="utf-8").read() for ref in skill_references(path)]
    return "\n".join(parts)


def frontmatter(text):
    """The YAML block between the leading '---' lines, as a dict of the
    top-level 'key: value' pairs (the two the plugin format needs)."""
    assert text.startswith("---\n"), "a skill begins with frontmatter"
    end = text.index("\n---", 4)
    fields = {}
    for line in text[4:end].splitlines():
        if ":" in line and not line.startswith(" "):
            key, value = line.split(":", 1)
            fields[key.strip()] = value.strip().strip('"')
    return fields


def _pyproject_version():
    text = open(os.path.join(REPO_ROOT, "pyproject.toml"), encoding="utf-8").read()
    return re.search(r'^version = "(.*)"$', text, re.M).group(1)


def test_the_plugin_declares_the_dw_server_at_the_stable_shim_path():
    with open(os.path.join(PLUGIN_DIR, ".mcp.json"), encoding="utf-8") as f:
        servers = json.load(f)["mcpServers"]
    assert set(servers) == {"dw"}
    # Not ${HOME}: Windows does not set it, and Claude Code then refuses the
    # server ("Missing environment variables: HOME")
    assert servers["dw"]["command"] == "${CLAUDE_PLUGIN_ROOT}/bin/dw-mcp"
    posix = os.path.join(PLUGIN_DIR, "bin", "dw-mcp")
    assert os.access(posix, os.X_OK)
    with open(posix, encoding="utf-8") as f:
        assert '"$HOME/.local/share/diffusers-workflow/bin/dw-mcp" "$@"' in f.read()
    with open(posix + ".cmd", encoding="utf-8") as f:
        assert (
            '"%USERPROFILE%\\.local\\share\\diffusers-workflow\\bin\\dw-mcp.exe" %*'
            in f.read()
        )


def test_the_marketplace_names_both_plugins():
    manifest = json.load(
        open(
            os.path.join(REPO_ROOT, ".claude-plugin", "marketplace.json"),
            encoding="utf-8",
        )
    )

    assert manifest["name"] == "diffusers-workflow"
    sources = {p["name"]: p["source"] for p in manifest["plugins"]}
    assert sources == {"dw": "./plugins/dw", "dw-remote": "./plugins/dw-remote"}
    (remote,) = [p for p in manifest["plugins"] if p["name"] == "dw-remote"]
    assert "skills only; pair with an HTTP `dw` registration" in remote["description"]


def _remote_manifest():
    with open(
        os.path.join(REMOTE_PLUGIN_DIR, ".claude-plugin", "plugin.json"),
        encoding="utf-8",
    ) as f:
        return json.load(f)


def test_dw_remote_declares_no_mcp_server():
    """A laptop with no local install can start no stdio server; a declared
    one fails before any skill loads (#1914). Neither a `.mcp.json` nor the
    manifest's `mcpServers` may bring one in."""
    assert not os.path.lexists(os.path.join(REMOTE_PLUGIN_DIR, ".mcp.json"))
    manifest = _remote_manifest()
    assert manifest["name"] == "dw-remote"
    assert "mcpServers" not in manifest


def test_dw_remote_skills_are_dws_through_a_relative_symlink():
    """The skills exist once: a relative link, so it holds in any checkout
    and in the copy Claude Code makes of the marketplace."""
    link = os.path.join(REMOTE_PLUGIN_DIR, "skills")
    assert os.path.islink(link)
    assert os.readlink(link) == os.path.join("..", "dw", "skills")
    assert os.path.realpath(link) == os.path.realpath(
        os.path.join(PLUGIN_DIR, "skills")
    )


def test_dw_remote_version_is_dws_and_the_engines():
    assert _remote_manifest()["version"] == _plugin_version() == _pyproject_version()


def test_dw_remote_describes_itself_alike_in_marketplace_and_manifest():
    with open(
        os.path.join(REPO_ROOT, ".claude-plugin", "marketplace.json"),
        encoding="utf-8",
    ) as f:
        marketplace = json.load(f)
    entry = next(p for p in marketplace["plugins"] if p["name"] == "dw-remote")
    assert _remote_manifest()["description"] == entry["description"]


def test_the_skill_checks_count_each_skill_once():
    """SKILLS globs plugins/dw only, so the link through dw-remote never
    doubles a skill (or a count like the eleven server-first skills)."""
    assert len(SKILLS) == len(set(SKILLS))
    assert len({os.path.realpath(p) for p in SKILLS}) == len(SKILLS)
    assert all(os.path.commonpath([p, PLUGIN_DIR]) == PLUGIN_DIR for p in SKILLS), (
        "every skill is read from plugins/dw, never through dw-remote"
    )


def test_the_plugin_version_is_the_engine_version():
    """An installed plugin is matched to the engine it was written against by
    this number, so the release script bumps both in one commit."""
    import json

    plugin = json.load(
        open(
            os.path.join(PLUGIN_DIR, ".claude-plugin", "plugin.json"), encoding="utf-8"
        )
    )

    assert plugin["name"] == "dw"
    assert plugin["version"] == _pyproject_version()


def test_there_are_skills():
    assert SKILLS, "the plugin ships at least one skill"


# The line a skill states the dw release it was written for with, compared by
# the agent against get_server_info's `plugin.current_from` (#1535)
WRITTEN_FOR = re.compile(r"This skill is written for dw `([^`]+)`")
WRITTEN_FOR_LINE = (
    "This skill is written for dw `{version}`; `get_server_info`'s `plugin` "
    "says whether that is current."
)


def _plugin_version():
    with open(
        os.path.join(PLUGIN_DIR, ".claude-plugin", "plugin.json"), encoding="utf-8"
    ) as f:
        return json.load(f)["version"]


def _starts_at_get_server_info(text):
    """A skill whose first step calls get_server_info: its first numbered
    step under *Before anything*, or its first section's first sentence,
    read past the written-for line itself."""
    text = re.sub(r"^This skill is written for dw .*\n\n", "", text, flags=re.M)
    first_step = re.search(r"^(?:1\. |## 1\. .*\n\n)(.*)$", text, re.M)
    return bool(first_step) and first_step.group(1).startswith("`get_server_info`")


SERVER_FIRST_SKILLS = [
    path
    for path in SKILLS
    if _starts_at_get_server_info(open(path, encoding="utf-8").read())
]


def test_eleven_skills_start_at_get_server_info():
    """Every skill but cinematography, which makes no server call. A skill
    added without the first step, or with it, moves this count on purpose
    (choosing-a-model, #1724, made it eleven)."""
    names = sorted(os.path.basename(os.path.dirname(p)) for p in SERVER_FIRST_SKILLS)
    assert len(names) == 11, names
    assert "cinematography" not in names


@pytest.mark.parametrize(
    "path", SERVER_FIRST_SKILLS, ids=lambda p: os.path.basename(os.path.dirname(p))
)
def test_a_server_first_skill_states_the_plugin_version(path):
    text = open(path, encoding="utf-8").read()

    assert WRITTEN_FOR_LINE.format(version=_plugin_version()) in text
    assert WRITTEN_FOR.findall(text) == [_plugin_version()]


@pytest.mark.parametrize(
    "path", SKILLS, ids=lambda p: os.path.basename(os.path.dirname(p))
)
def test_a_stated_version_is_the_plugin_version(path):
    """No skill states a release other than plugin.json's."""
    stated = set(WRITTEN_FOR.findall(open(path, encoding="utf-8").read()))
    assert stated <= {_plugin_version()}


def test_release_sh_rewrites_the_written_for_lines(tmp_path):
    """The heredoc scripts/release.sh runs over the skills moves each line
    to the release being cut, and leaves the rest of the file alone."""
    import subprocess
    import sys

    script = open(
        os.path.join(REPO_ROOT, "scripts", "release.sh"), encoding="utf-8"
    ).read()
    heredoc = re.search(
        r'python3 - "\$version" \$skill_paths <<\'EOF\'\n(.*?)\nEOF\n', script, re.S
    )
    assert heredoc, "release.sh rewrites the skills' written-for lines"
    assert re.search(
        r"^skill_paths=\$\(ls plugins/dw/skills/\*/SKILL\.md\)$", script, re.M
    )
    # Both commits carry the skills along with the other version files, and
    # both plugin manifests are bumped (dw-remote's since #1914)
    assert script.count("$plugin_paths $skill_paths") == 3
    assert re.search(
        r'^plugin_paths="plugins/dw/\.claude-plugin/plugin\.json '
        r'plugins/dw-remote/\.claude-plugin/plugin\.json"$',
        script,
        re.M,
    )
    assert "for plugin_path in $plugin_paths; do" in script

    skill = tmp_path / "SKILL.md"
    before = "# x\n\n" + WRITTEN_FOR_LINE.format(version="0.9.0") + "\n\nrest `0.9.0`\n"
    skill.write_text(before, encoding="utf-8")
    untouched = tmp_path / "OTHER.md"
    untouched.write_text("no line here\n", encoding="utf-8")

    subprocess.run(
        [sys.executable, "-", "0.24.0", str(skill), str(untouched)],
        input=heredoc.group(1),
        text=True,
        check=True,
        capture_output=True,
    )

    assert skill.read_text(encoding="utf-8") == before.replace(
        "dw `0.9.0`", "dw `0.24.0`"
    )
    assert untouched.read_text(encoding="utf-8") == "no line here\n"


def test_each_description_opens_with_its_own_short_sentence():
    """Hermes Agent shows its model the first 60 characters of a description,
    cut at a word (57 kept at most), so what sets a skill apart comes first."""
    leads = set()
    for path in SKILLS:
        lead, _, rest = frontmatter(skill_body(path))["description"].partition(". ")
        assert len(lead) < 57 and rest.startswith("Use when "), path
        leads.add(lead)
    assert len(leads) == len(SKILLS) > 0


@pytest.mark.parametrize(
    "path", SKILLS, ids=lambda p: os.path.basename(os.path.dirname(p))
)
def test_a_skill_has_a_triggering_description_under_the_size_cap(path):
    """The cap is on SKILL.md, which loads every time the skill triggers;
    detail only some requests need goes in `references/`, read on demand."""
    text = skill_body(path)
    fields = frontmatter(text)

    assert fields["name"] == os.path.basename(os.path.dirname(path))
    assert "description" in fields and len(fields["description"]) > 40
    assert len(text.encode("utf-8")) <= SKILL_SIZE_LIMIT, (
        f"{path} is over {SKILL_SIZE_LIMIT} bytes"
    )


@pytest.mark.parametrize(
    "path", SKILLS, ids=lambda p: os.path.basename(os.path.dirname(p))
)
def test_a_skill_links_each_reference_and_each_link_resolves(path):
    """A reference no SKILL.md names is never read, and a link to a file that
    is not there sends the agent nowhere."""
    linked = set(REFERENCE_LINK.findall(skill_body(path)))
    shipped = {"references/" + os.path.basename(ref) for ref in skill_references(path)}

    assert linked == shipped, (
        f"{path}: linked but missing {sorted(linked - shipped)}, "
        f"shipped but never linked {sorted(shipped - linked)}"
    )


@pytest.mark.parametrize(
    "path", SKILLS, ids=lambda p: os.path.basename(os.path.dirname(p))
)
def test_every_catalog_name_a_skill_quotes_resolves(path):
    """A renamed template fails here rather than in a cold session."""
    names = CATALOG_NAME.findall(skill_text(path))

    assert names, f"{path} quotes no catalog names"
    for name in names:
        target = os.path.join(
            REPO_ROOT, "workflows", name.removesuffix(".json") + ".json"
        )
        assert os.path.isfile(target), (
            f"{path} quotes {name}, which is not a workflow ({target})"
        )


# The task commands a skill sends an agent to by name. A skill cannot be
# swept for these the way catalog names are - a backticked identifier may be
# a tool, a field or a task - so each one is listed here.
SKILL_TASKS = {
    "minimax-music3": ["attribute_voices"],
    "minimax-h3": ["join_into_song", "slice_audio", "normalize_audio", "pair_audio"],
    "script-to-video": ["concat_videos", "get_first_frame", "get_last_frame"],
    "series-episodes": ["apply_lut", "film_grain", "concat_videos", "loop_audio"],
    "long-form": ["pair_audio", "export_timeline", "split_takes", "find_loop_bed"],
}


@pytest.mark.parametrize(
    "skill,task",
    [(skill, task) for skill, tasks in SKILL_TASKS.items() for task in tasks],
)
def test_every_task_a_skill_names_is_in_list_tasks(skill, task):
    """A renamed task fails here rather than in a cold session."""
    from dw.introspection import list_tasks

    path = os.path.join(PLUGIN_DIR, "skills", skill, "SKILL.md")
    assert f"`{task}`" in skill_text(path)
    tasks = list_tasks()
    # get_first_frame and its kin are listed as video processors, not commands
    assert task in tasks["commands"] + tasks["video_processors"]


H3_SKILL = os.path.join(PLUGIN_DIR, "skills", "minimax-h3", "SKILL.md")


class TestMiniMaxH3Skill:
    """The numbers the H3 skill states come from the diffusers modular
    pipeline that enforces them, so a library change fails here."""

    def test_the_frame_rule_and_bounds_are_the_pipeline_s(self):
        import inspect

        from diffusers.modular_pipelines.minimax_h3 import (
            before_encoder,
            modular_pipeline,
        )

        text = skill_text(H3_SKILL)
        assert "17n + 5" in text or "17 * n + 5" in text
        assert "17 * n + 5" in inspect.getsource(before_encoder)
        assert modular_pipeline.MINIMAX_H3_FPS == 24 and "24 fps" in text
        # 124 and 345 are the smallest and largest 17n + 5 inside 5 to 15 seconds at 24 fps
        assert "124" in text and "345" in text
        # min_duration/max_duration are instance properties on MiniMaxH3ModularPipeline, so
        # the window is pinned by the check that reads them rather than by their values
        assert (
            "min_duration <= duration <= components.max_duration"
            in inspect.getsource(before_encoder)
        )
        assert (
            124 / modular_pipeline.MINIMAX_H3_FPS >= 5
            and 345 / modular_pipeline.MINIMAX_H3_FPS <= 15
        )

    def test_the_denoise_step_count_is_the_scheduler_s(self):
        """#110: `denoise_total_steps` comes back one less than the
        `num_inference_steps` asked for, on every H3 run. Not a dropped step
        and not an off-by-one in our progress reporting - MiniMaxH3Scheduler
        counts sigma grid points with the terminal zero among them, so the
        schedule it builds evaluates the model N-1 times, and the bar we
        report is `len(scheduler.timesteps)`. Pinned here because from
        outside the two are indistinguishable, which is what got it filed.
        """
        from diffusers import MiniMaxH3Scheduler

        scheduler = MiniMaxH3Scheduler(shift=12.0)
        for requested, evaluations in ((5, 4), (9, 8), (20, 19)):
            scheduler.set_timesteps(requested)
            assert len(scheduler.timesteps) == evaluations

        text = skill_text(H3_SKILL)
        # The 4-step default since 2026-10-10
        assert "denoise_total_steps" in text and "reports 4" in text

    def test_pika_flex_runs_six_passes_and_takes_no_steps(self):
        """#1344: Pika H3 Flex is the carve-out from the N-1 rule above. Its
        blocks run a fixed `denoising_step_list` (7 points, 6 passes) and take
        no `num_inference_steps` or shift, so the skill must say so and every
        pika-h3 template must carry the pipeline's own list and no steps."""
        import inspect

        from diffusers.modular_pipelines.pika_h3_flex import before_denoise

        step_list = [1000, 750, 500, 250, 100, 40, 0]
        assert f'ConfigSpec("denoising_step_list", {step_list})' in inspect.getsource(
            before_denoise
        )

        skill = open(H3_SKILL, encoding="utf-8").read()
        assert "references/pika-flex.md" in skill
        pika = open(
            os.path.join(os.path.dirname(H3_SKILL), "references", "pika-flex.md"),
            encoding="utf-8",
        ).read()
        assert "6 passes" in pika and "no `num_inference_steps`" in pika
        assert str(step_list) in pika

        templates = glob.glob(
            os.path.join(REPO_ROOT, "workflows", "templates", "pika-h3", "*.json")
        )
        assert templates
        for path in templates:
            with open(path, encoding="utf-8") as f:
                workflow = json.load(f)
            assert "num_inference_steps" not in workflow.get("variables", {}), path
            for step in workflow["steps"]:
                pipeline = step.get("pipeline")
                if not pipeline:
                    continue
                configs = pipeline["configuration"]["configs"]
                assert configs["denoising_step_list"] == step_list, path
                assert len(step_list) - 1 == 6
                arguments = pipeline.get("arguments", {})
                for key in (
                    "num_inference_steps",
                    "shift",
                    "video_shift",
                    "audio_shift",
                ):
                    assert key not in arguments, (path, key)

    def test_the_canvas_rules_are_the_pipeline_s(self):
        import inspect

        from diffusers.modular_pipelines.minimax_h3 import (
            before_encoder,
            modular_pipeline,
        )

        text = skill_text(H3_SKILL)
        source = inspect.getsource(before_encoder)
        assert 'ConfigSpec("canvas_short_edge", 768)' in source and "768" in text
        assert "768 * 1344" in source and "1344" in text
        assert modular_pipeline.MINIMAX_H3_MIN_ASPECT_RATIO == 1 / 4
        assert modular_pipeline.MINIMAX_H3_MAX_ASPECT_RATIO == 4
        assert "1:4" in text and "4:1" in text
        assert "multiples of 32" in text

    def test_the_reference_and_audio_limits_are_the_pipeline_s(self):
        import inspect

        from diffusers.modular_pipelines.minimax_h3 import modular_pipeline
        from diffusers.modular_pipelines.minimax_h3.before_encoder import (
            MiniMaxH3Ref2VASetupStep,
        )

        text = skill_text(H3_SKILL)
        limits = inspect.signature(MiniMaxH3Ref2VASetupStep.__init__).parameters
        assert limits["max_images"].default == 9 and "9 images" in text
        assert limits["max_videos"].default == 3 and "3 videos" in text
        assert limits["max_audios"].default == 3 and "3 audio clips" in text
        assert limits["max_references"].default == 12 and "12 files" in text
        # the 32 kHz rate is the audio VAE's, with this literal as the fallback
        assert "return 32000" in inspect.getsource(modular_pipeline)
        assert (
            modular_pipeline.MINIMAX_H3_AUDIO_CHANNELS == 2 and "32 kHz stereo" in text
        )
        assert "audio can" in text and "never be the only reference" in text

    def test_the_checkpoint_coupling_is_stated(self):
        """A checkpoint comes with its canvas, its shift and its alpha.

        Six reference-only templates used to carry no LoRA and run 20 steps,
        because the only turbo LoRA was distilled against the base transformer
        while they load the reference one. A Ref2VA turbo LoRA ended that
        (#149), and the skill has to say what now goes with what - the
        2026-09-08 drill caught it saying 20 for storyboard, and a wrong shift
        or alpha is the same class of error with no error message.
        """
        import json

        text = skill_text(H3_SKILL)
        assert "Never put an FL2VA LoRA on a reference template" in text
        assert "video_shift" in text and "lora_alpha" in text
        assert "alpha 128" not in text
        assert "alpha unset" in text

        for name in (
            "storyboard",
            "dialogue-short",
            "music-video",
            "chain-matched-and-aligned",
            "reference-to-video",
            "composable-references",
            "voice-timbre-reference",
            "generated-subject-reference",
            "chain-matched-to-audio",
            "chain-video-continuity",
        ):
            path = os.path.join(
                REPO_ROOT, "workflows", "templates", "minimax", name + ".json"
            )
            spec = open(path, encoding="utf-8").read()
            definition = json.loads(spec)
            assert "ref2v" in definition["variables"]["lora_weight_name"], name
            assert definition["variables"]["num_inference_steps"] == 9, name
            assert definition["variables"]["video_shift"] == 12.0, name

    def test_the_768p_path_is_offered_and_its_numbers_are_right(self):
        """The three that move together, on the one template that differs."""
        import json

        text = skill_text(H3_SKILL)
        assert "video-with-audio-768p" in text

        path = os.path.join(
            REPO_ROOT,
            "workflows",
            "templates",
            "minimax",
            "video-with-audio-768p.json",
        )
        variables = json.load(open(path, encoding="utf-8"))["variables"]
        assert variables["width"] == 1344 and variables["height"] == 768
        assert variables["video_shift"] == 6.0
        assert variables["audio_shift"] == 3.0
        assert variables["lora_alpha"] is None
        # The 4-step v1.2 file, trained at 768p (2026-10-10)
        assert variables["num_inference_steps"] == 5
        assert "768p" in variables["lora_weight_name"]

    def test_the_skill_defers_prompt_format_to_minimax(self):
        text = skill_text(H3_SKILL)
        assert "h3-prompt-writing" in text
        assert "npx skills add MiniMax-AI/MiniMax-H3 --skill h3-prompt-writing" in text
        assert "VIDEO_PROMPT_WRITING_GUIDE_base_en.md" in text
        assert "VIDEO_PROMPT_WRITING_GUIDE_ref_en.md" in text
        assert "`templates/minimax/enhance-prompt`" in text
        # no transcription of the format: none of its section labels appear as instructions
        assert "retention_analysis:" not in text

    def test_the_skill_starts_with_the_server(self):
        text = skill_text(H3_SKILL)
        assert text.index("get_server_info") < text.index("templates/minimax/")

    def test_the_cuts_templates_are_described_as_list_driven(self):
        """Both cut templates take one 'shots' list; the skill says what an
        entry carries, so an agent writes entries rather than the shot_N_*
        arguments T005 and this rewrite removed."""
        import json

        text = skill_text(H3_SKILL)
        assert "`shots`" in text
        assert "shot_1_" not in text and "shot_2_" not in text
        for name, fields in (
            ("dialogue-short", {"name", "prompt", "references", "num_frames"}),
            (
                "music-video",
                {
                    "name",
                    "prompt",
                    "start_frame",
                    "num_frames",
                    "lead_frames",
                    "cut_frames",
                },
            ),
        ):
            path = os.path.join(
                REPO_ROOT, "workflows", "templates", "minimax", name + ".json"
            )
            with open(path, encoding="utf-8") as f:
                spec = json.load(f)
            entries = spec["variables"]["shots"]
            assert all(set(entry) == fields for entry in entries), name
            for field in fields:
                assert f"`{field}`" in text, f"the skill does not name {field}"
        # cost: the listing's per_entry block when present, the honest
        # fallback when it is not
        assert "`per_entry`" in text
        assert "`lists`" in text

    def test_the_768p_ref2va_tradeoff_points_at_the_recipes_guide(self):
        """Ref2VA reaches 1344x768 too (field report #484 item 6), but the
        skill's byte cap can't hold the long-form trade-off - it has to
        point at the recipes guide, and the guide has to actually say it.

        No diffusers symbol enforces these figures (they're a measured
        field report, not a library constant), so this pins the literal
        numbers directly rather than deriving them.
        """
        text = skill_text(H3_SKILL)
        assert "1344x768" in text
        assert "`recipes` guide" in text and "MiniMax-H3" in text

        from dw.server.guides import get_guide

        guide = get_guide("recipes", section="MiniMax-H3")["content"]
        assert "1344x768" in guide
        assert "175" in guide and "17n+5" in guide
        assert "31 minutes" in guide

    def test_the_guides_argument_is_offered_and_its_numbers_are_the_engine_s(self):
        """#648: an agent working from the skill alone has to find `guides`.
        The limit and the frame step come from the guide layout that
        enforces them, and the section the skill points at has to exist."""
        from dw.pipeline_processors.h3_rules import GUIDE_FRAMES_PER_CHUNK, GUIDE_LIMIT
        from dw.server.guides import get_guide

        body = skill_body(H3_SKILL)
        section = "H3: holding a clip with `guides`"
        assert "`guides`" in body
        assert f'section="{section}"' in body
        assert f"up to {GUIDE_LIMIT} clips" in body
        # the chain adds a guide at frame 0, so one fewer of the caller's own
        assert f"{GUIDE_LIMIT - 1} on a guide chain" in " ".join(body.split())
        assert f"multiple of {GUIDE_FRAMES_PER_CHUNK}" in body
        assert "`guides`" in get_guide("workflows", section=section)["content"]
        # C-F301: a full-length guide copies the take, so the skill must not
        # offer guides as a restyle
        assert "restyle a take" not in body
        assert "does not restyle" in " ".join(body.split())

    def test_the_guide_chain_lengths_the_skill_offers_are_the_engines(self):
        """Review 2026-10-07: `guide_frames` 22 or 39 is hand-written in the
        skill; the engine's GUIDE_CHAIN_FRAMES is the rule it must match."""
        from dw.pipeline_processors.h3_chain_rules import GUIDE_CHAIN_FRAMES

        body = " ".join(skill_body(H3_SKILL).split())
        offered = " or ".join(str(frames) for frames in GUIDE_CHAIN_FRAMES)
        assert f"`guide_frames` {offered}" in body

    def test_the_dialogue_into_a_song_recipe_is_the_task_s_and_the_guide_s(self):
        """#514: the skill states the recipe in brief and points at the
        `workflows` guide for the worked tail. The parameter names are
        join_into_song's own, the -3 dBFS is music-video's `balanced` step,
        and the guide's tail validates as a workflow, so a rename or a
        re-level fails here rather than in a session following the text."""
        from dw.server.guides import get_guide
        from dw.tasks.join_into_song import join_into_song
        from dw.workflow import Workflow

        text = skill_text(H3_SKILL)
        parameters = inspect.signature(join_into_song).parameters
        for name in ("cue_seconds", "song_shots", "song"):
            assert name in parameters
            assert f"`{name}`" in text

        path = os.path.join(
            REPO_ROOT, "workflows", "templates", "minimax", "music-video.json"
        )
        steps = json.load(open(path, encoding="utf-8"))["steps"]
        (balanced,) = [step for step in steps if step["name"] == "balanced"]
        assert balanced["task"]["arguments"]["peak_dbfs"] == -3.0
        assert "-3 dBFS" in text

        section = "A spoken scene breaking into a song"
        assert f'"{section}"' in text
        guide = get_guide("workflows", section=section)["content"]
        for word in (
            "`join_into_song`",
            "`cue_seconds`",
            "`slice_audio`",
            "`normalize_audio`",
            "`pair_audio`",
            "-3 dBFS",
        ):
            assert word in guide

        (tail,) = re.findall(r"```json\n(.*?)```", guide, re.DOTALL)
        definition = {"id": "number", "steps": json.loads(f"[{tail}]")}
        (normalize,) = [
            step
            for step in definition["steps"]
            if step["task"]["command"] == "normalize_audio"
        ]
        assert normalize["task"]["arguments"]["peak_dbfs"] == -3.0
        workflow = Workflow(definition, REPO_ROOT, os.path.join(REPO_ROOT, "n.json"))
        assert workflow.validation_errors() == []

    def test_the_locked_frame_lip_sync_recipe_names_real_task_types(self):
        """#985: a locked frame that lip-syncs is FL2VA with the song held,
        which keeps the pixels; #852's Ref2VA with a first-frame keyframe and
        the song held is the fallback. "FL2VA takes no audio" was false as
        stated, and stays out. The task types are MiniMax's, which the
        built-in Context-IR enhancer teaches, and `hold_audio` is the argument
        music-video's ref2va step takes, so a rename of either fails here."""
        body = " ".join(skill_body(H3_SKILL).split())
        assert "FL2VA takes no audio" not in body
        assert (
            "FL2VA with the song held by `hold_audio` keeps the first frame's pixels"
            in body
        )
        task = "[keyframe completion + audio reuse]"
        assert f"Fallback: Ref2VA `{task}`" in body
        assert "`hold_audio`" in body

        enhancer = os.path.join(REPO_ROOT, "dw", "workflows", "h3_context_ir.json")
        system_prompt = open(enhancer, encoding="utf-8").read()
        for name in ("keyframe completion", "audio reuse"):
            assert name in system_prompt

        path = os.path.join(
            REPO_ROOT, "workflows", "templates", "minimax", "music-video.json"
        )
        steps = json.load(open(path, encoding="utf-8"))["steps"]
        assert any(
            step.get("pipeline", {})
            .get("from_pretrained_arguments", {})
            .get("workflow")
            == "ref2va"
            and "hold_audio" in step["pipeline"].get("arguments", {})
            for step in steps
        )

    def test_the_1344x768_reference_ceilings_are_the_templates_vram_estimate(self):
        """#479: `gb_per_reference` and the per-step projection moved the
        Ref2VA ceiling from one number (175 frames, unstated reference count)
        to one per reference count. Derived here from
        reference-to-video.json's own `vram_estimate`/`cost`/
        `variable_constraints` rather than hardcoded, so a recalibration of
        the template fails this rather than leaving the skill stale.
        """
        import json

        from dw.vram_estimate import required_gb

        path = os.path.join(
            REPO_ROOT, "workflows", "templates", "minimax", "reference-to-video.json"
        )
        definition = json.load(open(path, encoding="utf-8"))
        estimate = definition["vram_estimate"]
        (cost_entry,) = definition["cost"]
        # #1586: the gate holds a projection to what the card reports
        # (23.6 on a 3090), not the catalog's rounded-up 24, so the pin
        # derives the ceiling from the same figure
        capacity = min(cost_entry["vram_gb"], 23.6)
        constraint = definition["variable_constraints"]["num_frames"]
        width, height = 1344, 768

        def max_frames_for(references):
            best = None
            n = 0
            while True:
                frames = constraint["modulus"] * n + constraint["remainder"]
                if frames > constraint["max_frames"]:
                    return best
                if frames >= constraint["min_frames"]:
                    values = {"width": width, "height": height, "num_frames": frames}
                    if required_gb(estimate, values, references) <= capacity:
                        best = frames
                n += 1

        ceilings = {refs: max_frames_for(refs) for refs in (1, 2, 3, 4)}
        assert ceilings == {1: 243, 2: 209, 3: 175, 4: 141}

        text = skill_text(H3_SKILL)
        for frames in ceilings.values():
            assert str(frames) in text

    def test_the_regional_edit_branch_is_the_template_s_and_the_guide_s(self):
        """#1078: "fix one region of a good take" sends an agent to a template
        whose edit step the engine's own checks pass, at the strength and grain
        the guide measured."""
        from dw.hold_audio import (
            hold_audio_errors,
            mask_errors,
            refine_strength_errors,
        )
        from dw.pipeline_processors import h3_mask_cells

        text = skill_text(H3_SKILL)
        assert "`templates/minimax/regional-edit`" in text
        assert "`references/regional-edit.md`" in text
        with open(
            os.path.join(os.path.dirname(H3_SKILL), "references", "regional-edit.md")
        ) as f:
            reference = f.read()

        path = os.path.join(
            REPO_ROOT, "workflows", "templates", "minimax", "regional-edit.json"
        )
        with open(path) as f:
            template = json.load(f)
        variables = template["variables"]
        assert variables["refine_strength"] == 0.9
        # 5: the 4-step turbo file plus the terminal zero, the bands' step count
        assert variables["num_inference_steps"] == 5
        (step,) = template["steps"]
        pipeline = step["pipeline"]
        assert pipeline["from_pretrained_arguments"]["workflow"] == "t2va"
        arguments = pipeline["arguments"]
        assert arguments["source_video"] == "variable:source_video"
        assert arguments["mask_image"] == "variable:mask_image"
        assert arguments["hold_audio"] == "variable:source_video"
        assert arguments["refine_strength"] == "variable:refine_strength"

        # The engine's static checks on the substituted step: the arguments
        # rules pass (the placeholder assets are not on disk, so no probe)
        substituted = copy.deepcopy(template)
        for name, value in substituted["steps"][0]["pipeline"]["arguments"].items():
            if isinstance(value, str) and value.startswith("variable:"):
                substituted["steps"][0]["pipeline"]["arguments"][name] = variables[
                    value.removeprefix("variable:")
                ]
        assert mask_errors(substituted) == []
        assert refine_strength_errors(substituted) == []
        assert hold_audio_errors(substituted) == []

        # The bands and the grain are the guide's section, word for word
        guide = open(os.path.join(REPO_ROOT, "docs", "WORKFLOW_GUIDE.md")).read()
        section = guide.split("#### Choosing refine_strength for a regional edit")[1]
        section = section.split("\n#")[0]
        assert "seed 1062, 5 turbo steps" in section and "seed 1062" in reference
        assert "`video_shift` 6" in section and "`video_shift` 6" in reference
        for strength in ("0.85 or less", "| 0.9 |", "| 0.95 |", "| 1.0 |"):
            assert strength in section and strength in reference
        assert (
            "did not land below 1.0" in section
            and "did not land below 1.0" in reference
        )
        # Both wrap their prose, so the grain is matched with the lines joined
        assert "16 px times the patch size" in " ".join(guide.split())
        assert "16 px times the patch size" in " ".join(reference.split())
        assert "`16 * patch`" in inspect.getsource(h3_mask_cells)

    def test_no_reframe_template_is_named(self):
        """#1585: the H3 reframe template was withdrawn (#1066, Q6 route a):
        the skill points at crop or a native portrait re-render."""
        text = skill_text(H3_SKILL)
        assert "minimax/reframe" not in text
        assert 'mode: "crop"' in text
        assert not os.path.exists(
            os.path.join(REPO_ROOT, "workflows", "templates", "minimax", "reframe.json")
        )

    def _h3_reference(self, name):
        path = os.path.join(os.path.dirname(H3_SKILL), "references", name)
        return " ".join(open(path, encoding="utf-8").read().split())

    def test_the_band_probes_land_where_their_record_ruled(self):
        """#1528 stage B: the VRGDG band-video probes (#1561) were refuted
        (P1, P3, P4) or not settled (P2), so none is written as a rule. Each
        sits under the file's *Probed* heading and names the probe's issue; the
        record's path stays out of the shipped text (#1779)."""
        record = "docs/proposals/audits/2026-11-vrgdg-band-probes.md"
        assert os.path.isfile(os.path.join(REPO_ROOT, record))

        staging = self._h3_reference("staging.md")
        probed = staging[
            staging.index("## Probed and not a rule") : staging.index(
                "## Reported from outside"
            )
        ]
        assert "#1561" in probed and "docs/proposals" not in staging
        assert "Refuted (P1)" in probed and "exactly three people" in probed
        assert "Refuted, with a timing note (P3)" in probed
        assert "put the exit in its first half" in probed
        assert "Not settled (P2)" in probed and "Don's playback" in probed

        cuts = self._h3_reference("cuts.md")
        heading = "## Probed, not a rule: a silent player under a held sung slice"
        p4 = cuts[cuts.index(heading) : cuts.index("## Probed, not a rule: odd shots")]
        assert "#1561" in p4 and "P4" in p4 and "docs/proposals" not in cuts
        assert "needs no closed-lips sentence and no vocal-free slice" in p4
        # P4 didn't hold, so dialogue.md's silent-listener row stands without a
        # cross-reference and no vocal-free slice reaches the template
        with open(
            os.path.join(
                REPO_ROOT, "workflows", "templates", "minimax", "music-video.json"
            ),
            encoding="utf-8",
        ) as f:
            variables = json.load(f).get("variables", {})
        assert not [name for name in variables if "vocal" in name or "stem" in name]

    def test_the_outside_reported_list_names_its_source_and_is_unprobed(self):
        staging = self._h3_reference("staging.md")
        outside = staging[staging.index("## Reported from outside, not probed here") :]
        assert "vrgamegirl19/comfyui-vrgamedevgirl" in outside and "#1528" in outside
        assert "None of these is probed here" in outside
        assert "base H3 or a finetune" in outside
        # Every entry is worded as the outside run's report, never as our result
        entries = [e for e in outside.split(" - ")[1:]]
        assert len(entries) == 10
        assert all("they report" in e for e in entries)
        # The head-count wording goes beside placement, not instead of it
        rules = staging[: staging.index("## Probed and not a rule")]
        assert "beside that placement, never in place of it" in rules

    def test_head_counts_are_read_closer_than_the_staging_sheet(self):
        quality = self._h3_reference("quality-and-speed.md")
        judge = quality[
            quality.index("### 4. How to judge") : quality.index("### 5. Cost")
        ]
        assert "`get_output_frames(count=12)`" in judge
        line = judge[judge.index("Head counts") :]
        assert "`max_dimension`" in line and "`crop`" in line

    def test_a_same_seed_draft_does_not_vouch_for_the_final(self):
        """#1911: a 30-step final with its 12-step draft's exact arguments cut
        to a reference portrait. The references that say staging carries name
        the counter-sample and say to check the whole take, and "base step
        count doesn't" re-stage never stands unqualified again."""
        quality = self._h3_reference("quality-and-speed.md")
        staging = self._h3_reference("staging.md")
        long_form = _flat(
            _read(os.path.join(LONG_FORM_DIR, "references", "quality-and-speed.md"))
        )
        for text in (quality, staging, long_form):
            assert "#1911" in text
            assert "check the whole take" in text
        assert "base step count doesn't." not in quality
        assert "neither does base step count" not in quality
        # Every "doesn't move blocking" claim carries the #1911 qualifier in
        # its own sentence
        claim = "base step count doesn't move blocking"
        start = quality.find(claim)
        assert start != -1
        while start != -1:
            end = quality.find(". ", start)
            assert "#1911" in quality[start : end if end != -1 else None], quality[
                start : start + 200
            ]
            start = quality.find(claim, start + 1)
        approve = quality[
            quality.index("### 3. What to approve") : quality.index(
                "### 4. How to judge"
            )
        ]
        assert "re-roll the final's seed (the draft is spent) or drop a reference" in (
            approve
        )
        assert "don't hunt for an argument diff" in approve
        assert "`reference_leak`" in approve
        # The opening rate stays attributed to the opening, and the unprobed
        # 2-vs-3 re-run stays out of the probed section
        assert "about 1 in 25 for the opening" in staging
        probed = staging[
            staging.index("## Probed and not a rule") : staging.index(
                "## Reported from outside"
            )
        ]
        assert "#1911" not in probed
        assert "not a rule that 2 references are safer" in quality

    def test_the_lyric_hand_check_is_marked_outside_reported(self):
        cuts = self._h3_reference("cuts.md")
        assert "hand-check the plan's last lyric lines and any held note" in cuts
        start = cuts.index("hand-check the plan's last lyric lines")
        assert "Not probed here." in cuts[start : start + 400]


LTX_SKILL = os.path.join(PLUGIN_DIR, "skills", "ltx-2.5", "SKILL.md")


def _fenced_block_after(text, heading):
    """The first fenced code block after a markdown heading."""
    start = text.index(heading)
    open_fence = text.index("\n```", start)
    open_end = text.index("\n", open_fence + 1)
    close_fence = text.index("\n```", open_end)
    return text[open_end + 1 : close_fence]


class TestLtx25Skill:
    """The LTX-2.5 skill's numbers come from the pipeline that enforces them,
    and the one vendor text it quotes is the library's own constant."""

    def test_the_schedule_is_the_library_s(self):
        from diffusers.pipelines.ltx2.utils import (
            DISTILLED_SIGMA_VALUES,
            STAGE_2_DISTILLED_SIGMA_VALUES,
        )

        text = skill_text(LTX_SKILL)
        assert len(DISTILLED_SIGMA_VALUES) == 8 and "eight" in text
        assert len(STAGE_2_DISTILLED_SIGMA_VALUES) == 3 and "three" in text
        assert str(STAGE_2_DISTILLED_SIGMA_VALUES[0]) in text

    def test_the_size_and_frame_rules_are_the_pipeline_s(self):
        import inspect

        from diffusers.pipelines.ltx2 import pipeline_ltx2
        from diffusers.pipelines.ltx2.utils import MAX_CONDITIONING_FPS

        text = skill_text(LTX_SKILL)
        source = inspect.getsource(pipeline_ltx2)
        assert (
            "height % 32 != 0 or width % 32 != 0" in source
            and "multiples of 32" in text
        )
        assert "(num_frames - 1) // self.vae_temporal_compression_ratio + 1" in source
        assert "8k + 1" in text or "8n + 1" in text
        assert MAX_CONDITIONING_FPS == 60.0 and "60" in text

    def test_the_image_condition_crf_is_the_library_s(self):
        from diffusers.pipelines.ltx2.utils import LTX2_5_IMAGE_CRF

        assert LTX2_5_IMAGE_CRF == 18
        assert "CRF 18" in skill_text(LTX_SKILL)

    def test_the_quoted_caption_spec_is_the_library_constant(self):
        """The one vendor text the plugin carries, tied to the library that
        ships it so it cannot drift."""
        from diffusers.pipelines.ltx2.utils import LTX2_5_T2V_DEFAULT_SYSTEM_PROMPT

        quoted = _fenced_block_after(
            skill_text(LTX_SKILL), "## The trained caption spec"
        )

        assert " ".join(quoted.split()) == " ".join(
            LTX2_5_T2V_DEFAULT_SYSTEM_PROMPT.split()
        )

    def test_the_skill_starts_with_the_server(self):
        text = skill_text(LTX_SKILL)
        assert text.index("get_server_info") < text.index("templates/ltx2/")


KANDINSKY6_SKILL = os.path.join(PLUGIN_DIR, "skills", "kandinsky-6", "SKILL.md")


class TestClipUpscaleRoute:
    """An "upscale this clip 2x" routes to the faithful Kandinsky upscale, Don's
    pick by eye (#1938, bench/records/clip-upscale-ab.md); the LTX re-render
    stays named as the alternative that may redraw a face."""

    ROUTE = "templates/kandinsky6/upscale-clip"
    ALTERNATIVE = "templates/ltx2/upscale-clip"

    def _text(self, *parts):
        path = os.path.join(PLUGIN_DIR, "skills", *parts)
        return " ".join(open(path, encoding="utf-8").read().split())

    def test_repair_sends_upscale_this_clip_to_kandinsky_first(self):
        section = self._text("ltx-2.5", "references", "repair.md").split(
            "## Upscale or sharpen"
        )[1]
        assert '"Upscale this clip 2x" runs `' + self.ROUTE + "`" in section
        assert section.index(self.ROUTE) < section.index(self.ALTERNATIVE)
        assert "redraw a face" in section

    def test_each_skill_that_names_both_puts_kandinsky_first(self):
        for parts in (
            ("ltx-2.5", "SKILL.md"),
            ("kandinsky-6", "SKILL.md"),
            ("choosing-a-model", "SKILL.md"),
        ):
            text = self._text(*parts)
            assert self.ROUTE in text and self.ALTERNATIVE in text, parts
            assert text.index(self.ROUTE) < text.index(self.ALTERNATIVE), parts

    def test_the_kandinsky_skill_triggers_on_a_clip_upscale(self):
        front = open(KANDINSKY6_SKILL, encoding="utf-8").read().split("---")[1]
        assert "upscale this clip 2x" in front


class TestKandinsky6Skill:
    """The Kandinsky 6.0 skill's numbers come from the pipeline that enforces
    them; the schedule, which the vendor states and no library constant
    holds, is the one the templates run."""

    def _call_defaults(self):
        from diffusers.pipelines.kandinsky6.pipeline_kandinsky6_ti2va import (
            Kandinsky6TI2VAPipeline,
        )

        signature = inspect.signature(Kandinsky6TI2VAPipeline.__call__)
        return {
            name: parameter.default
            for name, parameter in signature.parameters.items()
            if parameter.default is not inspect.Parameter.empty
        }

    def test_the_pipeline_defaults_the_skill_warns_about_are_the_pipeline_s(self):
        defaults = self._call_defaults()
        text = skill_text(KANDINSKY6_SKILL)
        assert (defaults["height"], defaults["width"]) == (512, 768)
        assert defaults["guidance_scale"] == 5.0
        assert "512x768 at guidance 5.0" in text
        assert defaults["num_frames"] == 121 and defaults["frame_rate"] == 24.0
        assert "121 frames at 24 fps" in text

    def test_the_size_and_frame_rules_are_the_pipeline_s(self):
        from diffusers.models.transformers import transformer_kandinsky6
        from diffusers.pipelines.kandinsky6 import pipeline_kandinsky6_ti2va

        text = skill_text(KANDINSKY6_SKILL)
        source = inspect.getsource(pipeline_kandinsky6_ti2va)
        # 8x spatial VAE times the transformer's 2x patch, refused outright
        assert (
            "spatial_multiple = self.vae_scale_factor_spatial * max(self.transformer_patch_size[1:])"
            in source
        )
        assert "else 8" in source and "else (1, 2, 2)" in source
        assert "multiples of 16" in text
        # 4x temporal VAE, floored rather than refused
        assert (
            "num_frames // self.vae_scale_factor_temporal * self.vae_scale_factor_temporal + 1"
            in source
        )
        assert "`4k + 1`" in text and "floors" in text
        # 128 latent frames of rotary table at 4x is 509 frames
        rope = inspect.signature(transformer_kandinsky6.Kandinsky6RoPE3D.__init__)
        assert rope.parameters["max_pos"].default[0] == 128
        assert (128 - 1) * 4 + 1 == 509 and "509 frames" in text

    def test_the_audio_rate_is_the_audio_vae_s(self):
        from diffusers import MMAudioVAE

        signature = inspect.signature(MMAudioVAE.__init__)
        assert signature.parameters["sample_rate"].default == 44_100
        assert "44.1 kHz" in skill_text(KANDINSKY6_SKILL)

    def test_the_scheduler_refuses_custom_sigmas(self):
        from diffusers.schedulers import scheduling_piflow

        source = inspect.getsource(scheduling_piflow)
        assert (
            "if sigmas is not None or mu is not None or timesteps is not None:"
            in source
        )
        assert "refuses custom sigmas" in skill_text(KANDINSKY6_SKILL)

    def test_the_schedule_the_skill_states_is_the_one_the_templates_run(self):
        text = skill_text(KANDINSKY6_SKILL)
        assert "10 steps at `guidance_scale` 1.0" in text
        for name in ("text-to-video", "image-to-video"):
            path = os.path.join(
                REPO_ROOT, "workflows", "templates", "kandinsky6", name + ".json"
            )
            with open(path, encoding="utf-8") as f:
                spec = json.load(f)
            arguments = spec["steps"][0]["pipeline"]["arguments"]
            assert arguments["num_inference_steps"] == 10, name
            assert arguments["guidance_scale"] == 1.0, name

    def test_the_upscale_limits_are_the_template_s_and_the_pipeline_s(self):
        """The 24 GB fit rests on two template values the skill tells an
        agent not to raise; the scale is one the pipeline accepts."""
        from diffusers.pipelines.kandinsky6 import pipeline_kandinsky6_sr

        source = inspect.getsource(pipeline_kandinsky6_sr)
        assert "if resolution_scale not in (2, 2.25, 4):" in source
        path = os.path.join(
            REPO_ROOT,
            "workflows",
            "templates",
            "kandinsky6",
            "generate-and-upscale.json",
        )
        with open(path, encoding="utf-8") as f:
            upscale = json.load(f)["steps"][1]["pipeline"]
        assert upscale["arguments"]["resolution_scale"] == 2
        assert upscale["transformer"]["from_pretrained_arguments"]["tile_sizes"] == [
            [512, 512]
        ]
        text = skill_text(KANDINSKY6_SKILL)
        assert "tiles are held to 512x512 and the scale to 2" in text

    def test_the_skill_starts_with_the_server(self):
        text = skill_text(KANDINSKY6_SKILL)
        assert text.index("get_server_info") < text.index("templates/kandinsky6/")


FLUX3_SKILL = os.path.join(PLUGIN_DIR, "skills", "flux3-klein", "SKILL.md")


def flux3_text():
    """The Klein skill with its line wraps collapsed, so a phrase the tests
    pin does not break when a paragraph is rewrapped."""
    return " ".join(skill_text(FLUX3_SKILL).split())


class TestFlux3KleinSkill:
    """The Klein skill's numbers come from the diffusers modular blocks that
    enforce them; the 10-reference cap is the vendor's training limit, which
    the pipeline does not enforce, and the skill says so."""

    def test_the_step_count_is_the_distilled_pipeline_s(self):
        # The distilled denoise step, not Flux3SetTimestepsStep (which
        # defaults to 50), holds the 16 the templates run.
        from diffusers.modular_pipelines.flux3.modular_blocks_flux3_distilled import (
            Flux3DistilledCoreDenoiseStep,
        )

        defaults = {p.name: p.default for p in Flux3DistilledCoreDenoiseStep().inputs}
        assert defaults["num_inference_steps"] == 16
        assert "16 steps" in flux3_text()

    def test_the_grid_is_the_vae_scale_times_the_2x2_packing(self):
        from diffusers.modular_pipelines.flux3 import before_denoise

        # The multiple is read off the loaded VAE, so only the source shows it.
        assert "vae_scale_factor * 2" in inspect.getsource(before_denoise)
        assert "multiples of 16" in flux3_text()

    def test_the_distilled_model_takes_no_guidance(self):
        assert "no guidance" in flux3_text()

    def test_the_reference_cap_is_stated_as_the_vendor_s(self):
        text = flux3_text()
        assert "10 references" in text and "<ref_image_0>" in text
        assert "does not enforce" in text

    def test_the_skill_defers_prompt_format_to_bfl(self):
        text = flux3_text()
        assert "https://docs.bfl.ml/guides/prompting_summary" in text
        assert "`flux3_klein_upsample`" in text
        assert "`flux3_klein_upsample_edit`" in text

    def test_the_skill_routes_a_wider_picture_and_states_its_limits(self):
        # #2348: the coverage range is the LoRA's trained one; `templates/outpaint`
        # is the one that takes a prompt for the new area.
        text = flux3_text()
        assert "`templates/flux3/outpaint`" in text and "`templates/outpaint`" in text
        assert "45 to 93%" in text

    def test_the_skill_starts_with_the_server(self):
        text = flux3_text()
        assert text.index("get_server_info") < text.index("list_workflows")
        assert text.index("get_server_info") < text.index("templates/flux3/")


H3_IMAGE_SKILL = os.path.join(PLUGIN_DIR, "skills", "minimax-h3-image", "SKILL.md")


def h3_image_text():
    """The MiniMax-H3-Image skill with its line wraps collapsed."""
    return " ".join(skill_text(H3_IMAGE_SKILL).split())


class TestMiniMaxH3ImageSkill:
    """#1425: the H3-Image skill's numbers are the diffusers modular blocks'
    (the six-step grid, the minimum generation area, the 32-pixel canvas),
    its costs are the templates', and it routes a host that cannot run it to
    Klein before any template is named."""

    def test_the_step_count_is_the_fixed_sigma_grid_s(self):
        from diffusers.modular_pipelines.minimax_h3_image import (
            before_denoise,
            modular_pipeline,
        )

        configs = {
            c.name: c.default
            for c in before_denoise.MiniMaxH3ImageSetTimestepsStep().expected_configs
        }
        # Seven sigmas, the last the terminal zero: six denoise steps.
        assert len(configs["sample_sigmas"]) - 1 == 6
        assert "fixed grid of six steps" in inspect.getsource(modular_pipeline)
        assert "fixed grid of 6 steps" in h3_image_text()

    def test_no_speedup_below_the_pipeline_s_minimum_area(self):
        from diffusers.modular_pipelines.minimax_h3_image import before_denoise

        defaults = {
            p.name: p.default
            for p in before_denoise.MiniMaxH3ImagePrepareCanvasStep().inputs
        }
        assert defaults["min_generation_area"] == 4194304 == 2048 * 2048
        text = h3_image_text()
        assert "4,194,304 pixels (2048x2048)" in text
        assert "No speedup below 2048x2048" in text

    def test_the_canvas_is_the_pipeline_s_multiple_of_32(self):
        from diffusers.modular_pipelines.minimax_h3_image import before_denoise

        assert "multiples of 32" in inspect.getsource(before_denoise)
        assert "multiples of 32" in h3_image_text()

    def test_the_costs_are_the_templates(self):
        text = h3_image_text()
        for name in ("text-to-image", "multi-reference"):
            path = os.path.join(
                REPO_ROOT, "workflows", "templates", "minimax-h3-image", f"{name}.json"
            )
            with open(path) as handle:
                template = json.load(handle)
            assert f"`templates/minimax-h3-image/{name}`" in text
            assert f"{name} {template['cost'][0]['minutes']} min" in text
            assert template["host_ram_gb"] == 64
        assert "`host_ram_gb: 64`" in text

    def test_the_host_ram_rules_and_the_klein_route(self):
        text = h3_image_text()
        for phrase in ("70 GB", "64 GB", "120 GB", "117 GB", "`plan.host_memory`"):
            assert phrase in text, phrase
        assert "`host_ram_gb`" in text and "`flux3-klein`" in text

    def test_the_skill_starts_with_the_server(self):
        text = h3_image_text()
        assert text.index("get_server_info") < text.index("list_workflows")
        assert text.index("get_server_info") < text.index("templates/minimax-h3-image/")

    def test_references_are_one_based_and_the_still_goes_to_h3_as_output(self):
        text = h3_image_text()
        assert "`<Picture 1>`" in text and "`<ref_image_0>`" in text
        assert "`output:<path from get_job>`" in text
        for template in ("image-to-video", "first-and-last-frame"):
            assert f"`templates/minimax/{template}`" in text

    def test_the_clip_cites_output_not_a_kept_asset(self):
        # The #1425 drill kept the still and cited `asset:`; the plan's
        # route is `output:` for the clip the still feeds.
        flat = " ".join(h3_image_text().split())
        assert "Cite `output:` for this clip" in flat
        assert "or `keep_output` it as a cast asset and cite `asset:`" not in flat

    def test_the_cost_and_host_floor_are_quoted_before_any_run(self):
        # The #1425 drill ran both jobs in its first turn with an
        # `acknowledged_cost` it filled in itself.
        text = h3_image_text()
        quote = text[text.index("## Quote, then wait") : text.index("## Run and judge")]
        for phrase in ("`plan.estimate`", "64 GB", "120 GB", "`plan.host_memory`"):
            assert phrase in quote, phrase
        assert "wait for the user's go-ahead" in quote
        assert "Never fill in `acknowledged_cost` yourself" in " ".join(quote.split())
        assert text.index("## Quote, then wait") < text.index(
            "After the go-ahead, `run_workflow`"
        )

    def test_mps_runs_from_the_prequantized_bench_workflow_as_measured(self):
        # #1730: the mps probe ran (job b99e189e1059 on mini-ai), so the
        # skill no longer stops on mps; it names the bench route and the
        # measured numbers, and every doc agrees.
        text = h3_image_text()
        flat = " ".join(text.split())
        assert "On `mps` or `cpu`, stop" not in flat
        bench = "bench/workflows/h3-image-mps-t2i.json"
        assert bench in flat
        assert os.path.isfile(os.path.join(REPO_ROOT, bench))
        assert "Never the catalog template" in flat
        before = text[text.index("## Before anything") : text.index("## Which shape")]
        cost = text[text.index("## Cost") : text.index("## Prompts")]
        quote = text[text.index("## Quote, then wait") : text.index("## Run and judge")]
        for section in (before, cost, quote):
            assert "3.2 min" in section
        # #1753: the host peak is ~60 GB RSS during the generate load, not
        # b99e189e1059's 40.4 GB job-peak field (growth above an earlier
        # job's ru_maxrss, #1754).
        for section in (before, quote):
            flat_section = " ".join(section.split())
            assert "60 GB RSS" in flat_section
            assert "20 GB of" in flat_section
            assert "40.4 GB" not in flat_section
        assert "40.4 GB" not in flat
        readme = open(
            os.path.join(
                REPO_ROOT, "workflows", "templates", "minimax-h3-image", "README.md"
            ),
            encoding="utf-8",
        ).read()
        accel = open(
            os.path.join(REPO_ROOT, "docs", "ACCELERATION.md"), encoding="utf-8"
        ).read()
        row = next(
            line for line in accel.splitlines() if line.startswith("| MiniMax H3-Image")
        )
        for doc in (" ".join(readme.split()), row):
            assert "3.2 min" in doc and "b99e189e1059" in doc
            assert "untested" not in doc and "by rule" not in doc
            assert "60 GB RSS" in doc and "40.4 GB" not in doc
        record = open(
            os.path.join(REPO_ROOT, "bench", "records", "h3-image.md"), encoding="utf-8"
        ).read()
        assert "b99e189e1059" in record and "190.7 s" in record

    def test_the_h3_skill_routes_its_picture_here_or_to_klein(self):
        flat = " ".join(skill_text(H3_SKILL).split())
        assert "`minimax-h3-image` skill (CUDA, ~70 GB RAM), else `flux3-klein`" in flat

    def test_storyboard_keeps_board_sheets_on_klein(self):
        flat = " ".join(
            skill_text(
                os.path.join(PLUGIN_DIR, "skills", "storyboard", "SKILL.md")
            ).split()
        )
        assert "`minimax-h3-image`" in flat
        assert "for a board sheet, it stays on Klein" in flat


SCRIPT_SKILL = os.path.join(PLUGIN_DIR, "skills", "script-to-video", "SKILL.md")
SCRIPT_JOINS = os.path.join(os.path.dirname(SCRIPT_SKILL), "references", "joins.md")


class TestScriptToVideoJoins:
    """The cutaway and lead-in joins (#1093): composed from separate runs,
    with the order the lead-in needs stated, since nothing enforces it."""

    def test_the_shot_list_names_every_join_and_links_the_recipes(self):
        body = skill_body(SCRIPT_SKILL)
        for join in ("`continue`", "`cut`", "`cutaway`", "`lead_in`"):
            assert join in body
        assert "`ending_state` of its\n  **source**" in body
        assert "`references/joins.md`" in body

    def test_the_recipes_name_both_joins_and_render_the_target_first(self):
        text = open(SCRIPT_JOINS, encoding="utf-8").read()
        assert "## Cutaway" in text and "## Lead-in" in text
        assert "Render the target first" in text
        assert "Re-rolling C invalidates B" in text
        # the cutaway's return continues from A, the lead-in pins C's opening
        assert "`get_last_frame` of `output:<A>`" in text
        assert "`get_first_frame` of `output:<C>`" in text

    def test_the_frame_step_is_a_real_task_step(self, tmp_path):
        from dw.workflow import workflow_from_file

        workflow = json.loads(
            _fenced_block_after(
                open(SCRIPT_JOINS, encoding="utf-8").read(),
                "## Taking a frame off a finished shot",
            )
        )
        step = workflow["steps"][0]
        assert step["task"]["command"] == "get_last_frame"
        step["task"]["arguments"]["video"] = "variable:video"
        workflow["variables"] = {"video": "shot.mp4"}
        (tmp_path / "shot.mp4").write_bytes(b"")
        path = tmp_path / "shot-frame.json"
        path.write_text(json.dumps(workflow), encoding="utf-8")
        workflow_from_file(str(path), str(tmp_path)).validate()


SCRIPT_BEATS = os.path.join(
    os.path.dirname(SCRIPT_SKILL), "references", "beat-review.md"
)
# What SKILL.md keeps free under SKILL_SIZE_LIMIT after the beat review moved
# to a reference (#1125): an addition that eats it belongs in `references/`.
SCRIPT_SKILL_MARGIN = 1024


class TestScriptToVideoBeatReview:
    """Beat authoring and the beat review (#1122 stage A): a beat a frame can
    prove, judged blind on a majority of frames, one reason per rejection."""

    def test_the_shot_sheet_names_beat_and_must_not(self):
        body = skill_body(SCRIPT_SKILL)
        assert "`beat`" in body and "`must_not`" in body
        assert body.index("`ending_state`") < body.index("`beat`")
        assert body.index("`beat`") < body.index("## 3.")

    def test_run_and_judge_keeps_its_tools_and_points_to_the_review(self):
        body = skill_body(SCRIPT_SKILL)
        judge = body[body.index("## Run and judge") : body.index("## 6.")]
        assert "get_output_frames" in judge
        assert "`references/beat-review.md`" in judge
        assert "adds no new mechanism" in body

    def test_the_review_names_its_rules(self):
        text = open(SCRIPT_BEATS, encoding="utf-8").read()
        assert "**majority**" in text
        for reason in (
            "`beat_not_shown`",
            "`must_not_present`",
            "`identity_drift`",
            "`text_in_frame`",
            "`reference_leak`",
        ):
            assert reason in text
        for banned in (
            "Motion over time",
            "Intent",
            "Off-screen facts",
            "Emotion words",
        ):
            assert f"**{banned}**" in text
        assert "**3 evenly spaced**" in text and "**5 only when" in text
        assert text.index("Describe blind, before the verdict") < text.index(
            "A verdict per frame"
        )
        assert "three-attempt budget" in text
        assert "Do not render while an\nedit-list shot has no beat" in text
        assert "## Audit the auditor" in text and "workspace note" in text

    def test_a_rejection_is_written_on_the_take_and_read_first(self):
        """#1683: the agent's own verdict is appended to the run's note, and
        read back with get_job (the note a request attempt carries is the
        submitted one) before the next take is judged."""
        text = _flat(open(SCRIPT_BEATS, encoding="utf-8").read())
        assert "`rejected: <reason> - <correction>`" in text
        assert "`set_note(<run_dir>, ...)`" in text
        assert "send the old text back" in text
        assert text.index("Read why earlier takes failed") < text.index("Pull frames")
        assert "`attempts[].note` does not" in text
        for path in (SCRIPT_REQUEST, STORYBOARD_SKILL):
            other = _flat(open(path, encoding="utf-8").read())
            assert "`rejected:`" in other and "`get_job`" in other

    def test_series_episodes_points_to_the_review(self):
        body = skill_body(SERIES_SKILL)
        assert "`script-to-video/references/beat-review.md`" in body
        assert "beat_not_shown" not in body  # a pointer, not a restatement

    def test_script_to_video_keeps_headroom_under_the_cap(self):
        size = len(skill_body(SCRIPT_SKILL).encode("utf-8"))
        assert size <= SKILL_SIZE_LIMIT - SCRIPT_SKILL_MARGIN, (
            f"{SCRIPT_SKILL} is {size} bytes, within {SCRIPT_SKILL_MARGIN} of "
            f"the {SKILL_SIZE_LIMIT}-byte cap: move detail to references/"
        )


STORY_CHECK = os.path.join(
    os.path.dirname(SCRIPT_SKILL), "references", "story-check.md"
)


class TestScriptToVideoStoryCheck:
    """#2275: a loose idea and a drafted shot list are checked as text, before
    GPU time; the agent proposes and the user decides."""

    def test_step_2_links_the_check_before_the_list_is_saved(self):
        body = skill_body(SCRIPT_SKILL)
        step = _flat(body[body.index("## 2.") : body.index("## 3.")])
        assert "or a story idea" in frontmatter(body)["description"]
        before_save = step[: step.index("Save the list as")]
        assert "`references/story-check.md`" in before_save
        assert "check that each earns its place (`story-check.md`)" in before_save
        assert "the user decides" in before_save
        assert "A finished script, or a single picture or clip, skips that" in step

    def test_the_check_leaves_the_decision_with_the_user(self):
        text = _flat(_read(STORY_CHECK))
        assert "**The user decides.**" in text
        assert "change only on their yes" in text
        assert "**together, once**" in text
        assert "**Deliberate repetition is not a finding.**" in text
        assert "Invent nothing" in text
        assert "`minimax-h3/references/prompt-lint.md`" in text


SERIES_SKILL = os.path.join(PLUGIN_DIR, "skills", "series-episodes", "SKILL.md")
SERIES_LOOK = os.path.join(os.path.dirname(SERIES_SKILL), "references", "look.md")


class TestSeriesEpisodesLook:
    """The optional look step: a shared palette through apply_lut, then
    film_grain, as a workflow the engine's own validator accepts."""

    def _look_workflow(self):
        text = open(SERIES_LOOK, encoding="utf-8").read()
        return json.loads(
            _fenced_block_after(text, "## The workflow, one run per episode")
        )

    def _validate(self, workflow, tmp_path):
        from dw.workflow import workflow_from_file

        path = tmp_path / "series-look.json"
        path.write_text(json.dumps(workflow), encoding="utf-8")
        workflow_from_file(str(path), str(tmp_path)).validate()

    def test_the_look_is_optional_and_not_a_sixth_beat(self):
        body = skill_body(SERIES_SKILL)
        assert "five-beat" in body and "Optional look" in body
        assert "Not a beat" in body
        assert "`references/look.md`" in body

    def test_the_recipe_is_a_shared_palette_then_grain(self):
        steps = self._look_workflow()["steps"]
        assert [s["task"]["command"] for s in steps] == ["apply_lut", "film_grain"]
        assert steps[0]["task"]["arguments"]["palette"] == "variable:look"
        assert steps[1]["task"]["arguments"]["media"] == "previous_result:graded"

    def test_the_recipe_validates(self, tmp_path):
        self._validate(self._look_workflow(), tmp_path)

    def test_the_validation_is_real(self, tmp_path):
        workflow = self._look_workflow()
        workflow["variables"]["look"] = ["#12345", "#ffffff"]
        with pytest.raises(Exception, match="#12345"):
            self._validate(workflow, tmp_path)


CINE_DIR = os.path.join(PLUGIN_DIR, "skills", "cinematography")
CINE_SKILL = os.path.join(CINE_DIR, "SKILL.md")
CINE_REFS = os.path.join(CINE_DIR, "references")

# The closed vocabulary. Later stages (the shot document, the storyboard
# skill, the A/B probes) cite these ids verbatim, so a rename fails here.
CINE_AXES = {
    "shot_size": [
        "extreme-wide",
        "wide",
        "full",
        "medium",
        "medium-close",
        "close-up",
        "extreme-close-up",
    ],
    "move": [
        "static",
        "dolly-in",
        "dolly-out",
        "truck-left",
        "truck-right",
        "crane-up",
        "crane-down",
        "orbit",
        "tracking",
        "whip-pan",
        "push-in",
        "handheld",
        "crash-zoom",
    ],
    "lens": ["wide", "normal", "long", "anamorphic", "vintage"],
    "light": ["high-key", "low-key", "golden-hour", "practical", "noir"],
    "era": ["8mm", "16mm", "35mm", "vhs-dv", "digital"],
    "tempo": ["still", "measured", "brisk", "frantic"],
}
CINE_GRADES = ["noir", "teal-orange", "70s-stock", "vhs", "bleach-bypass"]
CINE_COMPILES = {
    "minimax-h3": "compile-h3.md",
    "ltx-2.5": "compile-ltx-2.5.md",
    "kandinsky-6": "compile-kandinsky-6.md",
    "flux3-klein": "compile-flux3-klein.md",
    "minimax-h3-image": "compile-minimax-h3-image.md",
}


def _table_ids(text, section):
    """The backticked ids in the first column of a markdown table, read
    from `section` (a heading) to the next heading of any level."""
    start = text.index(section)
    end = text.find("\n#", start + len(section))
    block = text[start : end if end != -1 else len(text)]
    return re.findall(r"^\| `([^`]+)` \|", block, re.M)


class TestCinematographySkill:
    """A closed director vocabulary compiled to one sentence per family's
    caption format (#1142). The words are hints the models may ignore, so
    the skill says so; the grades are real apply_lut palettes and real
    film_grain arguments."""

    def _ref(self, name):
        return open(os.path.join(CINE_REFS, name), encoding="utf-8").read()

    def _grades(self):
        return json.loads(_fenced_block_after(self._ref("grades.md"), "## The grades"))

    def test_cinematography_skill_is_registered(self):
        for document in (
            os.path.join(PLUGIN_DIR, "README.md"),
            os.path.join(REPO_ROOT, "CLAUDE.md"),
        ):
            assert "`cinematography`" in open(document, encoding="utf-8").read()
        assert CINE_SKILL in SKILLS

    def test_cinematography_names_no_camera_brands(self):
        """Higgsfield retreated from camera-body presets; a brand only works
        if the model learned it, and nobody has measured that."""
        for path in glob.glob(os.path.join(CINE_DIR, "**", "*"), recursive=True):
            if not os.path.isfile(path):
                continue
            text = open(path, encoding="utf-8").read()
            for brand in ("ARRI", "RED ", "Cooke", "Venice", "Alexa"):
                assert brand not in text, f"{brand!r} in {path}"

    def test_cinematography_vocabulary_defines_every_axis(self):
        text = self._ref("vocabulary.md")
        for axis, ids in CINE_AXES.items():
            assert _table_ids(text, f"## `{axis}`") == ids, axis

    def _move_rows(self):
        """{id: [class, means, note]} for the vocabulary's `move` table."""
        text = self._ref("vocabulary.md")
        start = text.index("## `move`")
        end = text.find("\n#", start + len("## `move`"))
        rows = {}
        for line in text[start:end].splitlines():
            if not line.startswith("| `"):
                continue
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            rows[cells[0].strip("`")] = cells[1:]
        return rows

    def test_cinematography_every_move_has_a_static_or_moving_class(self):
        """#1255: the long-form playbook picks an H3 `shot` preset from this
        column; only `static` is static (push-in and handheld are moving)."""
        rows = self._move_rows()
        assert list(rows) == CINE_AXES["move"]
        classes = {move: cells[0] for move, cells in rows.items()}
        assert set(classes.values()) == {"`static`", "`moving`"}
        assert [m for m, c in classes.items() if c == "`static`"] == ["static"]
        assert classes["push-in"] == classes["handheld"] == "`moving`"
        text = _flat(self._ref("vocabulary.md"))
        assert "position and orientation don't change across the take" in text

    def test_cinematography_every_moving_id_carries_the_h3_last_frame_rule(self):
        for move, (cls, _means, note) in self._move_rows().items():
            if cls == "`moving`":
                assert "H3: never `last_frame` with `look_hold`/`carry_pick`" in note
                assert "measured on the arc only" in note, move
            else:
                assert "last_frame" not in note, move

    @pytest.mark.parametrize("family", sorted(CINE_COMPILES))
    def test_cinematography_vocabulary_covers_every_family(self, family):
        text = self._ref(CINE_COMPILES[family])
        assert _table_ids(text, "## `shot_size`") == CINE_AXES["shot_size"]
        assert _table_ids(text, "## `move`") == CINE_AXES["move"]
        assert f"`{family}`" in text

    @pytest.mark.parametrize("family", sorted(CINE_COMPILES))
    def test_cinematography_every_lens_has_its_own_words(self, family):
        """#2161: `normal` had no words in any table. Each id is named with
        its phrase, so a missing one can't hide in a positional list."""
        text = _flat(self._ref(CINE_COMPILES[family]))
        bullet = text[text.index("- **lens**") : text.index("- **light**")]
        for lens in CINE_AXES["lens"]:
            assert re.search(rf'`{lens}` "[^"]+"', bullet), lens

    def test_cinematography_says_presets_are_hints(self):
        body = " ".join(skill_body(CINE_SKILL).split())
        assert "a hint, not a promise" in body
        assert "get_output_frames" in body

    def test_cinematography_scopes_out_audio_families(self):
        body = skill_body(CINE_SKILL)
        section = body[body.index("## Not in scope") :]
        assert "`minimax-music3`" in section
        flat = " ".join(section.split())
        assert (
            "covers H3, LTX-2.5 and Kandinsky 6 video plus FLUX 3 Klein and "
            "MiniMax-H3-Image stills only" in flat
        )
        assert "do not borrow a table" in flat

    def test_cinematography_ltx_every_move_row_carries_a_viewpoint(self):
        text = self._ref("compile-ltx-2.5.md")
        section = text[text.index("## `move`") :]
        section = section[: section.index("Example:")]
        rows = [r for r in section.splitlines() if r.startswith("| `")]
        assert len(rows) == len(CINE_AXES["move"])
        for row in rows:
            assert "<viewpoint>" in row, row

    def test_cinematography_whip_pan_direction_is_the_shots(self):
        for name in CINE_COMPILES.values():
            for row in self._ref(name).splitlines():
                if row.startswith("| `whip-pan`"):
                    assert "to the right" not in row and "pans right" not in row

    def test_cinematography_compiles_to_each_family_s_own_spec(self):
        """Each table follows its family's caption rules, not a shared one."""
        ltx = " ".join(self._ref("compile-ltx-2.5.md").split())
        assert "remains static" in ltx and "viewpoint" in ltx
        assert "comes into view" in ltx
        k6 = " ".join(self._ref("compile-kandinsky-6.md").split())
        assert "exactly one camera sentence" in k6
        assert "The camera is static." in k6
        h3 = " ".join(self._ref("compile-h3.md").split())
        assert "integrated_multimodal_description" in h3
        assert "amplitude" in h3 and "speed" in h3
        klein = " ".join(self._ref("compile-flux3-klein.md").split())
        assert "still" in klein and "no camera move" in klein

    def test_grades_are_valid_palettes(self):
        from dw.task_problems import check_lut_source

        grades = self._grades()
        assert sorted(grades) == sorted(CINE_GRADES)
        for name, grade in grades.items():
            check_lut_source(palette=grade["palette"])
            assert 0 < grade["strength"] <= 1, name

    def test_grades_name_real_film_grain_arguments(self):
        from dw.introspection import list_tasks
        from dw.task_domains import check_arguments
        from dw.tasks.finish import film_grain

        list_tasks()  # registers the command domains
        accepted = set(inspect.signature(film_grain).parameters) - {"media", "seed"}
        for name, grade in self._grades().items():
            grain = grade["film_grain"]
            assert set(grain) <= accepted, name
            check_arguments("film_grain", **grain)

    def test_the_grade_recipe_validates(self, tmp_path):
        from dw.workflow import workflow_from_file

        workflow = json.loads(
            _fenced_block_after(self._ref("grades.md"), "## Applying one")
        )
        steps = workflow["steps"]
        assert [s["task"]["command"] for s in steps] == ["apply_lut", "film_grain"]
        path = tmp_path / "grade.json"
        path.write_text(json.dumps(workflow), encoding="utf-8")
        workflow_from_file(str(path), str(tmp_path)).validate()

    @pytest.mark.parametrize("family", sorted(CINE_COMPILES))
    def test_family_skills_point_at_cinematography(self, family):
        path = os.path.join(PLUGIN_DIR, "skills", family, "SKILL.md")
        assert "`cinematography`" in skill_body(path)


MUSIC_SKILL = os.path.join(PLUGIN_DIR, "skills", "minimax-music3", "SKILL.md")


class TestMiniMaxMusic3Skill:
    """The Music 3 skill's numbers come from the diffusers modular pipeline
    that enforces them, and the caption format is deferred to MiniMax."""

    def test_the_ceiling_and_the_caps_are_the_encoder_s(self):
        from diffusers.modular_pipelines.minimax_music3 import encoders

        text = skill_text(MUSIC_SKILL)
        source = inspect.getsource(encoders)
        assert encoders._MAX_AUDIO_FRAMES == 9000 and "9000 frames" in text
        assert encoders._MAX_PROMPT_TOKENS == 5000 and "5,000 tokens" in text
        # the ceiling semantics: the language model may stop earlier
        assert re.search(r'"audio_duration",\s*default=60.0', source)
        flat = " ".join(text.split())
        assert "pipeline's default is 60 seconds" in flat
        # each template's own ceiling, as the skill states it
        for template, stated in (
            ("music", "120 s (`music`)"),
            ("music-video", "30 s (`music-video`)"),
        ):
            with open(
                os.path.join(
                    REPO_ROOT, "workflows", "templates", "minimax", f"{template}.json"
                ),
                encoding="utf-8",
            ) as handle:
                default = json.load(handle)["variables"]["audio_duration"]
            assert stated.startswith(f"{default} s") and stated in flat, template
        with open(
            os.path.join(
                REPO_ROOT, "workflows", "templates", "minimax", "music-long.json"
            ),
            encoding="utf-8",
        ) as handle:
            sections = json.load(handle)["variables"]["sections"]
        assert {section["audio_duration"] for section in sections} == {45}
        assert "45 s a section (`music-long`)" in flat
        assert "ceiling, not a target" in text
        # a tag line keeps only its leading bracketed tags, lower-cased
        assert "_LEADING_TAGS_RE" in source and hasattr(encoders, "_normalize_lyrics")
        assert "dropped" in text and "lower-cased" in text

    def test_the_frame_rate_and_the_output_rate_are_the_pipeline_s(self):
        from diffusers.modular_pipelines.minimax_music3 import modular_pipeline
        from diffusers.models.autoencoders import minimax_music3_vocoder

        text = skill_text(MUSIC_SKILL)
        assert "frame_rate = 25.0" in inspect.getsource(modular_pipeline)
        assert "25 frames per second" in text and "360 seconds" in text
        assert "sampling_rate: int = 44100" in inspect.getsource(minimax_music3_vocoder)
        assert "44.1 kHz stereo" in text and "sample_rate: 44100" in text

    def test_the_window_steps_and_guidance_are_the_denoiser_s(self):
        from diffusers.modular_pipelines.minimax_music3 import before_denoise, denoise

        text = skill_text(MUSIC_SKILL)
        assert before_denoise._CHUNK_FRAMES == 200 and "200-frame windows" in text
        source = inspect.getsource(denoise)
        assert re.search(r'"num_inference_steps",\s*default=30', source)
        assert "30 steps" in text
        assert '"guidance_scale": 1.7' in source and "fixed at 1.7" in text

    def test_the_skill_defers_caption_format_to_minimax(self):
        text = skill_text(MUSIC_SKILL)
        assert "music-caption-rewriter" in text
        assert (
            "npx skills add MiniMax-AI/MiniMax-Music3 --skill music-caption-rewriter"
            in text
        )
        assert "https://github.com/MiniMax-AI/MiniMax-Music3" in text
        assert "https://huggingface.co/MiniMaxAI/MiniMax-Music3" in text
        for tag in ("[Intro]", "[Pre-Chorus]", "[Bridge]", "[Instrumental]", "[Outro]"):
            assert tag in text, tag
        # the audit is the repo's own record; the shipped skill names the
        # vendor's sources, never a repo path (#1779)
        assert "docs/proposals" not in text
        assert os.path.isfile(
            os.path.join(
                REPO_ROOT, "docs/proposals/audits/2026-09-08-minimax-music3-audit.md"
            )
        )

    def test_the_music_video_ceiling_clears_its_slices(self):
        """The sliced total is 496 frames at 24 fps; the ceiling must clear it
        with margin, since the model may stop early (audit 2026-09-08)."""
        import json

        path = os.path.join(
            REPO_ROOT, "workflows", "templates", "minimax", "music-video.json"
        )
        spec = json.load(open(path, encoding="utf-8"))
        assert spec["variables"]["audio_duration"] >= 496 / 24 + 5


@pytest.mark.parametrize(
    "path", SKILLS, ids=lambda p: os.path.basename(os.path.dirname(p))
)
def test_a_skill_states_the_subfolder_convention(path):
    """The templates put the deliverable in `final` and the scratch in
    `intermediate`; an agent reading get_job needs to know that, and one
    composing a new workflow needs to keep it."""
    text = skill_text(path)
    assert "`subfolder`" in text, f"{path} does not name the subfolder field"
    assert "`final`" in text and "`intermediate`" in text, (
        f"{path} does not state the final/intermediate convention"
    )
    # the convention is stated where the manifest is read
    assert text.index("`subfolder`") > text.index("## Run and judge")


@pytest.mark.parametrize("path", [H3_SKILL, LTX_SKILL], ids=["minimax-h3", "ltx-2.5"])
def test_a_video_skill_names_the_tools_that_see_and_hear_a_clip(path):
    """Both video skills said "no tool returns a frame from one" and told the
    agent to ask the user to look; `get_output_frames` and `get_output_audio`
    exist now (#193), and the skill has to send the agent there while still
    handing the user the gallery url."""
    text = skill_text(path)
    assert "no tool returns a frame" not in text
    assert "`get_output_frames(count=12)`" in text
    assert "`get_output_audio`" in text
    assert "gallery `url`" in text
    judge = text[text.index("## Run and judge") :]
    assert "get_output_frames" in judge


def test_the_h3_skill_names_each_cut_templates_final_step():
    """The skill names the one `final` step of each cut template - episode,
    music_video, voyage; if a template's roles change the skill must change
    with it."""
    text = skill_text(H3_SKILL)
    for name in ("dialogue-short", "music-video", "storyboard"):
        path = os.path.join(
            REPO_ROOT, "workflows", "templates", "minimax", name + ".json"
        )
        with open(path, encoding="utf-8") as f:
            spec = json.load(f)
        finals = [
            step["name"]
            for step in spec["steps"]
            if (step.get("result") or {}).get("subfolder") == "final"
        ]
        assert len(finals) == 1, (name, finals)
        assert f"`{finals[0]}`" in text, (
            f"the skill does not name {name}'s final step {finals[0]}"
        )


@pytest.mark.parametrize(
    "path", SKILLS, ids=lambda p: os.path.basename(os.path.dirname(p))
)
def test_a_skill_points_at_the_stored_exemplars(path):
    """Every family's hardest input is its prompt format, and the library
    already holds captions written to it. A skill that names the vendor's
    spec and not the worked example leaves an agent inventing prose it
    could have read - and `prompts/ltx2/` as a directory is unreachable
    from a client that has the MCP and no checkout."""
    text = skill_text(path)
    assert "`list_prompts" in text or "`get_prompt`" in text, (
        f"{path} never names the prompt library; a filesystem path is not a "
        f"call an MCP client can make"
    )


@pytest.mark.parametrize(
    "path", SKILLS, ids=lambda p: os.path.basename(os.path.dirname(p))
)
def test_a_skill_is_enumerated_where_the_plugin_describes_itself(path):
    """A skill nobody lists is a capability nobody installs for. The four
    documents that enumerate them drifted the moment a fourth skill shipped,
    and the size and catalog tests glob the directory, so nothing noticed."""
    name = os.path.basename(os.path.dirname(path))
    for document in (
        os.path.join(PLUGIN_DIR, "README.md"),
        os.path.join(REPO_ROOT, "CLAUDE.md"),
    ):
        with open(document) as file:
            content = file.read()
            assert f"`{name}`" in content, (
                f"skill {name!r} is not named in {os.path.relpath(document, REPO_ROOT)}"
            )


@pytest.mark.parametrize("path", [H3_SKILL, LTX_SKILL], ids=["minimax-h3", "ltx-2.5"])
def test_a_video_skill_maps_its_failure_modes_to_the_tool_that_shows_them(path):
    """Naming the tools and naming the failure modes in separate sentences
    leaves the agent to guess which shows which; the step has to say
    `seams=true` is for a join and `at` is for a moment."""
    text = skill_text(path)
    judge = text[text.index("## Run and judge") :]
    assert "`seams=true`" in judge
    assert "`at`" in judge


STORY_FORGE_FINDINGS = "docs/proposals/audits/2026-11-story-forge-lessons.md"


class TestStoryForgeLessons:
    """Story-forge's production lessons (#1123): only what held on dw's
    pipeline lands as a rule. The probes ruled lessons 1-4 and 6 not
    reproduced, so no skill states them; lesson 5 lands unmeasured, worded
    as guidance. The findings doc stays in the repo and out of the shipped
    text (#1779)."""

    def test_the_findings_doc_rules_what_landed(self):
        text = open(
            os.path.join(REPO_ROOT, STORY_FORGE_FINDINGS), encoding="utf-8"
        ).read()
        assert "## Lesson 5" in text and "(not probed)" in text
        assert "## What landed" in text

    @pytest.mark.parametrize(
        "path", [SCRIPT_SKILL, SERIES_SKILL], ids=["script-to-video", "series-episodes"]
    )
    def test_lesson_5_is_framing_guidance(self, path):
        body = " ".join(skill_body(path).split())
        assert "not a measured rule" in body
        assert "frame a recurring character large" in body
        # the wide master gave way to the place card (#1582)
        assert "keep a wide master too" not in body
        assert "docs/proposals" not in body

    def test_lesson_5_sits_in_the_casting_steps(self):
        script = skill_body(SCRIPT_SKILL)
        step3 = script[script.index("## 3.") : script.index("## 4.")]
        assert "frame a recurring character large" in " ".join(step3.split())
        series = skill_body(SERIES_SKILL)
        step0 = series[series.index("## 0.") : series.index("## 1-5.")]
        assert "frame a recurring character large" in " ".join(step0.split())

    def test_the_casting_steps_cast_a_place_card(self):
        """#1577 stage B (#1582): the wide master gives way to a place card,
        cast beside the portraits and pointing at the probe's pattern."""
        script = skill_body(SCRIPT_SKILL)
        step3 = " ".join(script[script.index("## 3.") : script.index("## 4.")].split())
        series = skill_body(SERIES_SKILL)
        step0 = " ".join(
            series[series.index("## 0.") : series.index("## 1-5.")].split()
        )
        for step in (step3, step0):
            assert "place card" in step
            assert "`asset:places/<set>`" in step
            assert "*A place card holds the set*" in step
            assert "#1581" in step and "PRELIMINARY" in step
            assert "without the cast" in step and "audience" in step
        assert "only the cast portraits and place cards" in " ".join(series.split())

    def test_no_rule_lands_for_a_lesson_not_reproduced(self):
        ltx_dir = os.path.dirname(LTX_SKILL)
        assert not os.path.exists(os.path.join(ltx_dir, "references", "staging.md"))
        for path in (LTX_SKILL, H3_SKILL, FLUX3_SKILL, SCRIPT_SKILL, SERIES_SKILL):
            text = skill_text(path).lower()
            assert "locked-off on a tripod" not in text  # L2's remedy wording
            assert "all-caps" not in text and "all caps" not in text  # L4
            assert "just before contact" not in text  # L3


STB_REFS = os.path.join(os.path.dirname(SCRIPT_SKILL), "references")
SHOT_DOCUMENT = os.path.join(STB_REFS, "shot-document.md")
FIX_LADDER = os.path.join(STB_REFS, "fix-ladder.md")
H3_LINT = os.path.join(
    PLUGIN_DIR, "skills", "minimax-h3", "references", "prompt-lint.md"
)
SHOT_KEYS = (
    "id cast location opening_state ending_state beat must_not join "
    "shot_size move lens light duration"
).split()


def _read(path):
    return open(path, encoding="utf-8").read()


def _registered_mcp_tools():
    import asyncio

    import httpx

    pytest.importorskip("mcp", reason="the mcp extra is not installed")
    from dw_mcp.client import DwClient
    from dw_mcp.server import build_server

    client = DwClient(transport=httpx.MockTransport(lambda r: httpx.Response(200)))
    server = build_server(client)
    return {tool.name for tool in asyncio.run(server.list_tools())}


class TestShotDocumentAndFixLadder:
    """Stage B (#1143): the shot list persisted in the prompt library, the
    fix ladder with its caps, and the H3 prompt lint."""

    def test_shot_document_names_its_prompt_keys(self):
        text = _read(SHOT_DOCUMENT)
        assert "<project>/shots" in text and "<project>/shot-NN" in text
        for key in SHOT_KEYS:
            assert f"`{key}`" in text, key

    def test_shot_document_points_at_the_vocabulary_not_a_copy(self):
        text = _read(SHOT_DOCUMENT)
        assert "cinematography/references/vocabulary.md" in text
        assert "extreme-close-up" not in text  # ids live in one place

    def test_shot_document_uses_only_existing_tools(self):
        tools = _registered_mcp_tools()
        for path in (SHOT_DOCUMENT, FIX_LADDER, H3_LINT):
            for name in re.findall(r"`([a-z][a-z_]+)\(", _read(path)):
                assert name in tools, f"{os.path.basename(path)}: {name}"

    def test_shot_document_templates_resolve(self):
        for path in (SHOT_DOCUMENT, FIX_LADDER, H3_LINT):
            for name in CATALOG_NAME.findall(_read(path)):
                assert os.path.exists(
                    os.path.join(REPO_ROOT, "workflows", name + ".json")
                ) or os.path.exists(os.path.join(REPO_ROOT, "workflows", name)), name

    def test_fix_ladder_order(self):
        text = _read(FIX_LADDER).lower()
        at = [
            text.index(marker)
            for marker in ("regional-edit", "face-repair", "re-prompt", "reseed", "ask")
        ]
        assert at == sorted(at)

    def test_fix_ladder_has_caps(self):
        text = " ".join(_read(FIX_LADDER).lower().split())
        assert "three failed attempts" in text and "gpu-minute" in text

    def test_h3_lint_checks(self):
        text = _read(H3_LINT)
        for check in ("overall_soundscape", "overfull", "no new information"):
            assert check in text

    def test_credits(self):
        text = _read(SHOT_DOCUMENT) + _read(FIX_LADDER) + _read(H3_LINT)
        for name in ("seriesmith", "OpenReel", "open-higgsfield-skills", "Picky"):
            assert name in text
        assert "GPL" in text

    def test_script_to_video_points_at_the_three_references(self):
        body = skill_body(SCRIPT_SKILL)
        for ref in ("references/shot-document.md", "references/fix-ladder.md"):
            assert f"`{ref}`" in body
        assert "minimax-h3/references/prompt-lint.md" in body
        for key in ("shot_size", "move", "lens", "light", "duration"):
            assert f"`{key}`" in body


STORY_DIR = os.path.join(PLUGIN_DIR, "skills", "storyboard")
STORY_SKILL = os.path.join(STORY_DIR, "SKILL.md")


class TestStoryboardSkill:
    """Boards on FLUX 3 Klein, a six-cut coverage set, boards as start
    frames, and an animatic of them (#1145, #1146)."""

    def _ref(self, name):
        return open(
            os.path.join(STORY_DIR, "references", name), encoding="utf-8"
        ).read()

    def test_storyboard_skill_registered(self):
        for document in (
            os.path.join(PLUGIN_DIR, "README.md"),
            os.path.join(REPO_ROOT, "CLAUDE.md"),
        ):
            assert "`storyboard`" in open(document, encoding="utf-8").read()
        assert STORY_SKILL in SKILLS

    def test_storyboard_names_six_coverage_cuts(self):
        text = self._ref("coverage-set.md").lower()
        for cut in (
            "establishing",
            "medium",
            "close-up",
            "over-the-shoulder",
            "insert",
            "low angle",
        ):
            assert cut in text, cut

    def test_storyboard_caps_boards_at_eight(self):
        flat = " ".join(skill_body(STORY_SKILL).split())
        assert "up to eight boards" in flat
        assert "image one" in flat

    def test_storyboard_credits_its_sources(self):
        text = skill_text(STORY_SKILL)
        assert "Higgsfield" in text and "Popcorn" in text
        assert "Shot Board" in text and "MIT" in text

    def test_storyboard_animatic_recipe_names_the_template(self):
        text = self._ref("animatic.md")
        assert "`templates/animatic`" in text
        assert "`templates/generate-speech`" in text
        assert "`templates/minimax/music`" in text

    def test_storyboard_maps_boards_to_each_family_s_start_frame(self):
        text = skill_text(STORY_SKILL)
        for template in (
            "templates/minimax/image-to-video",
            "templates/ltx2/image-to-video",
            "templates/kandinsky6/image-to-video",
        ):
            assert f"`{template}`" in text

    @pytest.mark.parametrize("template", ["animatic", "face-drift-check"])
    def test_new_templates_validate(self, template, tmp_path):
        from dw.workflow import workflow_from_file

        path = os.path.join(REPO_ROOT, "workflows", "templates", f"{template}.json")
        workflow_from_file(path, str(tmp_path)).validate()

    def test_face_drift_check_is_pointed_at_from_the_series_skills(self):
        for skill in ("script-to-video", "series-episodes"):
            body = skill_body(os.path.join(PLUGIN_DIR, "skills", skill, "SKILL.md"))
            assert "`templates/face-drift-check`" in body


SITCOM = os.path.join(os.path.dirname(SERIES_SKILL), "references", "sitcom-multicam.md")


class TestSitcomMulticam:
    """Stage F (#1147): the multicam grammar as a series-episodes reference."""

    def test_sitcom_reference_names_its_tools(self):
        from dw.introspection import list_tasks

        text = _read(SITCOM)
        tasks = list_tasks()
        for name in ("transcribe_audio", "plan_cuts", "analyze_face_drift"):
            assert f"`{name}`" in text, name
            assert name in tasks["commands"], name
        assert "`templates/minimax/dialogue-short`" in text
        assert "`templates/face-drift-check`" in text
        assert "`templates/assemble-and-score`" in text
        for name in CATALOG_NAME.findall(text):
            assert os.path.isfile(
                os.path.join(REPO_ROOT, "workflows", name + ".json")
            ), name
        assert "One-shot Multicam" in text and "MIT" in text
        assert "cinematography/references/vocabulary.md" in text
        assert "`templates/attribute-lines`" in text and "`attribute_voices`" in text
        assert '`timestamps` set to `"segment"`' in text
        assert '`timestamps` set to `"word"`' not in text
        for field in ("start_frame", "cut_frames", "num_frames", "modulus: 17"):
            assert field in text, field
        assert "script-to-video/references/shot-document.md" in text

    def test_series_points_at_sitcom(self):
        assert "`references/sitcom-multicam.md`" in skill_body(SERIES_SKILL)


def _fenced_json(text):
    """Every ```json block in `text`, parsed."""
    return [json.loads(block) for block in re.findall(r"```json\n(.*?)```", text, re.S)]


CINEMATOGRAPHY_KEYS = ("shot_size", "move", "lens", "light", "duration")
SCENE_KEYS = ("id", "shots", "length_seconds", "continuity")


def _is_scene_list(block):
    """`<project>/scenes` (#1199 Task 25) is the shot document's other array."""
    return all(isinstance(item, dict) and "length_seconds" in item for item in block)


class TestShotDocumentShape:
    """Final review of #1141: every shot carries the five cinematography keys,
    with null for the model's choice, a worked example, and the project name
    pattern the prompt library accepts."""

    def test_example_shot_and_two_shot_array_carry_every_key(self):
        blocks = _fenced_json(_read(SHOT_DOCUMENT))
        objects = [block for block in blocks if isinstance(block, dict)]
        arrays = [
            block
            for block in blocks
            if isinstance(block, list) and not _is_scene_list(block)
        ]
        assert objects and any(len(array) == 2 for array in arrays)
        for shot in objects + [shot for array in arrays for shot in array]:
            for key in SHOT_KEYS:
                assert key in shot, (shot.get("id"), key)
        nulls = [
            key
            for shot in objects + [s for a in arrays for s in a]
            for key in CINEMATOGRAPHY_KEYS
            if shot[key] is None
        ]
        assert nulls, "the example must show an axis left to the model as null"

    def test_null_and_seconds_are_stated(self):
        flat = " ".join(_read(SHOT_DOCUMENT).split())
        assert "all five cinematography keys" in flat
        assert "`null`" in flat and "model's own choice" in flat
        assert "`duration` is a number of seconds, not a vocabulary id" in flat
        body = " ".join(skill_body(SCRIPT_SKILL).split())
        assert "`null`" in body and "`duration` (seconds)" in body
        assert "ids from `cinematography`, never invented) and `duration`" in body

    def test_project_name_pattern_matches_the_prompt_library(self):
        from dw.security import PROMPT_REFERENCE_PATTERN

        segment = PROMPT_REFERENCE_PATTERN[1:].split("(")[0]
        assert segment == r"[\w][\w.-]*"
        text = _read(SHOT_DOCUMENT)
        assert f"`{segment}`" in text
        assert "no spaces and no further `/`" in " ".join(text.split())
        pattern = re.compile(PROMPT_REFERENCE_PATTERN)
        assert pattern.match("gilded_echoes/shots")
        assert not pattern.match("gilded echoes/shots")
        assert not pattern.match("series/ep1/shots")


class TestStoryboardFinalReview:
    """Final review of #1141: names keep_output accepts, one duration per
    board in the animatic, and one plugin description."""

    def test_no_storyboard_keep_output_name_ends_in_png(self):
        names = [
            (path, name)
            for path in glob.glob(os.path.join(STORY_DIR, "**", "*.md"), recursive=True)
            for name in re.findall(r'asset_name="([^"]*)"', _read(path))
        ]
        assert len(names) >= 2
        for path, name in names:
            assert not name.endswith(".png"), (path, name)
        assert "asset:boards/<scene>-NN.jpg" in skill_body(STORY_SKILL)

    def test_animatic_takes_one_float_duration_per_board(self, tmp_path):
        from dw.variables import argument_errors

        path = os.path.join(REPO_ROOT, "workflows", "templates", "animatic.json")
        with open(path, encoding="utf-8") as handle:
            definition = json.load(handle)
        variables = definition["variables"]
        assert variables["durations"] == [2.0] * len(variables["boards"])
        assert isinstance(variables["fps"], float)
        assert argument_errors(definition, {"durations": [1, 2, 0.5]}) == []
        assert argument_errors(definition, {"fps": 30}) == []
        assert "one duration per board" in definition["description"]
        assert "one number holds every board" not in definition["description"]

    def test_animatic_docs_say_one_duration_per_board(self):
        recipe = " ".join(
            open(os.path.join(STORY_DIR, "references", "animatic.md"), encoding="utf-8")
            .read()
            .split()
        )
        assert "one duration per board" in recipe
        assert "one number for every board" not in recipe
        assert "one duration per board" in " ".join(skill_body(STORY_SKILL).split())
        assert "`width`" not in skill_body(STORY_SKILL)

    def test_plugin_and_marketplace_describe_the_plugin_alike(self):
        with open(
            os.path.join(PLUGIN_DIR, ".claude-plugin", "plugin.json"), encoding="utf-8"
        ) as handle:
            plugin = json.load(handle)
        with open(
            os.path.join(REPO_ROOT, ".claude-plugin", "marketplace.json"),
            encoding="utf-8",
        ) as handle:
            marketplace = json.load(handle)
        entry = next(p for p in marketplace["plugins"] if p["name"] == "dw")
        assert plugin["description"] == entry["description"]
        assert "storyboard" in plugin["description"]


class TestAnimaticTimedLines:
    """#2083: the animatic recipe times dialogue lines to boards - measured
    lines set the holds, one `mix_audio` with `offsets` places them."""

    def _recipe(self):
        with open(
            os.path.join(STORY_DIR, "references", "animatic.md"), encoding="utf-8"
        ) as handle:
            return handle.read()

    def _section(self):
        text = self._recipe()
        start = text.index("## 5. Timing lines to boards")
        return text[start : text.index("\n## 6.", start)]

    def test_the_worked_example_validates(self, tmp_path):
        from dw.workflow import workflow_from_file

        blocks = _fenced_json(self._section())
        assert len(blocks) == 1
        path = tmp_path / "voice.json"
        path.write_text(json.dumps(blocks[0]), encoding="utf-8")
        workflow_from_file(str(path), str(tmp_path)).validate()

    def test_the_example_s_numbers_are_its_own_arithmetic(self):
        block = _fenced_json(self._section())[0]
        mix = next(s for s in block["steps"] if s["name"] == "mix")
        args = mix["task"]["arguments"]
        assert len(args["offsets"]) == len(args["audios"]) == len(args["gains"])
        assert args["offsets"] == [0, 0.3, 3.47, 6.3, 11.3]
        assert "[6.0, 5.0, 4.5]" in self._section()
        fades = [s for s in block["steps"] if s["task"]["command"] == "fade_audio"]
        assert len(fades) == 4

    def test_the_recipe_names_each_part(self):
        text = " ".join(self._section().split())
        for part in (
            "`templates/generate-speech`",
            "`voice_preset`",
            "`get_gallery_metadata",
            "`mix_audio` with `offsets`",
            "`fade_audio`",
            "click guard",
            "bed",
            "`templates/animatic`",
            "shot records",
            "envelope",
        ):
            assert part in text, part

    def test_neither_doc_says_the_animatic_cannot_be_timed_to_audio(self):
        recipe = " ".join(self._recipe().split())
        body = " ".join(skill_body(STORY_SKILL).split())
        assert "does not time boards to audio" not in recipe
        assert "it does not align them to audio" not in body
        assert "*Timing lines to boards*" in body
        assert "`references/animatic.md`'s *Timing lines to boards*" in body


class TestSitcomAssembly:
    """Final review of #1141: the master's dialogue is the score with the
    shots' own sound muted, and master spans are cut with trim_video."""

    def test_master_dialogue_is_the_score_with_world_gain_zero(self):
        text = " ".join(_read(SITCOM).split())
        assert "Pass the master as `score`" in text
        assert "`world_gain: 0`" in text
        path = os.path.join(
            REPO_ROOT, "workflows", "templates", "assemble-and-score.json"
        )
        with open(path, encoding="utf-8") as handle:
            variables = json.load(handle)["variables"]
        for name in ("score", "world_gain", "score_start_frame", "total_frames"):
            assert name in variables, name
            assert f"`{name}" in text, name

    def test_master_spans_are_cut_with_trim_video(self):
        text = _read(SITCOM)
        steps = [b for b in _fenced_json(text) if isinstance(b, dict)]
        trims = [s for s in steps if s.get("task", {}).get("command") == "trim_video"]
        assert trims
        tasks_doc = _read(os.path.join(REPO_ROOT, "docs", "TASKS.md"))
        section = tasks_doc[tasks_doc.index("### trim_video") :]
        section = section[: section.index("\n### ", 4)]
        for name in trims[0]["task"]["arguments"]:
            assert f"| `{name}` |" in section, name
        flat = " ".join(text.split())
        assert "planned `start_frame` and `cut_frames`" in flat


LONG_FORM_DIR = os.path.join(PLUGIN_DIR, "skills", "long-form")
LONG_FORM_SKILL = os.path.join(LONG_FORM_DIR, "SKILL.md")
CHAINED_SEGMENTS = os.path.join(
    REPO_ROOT, "workflows", "templates", "minimax", "chained-segments.json"
)


def test_long_form_skill_is_named_in_the_readme_and_claude_md():
    """The long-form playbook (#1199 Task 24) is a cross-cutting skill like
    storyboard: it ships, and the two documents that enumerate skills name it."""
    assert LONG_FORM_SKILL in SKILLS
    for document in (
        os.path.join(PLUGIN_DIR, "README.md"),
        os.path.join(REPO_ROOT, "CLAUDE.md"),
    ):
        assert "`long-form`" in open(document, encoding="utf-8").read(), document


class TestLongFormSkill:
    """The playbook's settled rules are the template's and the bench's; the
    open questions stay marked until a record settles them."""

    def _text(self):
        return " ".join(skill_text(LONG_FORM_SKILL).split())

    def test_the_shot_presets_are_the_template_s(self):
        with open(CHAINED_SEGMENTS, encoding="utf-8") as handle:
            spec = json.load(handle)
        presets = spec["presets"]["shot"]
        assert presets["static"] == {
            "continuity": "guide",
            "anchor": "segment_1",
            "anchor_strength": 0.25,
        }
        assert presets["static_long"] == {
            "continuity": "guide",
            "keystone": "segment_1",
            "keystone_slot": "last",
        }
        assert presets["moving"] == {"continuity": "guide"}
        assert presets["dialogue"] == {"continuity": "guide"}
        assert spec["variables"]["continuity"] == "guide"
        text = self._text()
        for shot in ("static", "static_long", "moving", "dialogue"):
            assert f"`shot: {shot}`" in text, shot
        assert "`anchor_strength` 0.25" in text

    def test_the_bridge_row_names_the_ltx_template_and_its_recipe(self):
        """#2241: `ltx-2.5` work reaches the bridge recipe from here, so the
        row names the LTX template and a section that exists."""
        (row,) = [
            line
            for line in _read(LONG_FORM_SKILL).splitlines()
            if line.startswith("| Bridge |")
        ]
        assert "`templates/ltx2/keyframes`" in row
        assert "`script-to-video/references/joins.md`, *LTX bridge*" in row
        assert "\n## LTX bridge" in _read(SCRIPT_JOINS)

    def test_the_ltx_keyframes_entry_reaches_the_bridge_check(self):
        """#2244: an agent making one keyframes clip learns how it can go wrong
        and lands on the check, which says it covers a clip that is no bridge."""
        body = " ".join(_read(LTX_SKILL).split())
        entry = body.split("`templates/ltx2/keyframes` (", 1)[1].split(");", 1)[0]
        assert "jump, dissolve or wipe" in entry
        assert "`script-to-video/references/joins.md`, *LTX bridge*, step 3" in entry

        section = _read(SCRIPT_JOINS).split("\n## LTX bridge", 1)[1]
        section = section.split("\n## ", 1)[0]
        step = section.split("\n**3. ", 1)[1].split("\n**4. ", 1)[0]
        assert "any single clip from `templates/ltx2/keyframes`" in " ".join(
            step.split()
        )
        (check,) = _fenced_json(step)
        assert check["steps"][0]["task"]["command"] == "detect_cuts"
        assert "misses dissolves" in step and "a wipe" in step

    @pytest.mark.parametrize(
        "colours, frames, quoted",
        [
            ("rb", 25, "under 22 frames, so padded to 124 from almost nothing"),
            ("r", 17, "under 22 frames, so padded to 124 from almost nothing"),
            ("r", 353, "split near-equally"),
        ],
    )
    def test_the_bridge_check_quotes_the_warnings_detect_cuts_gives(
        self, colours, frames, quoted
    ):
        """#2241: the recipe names the length warnings its check step can
        carry, with a jump (the first case) or without one."""
        from PIL import Image

        from dw.media_types import AudioVideo
        from dw.tasks import scene_cuts

        paint = {"r": (200, 30, 30), "b": (30, 30, 200)}
        pictures = [
            Image.new("RGB", (64, 36), paint[colours[i * len(colours) // frames]])
            for i in range(frames)
        ]
        with patch.object(scene_cuts, "emit_warning") as warn:
            found = scene_cuts.detect_cuts(AudioVideo(pictures, None, None, fps=24))
        reasons = [cut["detail"]["reason"] for cut in found["cuts"]]
        assert reasons.count("content") == len(colours) - 1
        (message,) = [call.args[0] for call in warn.call_args_list]
        assert quoted in message
        assert quoted in " ".join(_read(SCRIPT_JOINS).split())

    def test_the_cost_row_is_the_template_s(self):
        with open(CHAINED_SEGMENTS, encoding="utf-8") as handle:
            spec = json.load(handle)
        (row,) = spec["cost"]
        assert f"{row['minutes']} min" in self._text()

    def test_the_check_ceilings_are_the_engine_s(self):
        from dw.pipeline_processors import chain_check

        text = self._text()
        assert '`"check": {"cut_ratio_max": null}`' in text
        assert "warn-only" in text
        for name, ceiling in (
            ("jump_ratio", chain_check.JUMP_RATIO_MAX),
            ("look_ratio", chain_check.LOOK_RATIO_MAX),
            ("cut_ratio", chain_check.CUT_RATIO_MAX),
            ("texture_ratio", chain_check.TEXTURE_RATIO_MAX),
        ):
            assert f"`{name}` (ceiling {ceiling:g})" in text, name
        # The audio floor re-rolls (#1221), so it is quoted as a floor, not
        # a warn-only ceiling
        assert f"`audio_dbfs` (floor {chain_check.AUDIO_DBFS_MIN:g} dBFS)" in text
        assert '`"audio_dbfs_min": null`' in text

    def test_the_audio_re_roll_is_not_promised_to_fix_silence(self):
        # Plan v2 of #1221: on the S5 repro both seeds read about -89 dBFS,
        # so the skill and the guide say a re-roll may not bring sound back
        guide = " ".join(
            open(os.path.join(REPO_ROOT, "docs", "WORKFLOW_GUIDE.md"), encoding="utf-8")
            .read()
            .split()
        )
        for text in (self._text(), guide):
            assert "not guaranteed to bring sound back" in text
            assert "`chain_segment_silent`" in text

    def test_the_quoted_worst_case_is_the_estimate_s(self):
        # Both branches of cost_scaling._worst_case_retries (#1221)
        text = self._text()
        assert "N(1 + `retries`)" in text
        assert "1 + (N - 1)(1 + `retries`)" in text

    def test_every_rule_cites_the_bench(self):
        text = self._text()
        for record in (
            "counters.md",
            "check.md",
            "repair.md",
            "structural.md",
            "noise-floor.md",
            "determinism.md",
        ):
            assert f"bench/records/{record}" in text, record

    def test_the_open_questions_are_marked_pending(self):
        text = self._text()
        assert "pending measurement" in text
        for topic in ("latent carry", "capstone", "tier", "ltx"):
            assert topic in text.lower(), topic

    def test_the_measured_levers_carry_their_verdicts(self):
        """The structural levers, the keystone and LTX parity were measured
        (bench/records/structural.md, repair.md, ltx.md): each names its
        verdict rather than reading as pending."""
        text = " ".join(self._text().split())
        for verdict in (
            "not a burn fix",  # windowed refine, the seam pass
            "not a default",  # latent carry
            "does not win",  # late capstone
            "Don ruled slot `last` the static long-take default",  # keystone
            "stays the `templates/ltx2/chained-segments` default",
            "Cap an LTX-2.5 chain at about 15-20 s",
        ):
            assert verdict in text, verdict
        assert "experimental_keystone_slot" not in text

    def test_the_seam_pass_is_offered_with_its_cost_and_its_limit(self):
        """#1378: the windowed refine is measured and shipped as a template,
        so *Per seam* names it, when its cost is worth it, and that it is not
        a burn fix; levers.md no longer lists it under "do not offer"."""
        body = _flat(skill_body(LONG_FORM_SKILL))
        per_seam = body[body.index("## 4. Per seam") : body.index("## 5.")]
        assert "`templates/minimax/h3-seam-pass`" in per_seam
        assert "about 36 GPU-min per minute" in per_seam
        assert "not a burn fix" in per_seam
        levers = _flat(_read(os.path.join(LONG_FORM_DIR, "references", "levers.md")))
        structural = levers[levers.index("## Structural levers") :]
        structural = structural[: structural.index("## ", 3)]
        assert "Windowed refine" not in structural
        assert "`templates/minimax/h3-seam-pass`" in levers
        assert "not a burn fix" in levers
        speed = _flat(
            _read(os.path.join(LONG_FORM_DIR, "references", "quality-and-speed.md"))
        )
        assert "`templates/minimax/h3-seam-pass`" in speed
        assert "36-40 GPU-min per minute of take" in speed
        assert "do not offer it" not in speed

    def test_the_narrated_take_rule_cites_its_record_and_presets(self):
        """A speaking subject held to narration is one take: the template's
        `standing` and `dialogue` presets by length, longer than a take is
        passages joined as cuts, cited to bench/records/narrated.md."""
        text = self._text()
        for phrase in (
            "A speaking subject in one place is a narrated take",
            "`templates/narration-retime`",
            "`templates/minimax/narrated-take`",
            "`shot: standing`",
            "passages joined as cuts",
            "run end to end once",
            "bench/records/drill.md",
            "`face_drop`",
            "bench/records/narrated.md",
        ):
            assert phrase in text, phrase
        spec = json.load(
            open(
                os.path.join(
                    REPO_ROOT, "workflows", "templates", "minimax", "narrated-take.json"
                ),
                encoding="utf-8",
            )
        )
        assert spec["presets"]["shot"]["standing"]["keystone_slot"] == "last"
        # #1886: the default 'dialogue' shot anchors at contrast 0.7
        dialogue = spec["presets"]["shot"]["dialogue"]
        assert (dialogue["anchor_mode"], dialogue["anchor_strength"]) == (
            "contrast",
            0.7,
        )
        for name in ("run-and-repair.md", "levers.md"):
            body = _flat(_read(os.path.join(LONG_FORM_DIR, "references", name)))
            assert "bench/records/narrated.md" in body, name

    def test_the_narrated_take_names_the_promoted_contrast_anchor(self):
        """#1814 S4 (#1887): the narrated recipe names the `dialogue` preset's
        contrast 0.7 anchor and its 30 s span between resets, beside the 35 s
        rule; the levers say how to turn it off and that colour drains; a
        repair passes the contrast anchor; the records carry the supersede
        rows and the promotion note."""
        refs = os.path.join(LONG_FORM_DIR, "references")
        skill = _flat(_read(os.path.join(LONG_FORM_DIR, "SKILL.md")))
        for phrase in (
            "`anchor_mode: contrast`",
            "strength 0.7",
            "30 s or less between resets",
            "a cut or a turn-away",
            "colour drains",
            "drifts past about 35 s",
            "chains of 35 s or less",
            # #1899: the unanchored take is a shot of its own
            "off: `shot: dialogue_unanchored`",
        ):
            assert phrase in skill, phrase

        levers = _flat(_read(os.path.join(refs, "levers.md")))
        assert "The anchor is a static-shot lever only." not in levers
        narrated = levers[levers.index("## Narrated take levers") :]
        dialogue = narrated[: narrated.index("**`shot: standing`**")]
        for phrase in (
            "`anchor_mode: contrast`",
            "0.7",
            "30 s or less (4 segments) between resets",
            "colour drains",
            '`anchor: "none"`',
            "`anchor_strength: null`",
            "`anchor_mode: null`",
            "`shot: standing`",
            "*Anchor v2 arm 1*",
            # #1899: the preset first, the three keys as its JSON equal, and
            # the two-null trap named
            "**Turn it off** with `shot: dialogue_unanchored`",
            "The same in JSON is three keys together",
            "Never pass the two nulls without",
            "resume it with `shot: dialogue_unanchored`",
        ):
            assert phrase in dialogue, phrase
        assert "experimental" not in dialogue
        assert "static-shot" not in dialogue
        table = levers[levers.index("## Defaults") : levers.index("## Knobs")]
        assert "`narrated-take`'s `shot: dialogue`" in table
        assert "`anchor_mode: contrast`, `anchor_strength` 0.7" in table

        repair = _flat(_read(os.path.join(refs, "run-and-repair.md")))
        step = repair[
            repair.index("## Repair one segment in place") : repair.index(
                "## A chain that died"
            )
        ]
        assert "`latent_anchor_mode: contrast`" in step
        assert "`latent_anchor_strength` 0.7" in step
        assert "it is `shot: dialogue_unanchored`" in repair

        records = os.path.join(REPO_ROOT, "bench", "records")
        counters = _read(os.path.join(records, "counters.md"))
        assert counters.count("*(Superseded 2026-12-11 for the narrated take only") == 3
        promo = _read(os.path.join(records, "narrated.md"))
        assert "### Promotion (2026-12-11, #1814 plan v5)" in promo
        assert "issues/1814#issuecomment-7243427005" in promo

    def test_the_narrated_walk_names_the_turn_away_reset(self):
        """#1645 S8 (#1889): long-form's walk row and rule name the
        turn-away-reset template between anchored chains of 30 s or less,
        the Klein landing still and the join levels, cited to
        bench/records/narrated.md; the 35 s rule offers the reset for a walk
        and keeps the hard cut for everything else."""
        skill = _flat(_read(os.path.join(LONG_FORM_DIR, "SKILL.md")))
        row = next(
            line
            for line in _read(os.path.join(LONG_FORM_DIR, "SKILL.md")).splitlines()
            if line.startswith("| Narrated walk |")
        )
        assert "`templates/minimax/turn-away-reset`" in row
        walk = skill[skill.index("**A narrated walk**") :]
        walk = walk[: walk.index("Rules that bite")]
        for phrase in (
            "`templates/minimax/turn-away-reset`",
            "chains of 30 s or less",
            "Klein still a few steps on",
            "the next chain opens from it",
            "-16 / -31 LUFS",
            "`match_levels` off",
            "bench/records/narrated.md",
            "*Turn-away walk v11*",
        ):
            assert phrase in walk, phrase
        assert (
            "offer a walk past about 30 s the turn-away reset, everything else "
            "the hard cut" in skill
        )
        assert "never promise one locked-off take past 30 s" in skill
        assert os.path.isfile(
            os.path.join(
                REPO_ROOT, "workflows", "templates", "minimax", "turn-away-reset.json"
            )
        )

    def test_the_walk_run_order_is_in_run_and_repair(self):
        """#1645 S8 (#1889): chain, last segment, still, reset, next chain,
        then one join at -16 / -31 with match_levels off."""
        rr = _flat(
            _read(os.path.join(LONG_FORM_DIR, "references", "run-and-repair.md"))
        )
        section = rr[rr.index("### A narrated walk: chains joined by a turn-away") :]
        section = section[: section.index("## Finish the cut in one job")]
        order = [
            "**Chain.**",
            "**Its last segment.**",
            "**The landing still.**",
            "**The reset.**",
            "**The next chain**",
            "**Join.**",
        ]
        positions = [section.index(step) for step in order]
        assert positions == sorted(positions)
        for phrase in (
            "`keep_segments: true`",
            "`templates/flux3/image-edit`",
            "`landing_still`",
            "-16 LUFS",
            "-31",
            "`match_levels: null`",
            "`trim_frames: 0`",
            "orbit",
            "*Turn-away walk v11*",
        ):
            assert phrase in section, phrase

    def test_the_levers_carry_the_stationary_finding(self):
        """#1645 S8 (#1889): a locked-off speaker past about 30 s creeps more
        plainly even under contrast 0.7, and a hard reframe cut reads as a
        zoom (bench/records/narrated.md, Locked-off speaker)."""
        levers = _flat(_read(LONG_FORM_LEVERS))
        finding = levers[levers.index("**The stationary finding**") :]
        finding = finding[: finding.index("- **`shot: walk_keyframed`**")]
        for phrase in (
            "*Locked-off speaker*",
            "past about 30 s",
            "even under contrast 0.7",
            "x0.61-0.65",
            "reads as a zoom",
            "don't promise a locked-off take past about 30 s",
            "`templates/minimax/turn-away-reset`",
        ):
            assert phrase in finding, phrase

    def test_the_probe_offers_no_locked_off_take_past_30_s(self):
        """#1645 S8f (#1897): the narrated take's Probe step once offered
        `stop_after` up to 12 for `shot: standing` and said standing "holds to
        about 85 s", a locked-off take of 85 s, against the ~30 s rule
        (C-F1592 bullet 6). The 85 s stays only as a measurement."""
        body = _flat(
            _read(os.path.join(LONG_FORM_DIR, "references", "run-and-repair.md"))
        )
        probe = body[body.index("2. **Probe.**") :]
        probe = probe[: probe.index("3. **Judge.**")]
        for stale in ("up to 12", "holds to about 85 s", "Pick `shot` by length"):
            assert stale not in probe, stale
        for phrase in (
            "4 segments or fewer (about 30 s)",
            "`shot: standing` alike",
            "not a take length to offer",
            "*The stationary finding*",
        ):
            assert phrase in probe, phrase
        levers = _flat(_read(LONG_FORM_LEVERS))
        standing = levers[levers.index("- **`shot: standing`**") :]
        standing = standing[: standing.index("- **The stationary finding**")]
        assert "hold to 85 s" not in standing
        assert "not a take length to offer" in standing

    def test_the_hidden_cut_sits_beside_the_hard_cut(self):
        """#1645 S8 (#1889): minimax-h3's cuts reference names the turn-away
        reset as a hidden cut, and cinematography the motivated turn-away."""
        cuts = _flat(
            _read(os.path.join(os.path.dirname(H3_SKILL), "references", "cuts.md"))
        )
        hidden = cuts[cuts.index("## A hidden cut: the turn-away reset") :]
        hidden = hidden[: hidden.index("## Dialogue into a song")]
        for phrase in (
            "Beside the hard cut",
            "`templates/minimax/turn-away-reset`",
            "bench/records/narrated.md",
            "`match_levels` off",
        ):
            assert phrase in hidden, phrase
        cine = _flat(_read(CINE_SKILL))
        assert "A motivated turn-away hides a cut" in cine
        assert "`templates/minimax/turn-away-reset`" in cine

    def test_the_passage_procedure_names_its_tools(self):
        """#1311 stage #1336: the multi-passage procedure names its narration,
        its cut and its join, where it once said "the tools named above" and
        named none: one `narration-long` track, `slice_audio` passages, a
        `concat_videos` join at `trim_frames: 0` with `match_levels`."""
        body = _read(os.path.join(LONG_FORM_DIR, "references", "run-and-repair.md"))
        start = body.index("### Longer than one take: passages joined as cuts")
        end = body.index("\n## ", start)
        procedure = _flat(body[start:end])
        for name in (
            "`templates/narration-long`",
            "`templates/narration-retime`",
            "`slice_audio`",
            "`keep_output`",
            "`templates/minimax/narrated-take`",
            "different still or angle",
            "`concat_videos`",
            "`trim_frames: 0`",
            '`match_levels: "lufs"`',
            "`output:`",
            "Run end to end once",
            "Cold drill attempt 2",
            "Run the first passage and judge it",
        ):
            assert name in procedure, name
        assert "tools named above" not in body
        for name in ("levers.md", "audio.md"):
            other = _flat(_read(os.path.join(LONG_FORM_DIR, "references", name)))
            for tool in ("narration-long", "slice_audio", "concat_videos"):
                assert tool in other, (name, tool)
        guide = _read(os.path.join(REPO_ROOT, "docs", "WORKFLOW_GUIDE.md"))
        start = guide.index("### A narrated long take")
        section = _flat(guide[start : guide.index("\n## ", start)])
        for name in ("`concat_videos`", "`trim_frames: 0`", "`match_levels"):
            assert name in section, name

    def test_the_passage_procedure_carries_the_drill_fixes(self):
        """#1311 stage #1338: the cold drill (`bench/records/drill.md`, *Cold
        drill: the Gettysburg Address*) took `chained-segments` with an
        invented voice. The recipe now names the retime template by its
        catalog id (W1), makes a voice reference with `generate-speech` (W2),
        says `standing` for a monologue (W4), and judges the cuts with
        `analyze_seams` after the join (W7); the guide and levers agree."""
        body = _read(os.path.join(LONG_FORM_DIR, "references", "run-and-repair.md"))
        start = body.index("### Longer than one take: passages joined as cuts")
        procedure = _flat(body[start : body.index("\n## ", start)])
        for name in (
            'get_workflow("templates/narration-retime")',
            "`templates/generate-speech`",
            "`shot: standing` for a monologue",
            "`templates/image-edit`",
            "is **not** this recipe",
        ):
            assert name in procedure, name
        assert procedure.index("analyze_seams") > procedure.index("`concat_videos`")
        assert "After the join" in procedure
        guide = _read(os.path.join(REPO_ROOT, "docs", "WORKFLOW_GUIDE.md"))
        start = guide.index("### A narrated long take")
        section = _flat(guide[start : guide.index("\n## ", start)])
        for name in (
            'get_workflow("templates/narration-retime")',
            "`templates/generate-speech`",
            "`standing` for a monologue",
            "run end to end once",
        ):
            assert name in section, name
        assert section.index("analyze_seams") > section.index("`concat_videos`")
        levers = _flat(_read(LONG_FORM_LEVERS))
        for name in (
            "generate-speech",
            "`shot: standing` for a monologue",
            "analyze_seams",
        ):
            assert name in levers, name
        skill = _flat(self._text())
        assert "sum the `plan.estimate`s" in skill

    def test_the_cut_detail_reset_names_the_late_frame_route(self):
        """#1385 stage #1389: Don's viewing verdict on the #1388 cut probe
        picked arm L. A cut is no longer said to cost nothing; step 3 makes
        the next passage's still from the last take's late frame through
        flux3 image-edit, states that only B's opening segment was measured,
        and the guide and levers cite the probe's record."""
        record = "Cut probe at the #1311 keeper's 41.0 s cut"
        skill = _flat(skill_body(LONG_FORM_SKILL))
        assert "costs nothing at the seam" not in skill
        assert "late frame" in skill
        body = _read(os.path.join(LONG_FORM_DIR, "references", "run-and-repair.md"))
        start = body.index("### Longer than one take: passages joined as cuts")
        procedure = _flat(body[start : body.index("\n## ", start)])
        step3 = procedure[
            procedure.index("3. **Takes.**") : procedure.index("4. **Join.**")
        ]
        for name in (
            "`get_frame`",
            "`templates/flux3/image-edit`",
            "last 2 s",
            "Only B's opening segment was measured",
            "B's last segment",
            record,
        ):
            assert name in step3, name
        levers = _flat(_read(LONG_FORM_LEVERS))
        assert record in levers
        assert "`templates/flux3/image-edit`" in levers
        guide = _read(os.path.join(REPO_ROOT, "docs", "WORKFLOW_GUIDE.md"))
        start = guide.index("### A narrated long take")
        section = _flat(guide[start : guide.index("\n## ", start)])
        for name in (
            "resets the face's detail",
            "`templates/flux3/image-edit`",
            record,
        ):
            assert name in section, name

    def test_the_move_class_comes_from_the_vocabulary(self):
        """#1255: the "until #1200" stand-in is replaced by a pointer to the
        cinematography vocabulary's `class` column, in both files."""
        text = self._text()
        assert "#1200" not in text and "until #1200" not in text
        assert "`class` column of `cinematography/references/vocabulary.md`" in text
        assert "`push-in` and `handheld` included, is `shot: moving`" in text
        levers = _flat(_read(LONG_FORM_LEVERS))
        assert "#1200" not in levers
        assert "`class` column of `cinematography/references/vocabulary.md`" in levers

    def test_the_cut_ideas_are_named_so_they_are_not_re_proposed(self):
        text = self._text()
        for idea in ("keystone", "backoff", "sharpest", "guide `look_hold`"):
            assert idea in text, idea

    def test_the_words_measure_is_the_engine_s(self):
        """#1262 stage C: *Per seam* names the words measure, its default
        (off, from words.md's no-separation verdict) and the engine's
        ceiling, and the every_attempt_failed path to repair-segment."""
        from dw.pipeline_processors import chain_check

        assert chain_check.WORDS_SIMILARITY_DEFAULT is None
        body = _flat(skill_body(LONG_FORM_SKILL))
        per_seam = body[body.index("## 4. Per seam") : body.index("## 5.")]
        ceiling = f"{chain_check.WORDS_SIMILARITY_MIN:g}"
        assert "`words`" in per_seam
        assert f'`"check": {{"words_similarity_min": {ceiling}}}`' in per_seam
        assert "off by default (`null`)" in per_seam
        assert "`every_attempt_failed: true`" in per_seam
        assert "`repair-segment`" in per_seam
        assert "`lines`" in per_seam
        assert "bench/records/words.md" in per_seam
        # The stale "not a template variable" line went with #1252
        assert "not a template variable" not in body

        repair = _flat(
            _read(os.path.join(LONG_FORM_DIR, "references", "run-and-repair.md"))
        )
        assert (
            f"`words` (`words_similarity_min`, default `null` = off; {ceiling} when set)"
            in repair
        )
        assert f'"words_similarity_min": {ceiling}' in repair
        assert "`every_attempt_failed: true`" in repair
        assert "`repair-segment`" in repair
        for finding in (
            "line_clipped_at_end",
            "transcript_loop",
            "tag_spoken",
            "unscripted_speech",
            "line_clipped_at_head",
        ):
            assert f"`{finding}`" in repair, finding

    def test_the_template_passes_lines_to_the_chain(self):
        with open(CHAINED_SEGMENTS, encoding="utf-8") as handle:
            spec = json.load(handle)
        assert spec["variables"]["lines"] is None
        chain = spec["steps"][0]["pipeline"]["chain"]
        assert chain["lines"] == "variable:lines"
        assert chain["check"] == "variable:check"
        assert "`lines`" in spec["description"]
        assert "`words_similarity_min`" in spec["description"]

    def test_the_template_check_takes_the_words_object(self):
        """The skills tell a caller to pass `check: {"words_similarity_min":
        0.8}` to this template: a bool default refused that object, so `lines`
        could never reach a words check through it (#1299 bounce). Its null
        default takes true, false or the object, and off stays off."""
        from dw.cost_scaling import words_check_term
        from dw.pipeline_processors.chain_check import segment_check
        from dw.variables import set_variables

        with open(CHAINED_SEGMENTS, encoding="utf-8") as handle:
            spec = json.load(handle)
        assert spec["variables"]["check"] is None
        assert segment_check(spec["variables"]["check"]) is None

        lines = ["Rise now.", "The old ones are listening."]
        variables = dict(spec["variables"])
        set_variables(
            {
                "segments": 2,
                "retries": 1,
                "check": {"words_similarity_min": 0.8},
                "lines": lines,
            },
            variables,
        )
        assert variables["check"] == {"words_similarity_min": 0.8}
        assert segment_check(variables["check"]).words_similarity_min == 0.8
        minutes, axis = words_check_term(spec, variables)
        assert minutes > 0 and "words check" in axis

        plain = dict(spec["variables"])
        set_variables({"segments": 2, "check": True, "lines": lines}, plain)
        assert plain["check"] is True
        assert segment_check(True) is not None
        assert words_check_term(spec, plain) == (0.0, None)

    def test_the_h3_dialogue_reference_gives_a_line_per_segment(self):
        text = _flat(
            _read(os.path.join(os.path.dirname(H3_SKILL), "references", "dialogue.md"))
        )
        section = text[text.index("## A line per segment in a chain") :]
        assert "`prompts`, one per segment" in section
        assert "**Or pass `lines`**" in section
        assert "the last is not repeated" in section
        assert '`check: {"words_similarity_min": 0.8}`' in section


LONG_FORM_LEVERS = os.path.join(LONG_FORM_DIR, "references", "levers.md")
H3_CHAINS = os.path.join(os.path.dirname(H3_SKILL), "references", "chains.md")
STORYBOARD_SKILL = os.path.join(PLUGIN_DIR, "skills", "storyboard", "SKILL.md")
MUSIC3_SKILL = os.path.join(PLUGIN_DIR, "skills", "minimax-music3", "SKILL.md")


def _flat(text):
    return " ".join(text.split())


class TestLongFormPointers:
    """#1199 Task 25: the planning skills carry a scene's length and
    continuity, and the family skills hand anything longer than one clip to
    the `long-form` playbook instead of restating it."""

    def test_the_shot_document_plans_length_and_continuity_per_scene(self):
        text = _flat(_read(SHOT_DOCUMENT))
        assert "<project>/scenes" in text
        assert "`length_seconds`" in text and "`continuity`" in text
        for shape in ("`one_clip`", "`cuts`", "`chain`", "`bridge`"):
            assert shape in text, shape
        assert "`long-form`" in text
        scenes = [
            block
            for block in _fenced_json(_read(SHOT_DOCUMENT))
            if isinstance(block, list) and _is_scene_list(block)
        ]
        assert scenes, "the shot document shows a worked `<project>/scenes`"
        shapes = {"one_clip", "cuts", "chain", "bridge"}
        for scene in scenes[0]:
            assert set(scene) == set(SCENE_KEYS), scene
            assert isinstance(scene["length_seconds"], (int, float))
            assert scene["continuity"] in shapes, scene

    @pytest.mark.parametrize(
        "path", [H3_SKILL, LTX_SKILL], ids=["minimax-h3", "ltx-2.5"]
    )
    def test_a_video_family_hands_longer_than_one_clip_to_long_form(self, path):
        body = _flat(skill_body(path))
        assert "**Longer than one clip" in body
        assert "the `long-form` skill first" in body

    @pytest.mark.parametrize(
        "path",
        [STORYBOARD_SKILL, SCRIPT_SKILL, SERIES_SKILL],
        ids=["storyboard", "script-to-video", "series-episodes"],
    )
    def test_a_planning_skill_points_a_long_scene_to_long_form(self, path):
        assert "`long-form`" in skill_body(path)

    def test_music_over_one_track_points_to_the_long_form_audio_recipes(self):
        body = _flat(skill_body(MUSIC3_SKILL))
        assert "`long-form/references/audio.md`" in body

    def test_the_community_drift_notes_moved_into_the_playbook(self):
        chains = _read(H3_CHAINS)
        assert "NerdNotes" not in chains
        assert "`long-form`" in chains
        levers = _flat(_read(LONG_FORM_LEVERS))
        assert "NerdNotes" in levers
        for claim in (
            "half-static",
            "segments 3-6",
            "masked area",
            "Whole-frame averages",
            "#1033",
        ):
            assert claim in levers, claim

    @pytest.mark.parametrize(
        "path",
        [
            H3_SKILL,
            LTX_SKILL,
            STORYBOARD_SKILL,
            SCRIPT_SKILL,
            SERIES_SKILL,
            MUSIC3_SKILL,
        ],
        ids=lambda p: os.path.basename(os.path.dirname(p)),
    )
    def test_every_touched_skill_holds_its_budget(self, path):
        size = len(skill_body(path).encode("utf-8"))
        assert size <= SKILL_SIZE_LIMIT, f"{path} is {size} bytes"


RUN_AND_REPAIR = os.path.join(LONG_FORM_DIR, "references", "run-and-repair.md")
FINISH_HEADING = "## Finish the cut in one job"


class TestFinishTheCut:
    """#1622 stage #1700: the finishing recipe composes
    `templates/assemble-and-score` by name and grades what it returns in the
    same job, export stays a second job (#1613 refuses `previous_result:`
    there), and the score-placement rule sits beside the template's entry."""

    def _recipe(self):
        return json.loads(_fenced_block_after(_read(RUN_AND_REPAIR), FINISH_HEADING))

    def test_the_recipe_composes_the_template_and_grades_its_result(self):
        cut, graded, grain = self._recipe()["steps"]
        assert cut["workflow"]["path"] == "templates/assemble-and-score"
        assert cut["result"]["subfolder"] == "intermediate"
        assert graded["task"]["command"] == "apply_lut"
        assert graded["task"]["arguments"]["media"] == "previous_result:cut"
        assert grain["task"]["command"] == "film_grain"
        assert grain["task"]["arguments"]["media"] == "previous_result:graded"
        assert grain["result"]["subfolder"] == "final"

    def test_the_recipe_validates_with_no_undeclared_argument(self, tmp_path):
        from dw import validation
        from dw.workflow import workflow_from_file

        # The real template, laid out as a catalog the recipe names it from
        catalog = tmp_path / "workflows"
        (catalog / "templates").mkdir(parents=True)
        shutil.copy(
            os.path.join(
                REPO_ROOT, "workflows", "templates", "assemble-and-score.json"
            ),
            catalog / "templates" / "assemble-and-score.json",
        )
        path = catalog / "finished-cut.json"
        path.write_text(json.dumps(self._recipe()), encoding="utf-8")
        workflow = workflow_from_file(str(path), str(tmp_path))
        assert workflow.validation_errors() == []
        assert (
            validation.run_warning_check(workflow, "sub_workflow_warnings", None) == []
        )

    def test_the_recipe_s_look_is_a_named_grade(self):
        grades = json.loads(
            _fenced_block_after(
                _read(os.path.join(CINE_DIR, "references", "grades.md")),
                "## The grades",
            )
        )
        recipe = self._recipe()
        graded, grain = recipe["steps"][1:]
        grade = grades["teal-orange"]
        assert recipe["variables"]["look"] == grade["palette"]
        assert graded["task"]["arguments"]["strength"] == grade["strength"]
        arguments = dict(grain["task"]["arguments"])
        arguments.pop("media")
        assert arguments == grade["film_grain"]

    def test_the_page_says_name_not_copy_and_export_is_a_second_job(self):
        body = _read(RUN_AND_REPAIR)
        section = _flat(body[body.index(FINISH_HEADING) : body.index("\n## Export")])
        assert "a copy stops tracking the original" in section
        assert "Export is a second job" in section
        export = _flat(body[body.index("## Export the cut for an editor") :])
        assert "*Finish the cut in one job*" in export
        assert "Run it as a second job" in export

    @pytest.mark.parametrize(
        "path",
        [
            os.path.join(CINE_DIR, "references", "grades.md"),
            LONG_FORM_SKILL,
            SCRIPT_SKILL,
            os.path.join(LONG_FORM_DIR, "references", "audio.md"),
        ],
        ids=["grades", "long-form", "script-to-video", "audio"],
    )
    def test_the_pointers_name_the_recipe(self, path):
        assert "*Finish the cut in one job*" in _flat(_read(path))

    def test_the_placement_rule_counts_frames_at_the_template_s_fps(self):
        with open(
            os.path.join(
                REPO_ROOT, "workflows", "templates", "assemble-and-score.json"
            ),
            encoding="utf-8",
        ) as handle:
            spec = json.load(handle)
        (soundtrack,) = [s for s in spec["steps"] if s["name"] == "soundtrack"]
        arguments = soundtrack["task"]["arguments"]
        assert soundtrack["task"]["command"] == "slice_audio"
        assert arguments["start_frame"] == "variable:score_start_frame"
        assert arguments["fps"] == "variable:fps"
        audio = _flat(_read(os.path.join(LONG_FORM_DIR, "references", "audio.md")))
        rule = audio[audio.index("**Placing the score on a beat.**") :]
        for claim in (
            "`get_gallery_metadata(envelope=true)`",
            "`interval_seconds`",
            "`score_start_frame = round(t_peak × fps) − B`",
            "comes out negative",
            "`score_start_frame + total_frames`",
        ):
            assert claim in rule, claim
        assert audio.index("**Placing the score on a beat.**") > audio.index(
            "**`templates/assemble-and-score`**"
        )

    def test_the_generated_bed_recipe_has_its_own_section(self):
        """#1976: no room tone to loop -> text-to-sound-effect as bed_audio,
        levelled by bed_dbfs -50 with bed_gain 1.0 (plan v2 on #1967)."""
        raw = _read(os.path.join(LONG_FORM_DIR, "references", "audio.md"))
        heading = "### A generated bed when no shot has room tone"
        assert heading in raw
        audio = _flat(raw)
        recipe = audio[audio.index(heading) :]
        recipe = recipe[: recipe.index("## Voice across chain seams")]
        for claim in (
            "`templates/text-to-sound-effect`",
            '`negative_prompt: "music, speech"`',
            "10-12 s",
            "20 s",
            "`bed_audio:",
            "**`bed_dbfs: -50`**",
            "**`bed_gain: 1.0`**",
            "*before* the template's `balanced` step",
            "`bed_dbfs` to about -45",
            "`limit: true` or `target_lufs`",
        ):
            assert claim in recipe, claim


SCRIPT_REQUEST = os.path.join(os.path.dirname(SCRIPT_SKILL), "references", "request.md")
REQUEST_SKILLS = [SCRIPT_SKILL, LONG_FORM_SKILL, STORYBOARD_SKILL, SERIES_SKILL]


class TestSkillRequests:
    """The multi-job skills keep a request (#1484, #1458 stage 4): opened at
    the shot list for three or more jobs, items pointing at saved prompts,
    the keeper accepted in the ledger, comments read before a revision."""

    @pytest.mark.parametrize(
        "path", REQUEST_SKILLS, ids=lambda p: os.path.basename(os.path.dirname(p))
    )
    def test_each_skill_opens_a_request_from_its_shot_list(self, path):
        body = _flat(skill_body(path))
        assert "request.md`" in body
        # An episode is always several jobs, so series-episodes opens one
        # per episode; the others gate it on three or more.
        assert "shot list" in body
        if path != SERIES_SKILL:
            assert "three or more" in body.lower()

    @pytest.mark.parametrize(
        "path",
        [SCRIPT_SKILL, STORYBOARD_SKILL, SERIES_SKILL],
        ids=lambda p: os.path.basename(os.path.dirname(p)),
    )
    def test_run_accept_and_read_go_through_the_request(self, path):
        body = _flat(skill_body(path))
        assert "`request`" in body or 'request="' in body
        assert "`set_request`" in body
        assert "`get_request`" in body or "`get_request(" in body

    def test_the_reference_holds_the_procedure(self):
        text = _flat(_read(SCRIPT_REQUEST))
        for claim in (
            "three or more jobs",
            'save_prompt("<project>/shots"',
            "revision=0",
            "verbatim",
            "`prompt:<project>/shot-NN`",
            'request="<request>/<key>"',
            "not with `set_note`",
            'accepted: {"job": "<job id>"}',
            "`stale_revision`",
            "`notes`",
            "creative source",
            "`dropped`",
            "watches every workspace on the server",
            "belongs to another session",
            "hold the revised items again with a fresh",
            "the whole set shares",
        ):
            assert claim in text, claim

    def test_the_reference_holds_the_review_hold_rules(self):
        """The review hold (#1521): the user's yes comes first, the hold needs
        the notes channel, the server runs nothing at the deadline."""
        text = _flat(_read(SCRIPT_REQUEST))
        assert "## Hold items for the user's review" in text
        assert text.index("## Run each item") < text.index(
            "## Hold items for the user's review"
        )
        assert text.index("## Hold items for the user's review") < text.index(
            "## Accept the keeper"
        )
        for claim in (
            "get a yes to",
            "Silence on the page confirms that yes; it never replaces it",
            "only when the dw-notes channel is connected",
            "`review_until`",
            "an ISO time with an offset",
            "15 minutes ahead",
            "under 60 seconds or over 24 hours",
            "end the turn",
            "`wait_for_job`",
            "`review_due`",
            "still `ready` with no newer note",
            "acknowledged_cost=...",
            "more than a quarter",
            "no run and no new hold: clear the hold",
            "left out of an item, or null, clears its hold",
            "The server never starts a job for you",
            "marked stale",
        ):
            assert claim in text, claim

    def test_storyboard_request_is_self_contained(self):
        body = _flat(skill_body(STORYBOARD_SKILL))
        for claim in (
            "revision=0",
            '"board-NN"',
            '"prompt:<project>/board-NN"',
            'request="<project>/board-NN"',
            "`spent_minutes`",
            'accepted: {"job": "<job id>"}',
            "not `set_note`",
        ):
            assert claim in body, claim

    def test_the_shot_document_stays_the_source(self):
        script = _flat(skill_body(SCRIPT_SKILL))
        assert "`prompt:<project>/shot-NN` references, not text" in script

    @pytest.mark.parametrize(
        "path", REQUEST_SKILLS, ids=lambda p: os.path.basename(os.path.dirname(p))
    )
    def test_each_skill_holds_its_budget(self, path):
        size = len(skill_body(path).encode("utf-8"))
        assert size <= SKILL_SIZE_LIMIT, f"{path} is {size} bytes"


@pytest.mark.parametrize(
    "path",
    sorted(
        path
        for path in glob.glob(os.path.join(PLUGIN_DIR, "skills", "*", "SKILL.md"))
        if "`timeout_seconds`" in _flat(skill_body(path))
    ),
    ids=lambda p: os.path.basename(os.path.dirname(p)),
)
def test_a_skill_that_sets_a_wait_budget_gives_the_whole_wait_rule(path):
    """#2150: estimate plus margin alone sends the agent from one capped
    `wait_for_job` straight to `get_job` on a job still running."""
    body = _flat(skill_body(path))
    assert "`timeout_capped`" in body
    assert "`still_running`" in body


AGENT_RULES = os.path.join(REPO_ROOT, "docs", "AGENT_RULES.md")
CHOOSING_SKILL = os.path.join(PLUGIN_DIR, "skills", "choosing-a-model", "SKILL.md")

# Each agent-rules section and the skill whose rules it copies (#1547).
AGENT_RULES_SKILLS = {
    "FLUX 3 Klein": FLUX3_SKILL,
    "MiniMax H3": H3_SKILL,
    "Longer than one clip": LONG_FORM_SKILL,
    "Choosing a model": CHOOSING_SKILL,
}

# A rule's load-bearing words, which both copies must hold verbatim.
AGENT_RULES_PINS = {
    "FLUX 3 Klein": [
        "`templates/flux3/upsample-then-generate`",
        "16 steps, no guidance and no negative prompt",
        "Every component carries an explicit `device`",
        "FLUX Kommunity License",
    ],
    "MiniMax H3": [
        "Context-IR, MiniMax's",
        "`templates/minimax/enhance-prompt`",
        "Dialogue shots (any `<d>` line) drop the turbo LoRA, which digitizes",
        "`lora_model_name: null`, `num_inference_steps: 12`,"
        " `video_shift: 12.0`, `audio_shift: 3.0`",
        "about 2.5–4 written words/s fills",
        "At 124 frames (5.17 s) that is about 13–21 words; at 345 frames"
        " (14.4 s), about 36–57.",
        "Repeat a speaker's voice description verbatim across shots.",
        "face-on at medium close-up",
        "the portraits' backdrop",
        "`17n + 5`",
    ],
    "Longer than one clip": [
        "Prefer cuts. A cut resets drift",
        "drifts past about 35 s",
        "chains of 35 s or less",
        "`templates/assemble-and-score`",
        "`templates/minimax/music-long`",
        "past about 90 s",
        "`check: true, retries: 1`",
        "N(1 + `retries`) segment renders when it",
        "768x448",
        '`assess_output(probe="analyze_seams")`',
        "`get_output_frames(seams=true)`",
    ],
    "Choosing a model": [
        "A named family, workflow or model wins over the preference",
        'A "does it work" ask is the smoke test',
        "`templates/text-to-image`",
        "It is not the default picture",
        "`templates/preferred/text-to-image`",
        "`preference:text_to_image`",
        "Pass the tier the user asked for.",
        "If they asked for none, pass the server's `default_tier` from `get_preferences`.",
        "`arguments.tier`",
        'Before choosing a tier, `get_preferences(key="text_to_image")` shows the'
        " ladder and this host's pick per tier",
    ],
}

NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?:–\d+(?:\.\d+)?)?(?![\w])")


def _agent_rules_sections():
    text = open(AGENT_RULES, encoding="utf-8").read()
    parts = re.split(r"^## (.+)$", text, flags=re.M)
    return dict(zip(parts[1::2], parts[2::2]))


class TestAgentRulesGuide:
    """#1547: the served agent-rules guide copies the skills' hard rules for a
    client without the dw plugin, and a rule's number can't drift from its
    skill's."""

    def test_its_sections_are_the_skills_it_copies(self):
        assert list(_agent_rules_sections()) == list(AGENT_RULES_SKILLS)

    @pytest.mark.parametrize("section", list(AGENT_RULES_SKILLS))
    def test_each_section_names_its_skill(self, section):
        body = _agent_rules_sections()[section]
        skill = os.path.basename(os.path.dirname(AGENT_RULES_SKILLS[section]))
        assert f"The Claude Code skill `{skill}` carries the same rules" in _flat(body)

    @pytest.mark.parametrize(
        "section,pin",
        [(s, p) for s, pins in AGENT_RULES_PINS.items() for p in pins],
    )
    def test_a_pinned_rule_reads_the_same_in_both(self, section, pin):
        guide = _flat(_agent_rules_sections()[section])
        skill = _flat(skill_text(AGENT_RULES_SKILLS[section]))
        assert pin in guide, f"agent-rules {section!r} lost {pin!r}"
        assert pin in skill, f"{AGENT_RULES_SKILLS[section]} lost {pin!r}"

    @pytest.mark.parametrize("section", list(AGENT_RULES_SKILLS))
    def test_every_number_in_a_section_is_its_skills(self, section):
        guide = _agent_rules_sections()[section]
        skill = set(NUMBER.findall(_flat(skill_text(AGENT_RULES_SKILLS[section]))))
        missing = sorted(set(NUMBER.findall(_flat(guide))) - skill)
        assert not missing, f"agent-rules {section!r}: {missing} not in its skill"


H3_CUTS = os.path.join(PLUGIN_DIR, "skills", "minimax-h3", "references", "cuts.md")
PLACE_CARD_RECORD = "bench/records/place-card.md"


class TestPlaceCard:
    """#1577 stage B (#1582): stage A's place-card result (#1581) lands in
    the skills: the pattern in `cuts.md`, tried before the video window, and
    pointed at from the casting steps and the storyboard."""

    def _section(self):
        text = open(H3_CUTS, encoding="utf-8").read()
        start = text.index("## A place card holds the set")
        rest = text[start + 3 :]
        end = rest.find("\n## ")
        return " ".join((rest if end < 0 else rest[:end]).split())

    def test_the_section_cites_the_preliminary_record(self):
        section = self._section()
        assert PLACE_CARD_RECORD in section and "#1581" in section
        assert "PRELIMINARY" in section
        assert os.path.isfile(os.path.join(REPO_ROOT, PLACE_CARD_RECORD))

    def test_the_card_comes_after_the_people(self):
        section = self._section()
        assert "**after** the people" in section
        assert 'asset_name="places/<set>", shared=True' in section
        assert "the room of `<Picture K>`" in section

    def test_the_card_keeps_people_who_belong_to_the_set(self):
        """Plan v1, *The place card*: only the cast is left out; an audience
        stays (the #1582 bounce)."""
        assert "only the cast is left out" in self._section()

    def test_the_card_holds_only_what_it_shows(self):
        section = self._section()
        assert "The card holds what it shows, and nothing else." in section
        assert "A shot with no people can take the card alone." in section
        assert "A new look is a new card." in section
        assert "Don't ask Klein's edit for a reverse card." in section

    def test_the_card_is_tried_before_the_window(self):
        section = self._section()
        assert "**Which to try at a cut:** the card first." in section
        assert "A card and a window together were not probed." in section
        text = " ".join(open(H3_CUTS, encoding="utf-8").read().split())
        memory = text[text.index("## Visual memory at a cut") :]
        assert "Try a place card first" in memory[:400]

    def test_the_example_entry_parses_with_the_card_after_the_person(self):
        text = open(H3_CUTS, encoding="utf-8").read()
        start = text.index("## A place card holds the set")
        block = text[start:].split("```json", 1)[1].split("```", 1)[0]
        entry = json.loads(block)
        files = [ref["from_file"] for ref in entry["references"]]
        assert files[0].startswith("asset:cast/")
        assert files[1] == "asset:places/<set>.jpg"
        assert "the room of <Picture 2>" in entry["prompt"]

    def test_the_storyboard_draws_the_same_room(self):
        body = " ".join(skill_body(STORYBOARD_SKILL).split())
        assert "place card (`asset:places/<set>`" in body


H3_BLOCKOUT = os.path.join(
    PLUGIN_DIR, "skills", "minimax-h3", "references", "blockout.md"
)
JOINS = os.path.join(PLUGIN_DIR, "skills", "script-to-video", "references", "joins.md")


class TestBlockout:
    """#2089 S8 (#2286): the grey block-out is in the skills as an optional
    technique with every limit Don's rulings name, and the whole-clip rule in
    the neighbouring sections says it is about finished takes."""

    def _text(self, path=H3_BLOCKOUT):
        with open(path, encoding="utf-8") as handle:
            return " ".join(handle.read().split())

    def _json_blocks(self):
        with open(H3_BLOCKOUT, encoding="utf-8") as handle:
            parts = handle.read().split("```json\n")[1:]
        return [json.loads(part.split("```", 1)[0]) for part in parts]

    def _storyboard_section(self):
        text = self._text(STORYBOARD_SKILL)
        start = text.index("### When the camera must be exact")
        return text[start : text.index("## 3b.", start)]

    def test_both_skills_point_at_it_as_optional(self):
        assert os.path.isfile(H3_BLOCKOUT)
        assert (
            "block-out (optional, last to try: `references/blockout.md`)"
            in self._text(H3_SKILL)
        )
        section = self._storyboard_section()
        assert "(optional, H3)" in section
        assert "`minimax-h3/references/blockout.md`" in section
        assert "**Optional, and the last thing to try.**" in self._text()

    @pytest.mark.parametrize(
        "limit",
        [
            "One room, one pair of people, two seeds.",
            "Weaker faces in one wide take.",
            "Stiff arms.",
            "About 40% more time",
            "A smudge in one of the six takes",
            "Look for one in every take",
            "Run only at 960x544 and 141 frames.",
            "What 352 does to a face isn't known.",
            "These counts missed the pass mark",
        ],
    )
    def test_every_limit_is_stated(self, limit):
        text = self._text()
        assert limit in text[text.index("## What held, and the limits") :]

    def test_the_storyboard_states_the_limits_in_brief(self):
        section = self._storyboard_section()
        for words in (
            "one room, one pair of people and two seeds",
            "40% more time",
            "arms come out stiff",
            "weaker faces",
            "smudge",
            "missed its probe's pass mark",
        ):
            assert words in section, words

    def test_a_ghost_take_is_redone(self):
        """#2290: both faults came from the reverse camera, and a take that
        shows a ghost isn't used."""
        for text in (self._text(), self._storyboard_section()):
            assert "2 of its 3 takes" in text
            assert "0 of 4 on wide and side" in text
            assert "Redo a take that shows a ghost" in text

    def test_a_reader_without_blender_gets_the_place_card(self):
        assert "No Blender, no block-out." in self._text()
        assert "No Blender: stay with the place card." in self._storyboard_section()
        for text in (self._text(), self._storyboard_section()):
            assert "dw doesn't render 3D" in text

    def test_the_edit_fits_the_template_it_changes(self):
        """The blocks go into a copy of `composable-references`, whose output
        size stays explicit beside the smaller reference canvas."""
        variables, configuration, arguments = self._json_blocks()
        path = os.path.join(
            REPO_ROOT, "workflows/templates/minimax/composable-references.json"
        )
        with open(path, encoding="utf-8") as handle:
            template = json.load(handle)
        pipeline = template["steps"][0]["pipeline"]

        assert (variables["width"], variables["height"]) == (960, 544)
        assert variables["num_frames"] == 141
        assert configuration == {"configs": {"canvas_short_edge": 352}}
        assert "configs" not in pipeline["configuration"]

        references = arguments["references"]
        declared = set(template["variables"]) | set(variables)
        named = {ref["from_file"].removeprefix("variable:") for ref in references}
        assert named <= declared
        kinds = [ref["reference_type"].rsplit(".", 1)[1] for ref in references]
        assert kinds == ["MiniMaxH3ImageReference"] * 3 + ["MiniMaxH3VideoReference"]
        assert (references[-1]["fps"], references[-1]["audio"]) == (24, None)

        assert "**Take `cost` and `vram_estimate` out of the copy.**" in self._text()
        for measured in ("cost", "vram_estimate"):
            del template[measured]
        pipeline["configuration"].update(configuration)
        pipeline["arguments"].update(arguments)
        template["variables"].update(variables)
        status, message = validate_data(template, load_schema("workflow"))
        assert status, message

    @pytest.mark.parametrize(
        "path, rule",
        [
            (H3_CUTS, "**The recipe: a short window, not the whole clip.**"),
            (H3_CUTS, "**Speech at a cut: never pass the whole earlier clip.**"),
            (H3_CUTS, "**Don't ask Klein's edit for a reverse card.**"),
            (H3_CUTS, "**Which to try at a cut:** the card first."),
            (JOINS, "**When A or C speaks, never pass A's whole clip**"),
        ],
    )
    def test_the_neighbouring_rules_make_room_for_it(self, path, rule):
        text = self._text(path)
        start = text.index(rule)
        assert "block-out" in text[start : start + 1200]


H3_PER_CHARACTER = os.path.join(
    PLUGIN_DIR, "skills", "minimax-h3", "references", "per-character.md"
)
COSTUME_LINK = re.compile(
    r"\*([^*]+)\* in `(minimax-h3/references/[A-Za-z0-9_.-]+\.md)`"
)


class TestCostumeChange:
    """#1591 stage A (#1594): a costume change keeps the one portrait and
    names the clothes (measured, #1193); one portrait per outfit is untested;
    the casting and storyboard skills and the drift check point at it."""

    def _section(self):
        text = open(H3_PER_CHARACTER, encoding="utf-8").read()
        start = text.index("## A costume change")
        rest = text[start + 3 :]
        end = rest.find("\n## ")
        return " ".join((rest if end < 0 else rest[:end]).split())

    def test_the_measured_path_comes_first(self):
        section = self._section()
        assert "#1193" in section
        assert section.index("#1193") < section.index("Untested")
        assert "keeps the one cast portrait" in section
        assert "not taken from the picture" in section

    def test_wardrobe_across_cuts_quotes_the_place_card_rule(self):
        section = self._section()
        quote = (
            "Hold wardrobe or a prop with the window, or by putting it in the portrait."
        )
        assert f'"{quote}"' in section
        assert "*A place card holds the set*" in section
        cuts = " ".join(open(H3_CUTS, encoding="utf-8").read().split())
        assert quote in cuts

    def test_the_outfit_portrait_is_untested_and_named(self):
        section = self._section()
        assert "**Untested (#1591):**" in section
        assert 'asset_name="cast/<name>-<outfit>", shared=True' in section
        assert "`cast-<name>-<outfit>`" in section
        assert "On `mps` it is unmeasured" in section
        assert "say so before spending" in section
        for name in (
            "templates/flux3/multi-reference",
            "templates/minimax-h3-image/multi-reference",
        ):
            assert f"`{name}`" in section
            assert os.path.isfile(os.path.join(REPO_ROOT, "workflows", name + ".json"))
        assert os.path.isfile(
            os.path.join(REPO_ROOT, "bench", "records", "h3-image.md")
        )

    def test_drift_is_checked_against_the_portrait_the_shot_used(self):
        assert "the reference is the portrait the shot used" in self._section()
        ladder = " ".join(_read(FIX_LADDER).split())
        drift = ladder[ladder.index("## Face drift") :]
        assert "the cast portrait the shot was conditioned on (per outfit" in drift

    @pytest.mark.parametrize("path", [SERIES_SKILL, STORYBOARD_SKILL])
    def test_the_casting_and_storyboard_lines_link_a_heading_that_exists(self, path):
        body = " ".join(skill_body(path).split())
        if path == SERIES_SKILL:
            body = body[body.index("## 0. Draw the cast once") : body.index("## 1-5.")]
        links = [
            m for m in COSTUME_LINK.finditer(body) if m.group(1) == "A costume change"
        ]
        assert len(links) == 1
        target = os.path.join(PLUGIN_DIR, "skills", links[0].group(2))
        headings = re.findall(r"^## (.+)$", open(target, encoding="utf-8").read(), re.M)
        assert "A costume change" in headings
        assert "`cast-<name>-<outfit>`" in body

    def test_no_skill_puts_an_outfit_key_on_a_ledger_item(self):
        """The ledger refuses unknown item fields (`dw/ledger.py`), so the
        outfit rides in the item id and the asset name, never a field."""
        for path in (H3_PER_CHARACTER, SERIES_SKILL, STORYBOARD_SKILL, FIX_LADDER):
            text = open(path, encoding="utf-8").read()
            assert not re.search(r"\boutfit\b[\"'`]?\s*:", text), path
            assert '"outfit"' not in text and "`outfit`" not in text, path

    def test_the_intents_row_is_untested(self):
        intents = os.path.join(os.path.dirname(H3_PER_CHARACTER), "intents.md")
        rows = [
            line
            for line in open(intents, encoding="utf-8").read().splitlines()
            if "§ A costume change" in line
        ]
        assert len(rows) == 1
        assert rows[0].rstrip().endswith("| untested |")
        assert "#1591" in intents_evidence("minimax-h3", rows[0])


CONTINUITY_NOTE = os.path.join(CINE_REFS, "continuity.md")
CONTINUITY_RECORD = "bench/records/continuity-grammar.md"


class TestContinuityNote:
    """#1685 stage 2 (#1705): the continuity probes (#1704) land as one
    cinematography reference note. A rule is stated only where both seeds
    held it, with its family and the record; R5 sits under "Probed and not a
    rule"; the sweep's cuts are named, R7 and R13 as measured against."""

    def _note(self):
        return " ".join(open(CONTINUITY_NOTE, encoding="utf-8").read().split())

    def _section(self, heading):
        text = open(CONTINUITY_NOTE, encoding="utf-8").read()
        start = text.index(f"\n## {heading}\n")
        rest = text[start + 4 :]
        end = rest.find("\n## ")
        return " ".join((rest if end < 0 else rest[:end]).split())

    def test_the_note_cites_the_record_and_its_status(self):
        note = self._note()
        assert f"`{CONTINUITY_RECORD}`" in note
        assert "PRELIMINARY" in note and "#1704" in note
        assert os.path.isfile(os.path.join(REPO_ROOT, CONTINUITY_RECORD))

    def test_the_skill_links_the_note_in_one_line(self):
        lines = [
            line
            for line in open(CINE_SKILL, encoding="utf-8").read().splitlines()
            if "`references/continuity.md`" in line
        ]
        assert len(lines) == 1

    def test_r1_and_r2_are_confirmed_on_klein_with_their_words(self):
        section = self._section("Sides and eyelines (FLUX 3 Klein)")
        assert (
            "**The 180-degree rule and matched eyelines (R1, R2): confirmed on Klein.**"
            in section
        )
        for phrase in (
            '"June at frame left, facing right; Marcus at frame right, facing left."',
            '"June at frame left, facing right; Marcus, off screen, at frame right, facing left."',
            '"Marcus at frame right, facing left; June, off screen, at frame left, facing right."',
        ):
            assert phrase in section, phrase
        assert "**Text holds the partner's side, not their identity.**" in section
        assert "**over-the-shoulder**" in section

    def test_the_words_are_the_record_s_treatment_prompts(self):
        record = " ".join(
            open(os.path.join(REPO_ROOT, CONTINUITY_RECORD), encoding="utf-8")
            .read()
            .split()
        )
        for phrase in (
            "June at frame left, facing right; Marcus at frame right, facing left.",
            "June at frame left, facing right; Marcus, off screen, at frame right, facing left.",
            "Marcus at frame right, facing left; June, off screen, at frame left, facing right.",
            "walks from frame left to frame right",
            "Key light from frame left, warm practical.",
        ):
            assert phrase in record, phrase

    def test_r3_is_confirmed_on_h3_with_its_words(self):
        section = self._section("Screen direction (MiniMax-H3)")
        assert "**Screen direction (R3): confirmed on H3.**" in section
        assert '"walks from frame left to frame right"' in section

    def test_r5_is_probed_and_not_a_rule(self):
        section = self._section("Probed and not a rule")
        assert (
            "**R5, the light side held within a scene (Klein): unsettled, so not a rule.**"
            in section
        )
        assert "one seed of two" in section
        assert "R5" not in self._section("Sides and eyelines (FLUX 3 Klein)")

    def test_unprobed_families_are_untested(self):
        section = self._section("Families not probed")
        assert "**LTX-2.5 and Kandinsky 6: untested**" in section

    def test_the_cuts_are_named_and_r7_r13_measured_against(self):
        section = self._section("Cut without a probe")
        for rule in ("R4", "R6", "R7", "R8", "R9", "R10", "R11", "R12", "R13"):
            assert f"**{rule}," in section, rule
        for rule in ("R7", "R13"):
            line = section[section.index(f"**{rule},") :].split("- **", 1)[0]
            assert "measured against" in line, rule

    def test_the_face_on_line_stays(self):
        staging = open(
            os.path.join(
                PLUGIN_DIR, "skills", "minimax-h3", "references", "staging.md"
            ),
            encoding="utf-8",
        ).read()
        assert "face-on at medium close-up" in " ".join(staging.split())

    def test_the_pointers_name_the_note(self):
        for path in (
            os.path.join(
                PLUGIN_DIR, "skills", "storyboard", "references", "coverage-set.md"
            ),
            os.path.join(
                PLUGIN_DIR,
                "skills",
                "series-episodes",
                "references",
                "sitcom-multicam.md",
            ),
        ):
            assert (
                "`cinematography/references/continuity.md`"
                in open(path, encoding="utf-8").read()
            ), path

    def test_the_intents_rows_cite_the_record(self):
        # Klein holds R1 and R2 only: R5 is unsettled (#1704), and the format
        # has no unsettled status, so it stays out of the index (#1705 bounce).
        for family, count in (("flux3-klein", 2), ("minimax-h3", 1)):
            intents = os.path.join(
                PLUGIN_DIR, "skills", family, "references", "intents.md"
            )
            rows = [
                line
                for line in open(intents, encoding="utf-8").read().splitlines()
                if "`cinematography/references/continuity.md`" in line
            ]
            assert len(rows) == count, family
            assert all(
                f"`{CONTINUITY_RECORD}`" in intents_evidence(family, row)
                for row in rows
            ), family
            assert not any("key light" in row for row in rows), family


TERRITORIES = ("European Union", "United Kingdom", "Republic of Korea", "United States")


class TestMiniMaxLicenceTerritory:
    """#1825: both MiniMax skills say the licence grants use only outside the
    EU, the UK, the Republic of Korea and the US, Outputs included (§V.4), with
    each licence's own authorization threshold (§IV.1)."""

    def test_the_h3_image_skill_names_the_territories_and_us_1m(self):
        text = h3_image_text()
        assert "MiniMax-H3-Image Community License" in text
        for territory in TERRITORIES:
            assert territory in text
        assert "Outputs" in text and "§V.4" in text
        assert "US$1M" in text and "hosted service" in text

    def test_the_h3_skill_names_the_territories_and_us_20m_for_pika_too(self):
        text = " ".join(skill_body(H3_SKILL).split())
        assert "MiniMax H3 Community License" in text
        assert "Pika H3 Flex" in text
        for territory in TERRITORIES:
            assert territory in text
        assert "Outputs" in text and "§V.4" in text
        assert "US$20M" in text


def test_h3_dead_air_hands_the_pick_to_assemble_and_score():
    """#2154: the bed from the cut goes in assemble-and-score's variables."""
    path = os.path.join(
        REPO_ROOT,
        "plugins",
        "dw",
        "skills",
        "minimax-h3",
        "references",
        "watching-a-run.md",
    )
    body = _flat(_read(path))
    section = body[body.index("`shot_dead_air`") : body.index("`shot_bed_drop`")]
    for name in (
        "assemble-and-score",
        "bed_start_seconds",
        "bed_seconds",
        "bed_gain",
    ):
        assert name in section, name
    for command in ("slice_audio", "loop_audio", "mix_audio"):
        assert command not in section, command


BED_TEACHING_FILES = sorted(
    path
    for path in glob.glob(
        os.path.join(PLUGIN_DIR, "skills", "**", "*.md"), recursive=True
    )
    if "bed_gain" in skill_body(path) and "find_loop_bed" in skill_body(path)
)


@pytest.mark.parametrize("path", BED_TEACHING_FILES)
def test_a_file_teaching_a_picked_bed_warns_off_a_speech_window(path):
    """A looped window holding speech repeats its words under every gap (#2155)."""
    text = " ".join(skill_body(path).split())

    assert "window holding speech brings the hole back" in text


@pytest.mark.parametrize("path", [H3_CHAINS, H3_CUTS])
def test_h3_drift_references_point_at_the_texture_bands_guide(path):
    """A chain or cut drift question reaches the texture measure directly (#2162)."""
    text = " ".join(skill_body(path).split())

    assert "compare_outputs(texture_bands=true)" in text
    assert "*Comparing outputs*, *Texture bands*" in text


@pytest.mark.parametrize("name", ["video-to-sound-effects", "text-to-sound-effect"])
def test_skills_give_the_sound_effect_templates_the_name_the_server_accepts(name):
    """`get_workflow` refuses the bare name; it wants `templates/<name>` (#2211)."""
    assert os.path.isfile(
        os.path.join(REPO_ROOT, "workflows", "templates", f"{name}.json")
    )
    files = glob.glob(os.path.join(PLUGIN_DIR, "skills", "**", "*.md"), recursive=True)
    bare = []
    for path in files:
        with open(path, encoding="utf-8") as handle:
            if f"`{name}`" in handle.read():
                bare.append(os.path.relpath(path, PLUGIN_DIR))

    assert files and not bare
