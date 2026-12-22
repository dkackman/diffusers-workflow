"""#2081 (#2065 stage 2): `templates/generate-speech` takes a `voice_preset`,
default null, so a second scratch voice is one argument away (Bark's
`v2/en_speaker_0..9`) while the default MMS run is unchanged."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from dw.server.app import create_app
from dw.server.jobs import JobManager
from dw.tasks.speech_generation import _with_voice_controls
from tests.test_server import ScriptedWorkerManager, success_script

TEMPLATES = Path(__file__).resolve().parent.parent / "workflows" / "templates"
TEMPLATE = TEMPLATES / "generate-speech.json"


def _template():
    return json.loads(TEMPLATE.read_text())


@pytest.fixture
def client(tmp_path):
    workflows = tmp_path / "workflows"
    workflows.mkdir()
    manager = JobManager(
        str(tmp_path / "outputs"),
        worker_manager=ScriptedWorkerManager(success_script),
        history_path=str(tmp_path / "jobs.sqlite"),
        workflow_dir=str(workflows),
    )
    app = create_app(
        workflow_dir=str(workflows),
        output_dir=str(tmp_path / "outputs"),
        job_manager=manager,
        examples_dirs=[str(TEMPLATES)],
    )
    with TestClient(app, base_url="http://localhost") as client:
        yield client


def test_voice_preset_defaults_to_null_and_reaches_the_task():
    definition = _template()

    assert definition["variables"]["voice_preset"] is None
    # The default model stays MMS (tests/test_real_models.py speaks with it)
    assert definition["variables"]["model_name"] == "facebook/mms-tts-eng"
    arguments = definition["steps"][0]["task"]["arguments"]
    assert arguments["voice_preset"] == "variable:voice_preset"


def test_description_names_the_second_voice_route():
    description = _template()["description"]

    assert "suno/bark-small" in description
    assert "v2/en_speaker_0" in description
    assert "voice_preset" in description
    assert "one voice" in description
    assert "'sample_rate'" in description


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"voice_preset": None},
        {"model_name": "suno/bark-small", "voice_preset": "v2/en_speaker_0"},
        {"model_name": "suno/bark-small", "voice_preset": "v2/en_speaker_6"},
    ],
    ids=["omitted", "null", "bark-speaker-0", "bark-speaker-6"],
)
def test_template_validates_with_and_without_a_preset(client, arguments):
    answer = client.post(
        "/api/validate?sizes=false",
        json={"workflow_path": "generate-speech", "arguments": arguments},
    ).json()

    assert answer["valid"] is True, answer["errors"]


class _SingleVoicePipe:
    """An MMS/VITS pipeline as the task sees it: no processor to take a preset."""

    processor = None
    model = SimpleNamespace(config=SimpleNamespace(model_type="vits"))


def test_null_preset_on_the_default_model_speaks_as_today():
    forward = _with_voice_controls(
        _SingleVoicePipe(), "facebook/mms-tts-eng", None, None, {}, "cpu", None
    )

    assert forward == {}


def test_a_preset_on_the_default_model_is_refused_with_the_task_message():
    with pytest.raises(ValueError, match="takes no 'voice_preset' - it has one voice"):
        _with_voice_controls(
            _SingleVoicePipe(),
            "facebook/mms-tts-eng",
            "v2/en_speaker_0",
            None,
            {},
            "cpu",
            None,
        )


class _BarkPipe:
    """A Bark pipeline as the task sees it: a processor with a preset table."""

    processor = SimpleNamespace(
        speaker_embeddings={
            "repo_or_path": "suno/bark-small",
            "v2/en_speaker_0": {},
            "v2/en_speaker_1": {},
        }
    )
    model = SimpleNamespace(config=SimpleNamespace(model_type="bark"))


def test_an_unknown_bark_preset_is_refused_naming_the_presets():
    with pytest.raises(ValueError, match="no voice_preset 'v2/en_speaker_99'") as err:
        _with_voice_controls(
            _BarkPipe(), "suno/bark-small", "v2/en_speaker_99", None, {}, "cpu", None
        )

    assert "v2/en_speaker_0, v2/en_speaker_1" in str(err.value)


def test_a_known_bark_preset_passes():
    forward = _with_voice_controls(
        _BarkPipe(), "suno/bark-small", "v2/en_speaker_1", None, {}, "cpu", None
    )

    assert forward == {}
