"""The trim-and-fade finishing template must not encode lossily (#1912)."""

import os

import numpy as np
import soundfile as sf

from dw.workflow import workflow_from_file

TEMPLATE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "workflows",
    "templates",
    "audio-trim-fade.json",
)


def test_a_wav_in_gives_a_wav_out(tmp_path):
    source = tmp_path / "score.wav"
    sf.write(source, 0.5 * np.sin(np.linspace(0, 2000, 16000)), 16000)
    out = tmp_path / "out"
    out.mkdir()

    workflow = workflow_from_file(TEMPLATE, str(out))
    workflow.run({"input_audio": str(source), "fade_out_ms": 100})

    written = [p for p in out.rglob("*") if p.suffix in (".wav", ".mp3")]
    assert [p.suffix for p in written] == [".wav"]
    assert sf.info(written[0]).format == "WAV"
