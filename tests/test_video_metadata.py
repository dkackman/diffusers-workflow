"""A video saved with `embed_metadata` carries its generation record in the
container (the `dw` tag, written by dw.media.faststart's remux) plus a
readable `comment` line, and read_embedded_metadata reads it back (#1879)."""

import json
import logging

import av
from PIL import Image

from dw import media, writers
from dw.result import Result

METADATA = {
    "step_name": "clip",
    "seed": 42,
    "model_name": "some/model",
    "workflow": {"id": "wf", "steps": [{"name": "clip"}]},
    "arguments": {
        "prompt": "a cat on a mat",
        "negative_prompt": "blurry",
        "num_inference_steps": 8,
    },
}


def _frames(count=8):
    return [Image.new("RGB", (32, 32), (i * 10, 0, 0)) for i in range(count)]


def _save(tmp_path, metadata=METADATA, embed=True, content_type="video/mp4"):
    definition = {"content_type": content_type, "fps": 8}
    if embed is not None:
        definition["embed_metadata"] = embed
    result = Result(definition)
    if metadata is not None:
        result.set_metadata(metadata)
    result.add_result({"videos": [_frames()]})
    result.save(str(tmp_path), "clip")
    [saved] = [p for p in tmp_path.rglob("clip*") if p.suffix in (".mp4", ".mov")]
    return str(saved)


def _tags(path):
    with av.open(path) as container:
        return dict(container.metadata)


def test_a_saved_mp4_round_trips_its_metadata(tmp_path):
    path = _save(tmp_path)

    assert writers.read_embedded_metadata(path) == METADATA
    tags = _tags(path)
    assert json.loads(tags["dw"]) == METADATA
    assert tags["comment"] == (
        "a cat on a mat Negative prompt: blurry Steps: 8, Seed: 42, Model: some/model"
    )


def test_the_tagged_file_is_still_faststart_and_plays(tmp_path):
    from tests.test_faststart import _top_level_atoms

    path = _save(tmp_path)

    atoms = _top_level_atoms(path)
    assert atoms.index("moov") < atoms.index("mdat")
    with av.open(path) as container:
        assert sum(1 for _ in container.decode(video=0)) == 8


def test_a_quicktime_result_round_trips_too(tmp_path):
    path = _save(tmp_path, content_type="video/quicktime")

    assert path.endswith(".mov")
    assert writers.read_embedded_metadata(path) == METADATA


def test_a_200_kb_prompt_round_trips_intact(tmp_path):
    prompt = "".join(chr(0x41 + i % 26) for i in range(200_000)) + " ünïcødé"
    metadata = {**METADATA, "arguments": {"prompt": prompt}}

    path = _save(tmp_path, metadata=metadata)

    assert writers.read_embedded_metadata(path)["arguments"]["prompt"] == prompt


def test_without_the_flag_there_is_no_dw_tag(tmp_path):
    path = _save(tmp_path, embed=None)

    assert "dw" not in _tags(path)
    assert "comment" not in _tags(path)
    assert writers.read_embedded_metadata(path) is None


def test_the_flag_false_leaves_the_file_untagged(tmp_path):
    path = _save(tmp_path, embed=False)

    assert "dw" not in _tags(path)


def test_faststart_fallback_leaves_the_file_untagged_and_raises_nothing(
    tmp_path, caplog
):
    path = tmp_path / "broken.mp4"
    path.write_bytes(b"\x00" * 64)

    with caplog.at_level(logging.DEBUG, logger="dw"):
        media.faststart(str(path), tags=writers.video_metadata_tags(METADATA))

    assert path.read_bytes() == b"\x00" * 64
    assert not (tmp_path / "broken.mp4.faststart").exists()
    assert "without its generation metadata" in caplog.text
    assert writers.read_embedded_metadata(str(path)) is None


def test_a_tag_over_the_read_limit_is_ignored(tmp_path, monkeypatch):
    path = _save(tmp_path)
    monkeypatch.setattr(writers, "MAX_VIDEO_METADATA_BYTES", 16)

    assert writers.read_embedded_metadata(path) is None


def test_a_dw_tag_that_is_not_a_json_object_reads_as_none(tmp_path):
    path = _save(tmp_path, embed=None)
    media.faststart(path, tags={"dw": "not json"})
    assert writers.read_embedded_metadata(path) is None

    media.faststart(path, tags={"dw": "[1, 2]"})
    assert writers.read_embedded_metadata(path) is None


def test_reading_an_unreadable_video_returns_none(tmp_path):
    path = tmp_path / "x.mov"
    path.write_bytes(b"garbage")

    assert writers.read_embedded_metadata(str(path)) is None


def test_the_summary_leaves_out_what_is_absent():
    assert writers.generation_summary({}) == ""
    assert writers.generation_summary({"seed": 7}) == "Seed: 7"
    assert (
        writers.generation_summary(
            {"arguments": {"prompt": "a dog", "num_inference_steps": 4}}
        )
        == "a dog Steps: 4"
    )
    # a non-string prompt (a list of prompts, a reference) is not a line
    assert writers.generation_summary({"arguments": {"prompt": ["a", "b"]}}) == ""


def test_the_summary_is_not_json():
    """A viewer that reads a JSON comment as a ComfyUI graph must not misparse it."""
    tags = writers.video_metadata_tags(METADATA)
    assert not tags["comment"].lstrip().startswith("{")


def test_no_comment_tag_when_there_is_nothing_readable():
    assert "comment" not in writers.video_metadata_tags({"step_name": "x"})


def _warnings(monkeypatch):
    warnings = []
    monkeypatch.setattr(writers, "emit_warning", warnings.append)
    return warnings


def test_a_record_over_the_limit_is_written_without_its_workflow(tmp_path, monkeypatch):
    """The writer keeps to the reader's cap (#1899): what it embeds, the
    reader reads back."""
    warnings = _warnings(monkeypatch)
    big = {**METADATA, "workflow": {"id": "wf", "note": "x" * 4000}}
    monkeypatch.setattr(writers, "MAX_VIDEO_METADATA_BYTES", 2000)

    path = _save(tmp_path, metadata=big)

    expected = {k: v for k, v in METADATA.items() if k != "workflow"}
    assert writers.read_embedded_metadata(path) == expected
    assert _tags(path)["comment"].startswith("a cat on a mat")
    [warning] = warnings
    assert "workflow" in warning and "2000" in warning


def test_a_record_over_the_limit_without_its_workflow_is_not_tagged(
    tmp_path, monkeypatch
):
    warnings = _warnings(monkeypatch)
    big = {**METADATA, "arguments": {"prompt": "ü" * 3000}}
    monkeypatch.setattr(writers, "MAX_VIDEO_METADATA_BYTES", 2000)

    path = _save(tmp_path, metadata=big)

    tags = _tags(path)
    assert "dw" not in tags
    assert tags["comment"].startswith("ü")
    assert writers.read_embedded_metadata(path) is None
    [warning] = warnings
    assert "not embedded" in warning


def test_a_record_at_the_limit_is_written_whole_and_warns_nothing(monkeypatch):
    warnings = _warnings(monkeypatch)
    size = len(json.dumps(METADATA, default=str).encode("utf-8"))
    monkeypatch.setattr(writers, "MAX_VIDEO_METADATA_BYTES", size)

    tags = writers.video_metadata_tags(METADATA)

    assert json.loads(tags["dw"]) == METADATA
    assert warnings == []


def test_control_characters_do_not_cut_the_comment_short(tmp_path):
    """A NUL in the prompt ended the comment tag at it (#1899)."""
    metadata = {
        **METADATA,
        "arguments": {
            "prompt": "a cat\x00 on\x07 a\x1b mat\x7f,\ttabbed\nand a second line",
            "negative_prompt": "blur\x00ry",
            "num_inference_steps": 8,
        },
    }

    path = _save(tmp_path, metadata=metadata)

    assert _tags(path)["comment"] == (
        "a cat on a mat,\ttabbed\nand a second line Negative prompt: blurry "
        "Steps: 8, Seed: 42, Model: some/model"
    )
    # the record itself is JSON, which escapes them: the prompt is intact
    assert writers.read_embedded_metadata(path) == metadata


def test_the_brand_tags_are_not_doubled_by_the_tagging_remux(tmp_path):
    """`use_metadata_tags` writes the source's own brand tags back as
    metadata keys, and a reader then joins them onto the container's:
    `major_brand: 'isom;isom'` (#1899)."""
    path = _save(tmp_path)

    tags = _tags(path)
    assert tags["major_brand"] == "isom"
    assert ";" not in tags["minor_version"]
    assert ";" not in tags["compatible_brands"]
    # ... and what else the source carried is still copied
    assert "encoder" in tags
    assert writers.read_embedded_metadata(path) == METADATA
