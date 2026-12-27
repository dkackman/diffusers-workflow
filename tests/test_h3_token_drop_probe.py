"""The token-drop probe's hooks, on a small fake transformer (#2264, #1989).

Version 1 replayed the first step's timestep, audio and text on every later step, so its
dropped clips measured that and not the drop.
"""

import json

import pytest
import torch

from bench import h3_reference_token_drop_probe as probe_script

TEXT, IMAGE, AUDIO, TARGET = 3, 4, 2, 16
LATENTS, GRID = 2, 4  # a 5-frame reference: 17 * 0 + 5 pixel frames, 5 * 0 + 2 latents
REFERENCE = LATENTS * GRID * GRID
CHANNELS = 6


def grid_rows(time, size):
    axis = torch.arange(size)
    i, j = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack([torch.full((size * size,), time), i.flatten(), j.flatten()], 1)


def layout():
    """[text, image reference, <Video 1>, audio, target video], as ref2va lays it out."""
    rows = [
        torch.arange(TEXT)[:, None].expand(-1, 3),
        grid_rows(10, 2),
        *(grid_rows(11 + k, GRID) for k in range(LATENTS)),
        torch.arange(20, 20 + AUDIO)[:, None].expand(-1, 3),
        grid_rows(30, GRID),
    ]
    position_ids = torch.cat(rows)
    seq = position_ids.shape[0]
    audio_start = TEXT + IMAGE + REFERENCE
    audio = torch.arange(audio_start, audio_start + AUDIO)
    video = torch.cat(
        [torch.arange(TEXT, audio_start), torch.arange(audio_start + AUDIO, seq)]
    )
    tags = torch.zeros(seq, dtype=torch.long)
    tags[video], tags[audio] = 1, 2
    return {
        "position_ids": position_ids,
        "token_tags": tags,
        "video_indices": video,
        "audio_indices": audio,
        "text_indices": torch.arange(TEXT),
    }


def step(shared, n):
    """One denoise step's call: only the layout tensors are shared between steps."""
    seq = shared["position_ids"].shape[0]
    generator = torch.Generator().manual_seed(n)
    return {
        "hidden_states": torch.rand(
            1, shared["video_indices"].numel(), CHANNELS, generator=generator
        ),
        "audio_hidden_states": torch.rand(1, AUDIO, CHANNELS, generator=generator),
        "encoder_hidden_states": torch.rand(1, TEXT, CHANNELS, generator=generator),
        "timestep": torch.tensor([0.0, 1.0 - n / 10]),
        "timestep_indices": (torch.arange(seq) + n) % 2,
        "return_dict": False,
        **shared,
    }


class FakeTransformer(torch.nn.Module):
    """Records what it receives; its video output is its input, plus one."""

    def __init__(self):
        super().__init__()
        self.received = []

    def forward(self, **kwargs):
        self.received.append(kwargs)
        return kwargs["hidden_states"] + 1, kwargs["audio_hidden_states"]


@pytest.fixture
def rig():
    probe = probe_script.Probe()
    generator = torch.Generator().manual_seed(0)
    probe.pixels = (torch.rand(3, 5, 64, 64, generator=generator) * 255).byte()
    probe.clip = {"_start": 0.0, "_name": "test"}
    module = FakeTransformer()
    probe_script.install_drop(probe, module)
    return probe, module


def test_every_step_gets_its_own_inputs(rig):
    """The v1 bug: the second step ran on the first one's timestep, audio and text."""
    probe, module = rig
    probe.share = 0.5
    shared = layout()
    first, second = step(shared, 1), step(shared, 2)
    module(**first)
    module(**second)

    assert len(module.received) == 2
    for passed, received in zip((first, second), module.received):
        for name in ("timestep", "audio_hidden_states", "encoder_hidden_states"):
            assert torch.equal(received[name], passed[name]), name
        # the kept rows of this step's own per-row tensors, found by their positions
        kept = [
            next(
                k
                for k, original in enumerate(passed["position_ids"].tolist())
                if original == position
            )
            for position in received["position_ids"].tolist()
        ]
        assert len(kept) == len(passed["position_ids"]) - REFERENCE // 2
        assert torch.equal(
            received["timestep_indices"], passed["timestep_indices"][kept]
        )
        assert torch.equal(received["token_tags"], passed["token_tags"][kept])
    assert probe.clip["timesteps"] == [[0.0, 0.9], [0.0, 0.8]]


def test_dropped_rows_come_back_in_place(rig):
    probe, module = rig
    probe.share = 0.5
    call = step(layout(), 1)
    video, audio = module(**call)

    assert video.shape == call["hidden_states"].shape
    dropped = (video == 0).all(-1)[0]
    assert int(dropped.sum()) == REFERENCE // 2
    # nothing outside <Video 1>, and none of its first latent frame
    first_droppable = IMAGE + GRID * GRID
    assert not dropped[:first_droppable].any()
    assert not dropped[IMAGE + REFERENCE :].any()
    assert torch.equal(video[0, ~dropped], call["hidden_states"][0, ~dropped] + 1)
    assert audio is call["audio_hidden_states"]


def test_zero_drop_changes_nothing(rig):
    probe, module = rig
    call = step(layout(), 1)
    video, _ = module(**call)

    assert set(module.received[0]) == set(call)
    assert all(module.received[0][name] is value for name, value in call.items())
    assert torch.equal(video, call["hidden_states"] + 1)


@pytest.mark.parametrize("name", ["timestep", "audio_hidden_states"])
def test_a_replayed_input_stops_the_run(rig, monkeypatch, name):
    probe, module = rig
    probe.share = 0.5
    shared = layout()
    first = step(shared, 1)
    module(**first)
    real = probe_script.shorten
    monkeypatch.setattr(
        probe_script,
        "shorten",
        lambda kwargs, plan: {**real(kwargs, plan), name: first[name]},
    )
    with pytest.raises(probe_script.StaleInput, match=name):
        module(**step(shared, 2))
    assert name in probe.stale
    assert len(module.received) == 1


def test_a_repeated_timestep_stops_the_run(rig):
    probe, module = rig
    shared = layout()
    module(**step(shared, 1))
    with pytest.raises(probe_script.StaleInput, match="timestep"):
        module(**step(shared, 1))


def test_the_clips_are_the_approved_ten():
    names = [name for *_, name in probe_script.clip_list()]
    assert len(names) == len(set(names)) == 10
    assert sum(name.startswith("c768") for name in names) == 6
    assert not any(name.startswith("c384-d70") for name in names)


def clips(saving, sface):
    walls = {0.0: 1000.0, 0.5: 1000.0 * (1 - saving), 0.7: 500.0}
    return [
        {
            "name": name,
            "clip": f"{name}.mp4",
            "canvas": canvas,
            "share": share,
            "seed": seed,
            "sha256": name,
            "first_forward_s": 90.0,
            "wall_s": walls[share] * canvas / 768,
            "sface_median": 0.20 if share == 0.0 and sface else sface,
        }
        for canvas, share, seed, name in probe_script.clip_list()
    ]


def test_gate_lines():
    lines = probe_script.gate(clips(0.375, 0.18))["lines"]
    gated = [line for line in lines if line["gated"]]
    assert [line["clip"] for line in gated] == ["c768-d50-s1946", "c768-d50-s1947"]
    assert all(line["wall_ok"] and line["sface_ok"] for line in gated)
    small = [line for line in lines if "under_1_5x" in line]
    assert [line["clip"] for line in small] == ["c384-d50-s1946", "c384-d50-s1947"]

    failed = probe_script.gate(clips(0.1, 0.10))["lines"][0]
    assert not failed["wall_ok"] and not failed["sface_ok"]
    missing = probe_script.gate(clips(0.375, None))["lines"][0]
    assert missing["missing"] == "face drift" and "sface_ok" not in missing


class FakeServer:
    """The three client calls the probe makes, with one face-drift result to give."""

    def __init__(self, reused=False):
        self.payloads = []
        self.entry = {"files": ["run/final/drift.json"], "reused": reused}

    def post_json(self, path, payload):
        self.payloads.append(payload)
        return {"id": f"job-{len(self.payloads)}"}

    def get_json(self, path):
        return {"status": "succeeded", "manifest": [self.entry]}

    def get_bytes_if(self, path, accept):
        shot = {"similarity_median": 0.2, "similarity_min": 0.1}
        shot.update(faces_found=8, frames_sampled=8)
        return json.dumps({"measurements": [shot]}).encode(), "application/json"


def test_faces_are_measured_by_jobs_on_the_published_clips():
    state = {"clips": clips(0.375, None)}
    server = FakeServer()
    probe_script.measure_faces(state, server, lambda: None)

    faces, text = server.payloads[:-1], server.payloads[-1]
    assert [p["arguments"]["video"] for p in faces] == [
        f"asset:probe-1989/{row['clip']}" for row in state["clips"]
    ]
    assert probe_script.complete(state)
    assert all("sface_ok" in x for x in state["gate"]["lines"] if x["gated"])
    parts = text["workflow"]["steps"][0]["task"]["arguments"]["parts"]
    assert len(parts) == 11 and "job-10" in parts[-1]


def test_a_face_result_from_an_earlier_file_is_not_this_clips():
    state = {"clips": clips(0.375, None)[:1]}
    probe_script.measure_faces(state, FakeServer(reused=True), lambda: None)
    assert "reused" in state["clips"][0]["sface_error"]
    assert state["clips"][0]["sface_median"] is None


def test_the_text_record_is_a_valid_workflow(tmp_path):
    from dw.workflow import Workflow

    definition = probe_script.record_workflow({"clips": clips(0.375, 0.2)})
    Workflow(definition, str(tmp_path), "record.json").validate()
