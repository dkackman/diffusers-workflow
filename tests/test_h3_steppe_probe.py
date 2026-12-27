"""The Steppe probe's bookkeeping (#2266): which arms run, the minute cap, what a resume
skips, and what the Steppe process refuses. No GPU, no weights and no Steppe import; the
flicker mode runs for real on small clips."""

import argparse
import json
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from bench import h3_steppe_probe as probe


def clip_state(tmp_path, arm, ok=True):
    clip = tmp_path / f"{arm}.mp4"
    clip.write_bytes(arm.encode())
    return {
        "clip": str(clip),
        "clip_sha256": probe.sha256(clip),
        "decodes": 1,
        "colour": {"ok": ok},
    }


# --- arms ---------------------------------------------------------------------


def test_every_arm_runs_by_default_with_steppes_first_clip_first():
    assert probe.select_arms() == ["T1-B", "T1-D", "T2-B", "T2-D"]


def test_a_selection_keeps_the_run_order():
    assert probe.select_arms(["T2-D", "T1-B"]) == ["T1-B", "T2-D"]


@pytest.mark.parametrize("name", ["T1-A", "T3-B", "B"])
def test_an_arm_the_script_does_not_make_is_refused(name):
    with pytest.raises(ValueError, match=name):
        probe.select_arms(["T1-B", name])


@pytest.mark.parametrize("values", [["T1"], ["=a.mp4"], ["T1="], ["T1=a", "T1=b"]])
def test_a_malformed_named_path_is_refused(values):
    with pytest.raises(ValueError):
        probe.named_paths(values, "--source")


# --- the minute cap -----------------------------------------------------------


def test_the_budget_counts_earlier_runs_and_holds_back_the_reserve():
    now = [0.0]
    budget = probe.Budget(10, 100, 45, clock=lambda: now[0])
    assert budget.left() == 45
    budget.start()
    now[0] = 30 * 60
    assert budget.spent() == 40
    assert budget.left() == 15
    now[0] = 46 * 60
    assert budget.left() < 0


def runner(tmp_path, spent):
    args = argparse.Namespace(out=str(tmp_path), publish_dir=None)
    instance = object.__new__(probe.Runner)
    instance.args = args
    instance.state = {}
    instance.state_path = tmp_path / "probe.json"
    instance.budget = probe.Budget(spent, 100, 45)
    instance.torch = None
    return instance


def test_a_step_past_the_cap_never_starts(tmp_path):
    with pytest.raises(probe.CapReached, match="T1-D decode"):
        runner(tmp_path, 55).step("T1-D", "decode", lambda: pytest.fail("it ran"))


def test_a_finished_step_is_on_disk_at_once(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "measured", lambda torch, run: (run(), {"seconds": 1}))
    assert runner(tmp_path, 5).step("T1-D", "decode", lambda: "frames") == "frames"
    saved = json.loads((tmp_path / "probe.json").read_text())
    assert saved["steps"] == {"T1-D": {"decode": {"seconds": 1}}}
    assert saved["spent_min"] == 5


# --- resume -------------------------------------------------------------------


def test_a_resume_skips_finished_arms_only(tmp_path):
    state = {"arms": {"T1-B": clip_state(tmp_path, "T1-B")}}
    assert probe.pending_arms(state, list(probe.RUN_ORDER)) == ["T1-D", "T2-B", "T2-D"]


def test_a_changed_or_missing_clip_is_made_again(tmp_path):
    state = {
        "arms": {arm: clip_state(tmp_path, arm) for arm in ("T1-B", "T1-D", "T2-B")}
    }
    (tmp_path / "T1-B.mp4").write_bytes(b"other")
    (tmp_path / "T1-D.mp4").unlink()
    assert probe.pending_arms(state, ["T1-B", "T1-D", "T2-B"]) == ["T1-B", "T1-D"]


def test_only_a_steppe_clip_is_held_to_the_colour_check(tmp_path):
    state = {
        "arms": {arm: clip_state(tmp_path, arm, ok=False) for arm in ("T1-B", "T1-D")}
    }
    assert probe.pending_arms(state, ["T1-B", "T1-D"]) == ["T1-B"]


def test_a_third_steppe_decode_is_refused(tmp_path):
    instance = runner(tmp_path, 5)
    instance.state = {
        "arms": {"T1-B": {**clip_state(tmp_path, "T1-B", ok=False), "decodes": 2}}
    }
    with pytest.raises(probe.ColourFailed, match="2 times"):
        instance.run("T1-B")


def test_a_resume_over_a_changed_source_is_refused(tmp_path):
    take = tmp_path / "take.mp4"
    take.write_bytes(b"one")
    state = {}
    probe.check_sources(state, {"T1": str(take)})
    probe.check_sources(state, {"T1": str(take)})
    take.write_bytes(b"two")
    with pytest.raises(ValueError, match="T1"):
        probe.check_sources(state, {"T1": str(take)})


def test_state_round_trips_and_leaves_no_partial_file(tmp_path):
    path = tmp_path / "probe.json"
    assert probe.load_state(path) == {}
    probe.save_state(path, {"spent_min": 4})
    assert probe.load_state(path) == {"spent_min": 4}
    assert [p.name for p in tmp_path.iterdir()] == ["probe.json"]


# --- starting -----------------------------------------------------------------


def arguments(tmp_path, *more):
    take = tmp_path / "take.mp4"
    take.write_bytes(b"take")
    return [
        "--out", str(tmp_path / "out"), "--worker-out", str(tmp_path / "worker"),
        "--code-dir", "code", "--weights", "weights", "--source", f"T1={take}",
        *more,
    ]  # fmt: skip


def test_a_missing_source_does_not_start(tmp_path):
    assert probe.main(arguments(tmp_path)) == 2


def test_a_busy_or_silent_server_does_not_start(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "card_check", lambda torch: {"ok": True})
    monkeypatch.setattr(probe, "check_worker", lambda args, out: {"cards": 1})
    monkeypatch.setattr(probe, "Runner", lambda *a: pytest.fail("it started"))
    only_t1 = ("--arms", "T1-B", "T1-D")
    for answer in ({"idle": False, "running": ["a"]}, {"idle": False, "error": "x"}):
        monkeypatch.setattr(probe, "idle_check", lambda server, token, a=answer: a)
        assert probe.main(arguments(tmp_path, *only_t1)) == 2


def test_an_unreachable_server_is_not_idle():
    assert probe.idle_check("http://127.0.0.1:9", None)["idle"] is False


# --- colour -------------------------------------------------------------------


def frames(size, scale=1.0, shift=0):
    ramp = np.linspace(40, 200, size[0] * size[1] * 3).reshape(size[1], size[0], 3)
    return [Image.fromarray((ramp * scale + shift).astype(np.uint8))] * 5


def test_the_colour_check_passes_the_same_picture_larger():
    assert probe.colour_check(frames((60, 34)), frames((120, 68)))["ok"]


@pytest.mark.parametrize("change", [{"shift": 20}, {"scale": 0.7, "shift": 36}])
def test_the_colour_check_fails_a_cast_or_lost_contrast(change):
    assert not probe.colour_check(frames((60, 34)), frames((60, 34), **change))["ok"]


# --- the Steppe process ---------------------------------------------------------


def test_the_steppe_command_is_isolated_offline_and_time_limited(tmp_path):
    args = argparse.Namespace(
        worker_prefix="sudo -u someone", code_dir="/code", weights="/w.safetensors"
    )
    command = probe.worker_command(args, "/in", "/out", "/report", 2)
    assert command[:5] == ["sudo", "-u", "someone", "timeout", "120"]
    assert "HF_HUB_OFFLINE=1" in command
    python = command.index(sys.executable)
    assert command[python + 1] == "-I"
    assert command[command.index("--weights") + 1] == "/w.safetensors"


def test_the_steppe_step_refuses_an_unisolated_python(tmp_path):
    flags = ["--code-dir", "c", "--weights", "w", "--latents-in", "i"]
    with pytest.raises(RuntimeError, match="python -I"):
        probe.main(["steppe-worker", *flags, "--latents-out", "o", "--report", "r"])


def git(folder, *arguments):
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    return subprocess.run(
        ["git", "-C", str(folder), *identity, *arguments],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def test_the_pins_refuse_other_code_a_dirty_tree_and_other_weights(
    tmp_path, monkeypatch
):
    code = tmp_path / "code"
    code.mkdir()
    git(code, "init", "-q")
    (code / ".gitignore").write_text("*.pyc\n")
    git(code, "add", ".")
    git(code, "commit", "-qm", "one")
    weights = tmp_path / "w"
    weights.write_bytes(b"weights")

    with pytest.raises(ValueError, match="not the approved"):
        probe.verify_pins(code, weights)
    monkeypatch.setattr(probe, "STEPPE_COMMIT", git(code, "rev-parse", "HEAD"))
    with pytest.raises(ValueError, match="SHA-256"):
        probe.verify_pins(code, weights)
    monkeypatch.setattr(probe, "WEIGHTS_SHA256", probe.sha256(weights))
    probe.verify_pins(code, weights)
    (code / "stray.pyc").write_bytes(b"ignored, and importable")
    with pytest.raises(ValueError, match="not clean"):
        probe.verify_pins(code, weights)


# --- the latents between the two accounts ----------------------------------------

STEPPE_STUB = {
    "__init__.py": "",
    "model.py": """
class Model:
    def to(self, device): return self
    def plan(self, *shape): return None

class Upscaler:
    model = Model()
    def upscale(self, latents, settings):
        return latents.repeat_interleave(2, 3).repeat_interleave(2, 4)

def load_upscaler_file(path): return Upscaler()
""",
    "sampling.py": """
def UpscaleSettings(**settings): return settings
def pad_to_window_grid(latents, spatial): return latents
""",
}

# The worker's own entry point, isolated as in a real run, with the stub's pins
WORKER = """
import importlib.util, sys
script, commit, digest = sys.argv[1:4]
spec = importlib.util.spec_from_file_location("probe", script)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
probe.STEPPE_COMMIT, probe.WEIGHTS_SHA256 = commit, digest
sys.exit(probe.main(sys.argv[4:]))
"""


def mode(path):
    return path.stat().st_mode & 0o777


@pytest.fixture
def stub_worker(tmp_path, monkeypatch):
    """Runner arguments whose Steppe process really runs, on the CPU over a stub."""
    code = tmp_path / "code"
    (code / "steppe").mkdir(parents=True)
    for name, text in STEPPE_STUB.items():
        (code / "steppe" / name).write_text(text)
    git(code, "init", "-q")
    git(code, "add", ".")
    git(code, "commit", "-qm", "stub")
    weights = tmp_path / "weights"
    weights.write_bytes(b"weights")
    worker_out = tmp_path / "worker"
    worker_out.mkdir()
    pins = [git(code, "rev-parse", "HEAD"), probe.sha256(weights)]
    real = probe.worker_command

    def command(*args, **kwargs):
        built = real(*args, **kwargs)
        python = built.index(sys.executable)  # drops `timeout`, which macOS lacks
        script, *flags = built[python + 2 :]
        environment = ["env", "HF_HUB_OFFLINE=1"]
        isolated = [sys.executable, "-I", "-c", WORKER]
        return [*environment, *isolated, script, *pins, *flags, "--device", "cpu"]

    monkeypatch.setattr(probe, "worker_command", command)
    return argparse.Namespace(
        worker_prefix="", code_dir=code, weights=weights, worker_out=str(worker_out)
    )


def test_saved_latents_are_readable_by_another_account(tmp_path):
    import torch

    path = tmp_path / "latents.safetensors"
    for _ in range(2):  # safetensors resets the mode when it overwrites, too
        probe.save_latents(torch.zeros(2), path)
        assert mode(path) == 0o644


def test_the_steppe_process_takes_and_returns_readable_latents(tmp_path, stub_worker):
    import torch

    instance = runner(tmp_path, 5)
    instance.args = stub_worker
    sent = tmp_path / "T1-latents.safetensors"
    probe.save_latents(torch.zeros(1, 24, 2, 4, 6), sent)
    back = instance.steppe("T1-B", {"path": str(sent), "sha256": probe.sha256(sent)})
    assert list(back.shape) == [1, 24, 2, 8, 12]
    worker_out = tmp_path / "worker"
    assert mode(worker_out / "T1-B-latents.safetensors") == 0o644
    assert mode(worker_out / "T1-B-report.json") == 0o644


def test_a_resume_opens_up_latents_an_earlier_run_left_private(tmp_path):
    import torch

    path = tmp_path / "T1-latents.safetensors"
    probe.save_latents(torch.zeros(2), path)
    path.chmod(0o600)
    instance = runner(tmp_path, 5)
    row = {"path": str(path), "sha256": probe.sha256(path)}
    instance.state = {"latents": {"T1": row}}
    instance.source_latents("T1")
    assert mode(path) == 0o644


def test_the_check_goes_through_the_steppe_process(tmp_path, stub_worker):
    import torch

    cards = torch.cuda.device_count()
    if cards == 1:
        assert probe.check_worker(stub_worker, tmp_path)["cards"] == 1
    else:
        with pytest.raises(RuntimeError, match=f"sees {cards} cards"):
            probe.check_worker(stub_worker, tmp_path)
    # Both files crossed before the cards were counted
    assert mode(tmp_path / "check-latents.safetensors") == 0o644
    assert mode(tmp_path / "worker" / "check-latents-back.safetensors") == 0o644


def test_unreadable_latents_stop_the_run_before_the_card_is_used(
    tmp_path, stub_worker, monkeypatch, capsys
):
    real = probe.save_latents

    def private(latents, path):
        real(latents, path)
        path.chmod(0)  # what the other account sees of a 0600 file

    monkeypatch.setattr(probe, "save_latents", private)
    monkeypatch.setattr(probe, "idle_check", lambda *a: pytest.fail("it went on"))
    monkeypatch.setattr(probe, "Runner", lambda *a: pytest.fail("it started"))
    flags = arguments(tmp_path, "--arms", "T1-B")
    flags[flags.index("--code-dir") + 1] = str(stub_worker.code_dir)
    flags[flags.index("--weights") + 1] = str(stub_worker.weights)
    assert probe.main(flags) == 2
    assert "the Steppe process check exited 1" in capsys.readouterr().out


# --- flicker --------------------------------------------------------------------


def test_measure_scores_every_clip_of_a_take_on_the_sources_mask(tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    monkeypatch.setattr(probe, "WIDTH", 128)
    monkeypatch.setattr(probe, "HEIGHT", 64)

    def write(name, size, noise):
        path = tmp_path / name
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24, size)
        rng = np.random.default_rng(0)
        for _ in range(8):
            level = 120 + rng.integers(-noise, noise + 1)
            writer.write(np.full((size[1], size[0], 3), level, np.uint8))
        writer.release()
        return path

    source = write("take.mp4", (64, 32), 0)
    steady = write("steady.mp4", (128, 64), 0)
    shaky = write("shaky.mp4", (128, 64), 12)
    out = tmp_path / "flicker.json"
    flags = ["--clip", f"T1-B={steady}", "--clip", f"T1-D={shaky}"]
    code = probe.main(
        ["measure", "--out", str(out), "--source", f"T1={source}", *flags]
    )
    row = json.loads(out.read_text())["T1"]
    assert code == 0
    assert row["static_share"] > 0.9
    assert row["T1-D"] > row["T1-B"] + 1


# --- an arm from end to end, with only the models faked -------------------------


def test_an_arm_goes_from_the_take_to_a_published_clip_and_resumes(
    tmp_path, monkeypatch
):
    import torch

    from dw.media_types import AudioVideo
    from dw.result import Result
    from dw.tasks import h3_latent_upscale as h3

    small, large = frames((64, 32)), frames((128, 64))
    tone = np.sin(np.linspace(0, 400, 10000, dtype=np.float32))[None] * 0.3
    result = Result({"content_type": "video/mp4", "fps": 24})
    result.result_list.append(AudioVideo(small, tone, 48000, fps=24))
    take = result.save(str(tmp_path / "takes"), "take")[0]

    encodes = []

    def encode(source, device):
        encodes.append(source)
        latents = torch.zeros(1, 24, 2, 2, 4)
        return {"latents": latents, "source_frames": len(small)}

    def decode(latents, device, num_frames):
        assert num_frames == len(small)
        return AudioVideo(large, None, None, fps=24)

    def upscale(latents, width, height, device):
        return torch.zeros(1, 24, 2, height // 16, width // 16)

    monkeypatch.setattr(probe, "WIDTH", 128)
    monkeypatch.setattr(probe, "HEIGHT", 64)
    monkeypatch.setattr(probe, "measured", lambda torch, run: (run(), {"seconds": 1}))
    monkeypatch.setattr(h3, "_load_decoder", lambda device, model_name: None)
    monkeypatch.setattr(h3, "_load_upscaler", lambda device, model, weight: None)
    monkeypatch.setattr(h3, "encode_h3_latents", encode)
    monkeypatch.setattr(h3, "decode_h3_latents", decode)
    monkeypatch.setattr(h3, "upscale_h3_latents", upscale)

    out = tmp_path / "out"
    out.mkdir()
    instance = runner(out, 5)
    instance.args.publish_dir = str(tmp_path / "published")
    instance.out = out
    instance.frames = {}
    instance.torch = torch
    probe.check_sources(instance.state, {"T1": take})
    instance.run("T1-D")

    row = instance.state["arms"]["T1-D"]
    assert (row["frames"], row["size"]) == (len(small), [128, 64])
    assert row["colour"]["ok"]
    published = {p.name for p in (tmp_path / "published").iterdir()}
    assert "probe.json" in published
    assert any(name.startswith("T1-D-upscale") for name in published)
    # The take's own soundtrack is back on the clip
    assert instance.source_video("T1").audio is not None
    clip = probe_video(row["clip"])
    assert clip.audio is not None and len(clip.frames) == len(small)

    # A second arm, as a resumed run would, starts from the saved latents
    state = probe.load_state(out / "probe.json")
    assert probe.pending_arms(state, ["T1-B", "T1-D"]) == ["T1-B"]
    monkeypatch.setattr(
        instance, "steppe", lambda arm, row: torch.zeros(1, 24, 2, 4, 8)
    )
    instance.run("T1-B")
    assert len(encodes) == 1


def probe_video(path):
    from dw.tasks.video_utils import _decode_audio_video

    return _decode_audio_video(path)
