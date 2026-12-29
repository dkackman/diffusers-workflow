"""Steppe-H3-Video against dw's latent upscale on two H3 takes (#2250, stage #2266).

Each 960x544 take is encoded once and every arm starts from that latent. This script
makes the two arms that need the latent in hand, in this order:

- **B**: Steppe (4 steps, default HFF, spatial only), then the H3 VAE decode
- **D**: `upscale_h3_latents`, then the same decode

The first Steppe clip is compared with its source for colour and contrast before
anything else is made. Arm A is `bench/workflows/refvsr-a.json`, run as a server job
afterwards, so what it measures is what a user gets today.

Steppe is third-party code. It runs in its own process under `python -I`, offline, from
a code directory and a local weights file passed by flag; that process checks the pinned
commit and the weights' SHA-256 before it imports anything of Steppe's, and never
imports dw. Latents cross as safetensors files. `--worker-prefix` runs that process as
another account; before any GPU work, a check passes a small file each way between the
two accounts through that same command.

    export DW_API_TOKEN=...
    CUDA_VISIBLE_DEVICES=0 venv/bin/python bench/h3_steppe_probe.py \\
        --out /var/tmp/probe-2266 --worker-out /var/tmp/steppe-2266 \\
        --code-dir DIR --weights FILE --source T1=take.mp4 --source T2=take.mp4 \\
        [--worker-prefix "sudo -u harnest-agent"] [--publish-dir DIR]

State is saved after every step, so the same command resumes where a run stopped.
Exit codes: 0 every arm asked for is made; 1 a step failed; 2 not started (server not
idle, card busy, missing input, Steppe process check failed); 3 the colour check failed; 4 stopped at the minute cap.

`measure` scores still-region flicker on finished clips, CPU only. All clips of a take
share one mask, taken from the source scaled to their size:

    venv/bin/python bench/h3_steppe_probe.py measure --out flicker.json \\
        --source T1=take.mp4 --clip T1-A=a.mp4 --clip T1-B=b.mp4 --clip T1-D=d.mp4
"""

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

STEPPE_COMMIT = "cc222d13a104fa80c2729422766076dccc12e586"
WEIGHTS_REPO = "TensorForger/Steppe-H3-Video"
WEIGHTS_REVISION = "0a66a15bbbf78fccf71760bfbf877f4a55c7405b"
WEIGHTS_SHA256 = "1cf8f2460b16106a50d7d87d0640bc1f5e0c6a74612ce6e9a2f11dada689d31c"

TAKES = ("T1", "T2")
ARMS = {"B": "steppe", "D": "upscale"}
# Steppe's T1 clip comes first: its colour check decides whether the rest is worth making
RUN_ORDER = ("T1-B", "T1-D", "T2-B", "T2-D")
WIDTH, HEIGHT = 1920, 1088
SEED = 42

# The probe's bar for "the colours came back", not a published one: a channel mean
# within 8 of 255, and a channel's spread within 15%
MEAN_LIMIT = 8.0
STD_RATIO = (0.85, 1.15)
MAX_COLOUR_DECODES = 2
FREE_GB = 22.0


def log(*parts):
    print(*parts, flush=True)


def record(stage, **fields):
    log("RECORD", json.dumps({"stage": stage, **fields}, sort_keys=True))


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_latents(latents, path):
    """Latents the other account can read. safetensors writes 0600 whatever the umask,
    also over an existing file, and reports an unreadable file as a missing one."""
    from safetensors.torch import save_file

    save_file({"latents": latents.contiguous()}, str(path))
    os.chmod(path, 0o644)


# ------------------------------------------------------------------ what to run


def named_paths(values, flag):
    """{name: path} from repeated NAME=PATH flags."""
    paths = {}
    for value in values or []:
        name, separator, path = value.partition("=")
        if not separator or not name or not path:
            raise ValueError(f"{flag} takes NAME=PATH, got {value!r}")
        if name in paths:
            raise ValueError(f"{flag} names {name} twice")
        paths[name] = path
    return paths


def select_arms(requested=None):
    """The arms asked for, always in RUN_ORDER; all of them by default."""
    if not requested:
        return list(RUN_ORDER)
    unknown = sorted(set(requested) - set(RUN_ORDER))
    if unknown:
        raise ValueError(
            f"unknown arm(s) {', '.join(unknown)}; this script makes "
            f"{', '.join(RUN_ORDER)}, and arm A is a server job"
        )
    return [arm for arm in RUN_ORDER if arm in requested]


def arm_done(state, arm):
    """Whether `arm`'s clip exists and is the file the state recorded. A Steppe clip
    must also have passed its colour check; D's colours are only reported."""
    row = state.get("arms", {}).get(arm) or {}
    clip = row.get("clip")
    if not clip:
        return False
    if arm.endswith("-B") and row.get("colour", {}).get("ok") is False:
        return False
    return os.path.isfile(clip) and sha256(clip) == row.get("clip_sha256")


def pending_arms(state, arms):
    return [arm for arm in arms if not arm_done(state, arm)]


class Budget:
    """GPU minutes across every run of the probe, counted on the wall clock from the
    first step to use the card, model loads included."""

    def __init__(self, spent_min, cap_min, reserve_min, clock=time.monotonic):
        self.before = spent_min
        self.cap = cap_min
        self.reserve = reserve_min
        self.clock = clock
        self.began = None

    def start(self):
        self.began = self.clock()

    def spent(self):
        running = 0 if self.began is None else (self.clock() - self.began) / 60
        return self.before + running

    def left(self):
        """Minutes this script may still use: the cap less what is held for arm A
        and the face-drift jobs."""
        return self.cap - self.reserve - self.spent()


class CapReached(Exception):
    pass


class ColourFailed(Exception):
    pass


def load_state(path):
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save_state(path, state):
    """Whole or not at all: a kill mid-write must not cost the run its record."""
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(partial, path)


def check_sources(state, sources):
    """Record each source's SHA-256; refuse a resume over a changed one, since the
    arms already made started from the old file."""
    known = state.setdefault("sources", {})
    for take, path in sources.items():
        digest = sha256(path)
        if take in known and known[take]["sha256"] != digest:
            raise ValueError(
                f"{take}'s source is not the file this state was made from; "
                f"use a new --out"
            )
        known[take] = {"path": str(path), "sha256": digest}


# ------------------------------------------------------------------ is it free


def idle_check(server, token):
    """Whether the server answers and has no running job. No answer is not idle."""
    request = urllib.request.Request(f"{server}/api/jobs?status=running")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            body = json.loads(response.read().decode("utf-8"))
    except Exception as e:  # unreachable, refused token: not proven idle
        return {"idle": False, "error": f"{type(e).__name__}: {e}"}
    if not isinstance(body, dict) or not isinstance(body.get("jobs"), list):
        return {"idle": False, "error": "unexpected answer"}
    running = [job.get("id") for job in body["jobs"]]
    return {"idle": not running, "running": running}


def card_check(torch):
    """One visible card with room: a server worker's cached models would count
    against every peak and tile plan here."""
    count = torch.cuda.device_count()
    if count != 1:
        return {"ok": False, "error": f"{count} cards visible; set one"}
    free, total = torch.cuda.mem_get_info(0)
    return {
        "ok": free / 2**30 >= FREE_GB,
        "name": torch.cuda.get_device_name(0),
        "free_gb": round(free / 2**30, 2),
        "total_gb": round(total / 2**30, 2),
    }


# ------------------------------------------------------------------ measuring


def measured(torch, step):
    """(result, {seconds, peaks}) for one step on the card."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    began = time.perf_counter()
    result = step()
    torch.cuda.synchronize()
    return result, {
        "seconds": round(time.perf_counter() - began, 2),
        "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
    }


def channel_stats(frames, size, samples=9):
    """Per-channel mean and spread over evenly spaced frames, each scaled to `size`."""
    import numpy as np

    picks = sorted(
        {round(i * (len(frames) - 1) / (samples - 1)) for i in range(samples)}
    )
    stack = np.stack(
        [
            np.asarray(frames[i].convert("RGB").resize(size), dtype=np.float32)
            for i in picks
        ]
    )
    pixels = stack.reshape(-1, 3)
    return pixels.mean(axis=0), pixels.std(axis=0)


def colour_check(source, clip):
    """The clip's colour and contrast against its source, at the source's size."""
    size = source[0].size
    source_mean, source_std = channel_stats(source, size)
    mean, std = channel_stats(clip, size)
    shift = [round(float(v), 2) for v in mean - source_mean]
    ratio = [round(float(v), 3) for v in std / source_std.clip(min=1e-3)]
    return {
        "mean_shift": shift,
        "std_ratio": ratio,
        "ok": all(abs(v) <= MEAN_LIMIT for v in shift)
        and all(STD_RATIO[0] <= v <= STD_RATIO[1] for v in ratio),
    }


# ------------------------------------------------------------------ the Steppe process


def worker_command(args, latents_in, latents_out, report, minutes, check=False):
    """The Steppe step's command line. The environment and the time limit travel inside
    it, because a `sudo` prefix resets one and cannot be killed from here for the other."""
    environment = {
        "HF_HUB_OFFLINE": "1",
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
    }
    return [
        *shlex.split(args.worker_prefix),
        "timeout",
        str(max(1, int(minutes * 60))),
        "env",
        *(f"{name}={value}" for name, value in environment.items()),
        sys.executable,
        "-I",
        str(Path(__file__).resolve()),
        "steppe-worker",
        "--code-dir",
        str(args.code_dir),
        "--weights",
        str(args.weights),
        "--latents-in",
        str(latents_in),
        "--latents-out",
        str(latents_out),
        "--report",
        str(report),
        *(["--check"] if check else []),
    ]


def check_worker(args, out):
    """Prove the Steppe step can start and hand its files back, before the card is used:
    the real command, on a small file, stopping short of the model. Raises if not."""
    import torch
    from safetensors.torch import load_file

    sent = torch.arange(8.0)
    latents_in = Path(out) / "check-latents.safetensors"
    latents_out = Path(args.worker_out) / "check-latents-back.safetensors"
    report_path = Path(args.worker_out) / "check-report.json"
    save_latents(sent, latents_in)
    command = worker_command(args, latents_in, latents_out, report_path, 5, check=True)
    log("checking:", shlex.join(command))
    code = subprocess.run(command, cwd="/").returncode
    if code:
        raise RuntimeError(f"the Steppe process check exited {code}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not torch.equal(load_file(str(latents_out))["latents"], sent):
        raise RuntimeError(f"{latents_out} is not what was sent")
    if report["cards"] != 1:
        raise RuntimeError(f"the Steppe process sees {report['cards']} cards, not 1")
    return report


def verify_pins(code_dir, weights):
    """Refuse any Steppe code or weights but the approved ones."""

    def git(*arguments):
        return subprocess.run(
            ["git", "-C", str(code_dir), *arguments],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    head = git("rev-parse", "HEAD")
    if head != STEPPE_COMMIT:
        raise ValueError(f"Steppe code is at {head}, not the approved {STEPPE_COMMIT}")
    # --ignored: an ignored file (a stray .pyc) can be imported as well as a tracked one
    if changed := git("status", "--porcelain", "--ignored"):
        raise ValueError(f"the Steppe checkout is not clean:\n{changed}")
    digest = sha256(weights)
    if digest != WEIGHTS_SHA256:
        raise ValueError(f"the weights' SHA-256 is {digest}, not {WEIGHTS_SHA256}")


def steppe_worker(argv):
    """One Steppe pass, latents file to latents file. Imports no dw."""
    parser = argparse.ArgumentParser(prog="h3_steppe_probe.py steppe-worker")
    parser.add_argument("--code-dir", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--latents-in", required=True)
    parser.add_argument("--latents-out", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--check", action="store_true", help="return the latents as they came, no model"
    )
    args = parser.parse_args(argv)

    if not sys.flags.isolated or os.environ.get("HF_HUB_OFFLINE") != "1":
        raise RuntimeError(
            "the Steppe step runs under `python -I` with HF_HUB_OFFLINE=1"
        )
    os.umask(0o022)
    sys.dont_write_bytecode = True
    verify_pins(args.code_dir, args.weights)

    import torch
    from safetensors.torch import load_file

    code_dir = os.path.realpath(args.code_dir)
    sys.path.insert(0, code_dir)
    import steppe
    from steppe.model import load_upscaler_file
    from steppe.sampling import UpscaleSettings, pad_to_window_grid

    if not os.path.realpath(steppe.__file__).startswith(code_dir + os.sep):
        raise RuntimeError(f"steppe came from {steppe.__file__}, not {code_dir}")

    device = torch.device(args.device)
    on_card = device.type == "cuda"
    latents = load_file(args.latents_in)["latents"]
    if args.check:
        save_latents(latents, args.latents_out)
        checked = {"cards": torch.cuda.device_count(), "uid": os.getuid()}
        Path(args.report).write_text(json.dumps(checked), encoding="utf-8")
        return 0

    began = time.perf_counter()
    upscaler = load_upscaler_file(args.weights)
    upscaler.model.to(device)
    if on_card:
        torch.cuda.synchronize()
    load_seconds = round(time.perf_counter() - began, 2)

    padded = pad_to_window_grid(latents, True)
    frames, height, width = padded.shape[2], 2 * padded.shape[3], 2 * padded.shape[4]
    # Asked just before the pass, which asks again itself: it depends on free memory
    plan = upscaler.model.plan(frames, height, width, device)

    settings = UpscaleSettings(spatial=True, temporal=False, seed=SEED)
    if on_card:
        result, cost = measured(torch, lambda: upscaler.upscale(latents, settings))
    else:
        began = time.perf_counter()
        result = upscaler.upscale(latents, settings)
        cost = {"seconds": round(time.perf_counter() - began, 2)}

    if not torch.isfinite(result).all():
        raise RuntimeError("Steppe returned non-finite latents")
    save_latents(result, args.latents_out)
    report = {
        **cost,
        "load_seconds": load_seconds,
        "tile_plan": None if plan is None else str(plan),
        "tiled": plan is not None,
        "settings": str(settings),
        "shape_in": list(latents.shape),
        "shape_out": list(result.shape),
        "latents_in_sha256": sha256(args.latents_in),
        "code_commit": STEPPE_COMMIT,
        "weights": f"{WEIGHTS_REPO}@{WEIGHTS_REVISION}",
        "weights_sha256": WEIGHTS_SHA256,
        "uid": os.getuid(),
    }
    Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


# ------------------------------------------------------------------ the arms


class Runner:
    """The arms' steps, over dw's own H3 tasks. Built only once the card is known free."""

    def __init__(self, args, state, state_path, budget):
        import torch

        self.torch = torch
        self.args = args
        self.state = state
        self.state_path = state_path
        self.budget = budget
        self.out = Path(args.out).resolve()
        self.frames = {}

    def save(self):
        self.state["spent_min"] = round(self.budget.spent(), 2)
        save_state(self.state_path, self.state)

    def step(self, arm, name, run):
        """One measured step: refused past the cap, on the record as soon as it ends."""
        if self.budget.left() <= 0:
            raise CapReached(f"stopped before {arm} {name}")
        result, cost = measured(self.torch, run)
        self.state.setdefault("steps", {}).setdefault(arm, {})[name] = cost
        self.save()
        record("step", arm=arm, step=name, **cost)
        return result

    def release(self):
        import gc

        from dw.tasks.model_cache import clear_model_cache

        clear_model_cache()
        gc.collect()
        self.torch.cuda.empty_cache()

    def source_video(self, take):
        if take not in self.frames:
            from dw.tasks.video_utils import _decode_audio_video

            self.frames[take] = _decode_audio_video(self.state["sources"][take]["path"])
        return self.frames[take]

    def source_latents(self, take):
        """The take's one encode, kept on disk so a resumed arm starts from it too."""
        from safetensors.torch import load_file

        from dw.tasks import h3_latent_upscale as h3
        from dw.tasks.video_utils import VideoFileReference

        row = self.state.setdefault("latents", {}).get(take)
        if row and os.path.isfile(row["path"]) and sha256(row["path"]) == row["sha256"]:
            os.chmod(row["path"], 0o644)  # an earlier version left it 0600
            return row, load_file(row["path"])["latents"]
        source = VideoFileReference(self.state["sources"][take]["path"])
        name = f"{take}-source"
        self.step(
            name, "load_vae", lambda: h3._load_decoder("cuda", h3.DEFAULT_H3_REPO)
        )
        encoded = self.step(
            name, "encode", lambda: h3.encode_h3_latents(source, device="cuda")
        )
        self.release()
        latents = encoded["latents"].detach().cpu()
        path = self.out / f"{take}-latents.safetensors"
        save_latents(latents, path)
        row = {
            "path": str(path),
            "sha256": sha256(path),
            "shape": list(latents.shape),
            "source_frames": encoded["source_frames"],
        }
        self.state["latents"][take] = row
        self.save()
        return row, latents

    def steppe(self, arm, row):
        """Steppe's pass in its own process; its report carries its own load and peak."""
        from safetensors.torch import load_file

        left = self.budget.left()
        if left <= 0:
            raise CapReached(f"stopped before {arm} steppe")
        worker_out = Path(self.args.worker_out)
        latents_out = worker_out / f"{arm}-latents.safetensors"
        report_path = worker_out / f"{arm}-report.json"
        command = worker_command(self.args, row["path"], latents_out, report_path, left)
        log("running:", shlex.join(command))
        began = time.perf_counter()
        code = subprocess.run(command, cwd="/").returncode
        if code == 124:  # timeout's own code
            raise CapReached(f"stopped inside {arm} steppe")
        if code:
            raise RuntimeError(f"the Steppe step exited {code}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report["latents_in_sha256"] != row["sha256"]:
            raise RuntimeError(f"{report_path} is not this run's report")
        report["process_seconds"] = round(time.perf_counter() - began, 2)
        self.state.setdefault("steps", {}).setdefault(arm, {})["steppe"] = report
        self.save()
        record("step", arm=arm, step="steppe", **report)
        return load_file(str(latents_out))["latents"]

    def upscale(self, arm, latents):
        from dw.tasks import h3_latent_upscale as h3

        self.step(arm, "load_upscaler", lambda: h3._load_upscaler("cuda", None, None))
        big = self.step(
            arm,
            "upscale",
            lambda: h3.upscale_h3_latents(latents, WIDTH, HEIGHT, device="cuda"),
        )
        self.release()
        return big.cpu()

    def write_clip(self, arm, decoded, take):
        """The clip as arm A's own mux writes it: same encoder, the take's track back."""
        from dw.result import Result
        from dw.tasks.pair_audio import pair_audio

        video = pair_audio(decoded, self.source_video(take), fps=24, fit="video")
        name = f"{arm}-{ARMS[arm[-1]]}"
        result = Result(
            {"content_type": "video/mp4", "fps": 24, "file_base_name": name}
        )
        result.result_list.append(video)
        paths = result.save(str(self.out / "clips"), name)
        clips = [path for path in paths if str(path).endswith(".mp4")]
        if len(clips) != 1:
            raise RuntimeError(f"{arm} wrote {len(clips)} clips: {paths}")
        return clips[0]

    def run(self, arm):
        from dw.tasks import h3_latent_upscale as h3

        take, kind = arm.split("-")
        previous = self.state.setdefault("arms", {}).get(arm) or {}
        decodes = previous.get("decodes", 0)
        if kind == "B" and previous.get("colour", {}).get("ok") is False:
            if decodes >= MAX_COLOUR_DECODES:
                raise ColourFailed(f"{arm} failed its colour check {decodes} times")
        latent_row, latents = self.source_latents(take)
        if kind == "B":
            big = self.steppe(arm, latent_row)
        else:
            big = self.upscale(arm, latents)
        expected = [1, latents.shape[1], latents.shape[2], HEIGHT // 16, WIDTH // 16]
        if list(big.shape) != expected:
            raise RuntimeError(f"{arm} gave latents {list(big.shape)}, not {expected}")

        self.step(arm, "load_vae", lambda: h3._load_decoder("cuda", h3.DEFAULT_H3_REPO))
        decoded = self.step(
            arm,
            "decode",
            lambda: h3.decode_h3_latents(
                big, device="cuda", num_frames=latent_row["source_frames"]
            ),
        )
        self.release()
        frames = decoded.frames
        clip = self.write_clip(arm, decoded, take)
        row = {
            "clip": str(clip),
            "clip_sha256": sha256(clip),
            "frames": len(frames),
            "size": list(frames[0].size),
            "decodes": decodes + 1,
            "colour": colour_check(self.source_video(take).frames, frames),
        }
        self.state["arms"][arm] = row
        self.save()
        self.publish(clip)
        record("arm", arm=arm, **row)
        if kind == "B" and not row["colour"]["ok"]:
            raise ColourFailed(f"{arm}'s colours moved: {row['colour']}")

    def publish(self, clip):
        if self.args.publish_dir:
            target = Path(self.args.publish_dir)
            target.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(clip, target / Path(clip).name)
            shutil.copyfile(self.state_path, target / self.state_path.name)


def run_arms(argv):
    parser = argparse.ArgumentParser(prog="h3_steppe_probe.py")
    parser.add_argument("--out", required=True, help="this account's output directory")
    parser.add_argument(
        "--worker-out", required=True, help="where the Steppe process writes"
    )
    parser.add_argument("--code-dir", required=True, help="the Steppe checkout")
    parser.add_argument("--weights", required=True, help="the local weights file")
    parser.add_argument("--source", action="append", metavar="TAKE=PATH")
    parser.add_argument("--arms", nargs="+", metavar="ARM", help="default: all four")
    parser.add_argument("--worker-prefix", default="", help="e.g. 'sudo -u NAME'")
    parser.add_argument("--publish-dir", help="also copy each clip and the state here")
    parser.add_argument("--server", default="http://localhost:8765")
    parser.add_argument("--cap-min", type=float, default=100.0)
    parser.add_argument(
        "--spent-min",
        type=float,
        default=2.7,
        help="GPU minutes used before this script's first run (the two takes)",
    )
    parser.add_argument(
        "--reserve-min",
        type=float,
        default=45.0,
        help="minutes of the cap held for arm A and the face-drift jobs",
    )
    args = parser.parse_args(argv)

    try:
        arms = select_arms(args.arms)
        sources = named_paths(args.source, "--source")
        needed = sorted({arm.split("-")[0] for arm in arms})
        missing = [t for t in needed if not os.path.isfile(sources.get(t, ""))]
        if missing:
            raise ValueError(f"no source file for {', '.join(missing)}")
        sources = {take: os.path.abspath(sources[take]) for take in needed}
        os.umask(0o022)  # the Steppe process may be another account
        out = Path(args.out).resolve()
        out.mkdir(parents=True, exist_ok=True)
        state_path = out / "probe.json"
        state = load_state(state_path)
        check_sources(state, sources)
    except (ValueError, OSError) as e:
        log(f"not started: {e}")
        return 2

    pending = pending_arms(state, arms)
    record("start", arms=arms, pending=pending)
    if not pending:
        return 0
    budget = Budget(
        state.get("spent_min", args.spent_min), args.cap_min, args.reserve_min
    )
    state.pop("stopped", None)

    sys.path.insert(0, str(REPO))
    import torch

    # Ahead of the idle check, which must be fresh: sudo may wait here for a password
    if any(arm.endswith("-B") for arm in pending):
        try:
            record("worker", **check_worker(args, out))
        except (RuntimeError, OSError, ValueError) as e:
            log(f"not started: {type(e).__name__}: {e}")
            return 2
    idle = idle_check(args.server, os.environ.get("DW_API_TOKEN"))
    card = card_check(torch)
    record("ready", idle=idle, card=card)
    if not idle["idle"] or not card["ok"]:
        log("not started: the server is not idle, or the card is not free")
        return 2
    state["card"] = card
    state["torch"] = torch.__version__

    from dw import startup

    startup("INFO")
    budget.start()
    runner = Runner(args, state, state_path, budget)
    code = 0
    try:
        for arm in pending:
            runner.run(arm)
    except CapReached as e:
        state["stopped"], code = f"minute cap: {e}", 4
    except ColourFailed as e:
        state["stopped"], code = f"colour check: {e}", 3
    except Exception as e:
        state["stopped"] = f"{type(e).__name__}: {e}"
        raise
    finally:
        runner.save()
        record("end", spent_min=state["spent_min"], stopped=state.get("stopped"))
    return code


# ------------------------------------------------------------------ flicker


def measure_clips(argv):
    parser = argparse.ArgumentParser(prog="h3_steppe_probe.py measure")
    parser.add_argument("--source", action="append", metavar="TAKE=PATH", required=True)
    parser.add_argument("--clip", action="append", metavar="ARM=PATH", required=True)
    parser.add_argument("--out", required=True, help="the JSON to write")
    args = parser.parse_args(argv)
    sources = named_paths(args.source, "--source")
    clips = named_paths(args.clip, "--clip")

    sys.path.insert(0, str(REPO))
    import cv2
    import numpy as np

    from bench import temporal_flicker

    results = {}
    for take, source in sources.items():
        frames, _ = temporal_flicker.read_clip(source)
        scaled = np.stack(
            [
                cv2.resize(f, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
                for f in frames
            ]
        )
        static, _ = temporal_flicker.motion_masks(scaled)
        row = {
            "static_share": round(float(static.mean()), 4),
            "source_scaled": temporal_flicker.flicker(scaled, static),
        }
        for arm in sorted(name for name in clips if name.startswith(f"{take}-")):
            clip, _ = temporal_flicker.read_clip(clips[arm])
            if clip.shape != scaled.shape:
                raise ValueError(f"{arm} is {clip.shape}, its source {scaled.shape}")
            row[arm] = temporal_flicker.flicker(clip, static)
        results[take] = row
        record("flicker", take=take, **row)
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["steppe-worker"]:
        return steppe_worker(argv[1:])
    if argv[:1] == ["measure"]:
        return measure_clips(argv[1:])
    return run_arms(argv)


if __name__ == "__main__":
    sys.exit(main())
