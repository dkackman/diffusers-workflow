"""Long-form bench driver: submit arms to the bench dw.serve, wait, and
measure each output through the server's compare and assess routes (the
same routes the MCP tools call, so the tester can repeat any number).
Stdlib only; never fetches media files."""

import argparse
import json
import math
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

DEFAULT_SERVER = "http://127.0.0.1:18766"
DEFAULT_TOKEN_FILE = "~/.dw-bench-token"
MAX_COMPARE_BYTES = 4_000_000
MAX_COMPARE_MOMENTS = 8
TERMINAL = ("succeeded", "failed", "cancelled")


@dataclass
class Arm:
    name: str
    scene: str
    workflow: str  # path under bench/workflows/
    arguments: dict
    seed: int
    workflow_id_suffix: str = ""  # distinct inline id forces a step-cache miss
    moments: list | None = None  # overrides the scene's moments for this arm


@dataclass
class Scene:
    name: str
    crop: list
    moments: list  # "frame:N" at segments 1, middle and last
    face_reference: str | None = None
    lines: list | None = None
    crop_verified: bool = False


def load_arms(path):
    data = json.loads(Path(path).read_text())
    return [
        Arm(
            name=a["name"],
            scene=a["scene"],
            workflow=a["workflow"],
            arguments=a.get("arguments") or {},
            seed=a["seed"],
            workflow_id_suffix=a.get("workflow_id_suffix", ""),
            moments=a.get("moments"),
        )
        for a in data
    ]


def load_scenes(path):
    data = json.loads(Path(path).read_text())
    return {
        s["name"]: Scene(
            name=s["name"],
            crop=s["crop"],
            moments=s["moments"],
            face_reference=s.get("face_reference"),
            lines=s.get("lines"),
            crop_verified=s.get("crop_verified", False),
        )
        for s in data
    }


def http(method, path, server, token, payload=None, params=None):
    """One JSON request; the single seam the tests fake."""
    url = server.rstrip("/") + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = None
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read() or b"null")
    except urllib.error.HTTPError as e:
        raise RuntimeError(
            f"{method} {path}: {e.code} {e.read().decode()[:500]}"
        ) from e


def _write_atomic(path, text):
    """Write via a temp file and rename, so an interrupted run never leaves a
    truncated record."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, target)


def health(server, token):
    return http("GET", "/api/health", server, token)


def _step_workflow_names(workflow, step):
    """The workflow files one step can compose: its `workflow.path` (a
    `variable:NAME` path read off the workflow's default for NAME) and any
    `.json` string it passes down as an argument, which a sub-workflow can
    use as its own step path (turn-away-reset's `still_workflow`, #1862)."""
    spec = step.get("workflow") or {}
    path = spec.get("path")
    if isinstance(path, str) and path.startswith("variable:"):
        path = (workflow.get("variables") or {}).get(path[len("variable:") :])
    names = [path] if isinstance(path, str) else []
    for value in (spec.get("arguments") or {}).values():
        if isinstance(value, str) and value.endswith(".json"):
            names.append(value)
    return names


def _composed_bench_workflows(workflow, seen=None):
    """The bench workflows a workflow's steps compose, in dependency order (a
    sub-workflow before the one that names it). A name that is no file in
    bench/workflows is a catalog name the server resolves itself."""
    seen = {} if seen is None else seen
    for step in workflow.get("steps") or []:
        for path in _step_workflow_names(workflow, step):
            if not path or path in seen:
                continue
            name = path if path.endswith(".json") else f"{path}.json"
            file = HERE / "workflows" / name
            if "/" in name or ":" in name or not file.is_file():
                continue
            seen[path] = None  # a cycle stops here
            sub = json.loads(file.read_text())
            _composed_bench_workflows(sub, seen)
            seen.pop(path)
            seen[path] = (name, sub)
    return seen


def _publish_sub_workflows(workflow, server, token, workspace):
    """An inline POST has no file location, so a step's relative sub-workflow
    path resolves only against the server's workflows. Save each bench
    workflow it composes there first, so the bench carries its own (#1855)."""
    params = {"workspace": workspace} if workspace else None
    for name, sub in _composed_bench_workflows(workflow).values():
        http("PUT", f"/api/workflows/{name}", server, token, {"workflow": sub}, params)


def submit(arm, server, token, workspace=None):
    workflow = json.loads((HERE / "workflows" / arm.workflow).read_text())
    _publish_sub_workflows(workflow, server, token, workspace)
    if arm.workflow_id_suffix:
        workflow["id"] = (
            workflow.get("id", Path(arm.workflow).stem) + arm.workflow_id_suffix
        )
    payload = {
        "workflow": workflow,
        "arguments": {**arm.arguments, "seed": arm.seed},
        "note": f"bench arm {arm.name} (scene {arm.scene}, seed {arm.seed})",
        "acknowledged_cost": True,
    }
    params = {"workspace": workspace} if workspace else None
    job = http("POST", "/api/jobs", server, token, payload, params)
    return job["id"]


def wait(job_id, server, token, timeout_s, poll_s=15):
    deadline = time.monotonic() + timeout_s
    while True:
        job = http("GET", f"/api/jobs/{job_id}", server, token)
        if job.get("status") in TERMINAL:
            return job
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"job {job_id} still {job.get('status')} after {timeout_s}s"
            )
        time.sleep(poll_s)


def output_name(job):
    """The gallery name of the job's deliverable video: the last video file
    in the manifest, `final` subfolder first."""
    kinds = job.get("output_kinds") or {}
    videos = [
        (entry.get("subfolder") == "final", name)
        for entry in job.get("manifest") or []
        for name in entry.get("files") or []
        if kinds.get(name, "video") == "video"
    ]
    finals = [name for final, name in videos if final]
    best = (finals or [name for _, name in videos] or [None])[-1]
    if best is None:
        raise ValueError(f"job {job.get('id')} wrote no video")
    return best


def _mean(values):
    return sum(values) / len(values) if values else None


def _stats(out, values, name_mean, name_max):
    values = [v for v in values if v is not None]
    if values:
        out[name_mean] = _mean(values)
        out[name_max] = max(values)


SPLIT_MEASURES = ("saturation", "lightness", "contrast", "detail")


def _number(value):
    return (
        float(value)
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        else None
    )


def _split(out, segment_looks):
    """Seam/segment split of each look measure (#1324), from analyze_seams'
    `segment_looks`. With endpoint windows the parts sum exactly:
    total = seams + segments, where seams is the sum of each next segment's
    first window minus this one's last, and segments the sum of each
    segment's last window minus its first. A segment without the measure is
    skipped and the seam bridges it, so the sum still telescopes.

    The split says where a measure changes, not whether a viewer sees the
    change: it informs a viewing verdict and doesn't replace one."""
    for m in SPLIT_MEASURES:
        spans = []
        for entry in segment_looks or []:
            first = _number(((entry or {}).get("first") or {}).get(m))
            last = _number(((entry or {}).get("last") or {}).get(m))
            if first is not None and last is not None:
                spans.append((first, last))
        if not spans:
            continue
        steps = [b[0] - a[1] for a, b in zip(spans, spans[1:])]
        seams = sum(steps)
        segments = sum(last - first for first, last in spans)
        out[f"split_{m}_total"] = spans[-1][1] - spans[0][0]
        out[f"split_{m}_segments"] = segments
        if not steps:
            continue  # one segment: no seam to split by
        out[f"split_{m}_seams"] = seams
        if abs(seams) + abs(segments) > 0:
            out[f"split_{m}_seam_share"] = seams / (abs(seams) + abs(segments))
        if seams != 0:
            agree = sum(1 for s in steps if s * seams > 0)
            out[f"split_{m}_seam_sign"] = agree / len(steps)


def measure(job, scene, server, token, workspace=None, moments=None):
    name = output_name(job)
    params = {"probe": "analyze_seams"}
    if workspace:
        params["workspace"] = workspace
    answer = http(
        "GET",
        f"/api/gallery/{urllib.parse.quote(name, safe='/')}/assess",
        server,
        token,
        params=params,
    )
    seams = answer.get("seams") or []
    out = {}
    _split(out, answer.get("segment_looks"))
    _stats(out, [s.get("jump_ratio") for s in seams], "seam_jump_mean", "seam_jump_max")
    _stats(out, [s.get("look_ratio") for s in seams], "seam_look_mean", "seam_look_max")
    _stats(
        out,
        [abs(s["level_step_db"]) for s in seams if s.get("level_step_db") is not None],
        "seam_level_step_db_mean",
        "seam_level_step_db_max",
    )
    at = moments or scene.moments
    cells = []
    # the compare route takes 1 to MAX_COMPARE_MOMENTS moments per call
    for i in range(0, len(at), MAX_COMPARE_MOMENTS):
        payload = {
            "names": [name],
            "max_dimension": 384,
            "max_total_bytes": MAX_COMPARE_BYTES,
            "at": at[i : i + MAX_COMPARE_MOMENTS],
            "crop": scene.crop,
            "texture_bands": True,
        }
        compared = http(
            "POST",
            "/api/gallery/compare",
            server,
            token,
            payload,
            {"workspace": workspace} if workspace else None,
        )
        row = (compared.get("texture") or [{}])[0]
        cells += [c.get("texture") for c in row.get("cells") or []]
    if len(cells) >= 2 and cells[0] and cells[-1]:
        # Two-sided: blur (ratio < 1) and crust (ratio > 1) both count as
        # drift, so the measure is |ln(last / first)| and lower is better.
        for band in ("fine", "mid", "coarse"):
            luma = cells[0].get("luma") or {}, cells[-1].get("luma") or {}
            first, last = luma[0].get(band), luma[1].get(band)
            if first and last and first > 0 and last > 0:
                out[f"texture_{band}_seg_last"] = abs(math.log(last / first))
    if job.get("started_at") is not None and job.get("finished_at") is not None:
        out["wall_minutes"] = (job["finished_at"] - job["started_at"]) / 60.0
    return out


def run_arms(
    arms, scenes, server, token, do_measure, timeout_s, workspace=None, out_path=None
):
    ids = {arm.name: submit(arm, server, token, workspace) for arm in arms}
    records = []

    def flush():
        if out_path:
            _write_atomic(out_path, json.dumps(records, indent=2))

    for arm in arms:
        record = {
            "arm": arm.name,
            "scene": arm.scene,
            "seed": arm.seed,
            "job_id": ids[arm.name],
        }
        try:
            job = wait(ids[arm.name], server, token, timeout_s)
            record["status"] = job.get("status")
            record["error"] = job.get("error")
            if job.get("status") == "succeeded":
                record["output"] = output_name(job)
                if do_measure:
                    record["measures"] = measure(
                        job, scenes[arm.scene], server, token, workspace, arm.moments
                    )
        except Exception as exc:  # one arm's failure must not lose the others
            record.setdefault("status", "error")
            record["error"] = f"{type(exc).__name__}: {exc}"
        records.append(record)
        flush()
    return records


def measure_records(
    records, scenes, arms, server, token, workspace=None, out_path=None
):
    """Measure again, without running again, every succeeded record, with the
    scene crops and moments as they are now (an arm's own moments, when an
    arms file names one, win). Other records pass through untouched."""
    moments = {arm.name: arm.moments for arm in arms}
    for record in records:
        if record.get("status") != "succeeded":
            continue
        job = http("GET", f"/api/jobs/{record['job_id']}", server, token)
        record["measures"] = measure(
            job,
            scenes[record["scene"]],
            server,
            token,
            workspace,
            moments.get(record["arm"]),
        )
        record["error"] = None  # a measure error from the run is now stale
        if out_path:
            _write_atomic(out_path, json.dumps(records, indent=2))
    return records


def report(records):
    lines = []
    keys = sorted({k for r in records for k in r.get("measures", {})})
    lines.append("| arm | scene | seed | status | " + " | ".join(keys) + " |")
    lines.append("|" + "---|" * (4 + len(keys)))
    for r in records:
        m = r.get("measures", {})
        cells = [f"{m[k]:.3f}" if k in m else "" for k in keys]
        lines.append(
            f"| {r['arm']} | {r['scene']} | {r['seed']} | {r['status']} | "
            + " | ".join(cells)
            + " |"
        )
    return "\n".join(lines)


def _token(args):
    if args.token_file:
        return Path(args.token_file).expanduser().read_text().strip()
    if os.environ.get("BENCH_TOKEN"):
        return os.environ["BENCH_TOKEN"]
    path = Path(DEFAULT_TOKEN_FILE).expanduser()
    if path.is_file():
        return path.read_text().strip()
    raise SystemExit(
        f"no bench token: pass --token-file, set BENCH_TOKEN, or write {DEFAULT_TOKEN_FILE}"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--server", default=os.environ.get("BENCH_SERVER", DEFAULT_SERVER)
    )
    parser.add_argument("--token-file")
    parser.add_argument("--workspace")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="submit arms, wait, optionally measure")
    run.add_argument("arms")
    run.add_argument("--scenes", default=str(HERE / "scenes.json"))
    run.add_argument("--measure", action="store_true")
    run.add_argument("--out")
    run.add_argument("--timeout", type=int, default=7200)
    meas = sub.add_parser(
        "measure", help="measure a record's succeeded jobs again; rewrites it"
    )
    meas.add_argument("record")
    meas.add_argument("--scenes", default=str(HERE / "scenes.json"))
    meas.add_argument("--arms", help="arms file whose per-arm moments apply")
    rep = sub.add_parser("report", help="markdown tables from records")
    rep.add_argument("records", nargs="+")
    args = parser.parse_args(argv)
    if args.command == "report":
        for path in args.records:
            print(f"### {path}\n")
            print(report(json.loads(Path(path).read_text())))
            print()
        return 0
    token = _token(args)
    if args.command == "measure":
        measure_records(
            json.loads(Path(args.record).read_text()),
            load_scenes(args.scenes),
            load_arms(args.arms) if args.arms else [],
            args.server,
            token,
            args.workspace,
            args.record,
        )
        return 0
    records = run_arms(
        load_arms(args.arms),
        load_scenes(args.scenes) if args.measure else {},
        args.server,
        token,
        args.measure,
        args.timeout,
        args.workspace,
        args.out,
    )
    if not args.out:
        print(json.dumps(records, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
