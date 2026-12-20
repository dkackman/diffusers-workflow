"""Run the workflow engine as a local HTTP server.

    python -m dw.serve
    python -m dw.serve --port 8765 --workflow-dir ./workflows

Binds to localhost by default - this serves your GPU to your own tools,
not to the network. Interactive API docs at http://127.0.0.1:8765/docs
"""

import argparse
import multiprocessing
import os
import sys
from dataclasses import dataclass

# Spawn start method before anything touches multiprocessing (CUDA/MPS)
if multiprocessing.get_start_method(allow_none=True) != "spawn":
    try:
        multiprocessing.set_start_method("spawn", force=True)
    except RuntimeError:
        pass


@dataclass(frozen=True)
class ServeConfig:
    """What the arguments and the environment resolved to, once."""

    host: str
    port: int
    log_level: str
    mcp: bool
    examples_dirs: list | None
    workspace_root: str
    workflow_dir: str
    output_dir: str
    prompt_dir: str
    asset_dir: str
    token: str | None
    # --devices as resolved: one worker per entry, None for the one default
    devices: list | None = None
    # started by dw setup's service, which restarts it
    managed: bool = False


def build_parser():
    parser = argparse.ArgumentParser(description="Serve diffusers workflows over HTTP.")
    parser.add_argument(
        "--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)"
    )
    parser.add_argument("--port", type=int, default=8765, help="Port (default: 8765)")
    parser.add_argument(
        "--workspace",
        default=None,
        help="Directory holding the workflows, prompts, assets and outputs "
        "this server serves (default: DW_WORKSPACE, else the 'workspace' "
        "setting, else the working directory when it looks like a "
        "workspace, else ~/diffusers-workspace). --workflow-dir, "
        "--output-dir and --prompt-dir each override one of its folders",
    )
    parser.add_argument(
        "--workflow-dir",
        default=None,
        help="Directory of workflow JSON files (default: the workspace's workflows/)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory results are written to (default: the workspace's outputs/)",
    )
    parser.add_argument(
        "--prompt-dir",
        default=None,
        help="Directory of stored prompt files (default: DW_PROMPT_DIR, "
        "else the prompts/ of a workspace named by --workspace, "
        "DW_WORKSPACE or the 'workspace' setting, else ./prompts if it "
        "exists, else the nearest prompts/ above the workflow directory, "
        "else the workspace's prompts/)",
    )
    parser.add_argument(
        "--examples-dir",
        action="append",
        default=None,
        dest="examples_dirs",
        metavar="DIR",
        help="A read-only directory of workflows to offer alongside the "
        "workspace's own - a checkout's workflows/ tree, say. Repeatable. "
        "Saves never go here: they always land in --workflow-dir. The "
        "prompts/ and assets/ beside such a tree come with it, read-only, "
        "at the back of the prompt and asset libraries, so an example runs "
        "with the prompts and media it references",
    )
    parser.add_argument(
        "--asset-dir",
        default=None,
        help="Directory of input media 'asset:' references resolve against, "
        "and where browser uploads are saved (default: the workspace's "
        "assets/)",
    )
    parser.add_argument(
        "--output-layout",
        choices=("run", "flat"),
        default=None,
        help="'run' (default) gives each job its own directory under "
        "<output_dir>/<workflow>/, with a manifest.json beside its files; "
        "'flat' writes the way it did before run directories",
    )
    parser.add_argument(
        "-l",
        "--log_level",
        default="INFO",
        help="DEBUG, INFO, WARNING, ERROR, CRITICAL",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Static bearer token required on every /api/ request "
        "(default: DW_API_TOKEN env var, else no authentication)",
    )
    parser.add_argument(
        "--trust-workflows",
        action="store_true",
        default=False,
        help="Trust every workflow this server loads - inline (from a "
        "POST /api/jobs body, e.g. MCP-authored), a stored one, or one at "
        "an arbitrary path - to execute arbitrary Python: allow "
        "pre_load_modules and any dotted *_type/*_dtype/dtype/config_type "
        "value, not just ones inside the diffusers/torch/transformers/"
        "quantization-backend ecosystem the tool already depends on. Off "
        "by default - see docs/SECURITY.md's Trust model. A server "
        "anything can submit jobs to (including an MCP client) should "
        "stay untrusted.",
    )
    parser.add_argument(
        "--devices",
        default=None,
        help="The cards this server runs workers on, e.g. cuda:1, or "
        "cuda:0,cuda:1 for one worker per card, each running one job at a "
        "time (default: the 'devices' setting, else DW_DEVICE / the 'device' "
        "setting / detection). Each worker is pinned to its card with "
        "CUDA_VISIBLE_DEVICES. A device this machine lacks is refused at "
        "startup.",
    )
    parser.add_argument(
        "--mcp",
        action="store_true",
        default=False,
        help="Also serve the MCP tool surface at /mcp over Streamable HTTP, "
        "behind the same token as /api, so an agent on another machine "
        "needs no local install (`claude mcp add --transport http dw "
        "http://<host>:<port>/mcp --header 'Authorization: Bearer <token>'`). "
        "Refused on a non-loopback --host without a token.",
    )
    parser.add_argument(
        "--managed",
        action="store_true",
        default=False,
        help="Started by dw setup's service; the service manager restarts it.",
    )
    parser.add_argument(
        "--install-root",
        default=None,
        help="The install root this server's install record is read from "
        "(sets DW_INSTALL_ROOT; dw setup's Windows task passes it, having no "
        "environment of its own).",
    )
    return parser


def check_bind_safety(args, token):
    """Refuse --mcp on a non-loopback host with no token (exit 2)."""
    from .server.netinfo import LOOPBACK_HOSTS

    # A hard error, where the REST-only case in run() is a warning: an MCP
    # endpoint can author and run workflows, and unlike the web UI there is
    # no page to paste a token into. Raised before startup() and before the
    # worker subprocess is ever spawned.
    if args.mcp and args.host not in LOOPBACK_HOSTS and not token:
        print(
            f"dw-serve: --mcp on {args.host} needs a token. An MCP endpoint "
            "can author and run workflows, and unlike the web UI there is "
            "no page to type a token into - pass --token or set "
            "DW_API_TOKEN, or bind to 127.0.0.1.",
            file=sys.stderr,
        )
        raise SystemExit(2)


def configure_devices(args):
    """Pick the workers' cards from --devices, else the `devices` setting,
    and refuse one this machine lacks (exit 2), unless others in a list are
    present (it is then dropped with a warning) - before any worker spawns.
    Returns the list, or None when neither names any.

    The first is pinned as DW_DEVICE, which `get_device()` reads in this
    process: with one entry the worker manager pins the worker to it
    (dw/devices.py) and a job record's `device` names it; with several,
    JobManager runs one worker per entry. Neither set leaves the device as
    it was."""
    from .devices import DeviceConfigError, resolve_serve_devices
    from .settings import load_settings

    def report_absent(message):
        print(f"dw-serve: WARNING: {message} - starting without it", file=sys.stderr)

    try:
        devices = resolve_serve_devices(
            getattr(args, "devices", None),
            load_settings().devices,
            on_absent=report_absent,
        )
    except DeviceConfigError as error:
        print(f"dw-serve: {error}", file=sys.stderr)
        raise SystemExit(2) from None
    if devices:
        os.environ["DW_DEVICE"] = devices[0]
    return devices


def packaged_examples_dir(package_dir=None):
    """The example catalog an installed wheel carries, or None.

    scripts/build_dist.sh copies the checkout's workflows/, prompts/ and
    loras/ into dw/examples/ (as docker/Dockerfile copies them into
    /opt/dw/examples/), so an installed server offers them read-only beside
    the workspace's own when no --examples-dir is given. A checkout has its
    own catalog and never uses a copy left behind by a build."""
    from pathlib import Path

    package = Path(package_dir or os.path.dirname(os.path.abspath(__file__)))
    checkout = package.parent
    if (checkout / "pyproject.toml").is_file() and (checkout / "workflows").is_dir():
        return None
    candidate = package / "examples" / "workflows"
    return str(candidate) if candidate.is_dir() else None


def configure_environment(args):
    """Resolve the directories and pin them in the environment.

    Everything here happens before create_app and before the worker is
    spawned: the spawned worker inherits the environment variables."""
    # Resolved and pinned before anything derives a directory from it - the
    # spawned worker inherits the environment variable, the way it inherits
    # the prompt directory and the trust flag below
    from .library import (
        ASSET_DIR_ENV_VAR,
        ASSETS_KIND,
        PROMPT_DIR_ENV_VAR,
        PROMPTS_KIND,
        WORKFLOWS_KIND,
        pin_library_path,
    )
    from .workspace import resolve_workspace, set_workspace

    if getattr(args, "install_root", None):
        from .security import SecurityError, validate_path

        # Normalized and refused on traversal; no base, the root is the user's
        try:
            os.environ["DW_INSTALL_ROOT"] = validate_path(args.install_root)
        except SecurityError as error:
            print(f"dw-serve: --install-root refused: {error}", file=sys.stderr)
            raise SystemExit(2) from None
    packaged = packaged_examples_dir() if args.examples_dirs is None else None
    if packaged:
        args.examples_dirs = [packaged]
    workspace = set_workspace(resolve_workspace(args.workspace))
    workflow_dir = args.workflow_dir or workspace.workflows
    output_dir = args.output_dir or workspace.outputs
    asset_dir = os.path.abspath(args.asset_dir or workspace.assets)

    # A workspace's workflow folder is where the UI and MCP clients save, so
    # it has to exist for a first run in a fresh workspace. Only the folder
    # actually defaulted to is created - an explicit --workflow-dir that does
    # not exist stays the operator's typo, not a new empty directory. The
    # output folder is created by the job manager on the same reasoning
    if not args.workflow_dir:
        os.makedirs(workflow_dir, exist_ok=True)

    # Created either way: it is the upload destination and a static mount,
    # both of which need it to exist before the first request
    os.makedirs(asset_dir, exist_ok=True)

    # Pinned like the prompt directory, so 'asset:' resolves to the same
    # library in the worker that the upload route writes into
    os.environ[ASSET_DIR_ENV_VAR] = asset_dir

    if args.output_layout:
        from .runs import set_output_layout

        set_output_layout(args.output_layout)

    token = args.token or os.environ.get("DW_API_TOKEN") or None

    check_bind_safety(args, token)

    devices = configure_devices(args)

    # Set before create_app / before the worker subprocess is ever spawned -
    # 'spawn' launches a fresh interpreter that inherits this environment
    # variable, so the job runner sees the same trust choice the API does
    from .trust import set_trust_workflows

    set_trust_workflows(args.trust_workflows)

    # Resolve the prompt directory once, with the same discovery a CLI run
    # uses, anchored at the workflow directory - then pin it, so the library
    # the Prompts page edits and the one 'prompt:' references resolve against
    # are always the same directory. The spawned worker inherits the variable.
    from .prompts import get_prompt_dir

    prompt_dir = os.path.abspath(
        args.prompt_dir or get_prompt_dir(base_dir=os.path.abspath(workflow_dir))
    )
    os.environ[PROMPT_DIR_ENV_VAR] = prompt_dir

    # An --examples-dir tree brings the prompts and assets its workflows
    # reference along with it, and those live beside the tree rather than in
    # this workspace. Putting them on the read-only end of each library's
    # search path is what lets an example run as it shipped: the workspace's
    # own library is still searched first and is still the only one written
    # to. Pinned in the environment, so the worker resolves as the API does
    pin_library_path(PROMPTS_KIND, workspace, args.examples_dirs)
    # The workflow trees themselves, so a sub-workflow step can compose a
    # stored template by the name list_workflows reports rather than a copy
    # of it in this workspace (#90)
    pin_library_path(WORKFLOWS_KIND, workspace, args.examples_dirs)
    # The shared library goes ahead of the examples and behind the
    # workspace's own, which is the order 'asset:' resolves in: a workspace
    # name shadows a shared one, and a shared one shadows an example's.
    # Created here rather than on first use so it is on the path the worker
    # inherited at startup, whenever the first shared asset lands
    common_assets = workspace.common_assets
    if common_assets:
        os.makedirs(common_assets, exist_ok=True)
    pin_library_path(ASSETS_KIND, workspace, args.examples_dirs)

    return ServeConfig(
        host=args.host,
        port=args.port,
        log_level=args.log_level,
        mcp=args.mcp,
        examples_dirs=args.examples_dirs,
        workspace_root=workspace.root,
        workflow_dir=workflow_dir,
        output_dir=output_dir,
        prompt_dir=prompt_dir,
        asset_dir=asset_dir,
        token=token,
        devices=devices,
        managed=args.managed,
    )


def run(config):
    try:
        import uvicorn
    except ImportError:
        print(
            "The server needs fastapi and uvicorn: pip install fastapi 'uvicorn[standard]'"
        )
        raise SystemExit(1)

    from . import startup

    startup(config.log_level)

    import logging

    from .server.netinfo import LOOPBACK_HOSTS

    logger = logging.getLogger("dw")

    if config.host not in LOOPBACK_HOSTS and not config.token:
        logger.warning(
            "Binding to %s with no API token configured (--token or "
            "DW_API_TOKEN) - anything that can reach this address can "
            "queue jobs, read and write workflows/prompts, and browse "
            "generated output. Set a token, or bind to 127.0.0.1 if this "
            "server does not need to be reachable off this machine.",
            config.host,
        )

    # The quantized-component cache's root is pinned for the workers and swept
    # here - after logging is up, so its lines reach the log, and before
    # create_app spawns a worker that could be reading an entry it deletes
    from .quantized_cache import configure_at_startup

    configure_at_startup()

    # Mark the cache roots dw may clear (dw/disk_caches.py) before a worker
    # starts writing into a missing one
    from .disk_caches import mark_roots

    mark_roots()

    from .server.app import create_app

    from .server.app import default_ui_dir

    app = create_app(
        # absolute, so the path the UI hands back on submit is unambiguous
        workflow_dir=os.path.abspath(config.workflow_dir),
        output_dir=config.output_dir,
        log_level=config.log_level,
        prompt_dir=config.prompt_dir,
        asset_dir=config.asset_dir,
        examples_dirs=config.examples_dirs,
        workspace=config.workspace_root,
        host=config.host,
        token=config.token,
        mcp=config.mcp,
        port=config.port,
        devices=config.devices,
        managed=config.managed,
    )
    ui = " - UI at /" if default_ui_dir() else ""
    mcp = " - MCP at /mcp" if config.mcp else ""
    print(
        f"diffusers-workflow server on http://{config.host}:{config.port}"
        f"  (docs at /docs{ui}{mcp})",
        # stdout is a pipe under systemd or nohup, where block buffering
        # would otherwise hold this line back until shutdown
        flush=True,
    )
    from .server.self_update import hand_off_restart, restart_requested

    try:
        uvicorn.run(
            app,
            host=config.host,
            port=config.port,
            log_level=config.log_level.lower(),
            # a streamable-HTTP MCP client left connected otherwise holds SIGTERM
            # off indefinitely (#477); a few seconds still lets lifespan cleanup run
            timeout_graceful_shutdown=5,
        )
    except KeyboardInterrupt:
        # uvicorn re-raises the SIGINT that stopped it once its shutdown has
        # run. An update asked for that stop; Ctrl-C did not.
        if restart_requested() is None:
            raise
    # The update's exit code, so the service manager restarts the server; on
    # Windows a relauncher does that instead (#2049)
    code = restart_requested()
    if code is not None:
        hand_off_restart(config.managed)
    return code


def main():
    args = build_parser().parse_args()
    return run(configure_environment(args))


if __name__ == "__main__":
    raise SystemExit(main())
