# The UI's response contract runs strict under test: an undeclared key a
# route emits is a 500 here, not a silent pass (dw/server/api_models.py)
import os as _os

_os.environ.setdefault("DW_STRICT_RESPONSES", "1")

# One torch thread per xdist worker: each worker's own pool of one thread per
# core oversubscribes the machine. Set before anything imports torch; a
# one-process run keeps every core.
if "PYTEST_XDIST_WORKER" in _os.environ:
    _os.environ.setdefault("OMP_NUM_THREADS", "1")

import gc
import json
import pytest
import os
import tempfile
import warnings
from PIL import Image

# Suppress FutureWarnings from dependencies (e.g., timm library deprecated imports)
warnings.filterwarnings("ignore", category=FutureWarning, module="timm")


def pytest_xdist_auto_num_workers(config):
    # Every worker pays a torch import, which costs a run of one or two files
    # more than it saves; `-n auto` parallelizes a directory or the whole suite
    if any(os.path.isfile(arg.split("::")[0]) for arg in config.args):
        return 0
    return None


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    # The engine calls gc.collect() between steps; over the whole suite's heap
    # each one costs ~0.2s, a third of the run. Freezing what earlier tests
    # left behind keeps a collection to the objects this test creates.
    gc.freeze()


_REAL_THREAD = __import__("threading").Thread


@pytest.fixture(autouse=True)
def _threading_thread_is_real():
    """A test that replaces threading.Thread on the shared module leaks a stub
    into every thread of the xdist worker (`thread.__init__() not called`,
    #1568). Patch the consuming module's own `threading` name instead."""
    import threading

    assert threading.Thread is _REAL_THREAD, "threading.Thread was left patched"
    yield
    leaked = threading.Thread is not _REAL_THREAD
    threading.Thread = _REAL_THREAD
    assert not leaked, "this test left threading.Thread patched; scope it to the module"


@pytest.fixture(autouse=True)
def _trust_workflows_by_default(monkeypatch):
    """Most of this suite exercises engine mechanics, not the trust gate
    itself - default every test to trusted so a dotted type/pre_load_modules
    fixture used to test something else does not also need to be an
    in-ecosystem name. tests/test_workflow_trust.py explicitly sets this
    False (or unsets it) to exercise the untrusted-by-default behavior.
    """
    monkeypatch.setenv("DW_TRUST_WORKFLOWS", "1")


@pytest.fixture(autouse=True)
def _isolate_settings_dir(tmp_path, monkeypatch):
    """Point dw's settings directory at the test's own tmp_path.

    Every run takes a lock under it (dw.runs.run_lock_path), so without
    this the suite writes into the real ~/.diffusers_helper - and a test
    would read whatever settings.json the machine running it happens to
    hold. A test about the settings directory itself sets its own.
    """
    monkeypatch.setenv("DIFFUSERS_HELPER_ROOT", str(tmp_path / "helper"))


@pytest.fixture(autouse=True)
def _isolate_install(tmp_path, monkeypatch):
    """No test reads the machine's own install record or probes its git.

    `DW_INSTALL_ROOT` points at an empty directory under tmp_path, so
    read_install_record() finds none, and the diffusers updater's git probe
    answers "git works" without running git - on a Mac without the Command
    Line Tools running /usr/bin/git pops their installer. A test of the probe
    itself (tests/test_updater.py) calls the function it imported.
    """
    import dw.server.updater

    monkeypatch.setenv("DW_INSTALL_ROOT", str(tmp_path / "install-root"))
    monkeypatch.setattr(dw.server.updater, "git_usable", lambda platform=None: True)


@pytest.fixture(autouse=True)
def _isolate_device_capacity(monkeypatch):
    """Check a vram_estimate against the catalog's measured cards, never the
    accelerator the suite happens to run on.

    The check uses the serving device's own capacity when no 'cost' entry
    describes its backend (dw/vram_estimate.py `_entries_for`), so on a
    24 GB Mac - an approximate 17.8 GB Metal working set - a template's own defaults were
    refused and its tests failed there and nowhere else. With no capacity
    read, every machine gets what CI gets. A test about the device ceiling
    patches its own capacity, which wins over this one.
    """
    import dw.validation
    import dw.workflow_run

    for module in (dw.validation, dw.workflow_run):
        monkeypatch.setattr(module, "device_capacity_gb", lambda device=None: None)


@pytest.fixture(autouse=True)
def _offline_hub_lookups(monkeypatch):
    """The pre-flight's hub lookups answer as an offline box would.

    A test that validates a workflow with a placeholder model_name ('m',
    'org/model') otherwise asks the real hub about it, which answers that no
    such repo exists - and a repo the hub says is missing fails validation.
    A test that wants a particular hub answer patches over this one.
    """
    import dw.plan_downloads

    def offline(*args, **kwargs):
        raise OSError("hub lookups are offline in the test suite")

    monkeypatch.setattr(dw.plan_downloads, "model_info", offline)
    monkeypatch.setattr(dw.plan_downloads, "get_hf_file_metadata", offline)


@pytest.fixture(autouse=True)
def _clear_task_model_cache():
    """Ensure dw.tasks.model_cache is empty at the start of every test.

    Task modules (segment, image_to_text, etc.) route model loading through
    a process-wide cache keyed on (task, model name, device, ...). Without
    resetting it between tests, a cache hit in one test can starve a later
    test's mocked loader of the call it expects.
    """
    from dw.tasks.model_cache import clear_model_cache

    clear_model_cache()
    yield
    clear_model_cache()


@pytest.fixture(autouse=True)
def _no_face_models_in_chain_checks(monkeypatch):
    """A checked chain measures face_drop on every segment, which reads
    YuNet and SFace weights; the suite's fake pipelines render flat frames
    with no face. The seam answers as for a clip with no face, so no test
    downloads or runs the models through a chain. A test of the measure
    patches over this one (tests/test_chain_check_face_sync.py).
    """
    import dw.pipeline_processors.chain_check as chain_check

    monkeypatch.setattr(chain_check, "_face_scores", lambda *args: [])


@pytest.fixture(autouse=True)
def _clear_step_cache_after_test():
    """Ensure dw.step_cache.step_cache is empty after every test.

    It is a process-global singleton keyed on (workflow id, step name), so a
    populated entry would let any later test that runs a seeded workflow
    twice - or runs one this suite already ran - be served a cached result
    instead of executing its step.
    """
    from dw.step_cache import step_cache

    step_cache.clear()
    yield
    step_cache.clear()


@pytest.fixture
def all_backends_available(monkeypatch):
    """Let a device named in a test reach the code under test unchanged.

    resolve_device translates a device whose backend this machine does not have,
    so a test that hardcodes 'cuda' to exercise placement or offload plumbing would
    otherwise be testing the translation instead. Portability itself is covered in
    tests/test_device_portability.py.
    """
    import dw

    monkeypatch.setattr(dw, "backend_available", lambda backend: True)


@pytest.fixture
def test_data_dir():
    """Get path to test data directory"""
    return os.path.join(os.path.dirname(__file__), "test_data")


@pytest.fixture
def temp_output_dir():
    """Create temporary output directory for tests"""
    with tempfile.TemporaryDirectory() as temp_dir:
        yield temp_dir


@pytest.fixture
def temp_image():
    """Create a temporary test image"""
    img = Image.new("RGB", (100, 100), color="red")
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        img.save(f.name)
        yield f.name
        os.unlink(f.name)


@pytest.fixture
def valid_workflow_json():
    """Valid workflow JSON for testing"""
    return {
        "id": "test_workflow",
        "variables": {"prompt": "test prompt", "num_images": 1},
        "steps": [
            {
                "name": "test_step",
                "task": {
                    "command": "qr_code",
                    "arguments": {"qr_code_contents": "variable:prompt"},
                },
                "result": {"content_type": "image/jpeg"},
            }
        ],
    }


@pytest.fixture
def invalid_workflow_json():
    """Invalid workflow JSON for testing"""
    return {
        "id": "test_workflow",
        # Missing required 'steps' field
        "variables": {"prompt": "test prompt"},
    }


@pytest.fixture
def minimal_workflow_json():
    """Minimal valid workflow for testing"""
    return {"id": "minimal_workflow", "steps": []}


@pytest.fixture
def mock_pipeline():
    """Mock pipeline for testing"""

    class MockPipeline:
        def __init__(self):
            self.called = False

        def __call__(self, **kwargs):
            self.called = True
            return type("MockOutput", (), {"images": ["mock_image"]})()

    return MockPipeline()


@pytest.fixture
def write_run():
    """Build a fake run directory: `write_run(root, identity, run_id, steps,
    realized=None, files=(), inputs=None)` writes the media `files` (paths
    relative to the run), a manifest.json carrying `steps` and, when given,
    `inputs`, and a workflow.json from `realized`. Returns the run directory."""

    def build(root, identity, run_id, steps, realized=None, files=(), inputs=None):
        run_dir = os.path.join(root, identity, run_id)
        os.makedirs(run_dir, exist_ok=True)
        for name in files:
            path = os.path.join(run_dir, name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as handle:
                handle.write(b"\x89PNG\r\n\x1a\n")
        manifest = {
            "run_id": run_id,
            "version": 1,
            "status": "succeeded",
            "steps": steps,
        }
        if inputs is not None:
            manifest["inputs"] = inputs
        with open(os.path.join(run_dir, "manifest.json"), "w") as handle:
            json.dump(manifest, handle)
        if realized is not None:
            with open(os.path.join(run_dir, "workflow.json"), "w") as handle:
                json.dump(realized, handle)
        return run_dir

    return build


@pytest.fixture
def output_root(tmp_path):
    """The output directory `gallery_client` serves."""
    return str(tmp_path / "outputs")


@pytest.fixture
def gallery_client(tmp_path, output_root):
    """A TestClient on an app with no jobs, over `output_root`."""
    from fastapi.testclient import TestClient

    from dw.server.app import create_app
    from dw.server.jobs import JobManager

    from .test_server import ScriptedWorkerManager, success_script

    os.makedirs(output_root, exist_ok=True)
    for sub in ("workflows", "prompts"):
        os.makedirs(tmp_path / sub, exist_ok=True)
    manager = JobManager(
        output_root,
        worker_manager=ScriptedWorkerManager(success_script),
        history_path=str(tmp_path / "jobs.sqlite"),
    )
    app = create_app(
        workflow_dir=str(tmp_path / "workflows"),
        output_dir=output_root,
        job_manager=manager,
        prompt_dir=str(tmp_path / "prompts"),
    )
    return TestClient(app, base_url="http://localhost")


@pytest.fixture(autouse=True)
def _isolated_host_claims(tmp_path, monkeypatch):
    # Servers on one host share a claims folder (dw/host_memory.py HostClaims,
    # #1227); a test's manager must not see another test's or the machine's
    monkeypatch.setenv("DW_HOST_CLAIMS_DIR", str(tmp_path / "host-claims"))
