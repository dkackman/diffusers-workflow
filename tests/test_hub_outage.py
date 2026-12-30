"""A component load while the Hugging Face Hub is unreachable (#1877).

The unit tests pin which failures retry from the local cache and what each
outcome reports; `test_a_real_hub_outage_*` runs the real thing
(`tests/hub_outage_check.py`): a tiny sharded model in a temp HF cache, the
Hub at a closed port, no diffusers mocks.
"""

import json
import logging
import os
import pathlib
import subprocess
import sys
from types import SimpleNamespace

import httpx
import pytest
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

from dw import component_load, hub_outage
from dw.events import RunContext, activate_context, deactivate_context

_LOGGER = "diffusers.modular_pipelines.modular_pipeline"


def _warnings(action):
    events = []
    token = activate_context(RunContext(on_event=events.append))
    try:
        action()
    finally:
        deactivate_context(token)
    return [e for e in events if e.get("event") == "warning"]


def _connect_error():
    request = httpx.Request("HEAD", "http://127.0.0.1:9/org/repo")
    return httpx.ConnectError("[Errno 61] Connection refused", request=request)


def _http_error(status):
    request = httpx.Request("GET", "https://huggingface.co/api/models/org/repo")
    return HfHubHTTPError(
        f"{status} Client Error", response=httpx.Response(status, request=request)
    )


def _chained(outer, inner):
    try:
        try:
            raise inner
        except Exception as cause:
            raise outer from cause
    except Exception as error:
        return error


# diffusers' "Failed to create component" warning, as `load_components` logs
# it: the spec, the kwargs, then `traceback.format_exc()` - whose first
# chained cause comes before Python's first "Traceback (most recent...)"
# header, and whose frames carry indented source lines
_WRAPPED = """Failed to create component NAME:
- Component spec: ComponentSpec(name='NAME', pretrained_model_name_or_path='org/repo')
- load() called with kwargs: {}
If this component is not required for your workflow you can safely ignore this message.

Traceback:
  File "httpx/_transports/default.py", line 101, in map_httpcore_exceptions
    yield
httpx.ConnectError: [Errno 61] Connection refused

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "huggingface_hub/file_download.py", line 1961, in _raise_on_head_call_error
    elif isinstance(head_call_error, (RepositoryNotFoundError, GatedRepoError)):
huggingface_hub.errors.LocalEntryNotFoundError: An error happened while trying to locate the file on the Hub and we cannot find the requested files in the local cache.PADDING

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "diffusers/modular_pipelines/modular_pipeline_utils.py", line 349, in load
    raise ValueError(f"Unable to load {self.name} using load method: {e}")
ValueError: Unable to load NAME using load method: An error happened while trying to locate the file on the Hub
"""


def _wrapped(name="vae", padding=""):
    return _WRAPPED.replace("NAME", name).replace("PADDING", padding)


def test_the_wrapped_diffusers_wording_reads_as_unreachable():
    # The ruling's pin: diffusers' wrapped wording still says "connection"
    message = _wrapped()
    assert hub_outage.is_connection_message(message)
    assert hub_outage.connection_error_line(message) == (
        "httpx.ConnectError: [Errno 61] Connection refused"
    )


def test_a_connection_error_past_the_display_cap_still_reads_as_unreachable():
    # The 400-character cap is for display: the test reads the whole message
    message = (
        "Failed to create component vae:\nTraceback (most recent call last):\n"
        '  File "diffusers/modular_pipelines/modular_pipeline_utils.py", line 349\n'
        "ValueError: Unable to load vae using load method: "
        + "a long wrapped error " * 30
        + "(httpx.ConnectError: [Errno 61] Connection refused)\n"
    )
    shown = component_load._swallowed_error(message)
    assert shown.endswith("...") and "ConnectError" not in shown
    assert hub_outage.is_connection_message(message)
    # and the chained form, the error on an earlier traceback, either way
    assert hub_outage.is_connection_message(_wrapped(padding=" padding" * 200))


def test_an_indented_source_line_naming_a_hub_error_is_not_one():
    # huggingface_hub's own `except RepositoryNotFoundError` source line is
    # in the frames of every outage traceback
    assert "RepositoryNotFoundError" in _WRAPPED
    assert hub_outage.is_connection_message(_wrapped())


@pytest.mark.parametrize(
    "raised",
    [
        "huggingface_hub.errors.HfHubHTTPError: 401 Client Error: Unauthorized",
        "huggingface_hub.errors.GatedRepoError: 403 Client Error",
        "huggingface_hub.errors.RepositoryNotFoundError: 404 Client Error",
        "huggingface_hub.errors.EntryNotFoundError: 404 Client Error",
        "huggingface_hub.errors.HfHubHTTPError: 500 Server Error",
        "torch.OutOfMemoryError: CUDA out of memory.",
    ],
)
def test_a_hub_answer_or_an_oom_never_reads_as_unreachable(raised):
    message = (
        "Failed to create component vae:\nTraceback:\n"
        "httpx.ConnectError: [Errno 61] Connection refused\n\n"
        "During handling of the above exception, another exception occurred:\n\n"
        f'Traceback (most recent call last):\n  File "x.py"\n{raised}\n'
    )
    assert not hub_outage.is_connection_message(message)


def test_a_dns_failure_reads_as_unreachable():
    message = (
        "Failed to create component vae:\nTraceback (most recent call last):\n"
        "httpx.ConnectError: [Errno 8] nodename nor servname provided, or not known\n"
    )
    assert hub_outage.is_connection_message(message)


def test_the_cause_chain_decides_on_the_standard_path():
    assert hub_outage.is_connection_error(_connect_error())
    wrapped = _chained(
        OSError("org/repo does not appear to have config.json"),
        _chained(LocalEntryNotFoundError("not cached"), _connect_error()),
    )
    assert hub_outage.is_connection_error(wrapped)
    assert not hub_outage.is_connection_error(_http_error(401))
    assert not hub_outage.is_connection_error(_chained(OSError("x"), _http_error(404)))
    assert not hub_outage.is_connection_error(RuntimeError("CUDA out of memory"))
    assert not hub_outage.is_connection_error(RuntimeError("plain"))


class _Model:
    """Loads that fail as asked, recording each call."""

    calls = []
    online_error = None
    offline_error = None

    @classmethod
    def from_pretrained(cls, model_name, **kwargs):
        cls.calls.append(kwargs)
        if kwargs.get("local_files_only"):
            if cls.offline_error:
                raise cls.offline_error
            return cls()
        raise cls.online_error

    from_single_file = from_pretrained


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setattr(_Model, "calls", [])
    monkeypatch.setattr(_Model, "offline_error", None)
    monkeypatch.setattr(hub_outage, "_cached_commit", lambda *where: "c0ffee")
    return _Model


# huggingface_hub 2.x raises from its own transport (`huggingface_hub.utils
# .httpx`, the `httpx2` package), whose errors are no subclass of `httpx`'s
hub_httpx = pytest.importorskip("huggingface_hub.utils").httpx


class _TransportCause(Exception):
    """Stands for the httpcore error between the socket's and the client's."""


def _outage(kind):
    """A real chain for one way the Hub can't be reached: the client's error,
    caused by the transport's, caused by the socket's `OSError`."""
    request = hub_httpx.Request("HEAD", "https://huggingface.co/org/repo")
    client, text, os_error = {
        "connect_timeout": (hub_httpx.ConnectTimeout, "timed out", TimeoutError()),
        "network_unreachable": (
            hub_httpx.ConnectError,
            "[Errno 101] Network is unreachable",
            OSError(101, "Network is unreachable"),
        ),
        "connection_reset": (
            hub_httpx.ReadError,
            "[Errno 54] Connection reset by peer",
            ConnectionResetError(54, "Connection reset by peer"),
        ),
        "read_timeout": (
            hub_httpx.ReadTimeout,
            "The read operation timed out",
            TimeoutError("The read operation timed out"),
        ),
        "server_disconnected": (
            hub_httpx.RemoteProtocolError,
            "Server disconnected without sending a response.",
            OSError("Server disconnected"),
        ),
    }[kind]
    return _chained(
        client(text, request=request), _chained(_TransportCause(text), os_error)
    )


_OUTAGES = [
    "connect_timeout",
    "network_unreachable",
    "connection_reset",
    "read_timeout",
    "server_disconnected",
]


def _hub_answer(kind):
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    request = hub_httpx.Request("GET", "https://huggingface.co/api/models/org/repo")
    cls, status = {
        "401": (HfHubHTTPError, 401),
        "gated": (GatedRepoError, 403),
        "not_found": (RepositoryNotFoundError, 404),
        "500": (HfHubHTTPError, 500),
        "502": (HfHubHTTPError, 502),
        "503": (HfHubHTTPError, 503),
        "504": (HfHubHTTPError, 504),
        "requests_503": (HfHubHTTPError, 503),
    }[kind]
    word = "Server" if status >= 500 else "Client"
    text = f"{status} {word} Error"
    if kind in ("502", "503", "504"):
        # huggingface_hub 2.x's own wording (httpx's raise_for_status)
        text = f"Server error '{status} Unavailable' for url '{request.url}'"
    return cls(text, response=hub_httpx.Response(status, request=request))


_ANSWERS = ["401", "gated", "not_found", "500"]
# The Hub's gateway answering for a Hub that is down: an outage (#1899)
_GATEWAYS = ["502", "503", "504", "requests_503"]


def _as_huggingface_hub_raises(error):
    # file_download._raise_on_head_call_error, then diffusers' EnvironmentError
    return _chained(
        OSError("org/repo does not appear to have a file named config.json"),
        _chained(LocalEntryNotFoundError("cannot find the requested files"), error),
    )


def _as_diffusers_logs(error):
    """The modular path's "Failed to create component" warning for `error`:
    `traceback.format_exc()` of diffusers' own wrapping ValueError."""
    import traceback

    wrapped = _chained(
        ValueError(f"Unable to load vae using load method: {error}"),
        _as_huggingface_hub_raises(error),
    )
    return "Failed to create component vae:\n\nTraceback:\n" + "".join(
        traceback.format_exception(wrapped)
    )


@pytest.mark.parametrize("kind", _OUTAGES)
def test_every_way_the_hub_is_unreachable_retries_on_the_standard_path(model, kind):
    error = _outage(kind)
    assert hub_outage.is_connection_error(error)
    model.online_error = _as_huggingface_hub_raises(error)
    hub_outage.from_pretrained_or_cached("vae", model, "org/repo", {})
    assert [call.get("local_files_only") for call in model.calls] == [None, True]


@pytest.mark.parametrize("kind", _OUTAGES)
def test_every_way_the_hub_is_unreachable_reads_so_on_the_modular_path(kind):
    assert hub_outage.is_connection_message(_as_diffusers_logs(_outage(kind)))


@pytest.mark.parametrize("kind", _GATEWAYS)
def test_a_gateway_answer_is_an_outage_on_either_path(model, kind):
    error = _hub_answer(kind)
    assert hub_outage.is_connection_message(_as_diffusers_logs(error))
    model.online_error = _as_huggingface_hub_raises(error)
    hub_outage.from_pretrained_or_cached("vae", model, "org/repo", {})
    assert [call.get("local_files_only") for call in model.calls] == [None, True]


def test_an_oom_naming_a_gateway_answer_is_no_outage_on_either_path(model):
    class OutOfMemoryError(RuntimeError):
        """Named as torch's is: the name is what the check reads."""

    oom = _chained(OutOfMemoryError("CUDA out of memory"), _hub_answer("503"))
    assert not hub_outage.is_connection_error(oom)
    assert not hub_outage.is_connection_message(_as_diffusers_logs(oom))


@pytest.mark.parametrize("kind", _ANSWERS)
def test_a_hub_answer_is_no_outage_on_either_path(model, kind):
    # A 500 too: the Hub answered, and the fault can be the request's
    error = _hub_answer(kind)
    assert not hub_outage.is_connection_message(_as_diffusers_logs(error))
    model.online_error = _chained(OSError("could not load"), error)
    with pytest.raises(OSError):
        hub_outage.from_pretrained_or_cached("vae", model, "org/repo", {})
    assert len(model.calls) == 1


def test_an_oom_naming_a_timeout_is_no_outage_on_either_path(model):
    class OutOfMemoryError(RuntimeError):
        """Named as torch's is: the name is what the check reads."""

    error = _chained(OutOfMemoryError("CUDA out of memory"), _outage("read_timeout"))
    assert not hub_outage.is_connection_error(error)
    assert not hub_outage.is_connection_message(_as_diffusers_logs(error))


def test_an_unreachable_hub_loads_from_the_cache_with_a_warning(model):
    model.online_error = _connect_error()
    loaded = []
    warnings = _warnings(
        lambda: loaded.append(
            hub_outage.from_pretrained_or_cached(
                "vae", model, "org/repo", {"subfolder": "vae", "revision": "v1"}
            )
        )
    )
    assert isinstance(loaded[0], _Model)
    assert model.calls == [
        {"subfolder": "vae", "revision": "v1"},
        {"subfolder": "vae", "revision": "v1", "local_files_only": True},
    ]
    assert [w["kind"] for w in warnings] == ["hub_unreachable_cached"]
    assert warnings[0]["component"] == "vae"
    assert warnings[0]["repo"] == "org/repo"
    assert warnings[0]["revision"] == "v1"
    assert warnings[0]["commit"] == "c0ffee"


def test_an_unreachable_hub_and_an_uncached_model_says_so(model):
    model.online_error = _connect_error()
    model.offline_error = LocalEntryNotFoundError("not in the cache")
    with pytest.raises(hub_outage.NotCachedError) as raised:
        hub_outage.from_pretrained_or_cached("vae", model, "org/repo", {})
    assert str(raised.value) == (
        "the Hub was unreachable and `org/repo` at `main` is not fully in the "
        "local cache (the cache-only retry failed with: not in the cache)"
    )
    assert raised.value.__cause__ is model.online_error


def test_a_cache_retry_that_fails_otherwise_says_what_it_failed_with(model):
    # Not a missing file: the message must not leave it at "not fully cached"
    model.online_error = _connect_error()
    model.offline_error = OSError(
        "Error while deserializing header: MetadataIncompleteBuffer\nsecond line"
    )
    with pytest.raises(hub_outage.NotCachedError) as raised:
        hub_outage.from_pretrained_or_cached("vae", model, "org/repo", {})
    assert str(raised.value).endswith(
        "(the cache-only retry failed with: Error while deserializing header: "
        "MetadataIncompleteBuffer second line)"
    )


@pytest.mark.parametrize(
    "error",
    [
        _http_error(401),
        _http_error(403),
        _http_error(404),
        RuntimeError("CUDA out of memory"),
    ],
)
def test_a_hub_answer_or_an_oom_is_not_retried(model, error):
    model.online_error = error
    with pytest.raises(type(error)):
        hub_outage.from_pretrained_or_cached("vae", model, "org/repo", {})
    assert len(model.calls) == 1


def test_a_load_already_cache_only_is_not_retried(model):
    model.online_error = _connect_error()
    model.offline_error = LocalEntryNotFoundError("not in the cache")
    with pytest.raises(LocalEntryNotFoundError):
        hub_outage.from_pretrained_or_cached(
            "vae", model, "org/repo", {"local_files_only": True}
        )
    assert len(model.calls) == 1


def test_an_oom_on_the_cache_retry_is_its_own_failure(model):
    model.online_error = _connect_error()
    model.offline_error = RuntimeError("CUDA out of memory")
    with pytest.raises(RuntimeError, match="out of memory"):
        hub_outage.from_pretrained_or_cached("vae", model, "org/repo", {})


def _spec(name, path="org/repo", subfolder=None, revision=None):
    return SimpleNamespace(
        name=name,
        pretrained_model_name_or_path=path,
        default_creation_method="from_pretrained",
        subfolder=subfolder,
        revision=revision,
        variant=None,
    )


class _OfflinePipe:
    """diffusers' modular load_components as it behaves in an outage: a
    component fails with the logged connection error unless the call is
    cache-only, and then loads if it is in `cached`."""

    def __init__(self, specs, cached=(), failures=None):
        self._component_specs = {spec.name: spec for spec in specs}
        self.cached = set(cached)
        self.failures = failures or {}
        self.calls = []
        for name in self._component_specs:
            setattr(self, name, None)

    def load_components(self, names=None, workflow=None, **kwargs):
        self.calls.append({"names": names, "workflow": workflow, **kwargs})
        for name in component_load.names_to_load(self, {"names": names}):
            offline = component_load.per_component(kwargs, name).get("local_files_only")
            if offline and name in self.cached:
                setattr(self, name, object())
                continue
            logging.getLogger(_LOGGER).warning(
                self.failures.get(name, _wrapped(name))
                if not offline
                else "Failed to create component "
                f"{name}:\nTraceback (most recent call last):\n"
                "huggingface_hub.errors.LocalEntryNotFoundError: not in the cache\n"
            )


@pytest.fixture
def no_commit(monkeypatch):
    monkeypatch.setattr(hub_outage, "_cached_commit", lambda *where: "c0ffee")


def test_a_modular_load_retries_only_the_unreachable_cache_only(no_commit):
    pipe = _OfflinePipe(
        [_spec("vae", subfolder="vae"), _spec("text_encoder", subfolder="te")],
        cached={"vae", "text_encoder"},
    )
    warnings = _warnings(
        lambda: component_load.load_checked(pipe, {"torch_dtype": "bf16"})
    )
    assert pipe.vae is not None and pipe.text_encoder is not None
    retry = pipe.calls[1]
    assert retry["local_files_only"] is True
    assert sorted(retry["names"]) == ["text_encoder", "vae"]
    assert retry["workflow"] is None
    assert retry["torch_dtype"] == "bf16"
    assert {(w["kind"], w["component"], w["commit"]) for w in warnings} == {
        ("hub_unreachable_cached", "vae", "c0ffee"),
        ("hub_unreachable_cached", "text_encoder", "c0ffee"),
    }


def test_a_modular_load_not_in_the_cache_names_it_and_the_network_error(no_commit):
    pipe = _OfflinePipe([_spec("vae", revision="v2")], cached=())
    with pytest.raises(RuntimeError) as raised:
        component_load.load_checked(pipe, {})
    message = str(raised.value)
    assert "vae from org/repo at revision v2: the Hub was unreachable and " in message
    assert "`org/repo` at `v2` is not fully in the local cache" in message
    assert "httpx.ConnectError: [Errno 61] Connection refused" in message
    assert "NoneType" not in message
    assert (
        "the cache-only retry failed with: huggingface_hub.errors."
        "LocalEntryNotFoundError: not in the cache" in message
    )


def test_a_modular_hub_answer_is_not_retried(no_commit):
    answered = (
        "Failed to create component vae:\nTraceback (most recent call last):\n"
        "huggingface_hub.errors.GatedRepoError: 403 Client Error\n"
    )
    pipe = _OfflinePipe([_spec("vae")], cached={"vae"}, failures={"vae": answered})
    with pytest.raises(RuntimeError, match="GatedRepoError"):
        component_load.load_checked(pipe, {})
    assert len(pipe.calls) == 1


def test_a_modular_load_already_cache_only_is_not_retried(no_commit):
    pipe = _OfflinePipe([_spec("vae")], cached=())
    with pytest.raises(RuntimeError, match="Failed to load|failed to load"):
        component_load.load_checked(pipe, {"local_files_only": True})
    assert len(pipe.calls) == 1


_CHECK = pathlib.Path(__file__).with_name("hub_outage_check.py")


@pytest.fixture(scope="module")
def real_outage():
    env = {k: v for k, v in os.environ.items() if not k.startswith("HF_")}
    done = subprocess.run(
        [sys.executable, str(_CHECK)],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("path", ["standard", "modular", "single-file"])
def test_a_real_hub_outage_loads_a_cached_sharded_model(real_outage, path):
    assert real_outage[f"{path} dwtest/tiny"] == {"loaded": True, "error": None}


@pytest.mark.parametrize("path", ["standard", "modular", "single-file"])
def test_a_real_hub_outage_names_a_model_not_in_the_cache(real_outage, path):
    outcome = real_outage[f"{path} dwtest/missing"]
    assert not outcome["loaded"]
    assert (
        "the Hub was unreachable and `dwtest/missing` at `main` is not fully in "
        "the local cache" in outcome["error"]
    )
    assert "NoneType" not in outcome["error"]


def test_a_real_hub_outage_warns_with_the_cached_commit(real_outage):
    # The two sharded loads. The single file has no unguarded Hub call, so
    # huggingface_hub reads it from the cache itself and nothing is retried
    assert (
        real_outage["warnings"]
        == [
            {
                "kind": "hub_unreachable_cached",
                "component": "vae",
                "repo": "dwtest/tiny",
                "commit": "a" * 40,
            }
        ]
        * 2
    )


def test_load_component_retries_an_unreachable_hub_from_the_cache(model):
    # The standard path's own entry point, not just the helper it calls
    from dw.pipeline_processors.components import load_component

    model.online_error = _chained(
        OSError("org/repo does not appear to have a file named config.json"),
        _connect_error(),
    )
    loaded = []
    warnings = _warnings(
        lambda: loaded.append(
            load_component(
                "vae",
                {"component_type": model, "preserve_device_placement": True},
                {"model_name": "org/repo"},
                "cpu",
            )
        )
    )
    assert isinstance(loaded[0], _Model)
    assert model.calls[-1].get("local_files_only") is True
    assert [w["kind"] for w in warnings] == ["hub_unreachable_cached"]


_CHECKPOINT = "https://huggingface.co/org/repo/blob/main/split/model.safetensors"


def _load_single_file(model, checkpoint, **arguments):
    from dw.pipeline_processors.components import load_component

    return load_component(
        "transformer",
        {"component_type": model},
        {"from_single_file": checkpoint, **arguments},
        "cpu",
    )


def test_a_single_file_load_retries_an_unreachable_hub_from_the_cache(model):
    model.online_error = _as_huggingface_hub_raises(_connect_error())
    loaded = []
    warnings = _warnings(
        lambda: loaded.append(_load_single_file(model, _CHECKPOINT, revision="v2"))
    )
    assert isinstance(loaded[0], _Model)
    assert [call.get("local_files_only") for call in model.calls] == [None, True]
    (warning,) = warnings
    assert warning["kind"] == "hub_unreachable_cached"
    assert (warning["component"], warning["repo"]) == ("transformer", "org/repo")
    assert "org/repo at v2 (cached commit c0ffee" in warning["message"]


def test_a_single_file_not_in_the_cache_names_its_repo(model):
    model.online_error = _as_huggingface_hub_raises(_connect_error())
    model.offline_error = LocalEntryNotFoundError("not cached")
    with pytest.raises(hub_outage.NotCachedError) as raised:
        _load_single_file(model, _CHECKPOINT)
    assert "`org/repo` at `main` is not fully in the local cache" in str(raised.value)


def test_a_single_file_failure_that_is_no_outage_is_not_retried(model):
    model.online_error = ValueError("weights appear to be missing")
    with pytest.raises(ValueError, match="appear to be missing"):
        _load_single_file(model, _CHECKPOINT)
    assert len(model.calls) == 1


def test_a_local_single_file_names_the_repo_its_config_comes_from(model, tmp_path):
    model.online_error = _as_huggingface_hub_raises(_connect_error())
    (warning,) = _warnings(
        lambda: _load_single_file(
            model,
            str(tmp_path / "model.safetensors"),
            config="org/base",
            config_revision="v3",
        )
    )
    assert warning["repo"] == "org/base"
    assert "org/base at v3" in warning["message"]


def test_a_single_file_commit_is_read_by_the_checkpoint(tmp_path):
    # The repo has no config.json for the commit to be read by
    commit = "b" * 40
    root = tmp_path / "models--org--repo"
    checkpoint = root / "snapshots" / commit / "split" / "model.safetensors"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"")
    (root / "refs").mkdir()
    (root / "refs" / "main").write_text(commit)
    (warning,) = _warnings(
        lambda: hub_outage.report_cached(
            "transformer",
            "org/repo",
            None,
            cache_dir=str(tmp_path),
            filename="split/model.safetensors",
        )
    )
    assert warning["commit"] == commit
