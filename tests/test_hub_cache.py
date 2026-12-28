"""The hub cache manager: scanning what from_pretrained left on disk and
deleting it through huggingface_hub's own strategy."""

import json
import os
import shutil

import pytest

from dw.hub_cache import scan_models, delete_model, repo_download_incomplete
from dw.plan_downloads import downloads_required


def make_repo(cache_dir, name="tiny", commit="aaaa1111", size=64):
    """A minimal hub-cache repo layout scan_cache_dir accepts."""
    repo = cache_dir / f"models--acme--{name}"
    snapshot = repo / "snapshots" / commit
    snapshot.mkdir(parents=True)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(commit)
    (snapshot / "model.bin").write_bytes(b"x" * size)
    return repo


class TestScan:
    def test_repos_come_back_largest_first_with_revision_detail(self, tmp_path):
        make_repo(tmp_path, name="small", commit="a1", size=10)
        make_repo(tmp_path, name="big", commit="b1", size=1000)
        result = scan_models(tmp_path)
        assert [r["repo_id"] for r in result["repos"]] == ["acme/big", "acme/small"]
        assert result["size_on_disk"] >= 1010
        assert result["repos"][0]["revisions"][0]["refs"] == ["main"]
        assert result["disk_free"] > 0
        assert result["disk_total"] >= result["disk_free"]

    def test_a_missing_cache_dir_is_empty_not_an_error(self, tmp_path):
        result = scan_models(tmp_path / "never_downloaded_anything")
        assert result["repos"] == []
        assert result["size_on_disk"] == 0


class TestDelete:
    def test_delete_removes_the_repo_and_reports_freed_bytes(self, tmp_path):
        repo_path = make_repo(tmp_path, size=500)
        freed = delete_model("acme/tiny", cache_dir=tmp_path)
        assert freed >= 500
        assert not repo_path.exists()
        assert scan_models(tmp_path)["repos"] == []

    def test_delete_of_an_unknown_repo_is_refused_and_deletes_nothing(self, tmp_path):
        make_repo(tmp_path)
        with pytest.raises(ValueError, match="not in the hub cache"):
            delete_model("acme/other", cache_dir=tmp_path)
        assert len(scan_models(tmp_path)["repos"]) == 1


def make_pipeline_repo(
    cache_dir, name="pipe", commit="aaaa1111", components=None, variant=None
):
    """A repo shaped like a diffusers pipeline: model_index.json at the
    snapshot root plus one folder per component. `components` maps a
    component name to its file list (weight-suffixed names get the
    `.{variant}.` tag when `variant` is given); a component omitted from
    `components` gets no folder at all, as an interrupted pull would leave it.
    """
    repo = cache_dir / f"models--acme--{name}"
    snapshot = repo / "snapshots" / commit
    snapshot.mkdir(parents=True, exist_ok=True)
    (repo / "blobs").mkdir(exist_ok=True)
    (repo / "refs").mkdir(exist_ok=True)
    (repo / "refs" / "main").write_text(commit)
    index = {"_class_name": "SomePipeline"}
    for component in components or {}:
        weightless = component in ("scheduler", "tokenizer")
        index[component] = [
            "diffusers",
            "SomeScheduler" if weightless else "SomeComponent",
        ]
    (snapshot / "model_index.json").write_text(json.dumps(index))
    for component, files in (components or {}).items():
        folder = snapshot / component
        folder.mkdir()
        for file_name in files:
            tagged = file_name
            if variant and file_name.endswith((".safetensors", ".bin")):
                base, _, ext = file_name.rpartition(".")
                tagged = f"{base}.{variant}.{ext}"
            (folder / tagged).write_bytes(b"x")
    return repo


class TestRepoDownloadIncomplete:
    def test_a_repo_with_no_cache_trace_at_all_is_incomplete(self, tmp_path):
        assert repo_download_incomplete("acme/never-pulled", cache_dir=tmp_path) is True

    def test_an_incomplete_blob_marks_the_repo_incomplete(self, tmp_path):
        repo = make_repo(tmp_path)
        (repo / "blobs").mkdir(exist_ok=True)
        (repo / "blobs" / "deadbeef.incomplete").write_bytes(b"x")
        assert repo_download_incomplete("acme/tiny", cache_dir=tmp_path) is True

    def test_a_plain_checkpoint_with_no_model_index_is_complete_once_present(
        self, tmp_path
    ):
        # make_repo has no model_index.json - a bare checkpoint/LoRA repo
        make_repo(tmp_path)
        assert repo_download_incomplete("acme/tiny", cache_dir=tmp_path) is False

    def _model_repo(self, tmp_path, files, architectures=("Sam3VideoModel",)):
        """A transformers model repo: config.json at the root naming its
        architectures, plus `files`."""
        repo = make_repo(tmp_path)
        snapshot = repo / "snapshots" / "aaaa1111"
        (snapshot / "model.bin").unlink()
        config = {"architectures": list(architectures)} if architectures else {}
        (snapshot / "config.json").write_text(json.dumps(config))
        for name in files:
            (snapshot / name).write_bytes(b"x")
        return snapshot

    def test_a_model_repo_with_only_its_config_is_incomplete(self, tmp_path):
        # #1404: facebook/sam3 on mini-ai held config.json alone, and the
        # plan read it as cached
        self._model_repo(tmp_path, [])
        assert repo_download_incomplete("acme/tiny", cache_dir=tmp_path) is True

    def test_a_model_repo_with_its_weights_is_complete(self, tmp_path):
        self._model_repo(tmp_path, ["model.safetensors"])
        assert repo_download_incomplete("acme/tiny", cache_dir=tmp_path) is False

    def test_a_model_repo_missing_a_shard_its_index_names_is_incomplete(self, tmp_path):
        snapshot = self._model_repo(tmp_path, ["model-00001-of-00002.safetensors"])
        (snapshot / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "weight_map": {
                        "a": "model-00001-of-00002.safetensors",
                        "b": "model-00002-of-00002.safetensors",
                    }
                }
            )
        )
        assert repo_download_incomplete("acme/tiny", cache_dir=tmp_path) is True

    def test_a_config_naming_no_architectures_is_not_a_model_repo(self, tmp_path):
        # A processor- or config-only repo has nothing more to fetch
        self._model_repo(tmp_path, ["preprocessor_config.json"], architectures=())
        assert repo_download_incomplete("acme/tiny", cache_dir=tmp_path) is False

    def test_a_weightless_architecture_with_only_configs_is_complete(self, tmp_path):
        self._model_repo(tmp_path, [], architectures=("SomeTokenizer",))
        assert repo_download_incomplete("acme/tiny", cache_dir=tmp_path) is False

    def test_a_repo_whose_ref_points_at_no_snapshot_is_incomplete(self, tmp_path):
        repo = make_repo(tmp_path)
        (repo / "refs" / "main").write_text("some-other-commit-never-fetched")
        assert repo_download_incomplete("acme/tiny", cache_dir=tmp_path) is True

    def test_a_pipeline_with_every_component_present_is_complete(self, tmp_path):
        make_pipeline_repo(
            tmp_path,
            components={
                "unet": ["diffusion_pytorch_model.safetensors"],
                "scheduler": ["scheduler_config.json"],
            },
        )
        assert repo_download_incomplete("acme/pipe", cache_dir=tmp_path) is False

    def test_a_pipeline_missing_a_component_folder_entirely_is_incomplete(
        self, tmp_path
    ):
        # model_index.json lists "vae" but the folder was never fetched
        repo = make_pipeline_repo(
            tmp_path,
            components={"unet": ["diffusion_pytorch_model.safetensors"]},
        )
        snapshot = repo / "snapshots" / "aaaa1111"
        index = json.loads((snapshot / "model_index.json").read_text())
        index["vae"] = ["diffusers", "AutoencoderKL"]
        (snapshot / "model_index.json").write_text(json.dumps(index))
        assert repo_download_incomplete("acme/pipe", cache_dir=tmp_path) is True

    @pytest.mark.parametrize(
        "value", [[2, 5, 8, 11], ["a", "b", "c"], [None, None], []]
    )
    def test_an_index_entry_that_names_no_component_needs_no_folder(
        self, tmp_path, value
    ):
        # Krea 2's index carries `text_encoder_select_layers`, a list of ints,
        # which was read as a component never fetched (#1741)
        repo = make_pipeline_repo(
            tmp_path,
            components={"unet": ["diffusion_pytorch_model.safetensors"]},
        )
        snapshot = repo / "snapshots" / "aaaa1111"
        index = json.loads((snapshot / "model_index.json").read_text())
        index["text_encoder_select_layers"] = value
        (snapshot / "model_index.json").write_text(json.dumps(index))

        assert repo_download_incomplete("acme/pipe", cache_dir=tmp_path) is False
        definition = {
            "steps": [
                {"pipeline": {"from_pretrained_arguments": {"model_name": "acme/pipe"}}}
            ]
        }
        assert downloads_required(definition, None, None, str(tmp_path), False) == []

    def test_a_component_key_that_leaves_the_snapshot_is_not_followed(self, tmp_path):
        # model_index.json comes from whoever published the repo: a key that
        # is absolute or climbs out would make the answer depend on whether
        # some directory elsewhere on the box exists
        repo = make_pipeline_repo(
            tmp_path,
            components={"unet": ["diffusion_pytorch_model.safetensors"]},
        )
        snapshot = repo / "snapshots" / "aaaa1111"
        index = json.loads((snapshot / "model_index.json").read_text())
        index[str(tmp_path / "elsewhere")] = ["diffusers", "AutoencoderKL"]
        index["../../../../elsewhere"] = ["diffusers", "AutoencoderKL"]
        (snapshot / "model_index.json").write_text(json.dumps(index))

        assert repo_download_incomplete("acme/pipe", cache_dir=tmp_path) is False

    def test_a_component_with_only_config_files_is_complete_regardless_of_variant(
        self, tmp_path
    ):
        make_pipeline_repo(
            tmp_path,
            components={"scheduler": ["scheduler_config.json"]},
            variant="fp16",
        )
        assert (
            repo_download_incomplete("acme/pipe", cache_dir=tmp_path, variant="fp16")
            is False
        )

    def test_a_component_missing_the_requested_variant_is_incomplete(self, tmp_path):
        # weights were fetched in the default dtype, not the fp16 variant the
        # workflow's from_pretrained_arguments asks for
        make_pipeline_repo(
            tmp_path,
            components={"unet": ["diffusion_pytorch_model.safetensors"]},
        )
        assert (
            repo_download_incomplete("acme/pipe", cache_dir=tmp_path, variant="fp16")
            is True
        )

    def test_a_component_with_the_requested_variant_present_is_complete(self, tmp_path):
        make_pipeline_repo(
            tmp_path,
            components={"unet": ["diffusion_pytorch_model.safetensors"]},
            variant="fp16",
        )
        assert (
            repo_download_incomplete("acme/pipe", cache_dir=tmp_path, variant="fp16")
            is False
        )


class TestConfigOnlyComponents:
    """#894: FLUX.1-dev with every component folder holding only its small
    config files read as fully cached, and the run then pulled ~33 GB."""

    def _repo(self, tmp_path, classes, files):
        repo = make_pipeline_repo(tmp_path, components=files)
        snapshot = next((repo / "snapshots").iterdir())
        index = json.loads((snapshot / "model_index.json").read_text())
        for name, cls in classes.items():
            index[name] = ["diffusers", cls]
        (snapshot / "model_index.json").write_text(json.dumps(index))
        return snapshot

    def test_a_weight_bearing_component_with_only_a_config_is_incomplete(
        self, tmp_path
    ):
        self._repo(
            tmp_path,
            {
                "transformer": "FluxTransformer2DModel",
                "scheduler": "FlowMatchEulerDiscreteScheduler",
            },
            {"transformer": ["config.json"], "scheduler": ["scheduler_config.json"]},
        )
        assert repo_download_incomplete("acme/pipe", cache_dir=tmp_path) is True

    def test_weightless_components_alone_are_complete(self, tmp_path):
        self._repo(
            tmp_path,
            {
                "scheduler": "FlowMatchEulerDiscreteScheduler",
                "tokenizer": "CLIPTokenizer",
            },
            {"scheduler": ["scheduler_config.json"], "tokenizer": ["vocab.json"]},
        )
        assert repo_download_incomplete("acme/pipe", cache_dir=tmp_path) is False

    def test_a_shard_named_by_the_index_but_absent_is_incomplete(self, tmp_path):
        snapshot = self._repo(
            tmp_path,
            {"transformer": "FluxTransformer2DModel"},
            {"transformer": ["m-00001-of-00002.safetensors"]},
        )
        (snapshot / "transformer" / "m.safetensors.index.json").write_text(
            json.dumps(
                {
                    "weight_map": {
                        "a": "m-00001-of-00002.safetensors",
                        "b": "m-00002-of-00002.safetensors",
                    }
                }
            )
        )
        assert repo_download_incomplete("acme/pipe", cache_dir=tmp_path) is True

    def test_a_dangling_weight_symlink_is_incomplete(self, tmp_path):
        snapshot = self._repo(
            tmp_path, {"transformer": "FluxTransformer2DModel"}, {"transformer": []}
        )
        os.symlink(tmp_path / "gone", snapshot / "transformer" / "model.safetensors")
        assert repo_download_incomplete("acme/pipe", cache_dir=tmp_path) is True


class FakeSibling:
    def __init__(self, size):
        self.size = size


class FakeInfo:
    def __init__(self, sizes):
        self.siblings = [FakeSibling(size) for size in sizes]


def bare_tracker(cancel):
    """A real tracker class on a throwaway manager and entry."""
    from dw.hub_downloads import DownloadManager, _tracker_class

    manager = DownloadManager(download_fn=object(), info_fn=object())
    return _tracker_class(manager, {"downloaded": 0, "total": None}, cancel)


def fake_download(chunks, gate=None):
    """A download_fn that feeds `chunks` byte counts through the tracker,
    pausing at `gate` (if given) so a test can cancel mid-flight."""

    def download(repo_id, tqdm_class=None):
        tracker = tqdm_class(total=sum(chunks), desc=repo_id)
        for i, chunk in enumerate(chunks):
            if gate is not None and i == len(chunks) // 2:
                gate.wait(timeout=5)
            tracker.update(chunk)
        tracker.close()

    return download


class TestDownloadManager:
    def wait_status(self, manager, download_id, statuses, timeout=5.0):
        import time

        deadline = time.time() + timeout
        while time.time() < deadline:
            status = manager.status(download_id)
            if status["status"] in statuses:
                return status
            time.sleep(0.01)
        raise AssertionError(f"never reached {statuses}: {status}")

    def test_download_completes_and_reports_progress(self):
        from dw.hub_downloads import DownloadManager

        manager = DownloadManager(
            download_fn=fake_download([100, 200, 300]),
            info_fn=lambda repo_id: FakeInfo([100, 200, 300]),
        )
        started = manager.start("acme/tiny")
        status = self.wait_status(manager, started["id"], ["completed"])
        assert status["downloaded"] == 600
        assert status["total"] == 600
        assert status["error"] is None

    def test_cancel_stops_the_download_mid_flight(self):
        import threading

        from dw.hub_downloads import DownloadManager

        gate = threading.Event()
        manager = DownloadManager(
            download_fn=fake_download([10] * 10, gate=gate),
            info_fn=lambda repo_id: FakeInfo([10] * 10),
        )
        started = manager.start("acme/tiny")
        manager.cancel(started["id"])
        gate.set()
        status = self.wait_status(manager, started["id"], ["cancelled"])
        assert status["downloaded"] < 100

    def test_cancel_shows_pending_then_aborts_xet_and_ends_cancelled(self):
        """#899: the record says the cancel is pending, the xet session is
        aborted, and the library's own error from the abort is a cancel."""
        import threading
        from unittest import mock

        from dw.hub_downloads import DownloadManager

        release = threading.Event()

        def stuck_download(repo_id, tqdm_class=None):
            release.wait(5)
            raise RuntimeError("xet session aborted")

        manager = DownloadManager(
            download_fn=stuck_download,
            info_fn=lambda repo_id: FakeInfo([10]),
        )
        started = manager.start("acme/tiny")
        assert started["cancel_requested"] is False
        from dw import hub_downloads

        with mock.patch.object(hub_downloads, "_abort_xet_session") as abort:
            pending = manager.cancel(started["id"])
        abort.assert_called_once()
        assert pending["status"] == "downloading"
        assert pending["cancel_requested"] is True
        release.set()
        status = self.wait_status(manager, started["id"], ["cancelled"])
        assert status["cancel_requested"] is False
        assert status["error"] is None

    def test_xet_aggregate_bars_count_file_bytes_once(self):
        """huggingface_hub's xet path builds two aggregate bars from the
        tracker class - reconstruction (file bytes) and transfer (network
        bytes) - and drives tqdm APIs the tracker must answer. Only the
        reconstruction bar may feed the shared counters, or progress
        double-counts past the total."""
        from dw.hub_downloads import DownloadManager
        from huggingface_hub.utils._xet_progress_reporting import (
            XET_BYTES_BAR_FORMAT,
            XET_TRANSFER_BAR_FORMAT,
        )

        def xet_download(repo_id, tqdm_class=None):
            reconstruction = tqdm_class(
                desc="Reconstructing (incomplete total...)",
                total=0,
                initial=0,
                unit="B",
                unit_scale=True,
                bar_format=XET_BYTES_BAR_FORMAT,
            )
            transfer = tqdm_class(
                desc="Downloading bytes",
                total=0,
                initial=0,
                unit="B",
                unit_scale=True,
                bar_format=XET_TRANSFER_BAR_FORMAT,
            )
            for bar in (reconstruction, transfer):
                bar.total = 600
                bar.update(600)
                # the calls that crashed on the fake tqdm before
                bar.set_postfix_str("500MB/s", refresh=False)
                assert "rate" in bar.format_dict
                bar.refresh()
                bar.close()
            # huggingface_hub 1.33 labels the finished transfer bar; without
            # the method a complete download was reported failed (#663)
            transfer.set_description_str("Download complete")

        manager = DownloadManager(
            download_fn=xet_download, info_fn=lambda repo_id: FakeInfo([600])
        )
        started = manager.start("acme/xet")
        status = self.wait_status(manager, started["id"], ["completed"])
        assert status["downloaded"] == 600
        assert status["total"] == 600

    def test_failure_is_reported_not_raised(self):
        from dw.hub_downloads import DownloadManager

        def broken(repo_id, tqdm_class=None):
            raise OSError("no such repo")

        manager = DownloadManager(
            download_fn=broken, info_fn=lambda repo_id: FakeInfo([])
        )
        started = manager.start("acme/missing")
        status = self.wait_status(manager, started["id"], ["failed"])
        assert "no such repo" in status["error"]

    def test_invalid_and_duplicate_repos_are_refused(self):
        import threading

        from dw.hub_downloads import DownloadManager

        gate = threading.Event()
        manager = DownloadManager(
            download_fn=fake_download([10] * 10, gate=gate),
            info_fn=lambda repo_id: FakeInfo([10] * 10),
        )
        with pytest.raises(ValueError):
            manager.start("../../etc/passwd")

        started = manager.start("acme/tiny")
        with pytest.raises(ValueError, match="already downloading") as refused:
            manager.start("acme/tiny")
        # #2312: the refusal alone is enough to follow or cancel the download
        assert f"(download {started['id']})" in str(refused.value)
        assert "cancel_download" in str(refused.value)
        manager.cancel(started["id"])
        gate.set()
        self.wait_status(manager, started["id"], ["cancelled"])


class TestDownloadRepoCancel:
    def test_cancel_skips_files_not_yet_started(self):
        """#899: after a cancel no queued file starts (snapshot_download's
        pool ran them all). Runs the real _download_repo loop."""
        import threading
        from types import SimpleNamespace
        from unittest import mock

        from dw.hub_downloads import DownloadCancelled, _download_repo

        cancel = threading.Event()
        fetched = []

        def fake_hub_download(repo_id, filename, revision, tqdm_class, **kwargs):
            fetched.append(filename)
            cancel.set()

        info = SimpleNamespace(
            sha="abc",
            siblings=[SimpleNamespace(rfilename=f"f{i}") for i in range(20)],
        )
        tracker = bare_tracker(cancel)
        with (
            mock.patch("huggingface_hub.HfApi") as api,
            mock.patch("huggingface_hub.hf_hub_download", fake_hub_download),
        ):
            api.return_value.repo_info.return_value = info
            try:
                _download_repo("acme/tiny", tracker, max_workers=1)
            except DownloadCancelled:
                pass
            else:
                raise AssertionError("expected DownloadCancelled")
        assert len(fetched) == 1


class TestCancelBeforeXetStarts:
    """#2145: a file still in its metadata request at cancel time reaches xet
    after the abort, on a fresh session, and ran to the end."""

    def test_the_hubs_xet_get_opens_no_group_after_a_cancel(self, tmp_path):
        import threading
        from types import SimpleNamespace
        from unittest import mock

        from huggingface_hub.file_download import xet_get

        from dw.hub_downloads import DownloadCancelled

        cancel = threading.Event()
        session = mock.MagicMock()
        tracker = bare_tracker(cancel)
        cancel.set()
        with (
            mock.patch(
                "huggingface_hub.utils._xet.get_xet_session", return_value=session
            ),
            mock.patch(
                "huggingface_hub.utils._xet.refresh_xet_connection_info",
                return_value=SimpleNamespace(
                    endpoint="e", access_token="t", expiration_unix_epoch=0
                ),
            ),
            pytest.raises(DownloadCancelled),
        ):
            xet_get(
                incomplete_path=tmp_path / "f.incomplete",
                xet_file_data=SimpleNamespace(file_hash="0" * 64, refresh_route="r"),
                headers={},
                expected_size=10,
                displayed_filename="f",
                tqdm_class=tracker,
            )
        session.new_file_download_group.assert_not_called()

    def test_an_aborted_sessions_keyboard_interrupt_ends_cancelled(self, tmp_path):
        """hf_xet raises KeyboardInterrupt on a group opened after the abort."""
        import threading
        from unittest import mock

        from hf_xet import XetSession

        from dw.hub_downloads import DownloadCancelled, _fetch_files

        cancel = threading.Event()

        def fake_hub_download(repo_id, **kwargs):
            session = XetSession()
            cancel.set()
            session.sigint_abort()
            with session.new_file_download_group():
                pass

        with (
            mock.patch("huggingface_hub.hf_hub_download", fake_hub_download),
            pytest.raises(DownloadCancelled),
        ):
            _fetch_files(
                "acme/tiny",
                ["a.bin"],
                "abc",
                None,
                bare_tracker(cancel),
                cache_dir=tmp_path,
            )


class TestDownloadRepoMainRef:
    """#899 regression: per-file hf_hub_download pinned to a commit hash never
    writes refs/main, so a pulled repo read as incomplete and offline loads
    could not resolve 'main'. _download_repo writes it once every file is in."""

    SHA = "0123456789abcdef0123456789abcdef01234567"

    def run(self, tmp_path, fake_hub_download, cancel=None):
        import threading
        from types import SimpleNamespace
        from unittest import mock

        from dw.hub_downloads import _download_repo

        cancel = cancel or threading.Event()
        info = SimpleNamespace(
            sha=self.SHA,
            siblings=[SimpleNamespace(rfilename=name) for name in ("a.bin", "b.bin")],
        )
        tracker = bare_tracker(cancel)
        with (
            mock.patch("huggingface_hub.HfApi") as api,
            mock.patch("huggingface_hub.hf_hub_download", fake_hub_download),
        ):
            api.return_value.repo_info.return_value = info
            _download_repo("acme/tiny", tracker, max_workers=1, cache_dir=tmp_path)

    def fake_writer(self, tmp_path, on_fetch=None):
        def fake_hub_download(repo_id, filename, revision, tqdm_class, cache_dir):
            assert revision == self.SHA
            snapshot = (
                tmp_path / "models--acme--tiny" / "snapshots" / revision / filename
            )
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            snapshot.write_bytes(b"x")
            if on_fetch:
                on_fetch(filename)

        return fake_hub_download

    def test_a_completed_download_writes_refs_main_at_the_sha(self, tmp_path):
        self.run(tmp_path, self.fake_writer(tmp_path))
        ref = tmp_path / "models--acme--tiny" / "refs" / "main"
        assert ref.read_text() == self.SHA
        assert repo_download_incomplete("acme/tiny", cache_dir=tmp_path) is False
        # The temp file the ref was written through is gone
        assert os.listdir(ref.parent) == ["main"]

    def test_a_cancelled_download_writes_no_ref(self, tmp_path):
        import threading

        from dw.hub_downloads import DownloadCancelled

        cancel = threading.Event()
        with pytest.raises(DownloadCancelled):
            self.run(
                tmp_path,
                self.fake_writer(tmp_path, on_fetch=lambda _: cancel.set()),
                cancel=cancel,
            )
        assert not (tmp_path / "models--acme--tiny" / "refs" / "main").exists()

    def test_a_cancel_after_the_last_file_writes_no_ref(self, tmp_path):
        import threading

        cancel = threading.Event()
        names = []

        def on_fetch(name):
            names.append(name)
            if len(names) == 2:
                cancel.set()

        from dw.hub_downloads import DownloadCancelled

        with pytest.raises(DownloadCancelled):
            self.run(tmp_path, self.fake_writer(tmp_path, on_fetch), cancel=cancel)
        assert not (tmp_path / "models--acme--tiny" / "refs" / "main").exists()


class TestSkippedComponentsInDownloadsRequired:
    """#1588: a component the workflow loads as null is never fetched, so its
    missing folder is not an interrupted pull."""

    SD15 = {
        "unet": ["diffusion_pytorch_model.safetensors"],
        "vae": ["diffusion_pytorch_model.safetensors"],
        "text_encoder": ["model.safetensors"],
        "tokenizer": ["vocab.json"],
        "scheduler": ["scheduler_config.json"],
    }

    def _required(self, tmp_path, components, skipped):
        # SD 1.5's index names safety_checker whether or not it was fetched
        repo = make_pipeline_repo(tmp_path, components=components)
        snapshot = repo / "snapshots" / "aaaa1111"
        index = json.loads((snapshot / "model_index.json").read_text())
        index["unet"] = ["diffusers", "UNet2DConditionModel"]
        index["safety_checker"] = ["stable_diffusion", "StableDiffusionSafetyChecker"]
        (snapshot / "model_index.json").write_text(json.dumps(index))
        source = {"model_name": "acme/pipe"}
        if skipped:
            source["safety_checker"] = None
        definition = {"steps": [{"pipeline": {"from_pretrained_arguments": source}}]}
        return downloads_required(definition, None, None, str(tmp_path), False)

    def test_a_missing_skipped_component_is_not_a_download(self, tmp_path):
        assert self._required(tmp_path, self.SD15, skipped=True) == []

    def test_the_same_repo_is_a_download_when_the_load_needs_it(self, tmp_path):
        required = self._required(tmp_path, self.SD15, skipped=False)
        assert [e["repo"] for e in required] == ["acme/pipe"]

    def test_a_missing_needed_component_is_still_a_download(self, tmp_path):
        components = {k: v for k, v in self.SD15.items() if k != "unet"}
        required = self._required(tmp_path, components, skipped=True)
        assert [e["repo"] for e in required] == ["acme/pipe"]


def moved_main(tmp_path, left_out="transformer"):
    """A pipeline repo whose `main` moved to a snapshot without one component."""
    components = {
        "transformer": ["config.json", "diffusion_pytorch_model.safetensors"],
        "vae": ["config.json", "diffusion_pytorch_model.safetensors"],
    }
    make_pipeline_repo(tmp_path, components=components, commit="aaaa1111")
    repo = make_pipeline_repo(tmp_path, components=components, commit="bbbb2222")
    shutil.rmtree(repo / "snapshots" / "bbbb2222" / left_out)
    return repo


class TestComponentHeldByAnOlderSnapshot:
    """#1759"""

    def test_it_is_not_missing(self, tmp_path):
        moved_main(tmp_path)
        assert not repo_download_incomplete("acme/pipe", str(tmp_path))

    def test_it_is_missing_when_the_hub_has_replaced_it(self, tmp_path):
        moved_main(tmp_path)
        asked = []

        def unchanged(names):
            asked.extend(names)
            return False

        assert repo_download_incomplete("acme/pipe", str(tmp_path), unchanged=unchanged)
        assert sorted(asked) == [
            "transformer/config.json",
            "transformer/diffusion_pytorch_model.safetensors",
        ]

    def test_a_folder_part_way_down_in_main_is_still_incomplete(self, tmp_path):
        moved_main(tmp_path)
        folder = (
            tmp_path / "models--acme--pipe" / "snapshots" / "bbbb2222" / "transformer"
        )
        folder.mkdir()
        (folder / "config.json").write_text("{}")
        assert repo_download_incomplete("acme/pipe", str(tmp_path))


SPEC_SHA = "0123456789abcdef0123456789abcdef01234567"


class TestDownloadSpec:
    def test_a_repo_id_is_a_snapshot_spec(self):
        from dw.hub_downloads import download_spec

        spec = download_spec("acme/x")
        assert spec["kind"] == "repo"
        assert spec["selection"] == "snapshot"

    @pytest.mark.parametrize(
        "spec",
        [
            {"repo_id": "acme/x", "filename": "../secret"},
            {"repo_id": "acme/x", "filename": "a/../../b"},
            {"repo_id": "acme/x", "filename": "/etc/passwd"},
            {"repo_id": "acme/x", "components": ["../unet"]},
            {"repo_id": "acme/x", "components": ["/unet"]},
            {"repo_id": "acme/x", "revision": "../main"},
            {"repo_id": "acme/x", "components": ["unet"], "filename": "a.bin"},
            {"repo_id": "acme/x", "components": []},
            {"repo_id": "no//pe"},
            {"repo_id": "../../etc/passwd"},
            42,
        ],
    )
    def test_an_invalid_spec_is_refused(self, spec):
        from dw.hub_downloads import download_spec

        with pytest.raises(ValueError):
            download_spec(spec)

    def test_a_spec_without_a_repo_id_is_refused(self):
        from dw.hub_downloads import download_spec

        with pytest.raises(ValueError):
            download_spec({"filename": "a.bin"})

    def test_components_are_sorted_and_deduplicated(self):
        from dw.hub_downloads import download_spec

        spec = download_spec(
            {"repo_id": "acme/x", "components": ["vae", "unet", "vae"]}
        )
        assert spec["kind"] == "components"
        assert spec["components"] == ["unet", "vae"]


def _blocking_manager(sizes=(10, 20), gate=None):
    """A manager whose select_fn/fetch_fn block on `gate` so a download
    stays `downloading`; returns (manager, gate, fetched)."""
    import threading

    from dw.hub_downloads import DownloadManager

    gate = gate or threading.Event()
    fetched = []

    def select_fn(spec):
        return [f"f{i}" for i in range(len(sizes))], list(sizes), SPEC_SHA, "main"

    def fetch_fn(repo_id, names, commit, ref, tracker):
        gate.wait(timeout=5)
        fetched.append((repo_id, names, commit, ref))

    manager = DownloadManager(
        download_fn=fake_download([1]),
        info_fn=lambda repo_id: FakeInfo([1]),
        select_fn=select_fn,
        fetch_fn=fetch_fn,
    )
    return manager, gate, fetched


class TestDownloadManagerSpecs:
    def wait_done(self, manager, download_id):
        return TestDownloadManager().wait_status(
            manager, download_id, ["completed", "failed", "cancelled"]
        )

    def test_the_same_file_in_flight_is_refused_with_the_first_download(self):
        from dw.hub_downloads import DownloadInFlight

        manager, gate, _ = _blocking_manager()
        try:
            first = manager.start({"repo_id": "acme/x", "filename": "a.safetensors"})
            with pytest.raises(DownloadInFlight) as raised:
                manager.start({"repo_id": "acme/x", "filename": "a.safetensors"})
            assert raised.value.download["id"] == first["id"]
            assert isinstance(raised.value, ValueError)
        finally:
            gate.set()
        self.wait_done(manager, first["id"])

    def test_a_different_file_or_components_do_not_collide(self):
        manager, gate, _ = _blocking_manager()
        try:
            ids = {
                manager.start({"repo_id": "acme/x", "filename": "a.safetensors"})["id"],
                manager.start({"repo_id": "acme/x", "filename": "b.safetensors"})["id"],
                manager.start({"repo_id": "acme/x", "components": ["unet"]})["id"],
                manager.start({"repo_id": "acme/x", "components": ["vae"]})["id"],
                manager.start({"repo_id": "acme/x", "revision": "dev"})["id"],
            }
            assert len(ids) == 5
        finally:
            gate.set()
        for download_id in ids:
            self.wait_done(manager, download_id)

    def test_another_variant_or_skip_of_one_repo_is_its_own_download(self):
        # #1899: a prefetch needing fp16 was answered with the plain pull in
        # flight, and its files were never fetched
        from dw.hub_downloads import DownloadInFlight

        manager, gate, fetched = _blocking_manager()
        plain = {"repo_id": "acme/x", "selection": "diffusers"}
        try:
            ids = [
                manager.start(plain)["id"],
                manager.start({**plain, "variant": "fp16"})["id"],
                manager.start({**plain, "skip": ["safety_checker"]})["id"],
            ]
            assert len(set(ids)) == 3
            with pytest.raises(DownloadInFlight) as raised:
                manager.start({**plain, "variant": "fp16"})
            assert raised.value.download["id"] == ids[1]
            # A snapshot is every file: the selection in flight is not it
            ids.append(manager.start("acme/x")["id"])
            assert len(set(ids)) == 4
        finally:
            gate.set()
        for download_id in ids:
            self.wait_done(manager, download_id)

    @pytest.mark.parametrize("selected", [{}, {"variant": "fp16"}, {"skip": ["vae"]}])
    def test_a_legacy_snapshot_and_a_diffusers_selection_collide(self, selected):
        # The snapshot is every file, so it covers any selection of the repo
        import threading

        from dw.hub_downloads import DownloadInFlight, DownloadManager

        gate = threading.Event()
        manager = DownloadManager(
            download_fn=fake_download([10] * 10, gate=gate),
            info_fn=lambda repo_id: FakeInfo([10] * 10),
            select_fn=lambda spec: (["a"], [1], SPEC_SHA, "main"),
            fetch_fn=lambda *args: gate.wait(timeout=5),
        )
        try:
            first = manager.start("acme/x")
            with pytest.raises(DownloadInFlight) as raised:
                manager.start(
                    {"repo_id": "acme/x", "selection": "diffusers", **selected}
                )
            assert raised.value.download["id"] == first["id"]
        finally:
            gate.set()
        self.wait_done(manager, first["id"])

    def test_the_kind_and_its_fields_ride_on_the_entry(self):
        manager, gate, fetched = _blocking_manager(sizes=(10, 20, 30))
        gate.set()
        file_entry = manager.start({"repo_id": "acme/f", "filename": "a.safetensors"})
        comps = manager.start({"repo_id": "acme/c", "components": ["vae", "unet"]})
        legacy = manager.start("acme/legacy")
        assert file_entry["kind"] == "file"
        assert file_entry["filename"] == "a.safetensors"
        assert "components" not in file_entry
        assert comps["kind"] == "components"
        assert comps["components"] == ["unet", "vae"]
        assert "filename" not in comps
        assert legacy["kind"] == "repo"
        for key in ("filename", "components", "revision"):
            assert key not in legacy
        done = self.wait_done(manager, file_entry["id"])
        assert done["status"] == "completed"
        assert done["total"] == 60
        assert self.wait_done(manager, comps["id"])["total"] == 60
        self.wait_done(manager, legacy["id"])
        assert ("acme/f", ["f0", "f1", "f2"], SPEC_SHA, "main") in fetched

    def test_a_revision_rides_on_the_entry(self):
        manager, gate, _ = _blocking_manager()
        gate.set()
        entry = manager.start({"repo_id": "acme/x", "revision": "dev"})
        assert entry["revision"] == "dev"
        self.wait_done(manager, entry["id"])

    def test_a_listing_failure_fails_the_download(self):
        from dw.hub_downloads import DownloadManager

        def select_fn(spec):
            raise ValueError("selects no file")

        manager = DownloadManager(
            download_fn=fake_download([1]),
            info_fn=lambda repo_id: FakeInfo([1]),
            select_fn=select_fn,
            fetch_fn=lambda *args: None,
        )
        entry = manager.start({"repo_id": "acme/x", "filename": "nope"})
        status = self.wait_done(manager, entry["id"])
        assert status["status"] == "failed"
        assert "selects no file" in status["error"]


class _Sibling:
    def __init__(self, rfilename, size):
        self.rfilename = rfilename
        self.size = size


class _Info:
    def __init__(self, siblings, sha=SPEC_SHA):
        self.sha = sha
        self.siblings = siblings


def _patch_hub(monkeypatch, siblings):
    """HfApi whose repo_info answers `siblings`; returns the calls."""
    import huggingface_hub

    calls = []

    class FakeApi:
        def repo_info(self, repo, revision=None, files_metadata=False):
            calls.append((repo, revision, files_metadata))
            return _Info(siblings)

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    return calls


class TestSelectFiles:
    SIBLINGS = [
        _Sibling("unet/a.safetensors", 10),
        _Sibling("unet/config.json", 1),
        _Sibling("unet_extra/x", 5),
        _Sibling("vae/b.safetensors", 20),
        _Sibling("text_encoder/c.safetensors", 40),
        _Sibling("README.md", 2),
    ]

    def test_a_pinned_commit_has_no_ref(self, monkeypatch):
        from dw.hub_downloads import download_spec
        from dw.plan_downloads import _select_files

        calls = _patch_hub(monkeypatch, self.SIBLINGS)
        spec = download_spec(
            {"repo_id": "acme/x", "filename": "README.md", "revision": SPEC_SHA}
        )
        names, sizes, commit, ref = _select_files(spec)
        assert (names, sizes, commit, ref) == (["README.md"], [2], SPEC_SHA, None)
        assert calls == [("acme/x", SPEC_SHA, True)]

    @pytest.mark.parametrize("branch", ["main", "dev"])
    def test_a_branch_is_the_ref(self, monkeypatch, branch):
        from dw.hub_downloads import download_spec
        from dw.plan_downloads import _select_files

        _patch_hub(monkeypatch, self.SIBLINGS)
        spec = download_spec(
            {"repo_id": "acme/x", "filename": "README.md", "revision": branch}
        )
        _, _, commit, ref = _select_files(spec)
        assert ref == branch
        assert commit == SPEC_SHA

    def test_no_revision_is_main(self, monkeypatch):
        from dw.hub_downloads import download_spec
        from dw.plan_downloads import _select_files

        calls = _patch_hub(monkeypatch, self.SIBLINGS)
        _, _, _, ref = _select_files(
            download_spec({"repo_id": "acme/x", "filename": "README.md"})
        )
        assert ref == "main"
        assert calls[0][1] == "main"

    def test_components_select_only_those_folders(self, monkeypatch):
        from dw.hub_downloads import download_spec
        from dw.plan_downloads import _select_files

        _patch_hub(monkeypatch, self.SIBLINGS)
        spec = download_spec({"repo_id": "acme/x", "components": ["unet", "vae"]})
        names, sizes, _, _ = _select_files(spec)
        assert names == ["unet/a.safetensors", "unet/config.json", "vae/b.safetensors"]
        assert sizes == [10, 1, 20]

    def test_components_bring_the_root_index_and_small_text_files(self, monkeypatch):
        # #1899: without modular_model_index.json the first run asks the Hub
        from dw.hub_downloads import download_spec
        from dw.plan_downloads import _select_files

        root = [
            _Sibling("modular_model_index.json", 3),
            _Sibling("model_index.json", 4),
            _Sibling("notes.txt", 5),
            _Sibling("root_checkpoint.safetensors", 900),
            _Sibling("other/config.json", 7),
        ]
        _patch_hub(monkeypatch, [*self.SIBLINGS, *root])
        spec = download_spec({"repo_id": "acme/x", "components": ["vae"]})
        names, sizes, _, _ = _select_files(spec)
        assert names == [
            "model_index.json",
            "modular_model_index.json",
            "notes.txt",
            "vae/b.safetensors",
        ]
        assert sizes == [4, 3, 5, 20]

    def test_root_files_alone_are_no_component(self, monkeypatch):
        from dw.hub_downloads import download_spec
        from dw.plan_downloads import _select_files

        _patch_hub(monkeypatch, [_Sibling("modular_model_index.json", 3)])
        with pytest.raises(ValueError, match="selects no file"):
            _select_files(download_spec({"repo_id": "acme/x", "components": ["nope"]}))

    def test_a_missing_file_is_refused(self, monkeypatch):
        from dw.hub_downloads import download_spec
        from dw.plan_downloads import _select_files

        _patch_hub(monkeypatch, self.SIBLINGS)
        with pytest.raises(ValueError, match="selects no file"):
            _select_files(download_spec({"repo_id": "acme/x", "filename": "nope.bin"}))

    def test_components_matching_nothing_are_refused(self, monkeypatch):
        from dw.hub_downloads import download_spec
        from dw.plan_downloads import _select_files

        _patch_hub(monkeypatch, self.SIBLINGS)
        with pytest.raises(ValueError, match="selects no file"):
            _select_files(download_spec({"repo_id": "acme/x", "components": ["nope"]}))

    def test_a_repo_without_a_model_index_is_every_sized_file(self, monkeypatch):
        from dw.hub_downloads import download_spec
        from dw.plan_downloads import _select_files

        siblings = [*self.SIBLINGS, _Sibling("empty", None)]
        _patch_hub(monkeypatch, siblings)
        spec = download_spec({"repo_id": "acme/x", "selection": "diffusers"})
        names, sizes, _, _ = _select_files(spec)
        assert names == sorted(s.rfilename for s in self.SIBLINGS)
        assert sum(sizes) == 78


def put_file(cache_dir, filename, commit, data):
    path = cache_dir / "models--acme--tiny" / "snapshots" / commit / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


class TestDownloadedIsWhatTheCacheHolds:
    """#1837: a file the cache already holds ticks no progress, and a
    download is completed only with every selected file cached."""

    def finished(self, tmp_path, sizes):
        from functools import partial

        from dw.hub_downloads import DownloadManager, _fetch_files

        manager = DownloadManager(
            download_fn=object(),
            info_fn=object(),
            select_fn=lambda spec: (
                list(sizes),
                list(sizes.values()),
                SPEC_SHA,
                "main",
            ),
            fetch_fn=partial(_fetch_files, cache_dir=tmp_path),
        )
        started = manager.start({"repo_id": "acme/tiny", "selection": "diffusers"})
        return TestDownloadManager().wait_status(
            manager, started["id"], ["completed", "failed"]
        )

    def test_files_already_cached_are_counted(self, tmp_path):
        """The real hf_hub_download: a cache hit returns with no tick."""
        sizes = {"vae/a.bin": 30, "text_encoder/b.bin": 70}
        for name, size in sizes.items():
            put_file(tmp_path, name, SPEC_SHA, b"x" * size)
        status = self.finished(tmp_path, sizes)
        assert status["status"] == "completed", status["error"]
        assert status["downloaded"] == status["total"] == 100

    def test_ticked_bytes_are_not_counted_twice(self, tmp_path, monkeypatch):
        import huggingface_hub

        def partly_resumed(repo_id, filename, revision, tqdm_class, **kwargs):
            tqdm_class(total=10).update(4)
            put_file(tmp_path, filename, revision, b"x" * 10)

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", partly_resumed)
        status = self.finished(tmp_path, {"a.bin": 10, "b.bin": 10})
        assert status["downloaded"] == status["total"] == 20

    def test_a_fetch_that_writes_nothing_fails_naming_the_file(
        self, tmp_path, monkeypatch
    ):
        import huggingface_hub

        def skips_one(repo_id, filename, revision, **kwargs):
            if filename != "vae/b.bin":
                put_file(tmp_path, filename, revision, b"x")

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", skips_one)
        status = self.finished(tmp_path, {"a.bin": 1, "vae/b.bin": 1})
        assert status["status"] == "failed"
        assert "vae/b.bin" in status["error"]
        assert "a.bin" not in status["error"]
        assert not (tmp_path / "models--acme--tiny" / "refs" / "main").exists()


class TestFetchFiles:
    COMMIT = SPEC_SHA

    def run(self, tmp_path, monkeypatch, ref, names=("a.bin", "b.bin"), cancel=None):
        import threading

        import huggingface_hub

        from dw.hub_downloads import _fetch_files

        calls = []

        def recorder(repo_id, filename, revision=None, **kwargs):
            calls.append((repo_id, filename, revision, kwargs.get("cache_dir")))
            put_file(tmp_path, filename, revision, b"x")

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", recorder)
        cancel = cancel or threading.Event()
        tracker = bare_tracker(cancel)
        _fetch_files(
            "acme/tiny",
            list(names),
            self.COMMIT,
            ref,
            tracker,
            max_workers=1,
            cache_dir=tmp_path,
        )
        return calls

    def refs(self, tmp_path):
        folder = tmp_path / "models--acme--tiny" / "refs"
        return folder

    def test_each_file_is_fetched_at_the_commit(self, tmp_path, monkeypatch):
        calls = self.run(tmp_path, monkeypatch, "main")
        assert sorted(c[1] for c in calls) == ["a.bin", "b.bin"]
        assert {c[2] for c in calls} == {self.COMMIT}
        assert {c[0] for c in calls} == {"acme/tiny"}

    def test_main_writes_refs_main(self, tmp_path, monkeypatch):
        self.run(tmp_path, monkeypatch, "main")
        assert (self.refs(tmp_path) / "main").read_text() == self.COMMIT

    def test_a_branch_writes_its_ref(self, tmp_path, monkeypatch):
        self.run(tmp_path, monkeypatch, "dev")
        assert (self.refs(tmp_path) / "dev").read_text() == self.COMMIT
        assert os.listdir(self.refs(tmp_path)) == ["dev"]

    def test_a_pinned_commit_writes_no_ref(self, tmp_path, monkeypatch):
        self.run(tmp_path, monkeypatch, None)
        assert not self.refs(tmp_path).exists()

    def test_a_pull_request_ref_is_not_written(self, tmp_path, monkeypatch):
        self.run(tmp_path, monkeypatch, "pr/1")
        assert not (self.refs(tmp_path) / "pr").exists()
        assert not self.refs(tmp_path).exists() or os.listdir(self.refs(tmp_path)) == []


class TestWriteRef:
    @pytest.mark.parametrize("ref", ["..", "a/b", "", ".hidden/x", None, "pr/1"])
    def test_a_ref_that_is_not_one_plain_name_is_left_alone(self, tmp_path, ref):
        from dw.hub_downloads import _write_ref

        _write_ref("acme/tiny", ref, SPEC_SHA, tmp_path)
        assert not (tmp_path / "models--acme--tiny").exists()

    def test_a_commit_that_is_not_a_hash_is_left_alone(self, tmp_path):
        from dw.hub_downloads import _write_ref

        with pytest.raises(ValueError, match="no commit hash"):
            _write_ref("acme/tiny", "dev", "not-a-hash", tmp_path)
        assert not (tmp_path / "models--acme--tiny" / "refs" / "dev").exists()


class TestDiffusersSelectionMatchesLoadBytes:
    """The plan sizes a repo by `_load_bytes` and a prefetch fetches
    `diffusers_selection`: the two must be one set of files."""

    @staticmethod
    def files(rows):
        return [_Sibling(name, size) for name, size in rows.items()]

    CASES = {
        "plain": {
            "model_index.json": 1,
            "unet/config.json": 1,
            "unet/diffusion_pytorch_model.safetensors": 30,
            "vae/config.json": 1,
            "vae/diffusion_pytorch_model.safetensors": 7,
            "scheduler/scheduler_config.json": 2,
        },
        "variants": {
            "model_index.json": 1,
            "unet/config.json": 1,
            "unet/diffusion_pytorch_model.safetensors": 30,
            "unet/diffusion_pytorch_model.fp16.safetensors": 15,
            "unet/diffusion_pytorch_model.bin": 30,
            "vae/config.json": 1,
            "vae/diffusion_pytorch_model.safetensors": 7,
            "root.safetensors": 99,
        },
        "no_index": {"a.safetensors": 5, "b/c.bin": 6},
    }

    @pytest.mark.parametrize(
        "name,variant,skip",
        [
            (name, variant, skip)
            for name in CASES
            for variant, skip in [
                (None, None),
                ("fp16", None),
                (None, {"vae"}),
                ("fp16", {"vae"}),
            ]
            # diffusers refuses a variant no file carries
            if not (variant and name == "plain")
        ],
    )
    def test_the_bytes_are_the_sizes_of_the_selection(self, name, variant, skip):
        from dw.plan_downloads import _load_bytes, diffusers_selection

        siblings = self.files(self.CASES[name])
        sizes = self.CASES[name]
        selected = diffusers_selection(siblings, variant, skip)
        assert selected == sorted(selected)
        assert sum(sizes[n] for n in selected) == _load_bytes(siblings, variant, skip)

    def test_a_skipped_component_is_not_selected(self):
        from dw.plan_downloads import diffusers_selection

        selected = diffusers_selection(self.files(self.CASES["plain"]), None, {"vae"})
        assert not any(n.startswith("vae/") for n in selected)
        assert "unet/diffusion_pytorch_model.safetensors" in selected

    def test_the_variant_picks_its_file(self):
        from dw.plan_downloads import diffusers_selection

        selected = diffusers_selection(self.files(self.CASES["variants"]), "fp16")
        assert "unet/diffusion_pytorch_model.fp16.safetensors" in selected
        assert "unet/diffusion_pytorch_model.safetensors" not in selected
        assert "root.safetensors" not in selected
