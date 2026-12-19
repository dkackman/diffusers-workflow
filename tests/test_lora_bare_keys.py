"""A LoRA file whose keys are bare diffusers module names loads (#2017 Q4 (a), #2032).

Viggle's Remake LoRAs were saved straight off the model with peft: their keys
are `proj_in.lora_A.weight`, with no component prefix and no `.default.`
infix, and the MiniMax-H3 mixin loads nothing from such a file. dw re-keys it
under `transformer.` once the normal load has matched nothing, and diffusers'
routing then puts it on `transformer_ref` in a ref2va pipeline.

The first class runs the real mixin over a tiny peft-ready model, from a
safetensors file written by the test: nothing is downloaded.
"""

import json

import pytest
import torch
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.loaders.lora_pipeline import MiniMaxH3LoraLoaderMixin
from diffusers.loaders.peft import PeftAdapterMixin
from diffusers.models.modeling_utils import ModelMixin
from safetensors.torch import save_file

import dw.pipeline_processors.adapters as adapters
import dw.pipeline_processors.lora_keys as lora_keys
from dw.pipeline_processors.adapters import load_loras
from dw.pipeline_processors.lora_keys import _file_alpha, is_bare_key

RANK = 2
WEIGHT = "pytorch_lora_weights.safetensors"


class TinyDenoiser(ModelMixin, ConfigMixin, PeftAdapterMixin):
    """Two Linear layers named as H3's transformer names its first and last."""

    @register_to_config
    def __init__(self, dim=8):
        super().__init__()
        self.proj_in = torch.nn.Linear(dim, dim)
        self.proj_out = torch.nn.Linear(dim, dim)


class Ref2vaPipeline(MiniMaxH3LoraLoaderMixin):
    """What a ref2va load holds: `transformer_ref` alone."""

    hf_device_map = None

    def __init__(self):
        self.transformer = None
        self.transformer_ref = TinyDenoiser()

    @property
    def components(self):
        return {"transformer": None, "transformer_ref": self.transformer_ref}


def _factors(modules=("proj_in", "proj_out"), prefix="", infix=""):
    tensors = {}
    for module in modules:
        tensors[f"{prefix}{module}.lora_A{infix}.weight"] = torch.randn(RANK, 8)
        tensors[f"{prefix}{module}.lora_B{infix}.weight"] = torch.randn(8, RANK)
    return tensors


def _write(tmp_path, tensors, metadata=None, name=WEIGHT):
    path = tmp_path / name
    save_file(tensors, str(path), metadata=metadata)
    return path


def _viggle_metadata(alpha):
    """The header Viggle's files carry: peft's adapter config as JSON."""
    return {
        "lora_adapter_metadata": json.dumps(
            {"r": RANK, "lora_alpha": alpha, "alpha_pattern": {}, "rank_pattern": {}}
        )
    }


def _carriers(module, adapter):
    from peft.tuners.tuners_utils import BaseTunerLayer

    return [
        m
        for m in module.modules()
        if isinstance(m, BaseTunerLayer) and adapter in m.scaling
    ]


@pytest.fixture
def warnings(monkeypatch):
    seen = []
    monkeypatch.setattr(
        adapters, "emit_warning", lambda message, **data: seen.append((message, data))
    )
    return seen


@pytest.fixture
def cached(monkeypatch):
    """Point the Hub-cache lookup at the test's file (the normal load reads
    the same file from its directory, so nothing is downloaded)."""

    def use(path):
        def lookup(repo, filename, cache_dir=None, revision=None):
            return str(path) if filename == path.name else None

        import huggingface_hub

        monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lookup)

    return use


def _entry(tmp_path, **extra):
    return {
        "model_name": str(tmp_path),
        "weight_name": WEIGHT,
        "adapter_name": "viggle",
        "scale": 1.0,
        **extra,
    }


class TestABareKeyFileLoadsThroughTheRealMixin:
    def test_it_is_rekeyed_and_lands_on_transformer_ref(
        self, tmp_path, warnings, cached
    ):
        path = _write(tmp_path, _factors(), _viggle_metadata(RANK))
        cached(path)
        pipeline = Ref2vaPipeline()

        load_loras([_entry(tmp_path)], pipeline)

        carriers = _carriers(pipeline.transformer_ref, "viggle")
        assert {type(m).__name__ for m in carriers} == {"Linear"}
        assert len(carriers) == 2

    def test_one_warning_names_the_adapter_and_the_bare_keys(
        self, tmp_path, warnings, cached
    ):
        cached(_write(tmp_path, _factors()))

        load_loras([_entry(tmp_path)], Ref2vaPipeline())

        assert len(warnings) == 1
        message, data = warnings[0]
        assert "'viggle'" in message
        assert "bare keys" in message
        assert "'transformer_ref'" in message
        assert data["kind"] == "lora_bare_keys"
        assert data["adapter"] == "viggle"
        assert data["components"] == ["transformer_ref"]

    def test_the_files_metadata_alpha_is_kept(self, tmp_path, warnings, cached):
        cached(_write(tmp_path, _factors(), _viggle_metadata(4)))
        pipeline = Ref2vaPipeline()

        load_loras([_entry(tmp_path)], pipeline)

        for layer in _carriers(pipeline.transformer_ref, "viggle"):
            assert layer.lora_alpha["viggle"] == 4.0
            assert layer.scaling["viggle"] == pytest.approx(4.0 / RANK)

    def test_an_alpha_the_entry_states_wins_over_the_files(
        self, tmp_path, warnings, cached
    ):
        cached(_write(tmp_path, _factors(), _viggle_metadata(4)))
        pipeline = Ref2vaPipeline()

        load_loras([_entry(tmp_path, alpha=1)], pipeline)

        for layer in _carriers(pipeline.transformer_ref, "viggle"):
            assert layer.lora_alpha["viggle"] == 1.0

    def test_a_bare_file_whose_keys_match_no_module_still_fails(
        self, tmp_path, warnings, cached
    ):
        cached(_write(tmp_path, _factors(modules=("not_a_module",))))
        pipeline = Ref2vaPipeline()

        with pytest.raises(ValueError, match="matched 0 keys"):
            load_loras([_entry(tmp_path)], pipeline)
        assert not _carriers(pipeline.transformer_ref, "viggle")
        assert not warnings


class TestAFileThatLoadsTodayTakesTheSamePath:
    """The bare-key path is reached only when the normal load matched nothing."""

    @pytest.fixture(autouse=True)
    def _no_second_load(self, monkeypatch):
        def refuse(*args, **kwargs):
            raise AssertionError("a file that loads today reached the bare-key path")

        monkeypatch.setattr(adapters, "_load_bare_keys", refuse)

    def test_a_transformer_prefixed_file(self, tmp_path, warnings):
        _write(tmp_path, _factors(prefix="transformer."))
        pipeline = Ref2vaPipeline()

        load_loras([_entry(tmp_path)], pipeline)

        assert len(_carriers(pipeline.transformer_ref, "viggle")) == 2
        assert not warnings

    def test_a_peft_dump_with_the_default_infix(self, tmp_path, warnings):
        _write(tmp_path, _factors(infix=".default"))
        pipeline = Ref2vaPipeline()

        load_loras([_entry(tmp_path)], pipeline)

        assert len(_carriers(pipeline.transformer_ref, "viggle")) == 2
        assert not warnings


class TestWhatIsBareKey:
    def test_module_names_with_lora_factors(self):
        assert is_bare_key(["proj_in.lora_A.weight", "proj_in.lora_B.weight"])

    @pytest.mark.parametrize(
        "key",
        [
            "transformer.proj_in.lora_A.weight",
            "transformer_ref.proj_in.lora_A.weight",
            "unet.down.lora_A.weight",
            "proj_in.lora_A.default.weight",
            "lora_unet_proj_in.lora_down.weight",
            "proj_in.alpha",
        ],
    )
    def test_any_one_other_key_makes_it_not_bare(self, key):
        assert not is_bare_key(["proj_out.lora_A.weight", key])

    def test_a_prefix_the_mixin_lists_counts(self):
        assert not is_bare_key(
            ["denoiser.x.lora_A.weight"], known_prefixes=["denoiser"]
        )

    def test_an_empty_file_is_not_bare(self):
        assert not is_bare_key([])


class TestTheFilesAlpha:
    def test_peft_adapter_metadata(self):
        assert _file_alpha(_viggle_metadata(128)) == 128.0

    def test_a_plain_alpha_entry(self):
        assert _file_alpha({"alpha": "8"}) == 8.0

    def test_a_per_module_pattern_is_no_single_figure(self):
        metadata = {
            "lora_adapter_metadata": json.dumps(
                {"lora_alpha": 8, "alpha_pattern": {"proj_in": 4}}
            )
        }
        assert _file_alpha(metadata) is None

    def test_none_recorded(self):
        assert _file_alpha(None) is None
        assert _file_alpha({"format": "pt"}) is None


class TestOnlySafetensorsIsRead:
    @pytest.fixture
    def no_open(self, monkeypatch):
        import safetensors

        def refuse(*args, **kwargs):
            raise AssertionError("dw opened the file")

        monkeypatch.setattr(safetensors, "safe_open", refuse)

    def test_a_pickle_weight_name_is_never_looked_up(self, monkeypatch):
        import huggingface_hub

        def refuse(*args, **kwargs):
            raise AssertionError("dw looked a pickle up")

        monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", refuse)
        assert (
            lora_keys.cached_weight_file("org/repo", {"weight_name": "x.bin"}) is None
        )

    def test_a_pickle_path_is_never_opened(self, tmp_path, no_open):
        path = tmp_path / "pytorch_lora_weights.bin"
        torch.save(_factors(), path)
        assert lora_keys.read_bare_key_file(str(path)) is None

    def test_a_cached_file_is_resolved_only_as_safetensors(self, monkeypatch):
        import huggingface_hub

        monkeypatch.setattr(
            huggingface_hub,
            "try_to_load_from_cache",
            lambda *a, **k: "/cache/org/repo/snapshots/x/lora/edit/weights.bin",
        )
        assert (
            lora_keys.cached_weight_file("org/repo", {"subfolder": "lora/edit"}) is None
        )

    def test_the_cache_is_asked_for_the_subfolder_file(self, monkeypatch):
        import huggingface_hub

        asked = []

        def lookup(repo, filename, cache_dir=None, revision=None):
            asked.append((repo, filename, revision))
            return f"/cache/{filename}"

        monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lookup)
        path = lora_keys.cached_weight_file(
            "Viggle/Viggle-Remake", {"subfolder": "lora/swap/", "revision": "abc"}
        )
        assert path == "/cache/lora/swap/pytorch_lora_weights.safetensors"
        assert asked == [
            (
                "Viggle/Viggle-Remake",
                "lora/swap/pytorch_lora_weights.safetensors",
                "abc",
            )
        ]


class TestAFileThatCannotBeFetched:
    def test_the_error_names_the_adapter_and_the_entry(self):
        class Missing:
            _lora_loadable_modules = ["transformer"]

            def load_lora_weights(self, *args, **kwargs):
                raise OSError("no file named pytorch_lora_weights.safetensors")

        with pytest.raises(ValueError, match=r"'viggle' \(org/repo/lora/nope\)"):
            load_loras(
                [
                    {
                        "model_name": "org/repo",
                        "subfolder": "lora/nope",
                        "adapter_name": "viggle",
                    }
                ],
                Missing(),
            )
