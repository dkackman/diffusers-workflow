"""dw/lora_hub.py against a fake HfApi: exact-base search, safetensors-only,
format classification from the header, warnings rather than crashes."""

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

import dw.lora_hub as lora_hub
from dw.lora_catalog import rejection_reasons
from dw.lora_hub import (
    BUSY_ERROR,
    CARD_TEXT_LIMIT,
    MEASURED_LOADERS,
    PEFT_INFIX,
    READS_PEFT_DUMP,
    REFUSES_FULL_WEIGHT,
    classify_format,
    hub_candidates,
    load_warning,
    search_hub,
)

OLD = datetime(2025, 1, 1, tzinfo=timezone.utc)
NEW = datetime(2026, 9, 1, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def lock_cleanup():
    yield
    assert lora_hub._IN_FLIGHT.acquire(timeout=5)
    lora_hub._IN_FLIGHT.release()


def sibling(name):
    return SimpleNamespace(rfilename=name)


def info(
    repo,
    files=("lora.safetensors",),
    downloads=10,
    card=None,
    gated=False,
    modified=NEW,
):
    return SimpleNamespace(
        id=repo,
        downloads=downloads,
        likes=1,
        last_modified=modified,
        gated=gated,
        sha=f"{repo}-sha",
        siblings=[sibling(f) for f in files],
        card_data=card,
    )


class FakeApi:
    def __init__(self, listings, headers=None, base_modified=OLD, fail_header=()):
        self.listings = listings  # {(filter, search): [info]}
        self.headers = headers or {}
        self.base_modified = base_modified
        self.fail_header = set(fail_header)
        self.searches = []

    def list_models(self, *, filter, search=None, sort=None, limit=None, expand=None):
        self.searches.append((filter, search))
        return list(self.listings.get((filter, search), []))

    def model_info(self, repo):
        return SimpleNamespace(last_modified=self.base_modified)

    def parse_safetensors_file_metadata(
        self, repo, filename, *, revision=None, timeout=None
    ):
        if repo in self.fail_header:
            raise RuntimeError("range read refused")
        return SimpleNamespace(
            tensors=dict.fromkeys(
                self.headers.get(repo, ["transformer.x.lora_A.weight"])
            )
        )


F = "base_model:adapter:Qwen/Qwen-Image-2.1"


class TestFormat:
    def test_diffusers_peft_keys(self):
        assert (
            classify_format(["transformer.blocks.0.attn.to_q.lora_A.weight"])
            == "diffusers"
        )

    def test_kohya_keys(self):
        assert classify_format(["lora_unet_blocks_0_attn.lora_down.weight"]) == "kohya"

    def test_lora_down_up_alone_is_kohya_whatever_the_prefix(self):
        assert classify_format(["lora_transformer_blocks_0.lora_up.weight"]) == "kohya"
        assert classify_format(["blocks.0.lora_down.weight"]) == "kohya"

    def test_diffusers_needs_lora_a_b(self):
        assert classify_format(["transformer.x.lora_B.weight"]) == "diffusers"

    def test_full_weight_keys_win(self):
        assert (
            classify_format(["a.lora_A.weight", "b.diff", "c.diff_b"]) == "full_weight"
        )

    def test_anything_else(self):
        assert classify_format(["model.weight"]) == "unknown"


class TestCandidates:
    def test_searches_the_exact_base_per_word_and_merges(self):
        api = FakeApi(
            {
                (F, "voxel style"): [info("a/voxel")],
                (F, "voxel"): [info("a/voxel"), info("b/voxel2", downloads=99)],
            }
        )
        results = hub_candidates(
            ["Qwen/Qwen-Image-2.1"], "voxel style", ["voxel"], 8, {}, api
        )
        assert (F, "voxel style") in api.searches and (F, "voxel") in api.searches
        assert [r["model_name"] for r in results] == ["b/voxel2", "a/voxel"]

    def test_a_stop_word_query_searches_unfiltered(self):
        api = FakeApi({(F, None): [info("a/x")]})
        results = hub_candidates(["Qwen/Qwen-Image-2.1"], "style", [], 8, {}, api)
        assert api.searches == [(F, None)]
        assert results[0]["model_name"] == "a/x"

    def test_a_pickle_only_repo_is_dropped(self):
        api = FakeApi({(F, None): [info("a/bin", files=("lora.bin",))]})
        assert hub_candidates(["Qwen/Qwen-Image-2.1"], "", [], 8, {}, api) == []

    def test_a_candidate_carries_a_step_ready_lora(self):
        api = FakeApi({(F, None): [info("a/x")]})
        [result] = hub_candidates(["Qwen/Qwen-Image-2.1"], "", [], 8, {}, api)
        assert result["source"] == "hub" and result["status"] == "candidate"
        assert result["as_lora"] == {
            "model_name": "a/x",
            "weight_name": "lora.safetensors",
            "revision": "a/x-sha",
            "scale": 1.0,
        }
        assert result["format"] == "diffusers"

    def test_multiple_weights_leave_weight_name_unset(self):
        api = FakeApi(
            {(F, None): [info("a/x", files=("one.safetensors", "two.safetensors"))]}
        )
        [result] = hub_candidates(["Qwen/Qwen-Image-2.1"], "", [], 8, {}, api)
        assert "as_lora" not in result
        assert result["weights"] == ["one.safetensors", "two.safetensors"]
        assert "multiple_weights" in result["warnings"]

    def test_full_weight_keys_warn_will_not_load(self):
        api = FakeApi({(F, None): [info("a/x")]}, headers={"a/x": ["b.diff"]})
        [result] = hub_candidates(["Qwen/Qwen-Image-2.1"], "", [], 8, {}, api)
        assert "will_not_load" in result["warnings"]

    def test_no_card_is_warnings_not_a_crash(self):
        api = FakeApi({(F, None): [info("a/x", card=None, modified=None)]})
        [result] = hub_candidates(["Qwen/Qwen-Image-2.1"], "", [], 8, {}, api)
        assert "no_license" in result["warnings"]
        assert result.get("trigger") is None

    def test_a_list_instance_prompt_takes_its_first(self):
        card = {"license": "apache-2.0", "instance_prompt": ["Voxel Style", "other"]}
        api = FakeApi({(F, None): [info("a/x", card=card)]})
        [result] = hub_candidates(["Qwen/Qwen-Image-2.1"], "", [], 8, {}, api)
        assert result["trigger"] == "Voxel Style"
        assert result["license"] == "apache-2.0"

    def test_card_text_is_capped(self):
        card = {"license": "L" * 500, "instance_prompt": "x" * 500}
        api = FakeApi({(F, None): [info("a/x", card=card)]})
        [result] = hub_candidates(["Qwen/Qwen-Image-2.1"], "", [], 8, {}, api)
        assert CARD_TEXT_LIMIT == 200
        assert result["trigger"] == "x" * 200
        assert result["license"] == "L" * 200

    def test_older_than_its_base_is_stale(self):
        api = FakeApi({(F, None): [info("a/x", modified=OLD)]}, base_modified=NEW)
        [result] = hub_candidates(["Qwen/Qwen-Image-2.1"], "", [], 8, {}, api)
        assert "stale" in result["warnings"]

    def test_gated_is_flagged(self):
        api = FakeApi({(F, None): [info("a/x", gated="manual")]})
        assert (
            "gated"
            in hub_candidates(["Qwen/Qwen-Image-2.1"], "", [], 8, {}, api)[0][
                "warnings"
            ]
        )

    def test_an_unreadable_header_is_a_warning(self):
        api = FakeApi({(F, None): [info("a/x")]}, fail_header=["a/x"])
        [result] = hub_candidates(["Qwen/Qwen-Image-2.1"], "", [], 8, {}, api)
        assert "header_unreadable" in result["warnings"]

    def test_a_catalog_rejected_repo_comes_back_rejected(self):
        api = FakeApi({(F, None): [info("drozbay/FastH3")]})
        [result] = hub_candidates(
            ["Qwen/Qwen-Image-2.1"], "", [], 8, {"drozbay/FastH3": ".diff keys"}, api
        )
        assert result == {
            "source": "hub",
            "status": "rejected",
            "model_name": "drozbay/FastH3",
            "reason": ".diff keys",
        }

    def test_the_shipped_hyperflow_rejection_reaches_its_hub_row(self):
        """The Hub lists a renamed repo under its new id only, so an entry
        kept under the old one never matched and the repo was offered."""
        h3 = "MiniMaxAI/MiniMax-H3"
        path = Path(__file__).parent.parent / "loras/minimax-h3/hyperflow.json"
        rejected = rejection_reasons({"hyperflow": json.loads(path.read_text())})
        listing = {
            (f"base_model:adapter:{h3}", None): [info("VideoRebirthAI/hyperflow")]
        }
        [result] = hub_candidates([h3], "", [], 8, rejected, FakeApi(listing))
        assert result["status"] == "rejected"
        assert "load_hyperflow_lora" in result["reason"]

    def test_a_malformed_repo_id_from_the_hub_is_ignored(self):
        api = FakeApi({(F, None): [info("../evil")]})
        assert hub_candidates(["Qwen/Qwen-Image-2.1"], "", [], 8, {}, api) == []

    def test_limit_caps_the_candidates(self):
        api = FakeApi({(F, None): [info(f"a/x{i}", downloads=i) for i in range(5)]})
        assert len(hub_candidates(["Qwen/Qwen-Image-2.1"], "", [], 2, {}, api)) == 2


class TestFailure:
    def test_a_hub_error_is_returned_not_raised(self):
        class Down(FakeApi):
            def list_models(self, **kwargs):
                raise ConnectionError("hub unreachable")

        results, error = search_hub(
            ["Qwen/Qwen-Image-2.1"], "", [], 8, {}, api=Down({})
        )
        assert results == [] and error == "Hub search failed (ConnectionError)"

    def test_a_hub_error_does_not_carry_the_exception_text(self, caplog):
        class Denied(FakeApi):
            def list_models(self, **kwargs):
                raise PermissionError("[Errno 13] /home/srv/.cache/huggingface/hub")

        with caplog.at_level("WARNING", logger="dw"):
            results, error = search_hub(
                ["Qwen/Qwen-Image-2.1"], "", [], 8, {}, api=Denied({})
            )
        assert results == [] and "/home/srv" not in error
        assert "/home/srv" in caplog.text  # the log keeps it

    def test_a_hub_http_error_names_its_status(self):
        class Limited(FakeApi):
            def list_models(self, **kwargs):
                error = RuntimeError("429 for url https://huggingface.co/api/models")
                error.response = SimpleNamespace(status_code=429)
                raise error

        results, error = search_hub(
            ["Qwen/Qwen-Image-2.1"], "", [], 8, {}, api=Limited({})
        )
        assert error == "Hub search failed (HTTP 429)"

    def test_a_slow_hub_times_out(self):
        class Slow(FakeApi):
            def list_models(self, **kwargs):
                time.sleep(0.5)
                return []

        results, error = search_hub(
            ["Qwen/Qwen-Image-2.1"], "", [], 8, {}, api=Slow({}), timeout=0.1
        )
        assert results == [] and "timed out" in error

    def test_search_terms_are_capped(self):
        api = FakeApi({})
        hub_candidates(
            ["Qwen/Qwen-Image-2.1"],
            "a b",
            ["t1", "t2", "t3", "t4", "t5", "t6"],
            8,
            {},
            api,
        )
        assert len(api.searches) == 5  # typed query + 4 terms max
        assert (F, "t5") not in api.searches

    def test_a_concurrent_search_is_busy(self):
        lora_hub._IN_FLIGHT.acquire()
        try:
            results, error = search_hub(
                ["Qwen/Qwen-Image-2.1"], "", [], 8, {}, api=FakeApi({})
            )
            assert results == [] and error == BUSY_ERROR
        finally:
            lora_hub._IN_FLIGHT.release()

    def test_the_lock_outlives_a_timeout_until_the_worker_ends(self):
        class Slow(FakeApi):
            def list_models(self, **kwargs):
                time.sleep(0.5)
                return []

        # First call times out but lock is held
        results, error = search_hub(
            ["Qwen/Qwen-Image-2.1"], "", [], 8, {}, api=Slow({}), timeout=0.1
        )
        assert "timed out" in error
        # Second call immediately returns BUSY_ERROR
        results, error = search_hub(
            ["Qwen/Qwen-Image-2.1"], "", [], 8, {}, api=FakeApi({})
        )
        assert error == BUSY_ERROR
        # After worker finishes, lock is released
        time.sleep(0.6)
        results, error = search_hub(
            ["Qwen/Qwen-Image-2.1"], "", [], 8, {}, api=FakeApi({})
        )
        assert error is None

    def test_a_thread_that_cannot_start_releases_the_lock(self, monkeypatch):
        class FailingThread:
            def __init__(self, *args, **kwargs):
                pass

            def start(self):
                raise RuntimeError("can't start new thread")

        # Swap lora_hub's own `threading` name, never the shared module: patching
        # threading.Thread itself leaks a Thread whose __init__ is skipped to every
        # other thread in the xdist worker (#1568).
        import threading

        stub = SimpleNamespace(Lock=threading.Lock, Thread=FailingThread)
        monkeypatch.setattr(lora_hub, "threading", stub)
        results, error = search_hub(
            ["Qwen/Qwen-Image-2.1"], "", [], 8, {}, api=FakeApi({})
        )
        assert results == [] and error == "Hub search failed (RuntimeError)"
        # Lock is released, can be acquired immediately
        assert lora_hub._IN_FLIGHT.acquire(blocking=False)
        lora_hub._IN_FLIGHT.release()


H3 = "MiniMaxAI/MiniMax-H3"
KLEIN = "black-forest-labs/flux-3-image-klein"
LTX = "Lightricks/LTX-2.5-Diffusers"
QWEN = "Qwen/Qwen-Image-2.1"
# a full-weight file that also carries LoRA factors (FastH3-style)
FACTORS_AND_DIFF = [
    "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight",
    "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight",
    "diffusion_model.blocks.0.norm1.diff",
    "diffusion_model.blocks.0.norm1.diff_b",
]
# lightx2v/Minimax-h3-Turbo's minimax_h3_fl2v_turbo_4step_v0.1 (catalog
# `turbo-4step-keyframe`, proven): diffusers names in peft's own state dict
TURBO_DUMP = [
    "token_refiner.refiner_blocks.0.attn.to_k.lora_A.default.weight",
    "token_refiner.refiner_blocks.0.attn.to_k.lora_B.default.weight",
    "transformer_blocks.0.attn1.to_q.lora_A.default.weight",
    "transformer_blocks.0.attn1.to_q.lora_B.default.weight",
]
# prithivMLmods' H3 LoRAs: the original checkpoint's names, same peft infix
ORIGINAL_NAMES_DUMP = [
    "blocks.25.attn.out_proj.lora_A.default.weight",
    "blocks.25.attn.out_proj.lora_B.default.weight",
]
# ZhengmingYu/DMAD (bench/records/h3-dmad.md): no prefix, no infix, mixed factors
DMAD = [
    "transformer_blocks.0.attn.to_q.lora.down.weight",
    "transformer_blocks.0.ff.net.2.lora_A.weight",
]


class TestFamilyFormats:
    """The layouts stage 1 of #2040 met on H3, Klein and LTX-2.5 files."""

    def test_original_checkpoint_prefix(self):
        for key in (
            "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight",
            "model.diffusion_model.blocks.0.attn.to_q.lora_B.weight",
        ):
            assert classify_format([key]) == "original"

    def test_lokr(self):
        assert classify_format(["diffusion_model.blocks.0.attn.lokr_w1"]) == "lokr"

    def test_lokr_wins_over_kohya_names(self):
        assert classify_format(["lora_unet_blocks_0_attn.lokr_w1"]) == "lokr"

    def test_lowercase_factors_with_or_without_weight(self):
        assert classify_format(["transformer.x.lora_a.weight"]) == "lowercase"
        assert classify_format(["diffusion_model.blocks.0.attn.lora_b"]) == "lowercase"

    def test_unprefixed_diffusers_names(self):
        keys = [
            "transformer_blocks.0.attn.to_q.lora.down.weight",
            "transformer_blocks.0.ff.net.2.lora_A.weight",
        ]
        assert classify_format(keys) == "unprefixed"

    def test_a_peft_dump_over_either_naming_is_peft_dump(self):
        assert classify_format(TURBO_DUMP) == "peft_dump"
        assert classify_format(ORIGINAL_NAMES_DUMP) == "peft_dump"

    def test_dmad_without_the_peft_infix_stays_unprefixed(self):
        assert classify_format(DMAD) == "unprefixed"

    def test_bare_peft_factors_are_bare_keys(self):
        keys = ["blocks.0.attn.to_q.lora_A.weight", "blocks.0.attn.to_q.lora_B.weight"]
        assert classify_format(keys) == "bare_keys"


class TestLoadWarning:
    def test_full_weight_with_factors_is_refused_on_h3(self):
        assert load_warning("full_weight", FACTORS_AND_DIFF, H3) == "will_not_load"

    def test_full_weight_with_factors_is_dropped_on_klein_and_ltx(self):
        for base in (KLEIN, LTX):
            got = load_warning("full_weight", FACTORS_AND_DIFF, base)
            assert got == "full_weight_dropped"

    def test_full_weight_without_factors_never_loads(self):
        for base in (H3, KLEIN, LTX, QWEN):
            got = load_warning("full_weight", ["diffusion_model.x.diff"], base)
            assert got == "will_not_load"

    def test_lokr_is_refused_only_on_a_measured_base(self):
        keys = ["diffusion_model.x.lokr_w1"]
        for base in (H3, KLEIN, LTX):
            assert load_warning("lokr", keys, base) == "will_not_load"
        # diffusers converts LoKr for Z-Image and FLUX.2: unmeasured, no claim
        assert load_warning("lokr", keys, QWEN) is None

    def test_lowercase_and_unprefixed_never_load(self):
        for form in ("lowercase", "unprefixed"):
            assert load_warning(form, ["x"], QWEN) == "will_not_load"

    def test_a_peft_dump_loads_only_where_the_mixin_rekeys_it(self):
        assert load_warning("peft_dump", TURBO_DUMP, H3) is None
        for base in (KLEIN, LTX):
            assert load_warning("peft_dump", TURBO_DUMP, base) == "will_not_load"
        # unmeasured: no claim
        assert load_warning("peft_dump", TURBO_DUMP, QWEN) is None

    def test_loadable_forms_carry_no_warning(self):
        for form in ("diffusers", "original", "kohya", "bare_keys"):
            assert load_warning(form, ["x"], H3) is None

    def test_unknown_is_unknown_format(self):
        assert load_warning("unknown", ["model.weight"], H3) == "unknown_format"


def hub_row(base, keys):
    filt = f"base_model:adapter:{base}"
    api = FakeApi({(filt, None): [info("a/x")]}, headers={"a/x": keys})
    [result] = hub_candidates([base], "", [], 8, {}, api)
    return result


class TestFamilyAwareCandidates:
    def test_the_same_full_weight_file_warns_by_the_searched_base(self):
        h3 = hub_row(H3, FACTORS_AND_DIFF)
        klein = hub_row(KLEIN, FACTORS_AND_DIFF)
        assert h3["format"] == klein["format"] == "full_weight"
        assert "will_not_load" in h3["warnings"]
        assert "full_weight_dropped" in klein["warnings"]
        assert "will_not_load" not in klein["warnings"]

    def test_an_original_layout_row_has_no_load_warning(self):
        for base in (H3, KLEIN, LTX):
            row = hub_row(base, ["diffusion_model.blocks.0.attn.to_q.lora_A.weight"])
            assert row["format"] == "original"
            assert "will_not_load" not in row["warnings"]
            assert "unknown_format" not in row["warnings"]

    def test_a_lowercase_row_will_not_load(self):
        row = hub_row(H3, ["diffusion_model.blocks.0.attn.lora_a"])
        assert row["format"] == "lowercase"
        assert "will_not_load" in row["warnings"]

    def test_the_proven_turbo_lora_has_no_load_warning_on_h3(self):
        for keys in (TURBO_DUMP, ORIGINAL_NAMES_DUMP):
            row = hub_row(H3, keys)
            assert row["format"] == "peft_dump"
            assert "will_not_load" not in row["warnings"]
            assert "unknown_format" not in row["warnings"]

    def test_dmad_still_will_not_load_on_h3(self):
        row = hub_row(H3, DMAD)
        assert row["format"] == "unprefixed"
        assert "will_not_load" in row["warnings"]

    def test_multiple_weights_classify_the_first_by_name(self):
        api = FakeApi(
            {(F, None): [info("a/x", files=("b.safetensors", "a.safetensors"))]},
            headers={"a/x": ["lora_unet_x.lora_down.weight"]},
        )
        [result] = hub_candidates([QWEN], "", [], 8, {}, api)
        assert result["format"] == "kohya"
        assert "as_lora" not in result
        assert "multiple_weights" in result["warnings"]


class TestMeasuredLoadersMatchDiffusers:
    """MEASURED_LOADERS names real mixins, and REFUSES_FULL_WEIGHT is what each
    one's own converter does with a full-weight key next to LoRA factors."""

    def mixin(self, name):
        import diffusers.loaders.lora_pipeline as lora_pipeline

        return getattr(lora_pipeline, name)

    def test_every_named_mixin_exists(self):
        for name in set(MEASURED_LOADERS.values()):
            assert hasattr(self.mixin(name), "lora_state_dict"), name

    def test_only_the_refusing_mixins_raise_on_diff_keys(self):
        import torch

        for name in set(MEASURED_LOADERS.values()):
            state = {k: torch.zeros(2, 2) for k in FACTORS_AND_DIFF}
            try:
                self.mixin(name).lora_state_dict(state)
                raised = False
            except ValueError:
                raised = True
            assert raised == (name in REFUSES_FULL_WEIGHT), name

    def test_only_the_reading_mixins_rekey_a_peft_dump(self):
        import torch

        shapes = {"lora_A": (2, 6), "lora_B": (6, 2)}
        for dump in (TURBO_DUMP, ORIGINAL_NAMES_DUMP):
            for name in set(MEASURED_LOADERS.values()):
                state = {
                    k: torch.zeros(*shapes["lora_A" if "lora_A" in k else "lora_B"])
                    for k in dump
                }
                out = self.mixin(name).lora_state_dict(state)
                out = out[0] if isinstance(out, tuple) else out
                routed = bool(out) and all(
                    k.startswith("transformer.") and PEFT_INFIX not in k for k in out
                )
                assert routed == (name in READS_PEFT_DUMP), (name, dump[0])
