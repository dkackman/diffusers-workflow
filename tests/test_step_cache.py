import json
import pathlib

import numpy as np
import pytest

from dw.for_each import MAX_FOR_EACH_ENTRIES
from dw.step_cache import (
    StepCache,
    deep_equal,
    reference_resolves_to,
    audio_replaced_downstream,
    normalized_downstream,
    _result_bytes,
    pipeline_cache_key,
    weights_identity,
)


class FakeResult:
    def __init__(self, label, saved_files=None, result_list=None):
        self.label = label
        # Default to no files: a hit verifies every saved file still exists,
        # and most of these tests are about key matching, not disk state
        self.saved_files = [] if saved_files is None else list(saved_files)
        self.result_list = [] if result_list is None else result_list


def _frames(count, height=64, width=64, channels=3):
    # A stand-in for decoded video frames - real weight, not a mock of it
    return [np.zeros((height, width, channels), dtype=np.uint8) for _ in range(count)]


def test_deep_equal_matches_identical_nested_dicts():
    a = {"prompt": "a cat", "settings": {"steps": 9, "images": [1, 2, 3]}}
    b = {"prompt": "a cat", "settings": {"steps": 9, "images": [1, 2, 3]}}
    assert deep_equal(a, b)


def test_deep_equal_rejects_changed_nested_value():
    a = {"prompt": "a cat", "settings": {"steps": 9}}
    b = {"prompt": "a cat", "settings": {"steps": 25}}
    assert not deep_equal(a, b)


def test_step_cache_hit_on_unchanged_step_data_and_seed():
    cache = StepCache()
    step_data = {"name": "gen", "pipeline": {"arguments": {"prompt": "a cat"}}}
    result = FakeResult("first")
    cache.put("w", step_data, 42, result, "/out", True)

    hit = cache.get("w", step_data, 42, set(), "/out", True)

    assert hit is result


def test_step_cache_miss_when_step_data_changes():
    cache = StepCache()
    step_data = {"name": "gen", "pipeline": {"arguments": {"prompt": "a cat"}}}
    cache.put("w", step_data, 42, FakeResult("first"), "/out", True)

    changed = {"name": "gen", "pipeline": {"arguments": {"prompt": "a dog"}}}
    hit = cache.get("w", changed, 42, set(), "/out", True)

    assert hit is None


def test_step_cache_miss_when_seed_changes():
    cache = StepCache()
    step_data = {"name": "gen", "pipeline": {"arguments": {"prompt": "a cat"}}}
    cache.put("w", step_data, 42, FakeResult("first"), "/out", True)

    hit = cache.get("w", step_data, 99, set(), "/out", True)

    assert hit is None


def test_step_cache_miss_when_referenced_step_did_not_hit_this_run():
    cache = StepCache()
    step_data = {
        "name": "video",
        "pipeline": {"arguments": {"image": "previous_result:image_generation"}},
    }
    cache.put("w", step_data, 7, FakeResult("first"), "/out", True)

    # image_generation was NOT in hits_this_run - it re-ran and may have changed
    hit = cache.get("w", step_data, 7, set(), "/out", True)

    assert hit is None


def test_step_cache_hit_when_referenced_step_did_hit_this_run():
    cache = StepCache()
    step_data = {
        "name": "video",
        "pipeline": {"arguments": {"image": "previous_result:image_generation"}},
    }
    result = FakeResult("first")
    cache.put("w", step_data, 7, result, "/out", True)

    hit = cache.get("w", step_data, 7, {"image_generation"}, "/out", True)

    assert hit is result


def test_step_cache_hit_when_referenced_step_hit_via_property_suffix():
    cache = StepCache()
    step_data = {
        "name": "video",
        "pipeline": {"arguments": {"mask": "previous_result:segment.mask"}},
    }
    result = FakeResult("first")
    cache.put("w", step_data, 7, result, "/out", True)

    hit = cache.get("w", step_data, 7, {"segment"}, "/out", True)

    assert hit is result


def test_step_cache_miss_on_first_run():
    cache = StepCache()
    step_data = {"name": "gen", "pipeline": {"arguments": {"prompt": "a cat"}}}

    assert cache.get("w", step_data, 42, set(), "/out", True) is None


def test_step_cache_miss_when_output_dir_changes():
    """A hit reuses the entry's saved_files/manifest paths verbatim, so a
    changed effective output dir must force a miss rather than silently
    keep pointing at the old directory's files."""
    cache = StepCache()
    step_data = {"name": "gen", "pipeline": {"arguments": {"prompt": "a cat"}}}
    cache.put("w", step_data, 42, FakeResult("first"), "/out/a", True)

    hit = cache.get("w", step_data, 42, set(), "/out/b", True)

    assert hit is None


def test_step_cache_hit_when_saved_files_still_exist(tmp_path):
    cache = StepCache()
    step_data = {"name": "gen", "pipeline": {"arguments": {"prompt": "a cat"}}}
    kept = tmp_path / "kept.png"
    kept.write_bytes(b"x")
    result = FakeResult("first", [str(kept)])
    cache.put("w", step_data, 42, result, "/out", True)

    assert cache.get("w", step_data, 42, set(), "/out", True) is result


def test_step_cache_miss_when_a_saved_file_was_deleted(tmp_path):
    """A hit reports the cached entry's saved_files into the manifest and
    job history - if the user deleted one of those files, the entry is
    stale and the step must re-run rather than point at a missing file."""
    cache = StepCache()
    step_data = {"name": "gen", "pipeline": {"arguments": {"prompt": "a cat"}}}
    kept = tmp_path / "kept.png"
    kept.write_bytes(b"x")
    gone = tmp_path / "gone.png"
    gone.write_bytes(b"x")
    cache.put(
        "w", step_data, 42, FakeResult("first", [str(kept), str(gone)]), "/out", True
    )

    gone.unlink()

    assert cache.get("w", step_data, 42, set(), "/out", True) is None


def test_stale_entry_eviction_subtracts_its_size(tmp_path):
    """#418: dropping a stale entry (its saved_files no longer exist) must
    free its bytes the same as a replace or an LRU eviction does - otherwise
    the phantom bytes only ever grow, and once they pass max_retained_bytes
    every put() evicts down to one entry."""
    cache = StepCache()
    step_data = {"name": "gen", "pipeline": {"arguments": {"prompt": "a cat"}}}
    gone = tmp_path / "gone.png"
    gone.write_bytes(b"x")
    result = FakeResult("first", [str(gone)], result_list=[{"videos": _frames(5)}])
    cache.put("w", step_data, 42, result, "/out", True)
    size_before = cache._retained_bytes
    assert size_before > 0

    gone.unlink()

    assert cache.get("w", step_data, 42, set(), "/out", True) is None
    assert cache._retained_bytes == 0


def test_stats_reports_the_stale_drop_that_freed_its_bytes(tmp_path):
    """#418 follow-up: stats() is the read-only view of the same accounting
    the stale-drop test above exercises directly - entries/retained_bytes
    must go back down through this surface too, since it's the one a caller
    outside the process (get_memory) actually reads."""
    cache = StepCache()
    assert cache.stats() == {
        "entries": 0,
        "max_entries": cache.max_entries,
        "retained_bytes": 0,
        "max_retained_bytes": cache.max_retained_bytes,
    }

    step_data = {"name": "gen", "pipeline": {"arguments": {"prompt": "a cat"}}}
    gone = tmp_path / "gone.png"
    gone.write_bytes(b"x")
    result = FakeResult("first", [str(gone)], result_list=[{"videos": _frames(5)}])
    cache.put("w", step_data, 42, result, "/out", True)

    stats = cache.stats()
    assert stats["entries"] == 1
    assert stats["retained_bytes"] > 0

    gone.unlink()
    assert cache.get("w", step_data, 42, set(), "/out", True) is None

    assert cache.stats() == {
        "entries": 0,
        "max_entries": cache.max_entries,
        "retained_bytes": 0,
        "max_retained_bytes": cache.max_retained_bytes,
    }


def test_deep_equal_compares_array_values_by_content_rather_than_raising():
    """A realized step argument can hold a numpy array (or a tensor), whose
    == yields an array, not a bool - that must not abort the run with 'truth
    value of an array is ambiguous'. Two arrays with the same content are a
    match (#253: a from_file() reference rebuilt from an unchanged asset on
    every run must still compare equal to the entry it was cached under),
    and two with different content are correctly a miss."""
    numpy = pytest.importorskip("numpy")

    a = {"latents": numpy.zeros(4), "steps": 9}
    b = {"latents": numpy.zeros(4), "steps": 9}
    c = {"latents": numpy.ones(4), "steps": 9}

    assert deep_equal(a, b) is True
    assert deep_equal(a, c) is False


def test_deep_equal_matches_a_reconstructed_dataclass_holding_an_image():
    """#253: a from_file() reference (MiniMaxH3ImageReference,
    LTX2ReferenceCondition, ...) is a dataclass wrapping in-memory media,
    rebuilt fresh by realize_args on every run of a for_each member that
    takes an asset: reference - identical content, but never `is` the same
    object and never `==` by the dataclass's generated equality, since
    PIL.Image has no value equality and comparing tensor/array fields with
    `==` cannot resolve to a bool. Without special-casing these, that made
    every such step an unconditional cache miss."""
    from dataclasses import dataclass

    from PIL import Image

    numpy = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")

    @dataclass
    class FakeImageReference:
        image: object
        weight: float = 1.0

    def load():
        # A fresh object each call, like from_file() reloading the same file
        return FakeImageReference(image=Image.new("RGB", (4, 4), color=(1, 2, 3)))

    assert deep_equal(load(), load()) is True
    assert (
        deep_equal(
            load(), FakeImageReference(image=Image.new("RGB", (4, 4), color=(9, 9, 9)))
        )
        is False
    )

    # The same holds for a reference built straight over an array or tensor
    assert deep_equal(numpy.zeros((2, 2)), numpy.zeros((2, 2))) is True
    assert deep_equal(torch.zeros(3), torch.zeros(3)) is True
    assert deep_equal(torch.zeros(3), torch.ones(3)) is False


def test_deep_equal_is_false_when_comparison_raises_a_type_error():
    class Hostile:
        def __eq__(self, other):
            raise TypeError("no comparison for you")

    assert deep_equal({"x": Hostile()}, {"x": Hostile()}) is False


def test_step_cache_evicts_the_least_recently_used_entry_over_the_cap():
    """The cache holds realized media - unbounded growth would work against
    the very OOM avoidance release_unreferenced_results exists for."""
    cache = StepCache(max_entries=3)
    for name in ("a", "b", "c"):
        cache.put("w", {"name": name}, 1, FakeResult(name), "/out", True)

    # touch 'a' so 'b' becomes the least recently used
    assert cache.get("w", {"name": "a"}, 1, set(), "/out", True) is not None

    cache.put("w", {"name": "d"}, 1, FakeResult("d"), "/out", True)

    assert cache.get("w", {"name": "b"}, 1, set(), "/out", True) is None
    for name in ("a", "c", "d"):
        assert cache.get("w", {"name": name}, 1, set(), "/out", True) is not None


def test_step_cache_has_a_default_entry_cap():
    cache = StepCache()
    assert cache.max_entries == StepCache.DEFAULT_MAX_ENTRIES
    for i in range(StepCache.DEFAULT_MAX_ENTRIES + 5):
        cache.put("w", {"name": f"step{i}"}, 1, FakeResult(str(i)), "/out", True)

    assert len(cache._entries) == StepCache.DEFAULT_MAX_ENTRIES
    assert cache.get("w", {"name": "step0"}, 1, set(), "/out", True) is None
    assert cache.get("w", {"name": "step4"}, 1, set(), "/out", True) is None
    assert (
        cache.get(
            "w",
            {"name": f"step{StepCache.DEFAULT_MAX_ENTRIES}"},
            1,
            set(),
            "/out",
            True,
        )
        is not None
    )


def test_the_default_cap_fits_a_maximal_for_each_run():
    # A maximal for_each run over two groups plus fixed steps must fit, or a
    # run evicts its own earlier members before it finishes.
    assert StepCache.DEFAULT_MAX_ENTRIES >= 2 * MAX_FOR_EACH_ENTRIES + 8


def test_result_bytes_sums_array_frames_and_ignores_scalars():
    result = FakeResult("video", result_list=[{"videos": _frames(10), "fps": 24}])
    assert _result_bytes(result) == 10 * 64 * 64 * 3


def test_result_bytes_does_not_double_count_a_shared_object():
    # get_artifact_list's fitted-in-place audio can be referenced by more
    # than one artifact in the same result_list - the byte budget should
    # not charge for it twice
    audio = np.zeros(1000, dtype=np.float32)
    result = FakeResult("av", result_list=[{"audio": audio}, {"audio": audio}])
    assert _result_bytes(result) == audio.nbytes


def test_step_cache_evicts_retained_entries_over_the_byte_budget():
    """Every shot@ member of a for_each group is legitimately retained (the
    gather step genuinely reads all of them), but nothing bounded how much
    decoded media that retention pins resident once the run that needed it
    is done (#368) - the byte budget is the bound, on top of the entry cap."""
    frame_bytes = 64 * 64 * 3
    cache = StepCache(max_entries=128, max_retained_bytes=4 * frame_bytes)
    for name in ("shot@a", "shot@b", "shot@c"):
        result = FakeResult(name, result_list=[{"videos": _frames(2)}])
        cache.put("w", {"name": name}, 1, result, "/out", True)

    # 3 entries x 2 frames each = 6 frames worth, over the 4-frame budget -
    # the least recently used (shot@a) is evicted despite being well under
    # the entry-count cap
    assert cache.get("w", {"name": "shot@a"}, 1, set(), "/out", True) is None
    assert cache.get("w", {"name": "shot@b"}, 1, set(), "/out", True) is not None
    assert cache.get("w", {"name": "shot@c"}, 1, set(), "/out", True) is not None


def test_step_cache_has_a_default_byte_budget():
    cache = StepCache()
    assert cache.max_retained_bytes == StepCache.DEFAULT_MAX_RETAINED_BYTES


def test_step_cache_never_evicts_the_only_retained_entry_over_budget():
    cache = StepCache(max_retained_bytes=1)
    result = FakeResult("big", result_list=[{"videos": _frames(5)}])
    cache.put("w", {"name": "only"}, 1, result, "/out", True)

    assert cache.get("w", {"name": "only"}, 1, set(), "/out", True) is result


def test_step_cache_unretained_result_does_not_count_against_the_byte_budget():
    cache = StepCache(max_retained_bytes=1)
    heavy = FakeResult("heavy", result_list=[{"videos": _frames(5)}])
    cache.put("w", {"name": "unretained"}, 1, heavy, "/out", False)

    assert cache._retained_bytes == 0


def test_step_cache_clear():
    cache = StepCache()
    step_data = {"name": "gen", "pipeline": {"arguments": {"prompt": "a cat"}}}
    cache.put("w", step_data, 42, FakeResult("first"), "/out", True)

    cache.clear()

    assert cache.get("w", step_data, 42, set(), "/out", True) is None


def test_entries_are_scoped_to_the_workflow_id():
    """Saved files are named '{workflow_id}-{step}.{i}', so an entry keyed by
    the bare step name lets a different workflow hit and republish the other
    workflow's file paths while writing none of its own."""
    cache = StepCache()
    step_data = {"name": "main", "pipeline": {"arguments": {"prompt": "a cat"}}}
    result = FakeResult("first")
    cache.put("workflow_a", step_data, 42, result, "/out", True)

    assert cache.get("workflow_b", step_data, 42, set(), "/out", True) is None
    assert cache.get("workflow_a", step_data, 42, set(), "/out", True) is result


def test_miss_when_the_upstream_entry_changed_since_this_entry_was_stored():
    """An upstream that hit this run is not enough - the entry must have been
    computed from the upstream generation now in the cache. A run cancelled
    between A's put and B's leaves B stale against the new A."""
    cache = StepCache()
    a = {"name": "A", "pipeline": {"arguments": {"prompt": "one"}}}
    b = {"name": "B", "pipeline": {"arguments": {"image": "previous_result:A"}}}
    cache.put("w", a, 1, FakeResult("a1"), "/out", True)
    cache.put("w", b, 1, FakeResult("b1"), "/out", True)

    # A re-ran with changed inputs and was re-put; the run was cancelled
    # before B's put, so B's entry still describes the old A
    cache.put(
        "w",
        {**a, "pipeline": {"arguments": {"prompt": "two"}}},
        1,
        FakeResult("a2"),
        "/out",
        True,
    )

    assert cache.get("w", b, 1, {"A"}, "/out", True) is None


def test_hit_when_the_upstream_generation_still_matches():
    cache = StepCache()
    a = {"name": "A", "pipeline": {"arguments": {"prompt": "one"}}}
    b = {"name": "B", "pipeline": {"arguments": {"image": "previous_result:A"}}}
    cache.put("w", a, 1, FakeResult("a1"), "/out", True)
    result = FakeResult("b1")
    cache.put("w", b, 1, result, "/out", True)

    assert cache.get("w", b, 1, {"A"}, "/out", True) is result


def test_unretained_entry_stores_a_result_with_an_empty_result_list():
    """A result no later step reads is on disk already - keeping its decoded
    frames or latent tensors alive for the life of the cache is what
    release_unreferenced_results exists to avoid."""
    cache = StepCache()
    step_data = {"name": "gen", "pipeline": {"arguments": {"prompt": "a cat"}}}
    result = FakeResult("first")
    result.result_list = ["a decoded frame"]
    cache.put("w", step_data, 42, result, "/out", False)

    hit = cache.get("w", step_data, 42, set(), "/out", False)

    assert hit is not result
    assert hit.result_list == []
    assert hit.saved_files == result.saved_files
    assert result.result_list == ["a decoded frame"]


def test_unretained_entry_does_not_keep_the_artifacts_save_extracted():
    """The same rule, one layer down: Result memoizes get_artifact_list in
    _artifact_cache, which save() has already filled with the decoded frames
    and waveform - possibly still on the GPU. A shallow copy shares that dict,
    so emptying result_list released nothing at all for a step that saved."""
    cache = StepCache()
    step_data = {"name": "gen", "pipeline": {"arguments": {"prompt": "a cat"}}}
    result = FakeResult("first")
    result.result_list = ["a decoded frame"]
    frames = ["a decoded frame"]
    result._artifact_cache = {id(result.result_list): frames}
    cache.put("w", step_data, 42, result, "/out", False)

    hit = cache.get("w", step_data, 42, set(), "/out", False)

    assert hit._artifact_cache == {}
    # the original keeps its own - only the cached copy starts empty
    assert result._artifact_cache == {id(result.result_list): frames}


def test_retain_result_true_but_not_retainable_stores_without_result_list():
    """A chain step's save_segments cleans up its segment files during
    save(), before put() runs - Result.retainable turns False, and the entry
    must be stored the same stripped way as retain_result=False, whatever the
    caller passed."""

    class UnretainableResult(FakeResult):
        retainable = False

    cache = StepCache()
    step_data = {"name": "gen", "pipeline": {"arguments": {"prompt": "a cat"}}}
    result = UnretainableResult("first")
    result.result_list = ["a decoded frame"]

    cache.put("w", step_data, 42, result, "/out", True)

    # A downstream step that needs the result misses, exactly like an entry
    # stored with retain_result=False
    assert cache.get("w", step_data, 42, set(), "/out", True) is None

    hit = cache.get("w", step_data, 42, set(), "/out", False)
    assert hit is not None
    assert hit.result_list == []
    assert result.result_list == ["a decoded frame"]


def test_miss_when_this_run_needs_a_result_the_entry_did_not_retain():
    cache = StepCache()
    step_data = {"name": "gen", "pipeline": {"arguments": {"prompt": "a cat"}}}
    cache.put("w", step_data, 42, FakeResult("first"), "/out", False)

    assert cache.get("w", step_data, 42, set(), "/out", True) is None


def test_result_without_saved_files_raises_rather_than_hitting():
    """A result-like object with no saved_files must not silently pass the
    'every named file still exists' check."""
    cache = StepCache()
    step_data = {"name": "gen", "pipeline": {"arguments": {"prompt": "a cat"}}}

    class NoSavedFiles:
        result_list = []

    cache.put("w", step_data, 42, NoSavedFiles(), "/out", True)

    with pytest.raises(AttributeError):
        cache.get("w", step_data, 42, set(), "/out", True)


def test_reference_resolves_to_matches_a_name_or_a_property_of_it():
    assert reference_resolves_to("gen", "gen")
    assert reference_resolves_to("gen.mask", "gen")
    assert not reference_resolves_to("generate", "gen")
    assert not reference_resolves_to("gen", "gen.mask")


def test_normalized_downstream_true_when_a_later_step_normalizes_it():
    steps = [
        {"name": "write_song", "pipeline": {"arguments": {}}},
        {
            "name": "balanced",
            "task": {
                "command": "normalize_audio",
                "arguments": {"audio": "previous_result:write_song", "peak_dbfs": -3.0},
            },
        },
    ]
    assert normalized_downstream(steps, "write_song")


def test_normalized_downstream_false_when_only_a_non_normalizing_step_reads_it():
    """slice_audio reading the raw track for conditioning does not change
    what write_song's own written file sounds like (#286)."""
    steps = [
        {"name": "write_song", "pipeline": {"arguments": {}}},
        {
            "name": "slice",
            "task": {
                "command": "slice_audio",
                "arguments": {"audio": "previous_result:write_song"},
            },
        },
    ]
    assert not normalized_downstream(steps, "write_song")


def test_normalized_downstream_false_when_nothing_references_it():
    steps = [
        {"name": "write_song", "pipeline": {"arguments": {}}},
        {
            "name": "balanced",
            "task": {
                "command": "normalize_audio",
                "arguments": {"audio": "previous_result:other_step", "peak_dbfs": -3.0},
            },
        },
    ]
    assert not normalized_downstream(steps, "write_song")


# Every template's step_pipeline_keys, recorded at 1f94c2a0 - before
# pipeline identity moved from dw/workflow.py into dw/step_cache.py - by
# hashing each template's expanded_definition() (declared defaults folded,
# constants resolved, for_each expanded; not realize_args-realized, so a
# component_type is still its name). A pipeline's key names what is loaded
# and resident, and a worker compares this run's key against the last run's:
# a hash that moved would reload every resident model once and miss every
# step-cache entry that recorded a borrowed key. A template added since has
# no row and fails until one is recorded; a constant a diffusers upgrade
# changed is a row to regenerate, not a parity failure.
#
# Four rows were regenerated deliberately when a borrow chain became part
# of identity: the one step in each of base-and-refiner (main),
# ltx2/generative-upscale (upscaled), ltx2/refine-clip (refine) and
# ltx2/two-stage (upscale) reuses components, so its effective key hashes the
# own keys of its reuse closure (itself and its sources). Every step that
# reuses nothing kept its 1f94c2a0 hash.
#
# Four more were regenerated when #580 (9c708a12) moved embed-metadata,
# lora, prompt-weighting and step-caching from model to sequential offload:
# offload is part of how a pipeline is loaded, so its key moves with it.
#
# Every unquantized FLUX row (fourteen templates) and the Z-Image portrait
# steps of four minimax templates moved on 2026-10-10 when sequential offload
# left the catalog: FLUX streams its transformer block by block from pinned
# host memory, Z-Image takes model offload (docs/RECIPES_24GB.md).
#
# Nine minimax rows were regenerated when the T2VA/FL2VA templates moved from
# the 8-step turbo LoRAs to the 4-step v1.2 file (2026-10-10): the adapter and
# the scheduler shift were then part of how the pipeline is loaded.
#
# Thirty-eight rows across the minimax and ltx2 templates were regenerated
# when the key moved to the weights identity (2026-10-10): a LoRA's scale
# and alpha and a scheduler's shift are set in place on a warm pipeline, so
# they left the hash, and every step that states one moved. Thirty of them
# moved again the same day when an alpha's or a shift's presence (True,
# never its value) went back in: a hit cannot restore a checkpoint default,
# so dropping one has to reload.
#
# The H3 steps of the nineteen minimax templates that pin an attention backend
# moved when it defaulted to sparse instead of null (#931): the backend is part of
# the pipeline's identity, sparse_tau is not.
#
# ltx2/refine-clip (upscale, refine) and ltx2/two-stage (upscale) moved when
# the latent upsampler's component_type moved to its diffusers 0.43 home,
# diffusers.models.latent_upscaler (#1341): a worker reloads it once.
TEMPLATE_PIPELINE_KEYS = {
    "ace-step/music.json": {
        "generate_music": "2c410081490bde22381def02a2a4477f0876ff9d17e2c986d3b0f17ab86a1482"
    },
    "animatic.json": {},
    "assemble-and-score.json": {},
    "attention-processor.json": {
        "generate_with_sdpa": "8dc3e92052c445d5dbf20bf6e8b6fe91794cfa3772bb7366e2390889b4e99459"
    },
    "attribute-lines.json": {},
    "audio-trim-fade.json": {},
    "base-and-refiner.json": {
        "main": "384b0dccd2842b0c235b9d325e53e48bef5bc1b5150fd2e836f154d7dde32507",
        "sdxl_base": "5d64d980c2fb69c77b5547b8d8bd32d7de0e8e469ba7cc6ca73a60ad0e0b9058",
    },
    "best-of-n-to-video.json": {
        "still@0": "4e1fd3c983134c89fd764ab8635c410b08a14947fa5a34c372b6567fca12a4d3",
        "still@1": "4e1fd3c983134c89fd764ab8635c410b08a14947fa5a34c372b6567fca12a4d3",
        "still@2": "4e1fd3c983134c89fd764ab8635c410b08a14947fa5a34c372b6567fca12a4d3",
        "still@3": "4e1fd3c983134c89fd764ab8635c410b08a14947fa5a34c372b6567fca12a4d3",
    },
    "check-script.json": {},
    "community-pipeline.json": {
        "invert": "7013cd33f88d6c850c7775f0bdf6d7be74ef427bf6fdf34c3663ddd793028a25"
    },
    "compose-workflows.json": {},
    "consistent-set.json": {
        "base": "241e4cc77f00d837873d01e3ea9ec7105513af8362908d8229c740cbca997737",
        "first": "241e4cc77f00d837873d01e3ea9ec7105513af8362908d8229c740cbca997737",
        "second": "241e4cc77f00d837873d01e3ea9ec7105513af8362908d8229c740cbca997737",
        "third": "241e4cc77f00d837873d01e3ea9ec7105513af8362908d8229c740cbca997737",
    },
    "controlnet-component.json": {
        "main": "23e479d111c0c2883755e0d32ef48b686d89f8967b535524ed8c6cb6f863bb9d"
    },
    "controlnet.json": {
        "FluxCanny": "d5e1abfe8058ed9b2235c2b93aef6e155faaaedfc6cb3de849911fd577ea0f5b"
    },
    "depth-marigold.json": {
        "depth": "9338475d3fb48eab6e3dc8eb53cb07a916470906e338bb02a71e3ed0416a447b"
    },
    "describe-and-regenerate.json": {},
    "dissolve-between-shots.json": {},
    "embed-metadata.json": {
        "generate": "bfe2e09d70b6bf6e7799266cf735abd779e5a9e3c283b8287d962eab17d95425"
    },
    "expand-prompt.json": {},
    "face-drift-check.json": {},
    "flux3/image-edit.json": {
        "edit": "7538e376c40c6ebcca9ec9fccd707c2d7f40744b4428de6ce29d64792d960ca0"
    },
    "flux3/layout-boxes.json": {
        "layout_to_image": "af1014c287ace2f22907a6a91d05107d5874f22f6aeb066c58c639c0243d6a66"
    },
    "flux3/multi-reference.json": {
        "edit": "7538e376c40c6ebcca9ec9fccd707c2d7f40744b4428de6ce29d64792d960ca0"
    },
    "flux3/outpaint.json": {
        "edit": "87de46f55aec65c542e53d25d416269394ad8eec8e373ecd0af4f1ee818641ec"
    },
    "flux3/text-to-image.json": {
        "text_to_image": "af1014c287ace2f22907a6a91d05107d5874f22f6aeb066c58c639c0243d6a66"
    },
    # The VAE's enable_tiling is part of how the pipeline is loaded, so this key
    # is not text-to-image's (#1960)
    "flux3/typography.json": {
        "text_to_image": "7538e376c40c6ebcca9ec9fccd707c2d7f40744b4428de6ce29d64792d960ca0"
    },
    "flux3/upsample-then-generate.json": {
        "text_to_image": "af1014c287ace2f22907a6a91d05107d5874f22f6aeb066c58c639c0243d6a66"
    },
    "generate-speech.json": {},
    "narration-from-takes.json": {},
    "narration-long.json": {},
    "narration-retime.json": {},
    "split-takes.json": {},
    "check-narration.json": {},
    "image-edit.json": {
        "edit": "241e4cc77f00d837873d01e3ea9ec7105513af8362908d8229c740cbca997737"
    },
    "image-processors.json": {},
    "image-to-image.json": {
        "main": "d94c9c21dc83d4781a92dfda09ef657d142f1a62e6cef1a2f26edd87d14d6480"
    },
    "image-to-text.json": {},
    "image-variation.json": {
        "main": "1e30480fbe56f5c5c73f6f3f60876efceac5fbc2ecca4a3883e9e3a6b01dc876",
        "prior": "3253c892afe8ff8d02c464e2b175c519cfac4585fef0e9d2231683719db61a81",
    },
    "inpaint.json": {
        "fill": "8ece64de576884be947f5af07c5713b92d3a1e641035434ef805629f12ae8c77"
    },
    "interpolate-frames.json": {},
    "ip-adapter.json": {
        "main": "a67c769c0ee881e36aa15b62f8226a233c1e4b93542a8caaf5eab5715cb9f556"
    },
    "kandinsky6/generate-and-upscale.json": {
        "text_to_video": "3095873d2e63833c2e8c8048379035840694ca108309e544ff17a0722b4ee51a",
        "upscale": "838beb7eefde695da365c37927645fc388ab8feeaf8e1bc1695440cbd2b54fdd",
    },
    "kandinsky6/image-to-video.json": {
        "image_to_video": "3095873d2e63833c2e8c8048379035840694ca108309e544ff17a0722b4ee51a"
    },
    "kandinsky6/text-to-video.json": {
        "text_to_video": "3095873d2e63833c2e8c8048379035840694ca108309e544ff17a0722b4ee51a"
    },
    # Its own SR load since the repin to VSR 2.0 (#1937); generate-and-upscale stays on 1.0
    "kandinsky6/upscale-clip.json": {
        "upscale": "6e5f5cffdba9d92eaa7a5b09e2488545d94a612c7a972ffc70bd4ace102286c9"
    },
    "lora-styles.json": {
        "couple": "4ccc3e1cf80d2117f2be5a9b29c345a8d105cc901ef7f0e87330bd918d12c03b",
        "font-design": "430a83558b5a8e37726837e558c55aeca8b0d97c977a33ab3c022072fccece86",
        "home-decoration": "aa084137494a66c5ebbcb582451a439c46fb13a46ff18126ab3cf6718984aa71",
        "portrait-illustration": "af0647ee216ae5223ee690d49d38279d12394721bb03acf43f3e56e350544e02",
        "portrait-photography": "2abc410efe284258a9de41aa39bf5757e67dad6c120da66e3bcb77b4705c5acf",
        "ppt-templates": "5e599c25436980f20285584ab53a625342ea5a23cfd7ffa0916140cd419608ec",
        "sandstorm-visual-effect": "cfe11545ca180142a36773ecb86a8a0d9a879899ff55f7de5e23ff6d7e7a034f",
        "sparklers-visual-effect": "1ae7ca40cbd46a32ca6d0d396ed2882fb578f3b6b50ec21f429350176734ec65",
        "storyboard": "43728e3912d7dddffe8009e803c56c9b0885a9bc9ca524ad50df429dc11fcec7",
        "visual-identity-design": "ed6bb9742190c26d75bf5444ddff876a3198c66a8ee114f484c3b0f9298bb2ff",
    },
    "lora.json": {
        "txt2img": "04031c5e01597b46f9ceb50f717e036013d5f6e6a497ae3aaef585f7121bcf4e"
    },
    "ltx2/alpha-matte.json": {
        "matte": "5a04e525d8c8e42ca75d84515b9318c09cfd1f4e55b1dce8f5e7dcd4ae685357"
    },
    "ltx2/chained-segments.json": {
        "chained_image_to_video": "3a36def4e09fe10832bc1821c7cb6fd82d9e050ba149e5b6e7afa6ec66f60f68"
    },
    "ltx2/diffusion-decode.json": {
        "diffusion_decode": "127a7f5e3740bab50724eda1d06c465446cb4d47fb14868b82b8dc8c62ecdd37",
        "latents": "9c52ab1464a239a6e192ec36ffb4687b3dd61a66363886f38bb7ab5ceb83d638",
    },
    "ltx2/enhance-prompt.json": {
        "enhanced_image_to_video": "91126ea32e5fca936be3a03ddb4f1ec1488d95614b127730b6bb417a8dc5a93e"
    },
    "ltx2/extend-clip.json": {
        "extended": "7102a40f1655f06fd5173c45ea4989b877dc336221c4ab219fa0d0d9d845a69b",
        "opening": "9c52ab1464a239a6e192ec36ffb4687b3dd61a66363886f38bb7ab5ceb83d638",
    },
    "ltx2/face-repair.json": {
        "refine": "4b54a53f5c05de50d0b3094addf68b2d843135fdc02518b0ab02fb7e225b2552"
    },
    "ltx2/generative-upscale.json": {
        "low_resolution": "fab6e3ec8feb0909dc44660990636418bdccbbb045154e1a56b26f235435acf0",
        "upscaled": "0e3eeb97dc88f6a3ab74ea3cc6439fd266ade29d55459af400b905751777d2c3",
    },
    "ltx2/image-to-video.json": {
        "image_to_video": "3a36def4e09fe10832bc1821c7cb6fd82d9e050ba149e5b6e7afa6ec66f60f68"
    },
    "ltx2/keyframes.json": {
        "keyframes_to_video": "ea27aeb8d07376a1295ea2d102ddc61a8d64fa70aeae26e02f6f48e825a6d9ee"
    },
    "ltx2/reference-sheet.json": {
        "shot": "c3a7874569313ba50b184de0f22a52dc3f42f34fa5e53831c3586d948bf94372"
    },
    "ltx2/refine-clip.json": {
        "refine": "ef53cc602d55a8b2036b77cdd0bd6fef00d8c9e9c67fbbf8c6fb7ac8db8e1e78",
        "upscale": "108ca1acc56d30b99194ce36f7c773c7f72cd7ff028e2f7013d772fbea797aeb",
    },
    "ltx2/refine-in-place.json": {
        "refine": "4b54a53f5c05de50d0b3094addf68b2d843135fdc02518b0ab02fb7e225b2552"
    },
    "ltx2/restore-colorize.json": {
        "colorized": "e804709bcac668776c00b3ac58e13ae4024c67116c94e29c0a543005370277fb"
    },
    "ltx2/restore-deblur.json": {
        "restored": "676c6d3535647dca49d39838de6cf5962c1c817eefb4c750f73be169fd60aa78"
    },
    "ltx2/restore-decompression.json": {
        "restored": "ad261336e57932166606b7e3897163eb085ca8d85f6f855965b5def21950f581"
    },
    "ltx2/restore-long.json": {
        "restore@w0": "676c6d3535647dca49d39838de6cf5962c1c817eefb4c750f73be169fd60aa78",
        "restore@w1": "676c6d3535647dca49d39838de6cf5962c1c817eefb4c750f73be169fd60aa78",
        "restore@w2": "676c6d3535647dca49d39838de6cf5962c1c817eefb4c750f73be169fd60aa78",
    },
    "ltx2/text-to-video.json": {
        "text_to_video": "c4da9234234392f4df1a76b9d3ffb2cbff735540e278709da11e43f9b4bc7313"
    },
    "ltx2/two-stage.json": {
        "base": "21b2f1afafba342e7ca064bf431ddb00307a49bd1404eb3011c31b3d486cd239",
        "refine": "21b2f1afafba342e7ca064bf431ddb00307a49bd1404eb3011c31b3d486cd239",
        "upscale": "ad41af3095ee71e0e04d90e49affb916b743867dd50633b0e2cc254f49d88f60",
    },
    "ltx2/upscale-clip.json": {
        "upscaled": "94618b4210efdaaf17afda812fbcfd9566bdaba1220a5b2518b178a154a9677c"
    },
    # The audio pass loads no turbo LoRA, so its H3 key is its own (#1192)
    "minimax/add-sound.json": {
        "sound": "93827335f8bc9c15474c40054579240687ef3afa8217d1af13d09b6e952b685b"
    },
    "minimax/chain-matched-and-aligned.json": {
        "audio_aligned_chained_reference_to_video_audio": "ba9915580e6a8017d8c68efbddea776985d107222546f84cca18e319298243bf"
    },
    "minimax/chain-matched-to-audio.json": {
        "chained_reference_to_video_audio": "ba9915580e6a8017d8c68efbddea776985d107222546f84cca18e319298243bf"
    },
    "minimax/chain-video-continuity.json": {
        "chained_reference_to_video_audio": "ba9915580e6a8017d8c68efbddea776985d107222546f84cca18e319298243bf"
    },
    "minimax/chained-segments.json": {
        "chained_keyframe_to_video_audio": "0d1cd2532b5c19d97ba165ddb4c715c9ead5e05c2ab6ba4db9bb182e012ec4c0"
    },
    "minimax/narrated-take.json": {
        "take": "0959b31f34f2d8e8c8eb869d5389d7f89d1d7b7b06f219b1b51d9986c3ed51c5"
    },
    "minimax/turn-away-reset.json": {
        "turn_away": "0959b31f34f2d8e8c8eb869d5389d7f89d1d7b7b06f219b1b51d9986c3ed51c5",
        "bridge": "0959b31f34f2d8e8c8eb869d5389d7f89d1d7b7b06f219b1b51d9986c3ed51c5",
    },
    "minimax/h3-seam-pass.json": {
        "refine": "2a7fdf989a40500620fb03212502bbda8f52827f5fcd872b8fda182fab2fac77"
    },
    "minimax/repair-segment.json": {
        "repair": "0d1cd2532b5c19d97ba165ddb4c715c9ead5e05c2ab6ba4db9bb182e012ec4c0"
    },
    "minimax/composable-references.json": {
        "video_reference_to_video_audio": "ba9915580e6a8017d8c68efbddea776985d107222546f84cca18e319298243bf"
    },
    "minimax/dialogue-short.json": {
        "shot@cold_open": "ba9915580e6a8017d8c68efbddea776985d107222546f84cca18e319298243bf",
        "shot@deflect": "ba9915580e6a8017d8c68efbddea776985d107222546f84cca18e319298243bf",
        "shot@react": "ba9915580e6a8017d8c68efbddea776985d107222546f84cca18e319298243bf",
        "shot@button": "ba9915580e6a8017d8c68efbddea776985d107222546f84cca18e319298243bf",
        "shot@tag": "ba9915580e6a8017d8c68efbddea776985d107222546f84cca18e319298243bf",
    },
    "minimax/enhance-prompt-with-image.json": {
        "keyframe_to_video_audio": "0d1cd2532b5c19d97ba165ddb4c715c9ead5e05c2ab6ba4db9bb182e012ec4c0"
    },
    "minimax/enhance-prompt.json": {
        "text_to_video_audio": "2a7fdf989a40500620fb03212502bbda8f52827f5fcd872b8fda182fab2fac77"
    },
    "minimax/first-and-last-frame.json": {
        "first_and_last_frame_to_video_audio": "0d1cd2532b5c19d97ba165ddb4c715c9ead5e05c2ab6ba4db9bb182e012ec4c0"
    },
    "minimax/generated-subject-reference.json": {
        "reference_to_video_audio": "ba9915580e6a8017d8c68efbddea776985d107222546f84cca18e319298243bf",
    },
    "minimax/image-to-video.json": {
        "keyframe_to_video_audio": "0d1cd2532b5c19d97ba165ddb4c715c9ead5e05c2ab6ba4db9bb182e012ec4c0"
    },
    "minimax/last-frame-only.json": {
        "last_frame_to_video_audio": "0d1cd2532b5c19d97ba165ddb4c715c9ead5e05c2ab6ba4db9bb182e012ec4c0"
    },
    "minimax/music-video-cuts.json": {},
    "minimax/music-video.json": {
        "write_song": "1abd10e3c899fb5bbc490baa64467ed46d5005f78fa8f94bc777f3ddcaf81fb5",
        "shot@wide_open": "ba9915580e6a8017d8c68efbddea776985d107222546f84cca18e319298243bf",
        "shot@closeup": "ba9915580e6a8017d8c68efbddea776985d107222546f84cca18e319298243bf",
        "shot@room": "ba9915580e6a8017d8c68efbddea776985d107222546f84cca18e319298243bf",
        "shot@finale": "ba9915580e6a8017d8c68efbddea776985d107222546f84cca18e319298243bf",
    },
    "minimax/music.json": {
        "generate_music": "1abd10e3c899fb5bbc490baa64467ed46d5005f78fa8f94bc777f3ddcaf81fb5"
    },
    "minimax/music-long.json": {
        "generate_section@intro": "1abd10e3c899fb5bbc490baa64467ed46d5005f78fa8f94bc777f3ddcaf81fb5",
        "generate_section@chorus": "1abd10e3c899fb5bbc490baa64467ed46d5005f78fa8f94bc777f3ddcaf81fb5",
    },
    "minimax/reference-to-video.json": {
        "reference_to_video_audio": "ba9915580e6a8017d8c68efbddea776985d107222546f84cca18e319298243bf"
    },
    "minimax/replace-performer-cuts.json": {},
    "minimax/replace-performer.json": {
        "swap@cut-1": "ba9915580e6a8017d8c68efbddea776985d107222546f84cca18e319298243bf",
        "swap@cut-2": "ba9915580e6a8017d8c68efbddea776985d107222546f84cca18e319298243bf",
    },
    "minimax/face-repair.json": {
        "refine": "2a7fdf989a40500620fb03212502bbda8f52827f5fcd872b8fda182fab2fac77"
    },
    "minimax/face-repair-ref.json": {
        "refine": "26af47ee4084e9f0b84add510e2e0866249c0680fc1f3898a3115b7093f3528f"
    },
    "minimax/regional-edit.json": {
        "edit": "2a7fdf989a40500620fb03212502bbda8f52827f5fcd872b8fda182fab2fac77"
    },
    "minimax/shots-batch.json": {
        "shot@shot_1": "2a7fdf989a40500620fb03212502bbda8f52827f5fcd872b8fda182fab2fac77",
        "shot@shot_2": "2a7fdf989a40500620fb03212502bbda8f52827f5fcd872b8fda182fab2fac77",
        "shot@shot_3": "2a7fdf989a40500620fb03212502bbda8f52827f5fcd872b8fda182fab2fac77",
        "shot@shot_4": "2a7fdf989a40500620fb03212502bbda8f52827f5fcd872b8fda182fab2fac77",
        "shot@shot_5": "2a7fdf989a40500620fb03212502bbda8f52827f5fcd872b8fda182fab2fac77",
    },
    "minimax/storyboard.json": {
        "voyage": "9b0899c7c69c86106cdb39d8ba401ced9db175b31b31cb1e8e04440fc1d6801b",
    },
    "minimax/video-with-audio-768p.json": {
        "text_to_video_audio": "2a7fdf989a40500620fb03212502bbda8f52827f5fcd872b8fda182fab2fac77"
    },
    "minimax/video-with-audio.json": {
        "text_to_video_audio": "2a7fdf989a40500620fb03212502bbda8f52827f5fcd872b8fda182fab2fac77"
    },
    "minimax/voice-timbre-reference.json": {
        "reference_to_video_audio": "ba9915580e6a8017d8c68efbddea776985d107222546f84cca18e319298243bf"
    },
    "multi-image-reference.json": {
        "txt2img": "6e563b308f1508e0f24a660dcf25636774e2b70c4ccc723e8975421a7224b48d"
    },
    "outpaint.json": {
        "outpaint": "8ece64de576884be947f5af07c5713b92d3a1e641035434ef805629f12ae8c77"
    },
    "minimax-h3-image/multi-reference.json": {
        "multi_reference": "837e8e0f4989823775d05af1ce14c18b2edec9cfb9c32c7894a9a8fdeaf2b74b"
    },
    "minimax-h3-image/text-to-image.json": {
        "text_to_image": "837e8e0f4989823775d05af1ce14c18b2edec9cfb9c32c7894a9a8fdeaf2b74b"
    },
    "pika-h3/first-and-last-frame.json": {
        "first_and_last_frame_to_video_audio": "7af35d5951f5197222509c6447645ae2ccebc89526544cd45bf0898ce28e2904"
    },
    "pika-h3/reference-to-video.json": {
        "reference_to_video_audio": "0cb95dc5aa1da0005bb003359f084d7ea1b16e820809a42cafef6bfd50adf102"
    },
    "pika-h3/text-to-video.json": {
        "text_to_video_audio": "aed542a148ef71032b67465b7c9b053bfe11a7789025501598aa930c60e221e1"
    },
    "prompt-weighting.json": {
        "txt2img": "745df144eb83ac12caa01de34dc7238b8595b28b70db7c960f4d1c0366b2f2f4"
    },
    "qwen/transparent.json": {
        "main": "ccf1f3dcbc544e882885bddcc983995af6585d4d15231099fcdbe8b68cb59b06"
    },
    "qr-code.json": {
        "main": "29e6aa24618a4fa930946c49d30367670f652ab49fb7d653d77db74aecb19ad9"
    },
    "recenter-crop.json": {},
    "change-speed.json": {},
    "reverse-clip.json": {},
    "punch-in.json": {},
    "camera-shake.json": {},
    "relevel-clip.json": {},
    "layer-sounds.json": {},
    "mute-region.json": {},
    "room-bed.json": {},
    "remove-object.json": {},
    "restore-faces.json": {
        "generate": "8655c1f1635a7f9a1d3ce02a9cbf6f0f9e8b27130052d6e2758fcb7838270c14"
    },
    "segment-and-inpaint.json": {
        "inpaint": "8ece64de576884be947f5af07c5713b92d3a1e641035434ef805629f12ae8c77"
    },
    "matte-video.json": {},
    "composite-video.json": {},
    "segment-and-remove.json": {},
    "segment.json": {},
    "step-caching.json": {
        "txt2img": "3e3ea6a2cb1d2d1b1abaec9de159758b137ac0bcd3197a1bac0f7bbcead7ac24"
    },
    "sub-workflow.json": {},
    "surface-normals.json": {
        "normals": "e4236b2218a4e793c2c09489b9d6bd188c3038f6c7e8c8a016e49413db8c0fc1"
    },
    "text-to-image.json": {
        "main": "4e1fd3c983134c89fd764ab8635c410b08a14947fa5a34c372b6567fca12a4d3"
    },
    "preferred/text-to-image.json": {},
    "text-to-sound-effect.json": {},
    "transcribe-audio.json": {},
    "upscale-diffusion.json": {},
    "upscale-spandrel.json": {},
    "video-to-sound-effects.json": {},
    "voice-clone.json": {},
}

TEMPLATES_DIR = pathlib.Path(__file__).resolve().parents[1] / "workflows" / "templates"


@pytest.mark.parametrize(
    "template",
    sorted(
        p.relative_to(TEMPLATES_DIR).as_posix() for p in TEMPLATES_DIR.rglob("*.json")
    ),
)
def test_every_template_keeps_its_pipeline_keys(template, tmp_path):
    from dw.step_cache import step_pipeline_keys
    from dw.workflow import Workflow

    assert template in TEMPLATE_PIPELINE_KEYS, (
        f"{template} has no recorded keys - add its step_pipeline_keys row"
    )
    path = TEMPLATES_DIR / template
    workflow = Workflow(json.loads(path.read_text()), str(tmp_path), str(path))
    keys = step_pipeline_keys(workflow.expanded_definition()["steps"])
    assert keys == TEMPLATE_PIPELINE_KEYS[template]


def test_copy_containers_copies_exact_containers_and_shares_leaves():
    from collections import OrderedDict, namedtuple

    from dw.step_cache import copy_containers

    Pair = namedtuple("Pair", "a b")
    leaf = object()
    ordered = OrderedDict(x=[1])
    pair = Pair([1], [2])
    value = {"list": [leaf, (leaf, [leaf])], "ordered": ordered, "pair": pair}

    copied = copy_containers(value)

    assert copied == value
    assert copied is not value
    assert copied["list"] is not value["list"]
    assert type(copied["list"][1]) is tuple
    assert copied["list"][1][1] is not value["list"][1][1]
    assert copied["list"][0] is leaf and copied["list"][1][1][0] is leaf
    # A subclass keeps its type by being shared, never rebuilt as its base
    assert copied["ordered"] is ordered
    assert copied["pair"] is pair


def test_normalized_downstream_true_for_a_join_with_match_levels_set():
    """dialogue-short's shots are consumed by a concat_videos that levels
    them when match_levels is set (#671); with it null nothing resets them."""

    def steps(match_levels):
        return [
            {"name": "shot@a", "pipeline": {"arguments": {}}},
            {
                "name": "episode",
                "task": {
                    "command": "concat_videos",
                    "arguments": {
                        "videos": ["previous_result:shot@a"],
                        "match_levels": match_levels,
                    },
                },
            },
        ]

    assert normalized_downstream(steps("rms"), "shot@a")
    assert not normalized_downstream(steps(None), "shot@a")


def test_dialogue_short_shot_is_level_reset_with_variable_match_levels():
    """The real template passes `match_levels` as a variable; once expanded
    each shot is consumed by a leveling join, and the post-write check on
    the shot video stands down (#671). Null leaves it speaking."""
    import json

    from dw.audio_qc import written_peak_already_warned
    from dw.workflow import Workflow

    with open("workflows/templates/minimax/dialogue-short.json") as handle:
        definition = json.load(handle)
    shots = [
        {"name": n, "prompt": "p", "references": [], "num_frames": 124}
        for n in ("a", "b")
    ]

    def consumed(match_levels):
        definition["variables"]["shots"] = shots
        definition["variables"]["match_levels"] = match_levels
        steps = Workflow._expand(definition, definition["variables"])["steps"]
        index = next(i for i, s in enumerate(steps) if s["name"] == "shot@a")
        return normalized_downstream(steps[index + 1 :], "shot@a")

    assert consumed("rms")
    assert not consumed(None)
    assert written_peak_already_warned("video/mp4", True, False)
    assert not written_peak_already_warned("video/mp4", False, False)


def pair(name, video, audio):
    return {
        "name": name,
        "task": {
            "command": "pair_audio",
            "arguments": {
                "video": f"previous_result:{video}",
                "audio": f"previous_result:{audio}",
            },
        },
    }


def test_audio_replaced_downstream_true_when_pair_audio_takes_it_as_video():
    steps = [{"name": "other"}, pair("final", "edit", "score")]
    assert audio_replaced_downstream(steps, "edit")


def test_audio_replaced_downstream_false_when_it_is_the_audio_or_unread():
    steps = [pair("final", "edit", "score")]
    assert not audio_replaced_downstream(steps, "score")
    assert not audio_replaced_downstream(steps, "other")


def test_level_spread_warning_suppressed_when_audio_replaced(monkeypatch):
    """The real warn_on_level_spread, run under a context the way Step.run
    sets it: warns by default, silent when a pair_audio replaces the track."""
    from dw.events import RunContext, activate_context, deactivate_context
    from dw.tasks.joins import warn_on_level_spread

    loud = np.full(48000, 0.5, dtype=np.float32)
    quiet = np.full(48000, 0.01, dtype=np.float32)
    seen = []
    for replaced in (False, True):
        events = []
        context = RunContext(on_event=lambda e: events.append(e))
        context.audio_replaced_downstream = replaced
        token = activate_context(context)
        try:
            warn_on_level_spread([loud, quiet])
        finally:
            deactivate_context(token)
        seen.append(events)
    assert any("level_spread" in str(e) for e in seen[0])
    assert not any("level_spread" in str(e) for e in seen[1])


def _definition(**overrides):
    base = {
        "configuration": {"component_type": "FluxPipeline"},
        "from_pretrained_arguments": {"model_name": "black-forest-labs/FLUX.1-dev"},
        "loras": [
            {
                "model_name": "a/b",
                "weight_name": "x.safetensors",
                "scale": 1.0,
                "alpha": 16,
            },
        ],
        "scheduler": {"shift": 6.0},
        "audio_scheduler": {"shift": 3.0},
        "arguments": {"prompt": "p"},
    }
    base.update(overrides)
    return base


def test_lora_scale_and_alpha_do_not_change_the_pipeline_key():
    a = _definition()
    b = _definition(
        loras=[
            {
                "model_name": "a/b",
                "weight_name": "x.safetensors",
                "scale": 0.5,
                "alpha": 8,
            }
        ]
    )
    assert pipeline_cache_key(a) == pipeline_cache_key(b)


def test_scheduler_shift_does_not_change_the_pipeline_key():
    a = _definition()
    b = _definition(scheduler={"shift": 12.0}, audio_scheduler={"shift": 1.0})
    assert pipeline_cache_key(a) == pipeline_cache_key(b)


def test_lora_model_name_still_changes_the_pipeline_key():
    a = _definition()
    b = _definition(
        loras=[{"model_name": "a/c", "weight_name": "x.safetensors", "scale": 1.0}]
    )
    assert pipeline_cache_key(a) != pipeline_cache_key(b)


def test_scheduler_type_still_changes_the_pipeline_key():
    a = _definition(scheduler={"scheduler_type": "X", "shift": 6.0})
    b = _definition(scheduler={"scheduler_type": "Y", "shift": 6.0})
    assert pipeline_cache_key(a) != pipeline_cache_key(b)


def test_weights_identity_leaves_the_definition_untouched():
    definition = _definition()
    weights_identity(definition)
    assert definition["loras"][0]["scale"] == 1.0
    assert definition["scheduler"]["shift"] == 6.0


def test_lora_alpha_value_change_keeps_the_pipeline_key():
    a = _definition()
    b = _definition(
        loras=[{"model_name": "a/b", "weight_name": "x.safetensors", "alpha": 8}]
    )
    assert pipeline_cache_key(a) == pipeline_cache_key(b)


def test_lora_alpha_removed_changes_the_pipeline_key():
    """Nothing re-applies the checkpoint's own alpha on a hit, so dropping
    the override has to reload."""
    a = _definition()
    b = _definition(
        loras=[{"model_name": "a/b", "weight_name": "x.safetensors", "alpha": None}]
    )
    c = _definition(loras=[{"model_name": "a/b", "weight_name": "x.safetensors"}])
    assert pipeline_cache_key(a) != pipeline_cache_key(b)
    assert pipeline_cache_key(b) == pipeline_cache_key(c)


@pytest.mark.parametrize("scheduler", ["scheduler", "audio_scheduler"])
def test_scheduler_shift_removed_changes_the_pipeline_key(scheduler):
    a = _definition()
    b = _definition(**{scheduler: {"shift": None}})
    c = _definition(**{scheduler: {}})
    assert pipeline_cache_key(a) != pipeline_cache_key(b)
    assert pipeline_cache_key(b) == pipeline_cache_key(c)


def test_pipeline_definition_key_moves_with_runtime_settings():
    from dw.step_cache import pipeline_definition_key

    a = _definition()
    b = _definition(scheduler={"shift": 12.0})
    c = _definition(arguments={"prompt": "other"}, seed=7)
    assert pipeline_definition_key(a) != pipeline_definition_key(b)
    assert pipeline_definition_key(a) == pipeline_definition_key(c)


@pytest.mark.parametrize("name", ["dialogue-short", "music-video"])
def test_minimax_join_passes_match_levels_dbfs_through(name):
    """#836: the join's RMS target is an argument, not the fixed -20 that
    clip-holds every H3 shot."""
    path = pathlib.Path("workflows/templates/minimax") / f"{name}.json"
    definition = json.loads(path.read_text())
    assert definition["variables"]["match_levels_dbfs"] is None
    joins = [
        s["task"]["arguments"]
        for s in definition["steps"]
        if "match_levels" in s.get("task", {}).get("arguments", {})
    ]
    assert joins
    for args in joins:
        assert args["match_levels_dbfs"] == "variable:match_levels_dbfs"
