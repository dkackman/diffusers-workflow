"""A full cleanup releases the tensors transformers memoizes on its model code
(#1800): SAM2's position embedding stayed on the card after the model was gone.
"""

import functools
import gc
import queue
import weakref

import pytest
import torch
from transformers.models.sam2.modeling_sam2 import Sam2SinePositionEmbedding
from transformers.models.sam2_video.modeling_sam2_video import (
    Sam2VideoPositionEmbeddingSine,
)

from dw import clear_library_tensor_caches
from dw.worker import WorkflowWorker


@pytest.fixture(autouse=True)
def _unfrozen_heap():
    # conftest freezes the heap before each test, which hides the already
    # imported caches from gc.get_objects(); a worker never freezes
    gc.unfreeze()


def _embedding(cls):
    """A weakref to the tensor the real decorated method just memoized."""
    result = cls.build_sine_position_embedding(
        torch.Size((1, 8, 4, 4)), "cpu", torch.float32, 4
    )
    first = result[0] if isinstance(result, tuple) else result
    return weakref.ref(first)


def test_sam2_position_embeddings_are_released():
    held = [
        _embedding(Sam2SinePositionEmbedding),
        _embedding(Sam2VideoPositionEmbeddingSine),
    ]
    gc.collect()
    assert all(ref() is not None for ref in held)

    assert clear_library_tensor_caches() >= 2

    gc.collect()
    assert all(ref() is None for ref in held)


def test_a_cache_outside_the_libraries_is_left_alone():
    @functools.lru_cache(maxsize=1)
    def ours():
        return object()

    kept = ours()
    clear_library_tensor_caches()

    assert ours() is kept


def test_a_full_cleanup_releases_them():
    held = _embedding(Sam2SinePositionEmbedding)
    worker = WorkflowWorker(queue.Queue(), queue.Queue(), "WARNING")

    worker._cleanup_all()

    assert held() is None
