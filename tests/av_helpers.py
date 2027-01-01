"""Watching what the engine does with a PyAV container. PyAV's own classes
cannot be patched (immutable since 19.2), so a test wraps what `av.open`
returns: every read in the engine goes through that name."""

from contextlib import contextmanager
from unittest import mock

import av


class ContainerProxy:
    """An input container that passes everything on; a subclass overrides the
    method its test is about."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __enter__(self):
        self._inner.__enter__()
        return self

    def __exit__(self, *exc):
        return self._inner.__exit__(*exc)


@contextmanager
def opened_as(proxy):
    """Every container opened for reading is `proxy(container)`."""
    real_open = av.open

    def opening(*args, **kwargs):
        container = real_open(*args, **kwargs)
        if isinstance(container, (av.container.InputContainer, ContainerProxy)):
            return proxy(container)
        return container

    with mock.patch.object(av, "open", opening):
        yield


class Decodes:
    """How often `decode` was asked for, and the frames it gave."""

    def __init__(self):
        self.calls = 0
        self.frames = 0


@contextmanager
def counted_decodes():
    """The `Decodes` of every container opened inside the block."""
    counted = Decodes()

    class Counting(ContainerProxy):
        def decode(self, *args, **kwargs):
            counted.calls += 1
            return self._counted(self._inner.decode(*args, **kwargs))

        def _counted(self, frames):
            for frame in frames:
                counted.frames += 1
                yield frame

    with opened_as(Counting):
        yield counted
