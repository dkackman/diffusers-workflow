"""#2002: the cold-SDNQ host-RAM gate's key follows an update, and its
safetensors header read is capped."""

import importlib.metadata
import struct

import pytest

from dw import host_ram_declared, quantized_cache


def test_installed_versions_follow_an_update(monkeypatch):
    monkeypatch.setattr(importlib.metadata, "version", lambda package: "1.0")
    first = quantized_cache.installed_versions()
    monkeypatch.setattr(importlib.metadata, "version", lambda package: "2.0")
    assert quantized_cache.installed_versions() != first


def test_loaded_mb_refuses_an_oversized_header(tmp_path):
    weights = tmp_path / "w.safetensors"
    weights.write_bytes(struct.pack("<Q", 200_000_000) + b"{" * 64)
    with pytest.raises(ValueError, match="exceeds"):
        host_ram_declared._loaded_mb(tmp_path, [weights], "float16")
