"""#2005: runtime.packages reports the sdnq version (None when absent)."""

from importlib.metadata import PackageNotFoundError

from dw.server import sysinfo


def test_sdnq_listed_in_packages():
    assert "sdnq" in sysinfo.runtime_info()["packages"]


def test_sdnq_version_reported(monkeypatch):
    def fake(name):
        if name == "sdnq":
            return "0.3.1"
        raise PackageNotFoundError(name)

    monkeypatch.setattr(sysinfo, "version", fake)
    pk = sysinfo.runtime_info()["packages"]
    assert pk["sdnq"] == "0.3.1"
    assert pk["peft"] is None
