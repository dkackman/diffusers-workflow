"""Linking the dw plugin's skills into `~/.agents/skills`, for clients that have no dw plugin.

Codex CLI and Gemini CLI read that directory by default, and Hermes Agent when its
`skills.external_dirs` names it (checked against each one's skills docs). Each skill is
one symlink to the copy that came with this dw, so an update needs no second copy.
Setup records each link it made and removes only those still pointing where it left
them; a skill of the same name that is someone else's is reported and left alone.

Not on Windows, where a symlink needs a privilege a normal account lacks: there the
skills are copied by hand (docs/HARNESSES.md).
"""

import os
import sys
from pathlib import Path

from dw.setup_state import Manifest, SetupError

KIND = "skill"
# The CLIENTS rows whose docs say they read ~/.agents/skills
READERS = ("codex", "gemini", "hermes")


def skills_dir() -> Path:
    return Path.home() / ".agents" / "skills"


def source_dir() -> Path:
    """The skills beside this dw: the plugin's own in a checkout, else the copy
    build_dist.sh puts in the package. The checkout wins, as for the guides."""
    package = Path(__file__).resolve().parent
    checkout = package.parent / "plugins" / "dw" / "skills"
    return checkout if checkout.is_dir() else package / "skills"


def _available() -> dict[str, Path]:
    root = source_dir()
    return {p.parent.name: p.parent for p in sorted(root.glob("*/SKILL.md"))}


def _still_ours(detail: dict) -> bool:
    link = Path(detail["path"])
    return link.is_symlink() and os.readlink(link) == detail["target"]


def link_skills(manifest: Manifest, platform: str = sys.platform) -> str:
    """Link every dw skill, dropping links to skills this dw no longer has."""
    if platform == "win32":
        return "skipped on Windows; copy them by hand (docs/HARNESSES.md)"
    available = _available()
    if not available:
        raise SetupError(f"no dw skills at {source_dir()}")
    recorded = {e["key"]: e["detail"] for e in manifest.entries(KIND)}
    taken = []
    try:
        for name in recorded.keys() - available.keys():
            _drop(manifest, name, recorded[name])
        skills_dir().mkdir(parents=True, exist_ok=True)
        for name, target in available.items():
            link = skills_dir() / name
            if name in recorded and _still_ours(recorded[name]):
                if recorded[name] == {"path": str(link), "target": str(target)}:
                    continue
                _drop(manifest, name, recorded[name])
            if os.path.lexists(link):
                manifest.forget(KIND, name)
                if link.resolve() != target.resolve():
                    taken.append(name)
                continue
            link.symlink_to(target, target_is_directory=True)
            manifest.record(KIND, name, {"path": str(link), "target": str(target)})
    except OSError as e:
        raise SetupError(f"cannot link the dw skills: {e}") from e
    finally:
        manifest.save()
    done = f"{len(available) - len(taken)} dw skills in {skills_dir()}"
    if taken:
        done += f"; not setup's, left as they are: {', '.join(taken)}"
    return done


def _drop(manifest: Manifest, name: str, detail: dict) -> bool:
    ours = _still_ours(detail)
    if ours:
        Path(detail["path"]).unlink()
    manifest.forget(KIND, name)
    return ours


def unlink_skills(manifest: Manifest) -> str:
    """Remove the links setup made that still point where it left them."""
    try:
        removed = sum(
            _drop(manifest, e["key"], e["detail"]) for e in manifest.entries(KIND)
        )
    except OSError as e:
        raise SetupError(f"cannot remove a dw skill link: {e}") from e
    finally:
        manifest.save()
    return f"removed {removed} dw skill links from {skills_dir()}"
