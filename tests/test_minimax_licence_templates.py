"""Every catalog workflow that loads a MiniMax H3-family checkpoint says so (#2020).

The MiniMax H3 and H3-Image community licences grant use only outside the EU,
the UK, the Republic of Korea and the US (§V.4, Outputs included), and
Pika-H3-Flex ships the H3 licence. A client that sees only the catalog reads
that from the template's description, so each one ends with the licence
sentence. The rule is keyed off the repos a workflow's steps load, so a new
H3 or Pika template that forgets the sentence fails here.

- loads MiniMaxAI/MiniMax-H3-Image: the H3-Image sentence, read verbatim from
  models/minimax-h3-image.json so the two can't drift;
- otherwise loads MiniMaxAI/MiniMax-H3 or Pika-Labs/Pika-H3-Flex: the H3
  sentence (the "(via Pika-H3-Flex)" variant for Pika);
- loads none of them (Music3 only, or composes its H3 child): neither.

The sentence is the description's last, so the derived `summary` (its first
sentence) is what it was before.
"""

import json
from pathlib import Path

import pytest

from dw.server.catalog_shape import derive_catalog_metadata

ROOT = Path(__file__).resolve().parent.parent
SCAN_DIRS = (ROOT / "workflows" / "templates", ROOT / "dw" / "workflows")
MODEL_ENTRY = ROOT / "workflows" / "models" / "minimax-h3-image.json"

H3_REPO = "MiniMaxAI/MiniMax-H3"
H3_IMAGE_REPO = "MiniMaxAI/MiniMax-H3-Image"
PIKA_REPO = "Pika-Labs/Pika-H3-Flex"
MUSIC3_REPO = "MiniMaxAI/MiniMax-Music3"

H3_SENTENCE = (
    "Licensed under the MiniMax H3 Community License, which grants use only "
    "outside the European Union, the United Kingdom, the Republic of Korea and "
    "the United States (its §V.4 covers Outputs too); read it before use."
)
PIKA_SENTENCE = H3_SENTENCE.replace(
    "Community License,", "Community License (via Pika-H3-Flex),", 1
)


def _h3_image_sentence():
    description = json.loads(MODEL_ENTRY.read_text(encoding="utf-8"))["description"]
    start = description.index("Licensed under the MiniMax-H3-Image Community License")
    return description[start:]


H3_IMAGE_SENTENCE = _h3_image_sentence()
ALL_SENTENCES = (H3_SENTENCE, PIKA_SENTENCE, H3_IMAGE_SENTENCE)


def _strings(node):
    if isinstance(node, dict):
        for value in node.values():
            yield from _strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from _strings(value)
    elif isinstance(node, str):
        yield node


def _step_repos(definition):
    """The exact repo ids the steps name (prose that mentions a repo doesn't count)."""
    named = set(_strings(definition.get("steps", [])))
    return {r for r in (H3_REPO, H3_IMAGE_REPO, PIKA_REPO, MUSIC3_REPO) if r in named}


def _expected_sentence(repos):
    if H3_IMAGE_REPO in repos:
        return H3_IMAGE_SENTENCE
    if PIKA_REPO in repos:
        return PIKA_SENTENCE
    if H3_REPO in repos:
        return H3_SENTENCE
    return None


def _catalog():
    for base in SCAN_DIRS:
        for path in sorted(base.rglob("*.json")):
            definition = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(definition, dict):
                yield path.relative_to(ROOT).as_posix(), definition


CATALOG = dict(_catalog())
LICENSED = {
    name: _expected_sentence(_step_repos(d))
    for name, d in CATALOG.items()
    if _expected_sentence(_step_repos(d))
}


def test_canonical_sentences():
    assert H3_IMAGE_SENTENCE.endswith("read it before use.")
    for sentence in ALL_SENTENCES:
        for territory in (
            "European Union",
            "United Kingdom",
            "Republic of Korea",
            "United States",
            "§V.4 covers Outputs",
        ):
            assert territory in sentence
    assert "US$1M" in H3_IMAGE_SENTENCE and "hosted service" in H3_IMAGE_SENTENCE
    assert "US$1M" not in H3_SENTENCE and "hosted service" not in H3_SENTENCE


def test_the_licensed_set_is_the_plans():
    # 28 minimax/ H3 templates (27 in #2020 plan v1, face-repair-ref in #2288),
    # 3 pika-h3/, 2 minimax-h3-image/.
    by_sentence = {
        s: sorted(n for n, v in LICENSED.items() if v == s) for s in ALL_SENTENCES
    }
    assert len(by_sentence[H3_SENTENCE]) == 28
    assert all(
        n.startswith("workflows/templates/minimax/") for n in by_sentence[H3_SENTENCE]
    )
    assert by_sentence[PIKA_SENTENCE] == [
        f"workflows/templates/pika-h3/{n}.json"
        for n in ("first-and-last-frame", "reference-to-video", "text-to-video")
    ]
    assert by_sentence[H3_IMAGE_SENTENCE] == [
        f"workflows/templates/minimax-h3-image/{n}.json"
        for n in ("multi-reference", "text-to-image")
    ]


@pytest.mark.parametrize("name", sorted(LICENSED))
def test_licensed_description_ends_with_its_sentence(name):
    description = CATALOG[name]["description"]
    sentence = LICENSED[name]
    assert description.endswith(" " + sentence), name
    # Exactly one licence sentence, and not another family's.
    assert sum(description.count(s) for s in ALL_SENTENCES) == 1, name


@pytest.mark.parametrize("name", sorted(LICENSED))
def test_summary_is_not_the_licence(name):
    definition = CATALOG[name]
    sentence = LICENSED[name]
    before = dict(
        definition, description=definition["description"][: -len(sentence) - 1]
    )
    summary = derive_catalog_metadata(definition)["summary"]
    assert summary == derive_catalog_metadata(before)["summary"], name
    assert "Licensed under" not in summary, name


@pytest.mark.parametrize("name", sorted(n for n in CATALOG if n not in LICENSED))
def test_unlicensed_workflow_carries_no_sentence(name):
    description = CATALOG[name].get("description", "")
    assert "Community License" not in description, name


@pytest.mark.parametrize(
    "name",
    [
        "workflows/templates/minimax/music.json",
        "workflows/templates/minimax/music-long.json",
    ],
)
def test_music3_only_templates_are_unlicensed(name):
    assert _step_repos(CATALOG[name]) == {MUSIC3_REPO}
    assert name not in LICENSED


@pytest.mark.parametrize("name", sorted(LICENSED))
def test_licensed_workflow_declares_its_license(name):
    # The `license` key a plan quotes is the sentence the description ends with.
    definition = CATALOG[name]
    assert definition.get("license") == LICENSED[name], name
    assert definition["description"].endswith(" " + definition["license"]), name


def test_model_entry_declares_its_license():
    definition = json.loads(MODEL_ENTRY.read_text(encoding="utf-8"))
    assert definition.get("license") == H3_IMAGE_SENTENCE
    assert definition["description"].endswith(definition["license"])


@pytest.mark.parametrize("name", sorted(n for n in CATALOG if n not in LICENSED))
def test_unlicensed_workflow_declares_no_minimax_license(name):
    # Another family's licence is its own (flux3/outpaint, #2348)
    assert "MiniMax" not in CATALOG[name].get("license", ""), name
