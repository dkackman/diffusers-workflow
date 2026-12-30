"""A skill's intents index: one row per result someone wants, pointing at the
pattern that writes it, with the record that settled it held beside this test.

`plugins/dw/skills/<skill>/references/intents.md` holds a four-column table,
`intent | template | pattern | status`. The record behind each row is in
`tests/intents_evidence.json`, keyed by skill and then by the row's intent
text: an installed plugin carries no `bench/records/` or `docs/proposals/`, so
a path there is text its reader cannot open (#1779). The index is only worth
reading while its pointers resolve, so this pins them: the status is one of
three, every row has an evidence entry and every entry has a row, a confirmed
or refuted row's entry cites a record in the repo, every cited record exists,
and the pattern's file and heading exist. Every `bench/records/*.md` is cited
by some row's entry, or sits in `EXEMPT` with the reason it serves no family's
index: a record that lands owes its row and its entry in the same change
(`bench/README.md`, *Records*).
"""

import glob
import json
import os
import re

import pytest

from tests.test_examples import REPO_ROOT

SKILLS_DIR = os.path.join(REPO_ROOT, "plugins", "dw", "skills")
INDEXES = sorted(glob.glob(os.path.join(SKILLS_DIR, "*", "references", "intents.md")))

COLUMNS = ["intent", "template", "pattern", "status"]
EVIDENCE_FILE = os.path.join(REPO_ROOT, "tests", "intents_evidence.json")
with open(EVIDENCE_FILE, encoding="utf-8") as _handle:
    EVIDENCE = json.load(_handle)
STATUSES = {"confirmed", "refuted", "untested"}
RECORD = re.compile(r"`((?:bench/records|docs/proposals)/[^`]+)`")
PATTERN = re.compile(r"^`([^`]+\.md)`\s*§\s*(\S.*)$")
TEMPLATE = re.compile(r"^`((?:templates|models)/[A-Za-z0-9_./-]+)`$")
HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$")

BENCH_RECORDS = sorted(glob.glob(os.path.join(REPO_ROOT, "bench", "records", "*.md")))

# A bench record no index row cites, and why. Each serves neither an H3 nor an
# LTX-2.5 result, or is the bench's own infrastructure.
EXEMPT = {
    "2250-steppe-h3.md": "an engine-question probe with no template: Steppe against today's H3 upscale and refine; its look verdict is Don's and pending on #2250 (#2266)",
    "ltx-image-crf.md": "a start-image compression probe with no template change; its blind verdict is Don's and pending, and #2186's close-out owns any skill change (stage 1, #2197)",
    "cast-lora-klein.md": "an engine-question probe: does a trained Klein character LoRA beat reference-only identity; its verdict feeds #2040's plan v2, which owns any skill change (#2044)",
    "reference-size-ref2va.md": "a ref2va reference-size probe with no template change; no arm passed its gate, so #2089 changed no reference size (stage S1, #2100)",
    "reframe-2087.md": "a LoRA load check with no template yet: it picks S3's configuration, and #2087's later stages own any skill change (S2, #2096)",
    "aitoolkit-lora-load.md": "an engine-question probe across Klein, LTX-2.5 and H3: does an ai-toolkit-saved LoRA load; its verdict settles #2040 stage 2, which owns any skill change (#2042)",
    "h3-gguf.md": "an engine-question probe: GGUF ref2va fails its first forward, so no intent changes; Don closed the probe on it (#2014 Q5 (a), #2031)",
    "h3-comfy-int8.md": "an engine-question probe with no template change; Don passed its look and sound, and #2334's later stages own any template or skill change (stage A, #2338)",
    "seam-flash.md": "an engine-question measurement with no template; its verdict settles #1833's plan (stage A, #1834)",
    "h3-image.md": "MiniMax H3-Image stills: a family with no intents index",
    "h3-image-ostris-vae.md": "MiniMax H3-Image stills (no intents index): a VAE A/B Don judged no visible win, so #1782 shipped nothing",
    "longcat-avatar.md": "LongCat avatar: a family with no intents index",
    "face-encode-floor.md": "infrastructure: the face-score encode floor every face margin must clear",
    "noise-floor.md": "infrastructure: the bench's seed and rerun floors that verdicts are read against",
    "determinism.md": "infrastructure: the server's cuDNN and TF32 settings for reproducible reruns",
    "for-don.md": "a digest of Don's open checks and answers; each result is cited at its own record",
    "h3-hybrid.md": "an engine experiment with no template; its look verdict is Don's and pending (#1441)",
    "h3-audio-encode-context.md": "an engine-question probe with no template; its verdict (bar not met) settles #1516 stage A's gate (#1544)",
    "vanish-anything.md": "a probe with no template: whether the H3 Vanish-Anything LoRA loads, fits and removes on one clip; #2277 stage 2 and a later plan own any skill change (#2283)",
    "viggle-remake.md": "a probe with no template yet: its runs gate #2017 stage A, and a later stage owns the skill pointer (#2032)",
    "temporal-flicker.md": "a CPU bench probe with no task or template yet; it gates #1747 stage B, which owns the skill pointer (#1749)",
    "encode-cadence.md": "a CPU encode probe with no template; it settles #1748 stage A's confirmed/not-confirmed line, and stage B would own any skill pointer (#1752)",
    "held-frames.md": "a corpus probe with no template; its verdict settles #1527 stage A's gate (#1551)",
    "sol-h3-vae.md": "an engine-question probe with no template; its verdict settles #1574's build-or-not (#1583)",
    "hybrid-windows.md": "a flag-gated engine experiment with no template; its walk verdict is Don's and pending, and it settles #1188's S4-or-not (#1571)",
    "h3-dmad.md": "a LoRA probe stopped at its load check (0 tensors mapped); it settles no intent row, only that DMAD isn't adopted (#1584)",
    "side-by-side-canvas.md": "a bench probe with no template; its verdict settles #1870's re-plan (stage 1, #1875)",
    "texture-growth.md": "a CPU bench probe with no template; its verdict settles #1878's gate (stage 1, #1924)",
    "reference-leak.md": "a CPU corpus probe with no template; its verdict (no pixel margin) settles #1942's plan v2 (stage A, #1944)",
    "h3-effect-embeddings.md": "an out-of-engine probe with no template; its gate settles #1983's build-or-not (stage 1, #1987)",
    "h3-reference-token-drop.md": "an out-of-engine probe with no template; its gate settles #1989's build-or-not (#1990, re-measured by #2264)",
    "temporal-reference-bias.md": "an MCP probe with no template; its stop rule settles #1988's build-or-not (stage A, #1993)",
    "klein-edit-drift.md": "an MCP and CPU probe with no template change; its gate settles #1992's build-or-not (stage A, #1994)",
    "turbo-fusion.md": "a LoRA bench stopped at its load check (0 of 1089 keys loadable); it settles no intent row, only that Fusion isn't adopted (#1951)",
    "start-still-eye-distance.md": "a CPU corpus probe with no template; its verdict (too few broken faces for either model) settles #2187 (stage 1, #2196)",
    "matting.md": "a bench probe with no template; its record and Don's taste verdict settle #2011's build-or-not (stage A, #2026)",
    "2019-taomate-refvsr.md": "an upscaler bench stopped at its load gate (4 unexpected keys); it settles no intent row, and Don's ruling settles #2019's build-or-not (stage 1, #2037)",
    "ernie-image-turbo.md": "an MCP probe with no template; its gate failed, which settles #2117's build-or-not (stage A, #2120)",
    "audio8-reference-length.md": "the design and gate of a voice-clone probe, for a model with no intents index; its result (no length won, no guidance change) is in audio.md (#2191, #2192)",
    "zimage-seed-variety.md": "a Z-Image Turbo look probe, a family with no intents index; Don's verdict settles whether #2183 changes any guidance (stage 1, #2193)",
    "hidden-transitions.md": "a CPU corpus probe with no template; its gate (no kind passes) settles what #2234's stage 2 can ship (stage 1, #2240)",
    "transnet-probe.md": "a CPU corpus probe with no template; its gate (neither dissolves nor wipes pass) settles #2278's build-or-not (stage 1, #2285)",
    "blockout-ref2va.md": "an MCP probe with no template; its counts missed the gate and Don accepted arm C as an optional technique, which minimax-h3's references/blockout.md carries (#2089, S8, #2286)",
    "face-performance-ref2va.md": "an MCP probe with no template; its gate settles whether #2203's prompt pattern gets a plan (stage 1, #2214)",
    "2245-upscale-seams.md": "an upscaler seam measurement with no template change; whether its steps are visible is Don's call, and it feeds #2245's plan v2 (stage 1, #2258)",
    "2292-resolve-parts.md": "a hand-made timeline for a DaVinci Resolve import check, no model and no template; Don chose instructions only, which long-form's references/run-and-repair.md carries (#2291, stages #2292 and #2297)",
    "klein-outpaint.md": "an MCP and CPU probe with no template change; its measure failed its check, so Don's eye settles #2325's build-or-not (stage A, #2336)",
}


def _cells(line):
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def table_rows(path):
    """(line number, cells) for each body row of the file's table."""
    lines = open(path, encoding="utf-8").read().splitlines()
    rows, header_seen = [], False
    for number, line in enumerate(lines, 1):
        if not line.lstrip().startswith("|"):
            continue
        cells = _cells(line)
        if not header_seen:
            assert cells == COLUMNS, (
                f"{path}:{number}: header is {cells}, expected {COLUMNS}"
            )
            header_seen = True
            continue
        if all(set(cell) <= set("-: ") for cell in cells):
            continue
        rows.append((number, cells))
    assert header_seen, f"{path}: no intents table"
    return rows


def headings(path):
    with open(path, encoding="utf-8") as handle:
        return {match.group(1) for match in map(HEADING.match, handle) if match}


def skill_of(path):
    return os.path.basename(os.path.dirname(os.path.dirname(path)))


def evidence_of(path, cells):
    """The evidence entry for a row, or "" when the file holds none."""
    return EVIDENCE.get(skill_of(path), {}).get(cells[0], "")


def row_name(path, number, cells):
    skill = skill_of(path)
    return f"{skill} intents.md:{number} ({cells[0][:60]!r})"


ROWS = [(path, number, cells) for path in INDEXES for number, cells in table_rows(path)]
ROW_IDS = [row_name(*row) for row in ROWS]


CITED = {
    os.path.basename(record)
    for path, _number, cells in ROWS
    for record in RECORD.findall(evidence_of(path, cells))
    if record.startswith("bench/records/")
}


@pytest.mark.parametrize("skill", ["minimax-h3", "ltx-2.5"])
def test_an_index_exists(skill):
    path = os.path.join(SKILLS_DIR, skill, "references", "intents.md")
    assert path in INDEXES, f"{skill} has no references/intents.md"
    assert any(row[0] == path for row in ROWS), f"the {skill} intents index has no rows"


@pytest.mark.parametrize(
    "record", BENCH_RECORDS, ids=[os.path.basename(r) for r in BENCH_RECORDS]
)
def test_every_bench_record_is_cited(record):
    name = os.path.basename(record)
    if name in EXEMPT:
        return
    assert name in CITED, (
        f"bench/records/{name} is cited by no intents row's evidence: add the row "
        "its verdict settles to a family's references/intents.md and its entry to "
        "tests/intents_evidence.json, or exempt it in EXEMPT with a one-line reason"
    )


@pytest.mark.parametrize("name,reason", sorted(EXEMPT.items()))
def test_exempt_record_exists_with_a_reason(name, reason):
    assert reason.strip(), f"EXEMPT entry {name} has no reason"
    assert os.path.isfile(os.path.join(REPO_ROOT, "bench", "records", name)), (
        f"EXEMPT names bench/records/{name}, which does not exist"
    )
    assert name not in CITED, (
        f"bench/records/{name} is cited by an intents row's evidence; drop it from EXEMPT"
    )


@pytest.mark.parametrize("path,number,cells", ROWS, ids=ROW_IDS)
def test_row_shape_and_status(path, number, cells):
    name = row_name(path, number, cells)
    assert len(cells) == len(COLUMNS), (
        f"{name}: {len(cells)} columns, expected {len(COLUMNS)}"
    )
    assert cells[0], f"{name}: no intent"
    assert cells[3] in STATUSES, (
        f"{name}: status {cells[3]!r} is not one of {sorted(STATUSES)}"
    )
    template = cells[1]
    if template and template != "any":
        match = TEMPLATE.match(template)
        assert match, (
            f"{name}: template {template!r} is not one backticked catalog name"
        )
        target = os.path.join(REPO_ROOT, "workflows", match.group(1) + ".json")
        assert os.path.isfile(target), (
            f"{name}: template {match.group(1)} is not in workflows/"
        )


@pytest.mark.parametrize("path,number,cells", ROWS, ids=ROW_IDS)
def test_row_evidence_resolves(path, number, cells):
    name = row_name(path, number, cells)
    skill_evidence = EVIDENCE.get(skill_of(path), {})
    assert cells[0] in skill_evidence, (
        f"{name}: no entry in tests/intents_evidence.json under {skill_of(path)!r}; "
        "the key is the row's intent text, exactly"
    )
    records = RECORD.findall(skill_evidence[cells[0]])
    if cells[3] in ("confirmed", "refuted"):
        assert records, (
            f"{name}: a {cells[3]} row's evidence cites a `bench/records/` or "
            "`docs/proposals/` path; an issue-only result is untested"
        )
    for record in records:
        assert os.path.isfile(os.path.join(REPO_ROOT, record)), (
            f"{name}: {record} does not exist"
        )


@pytest.mark.parametrize("path,number,cells", ROWS, ids=ROW_IDS)
def test_row_pattern_heading_exists(path, number, cells):
    name = row_name(path, number, cells)
    match = PATTERN.match(cells[2])
    assert match, f"{name}: pattern {cells[2]!r} is not `file.md` § heading"
    relative, heading = match.groups()
    skill_dir = os.path.dirname(os.path.dirname(path))
    candidates = [os.path.join(skill_dir, relative), os.path.join(SKILLS_DIR, relative)]
    found = next((c for c in candidates if os.path.isfile(c)), None)
    assert found, (
        f"{name}: pattern file {relative} is in neither the skill nor plugins/dw/skills/"
    )
    assert heading in headings(found), f"{name}: {relative} has no heading {heading!r}"


def test_every_evidence_entry_has_its_row():
    """An entry whose row was reworded or removed is a record nothing points at."""
    intents = {(skill_of(path), cells[0]) for path, _number, cells in ROWS}
    orphans = [
        f"{skill}: {intent!r}"
        for skill, entries in EVIDENCE.items()
        for intent in entries
        if (skill, intent) not in intents
    ]
    assert not orphans, (
        "tests/intents_evidence.json holds entries no intents.md row matches: "
        + "; ".join(orphans)
    )


@pytest.mark.parametrize("path", INDEXES, ids=[skill_of(p) for p in INDEXES])
def test_the_shipped_index_names_no_repo_record(path):
    """The record path is the maintainer's; the installed reader cannot open it."""
    text = open(path, encoding="utf-8").read()
    assert not RECORD.search(text), (
        f"{path} cites a repo record: move it to tests/intents_evidence.json"
    )
