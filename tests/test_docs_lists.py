"""The short lists a reader starts from name what is really there: MCP.md's
at-a-glance table holds every registered MCP tool, TASKS.md's every registered
task command, each once, and workflows/README.md links files that exist and
quotes the minutes their catalog entries declare."""

import json
import re
from collections import Counter
from pathlib import Path

import dw.tasks.task  # noqa: F401 - importing it fills the registry
from dw.tasks.registry import _COMMAND_REGISTRY
from tests.test_mcp_server import EXPECTED_TOOLS

REPO = Path(__file__).resolve().parents[1]
LINK = re.compile(r"\]\(([^)#]+)(?:#[^)]*)?\)")


def _listed(doc, header):
    """The backticked names in the second column of the table under `header`."""
    text = (REPO / "docs" / doc).read_text(encoding="utf-8")
    table = text[text.index(header) :].split("\n\n", 1)[0]
    rows = table.splitlines()[2:]
    return Counter(
        name for row in rows for name in re.findall(r"`(\w+)`", row.split("|")[2])
    )


def test_the_tool_table_names_every_registered_tool_once():
    assert _listed("MCP.md", "| To | Tools |") == Counter(set(EXPECTED_TOOLS))


def test_the_task_table_names_every_registered_command_once():
    assert _listed("TASKS.md", "| For | Commands |") == Counter(set(_COMMAND_REGISTRY))


def test_the_workflow_list_links_exist():
    text = (REPO / "workflows" / "README.md").read_text(encoding="utf-8")
    links = [link for link in LINK.findall(text) if not link.startswith("http")]
    missing = [link for link in links if not (REPO / "workflows" / link).exists()]
    assert links and not missing, missing


def _minutes(path):
    """The RTX 3090 minutes a workflow's catalog entry declares, or None."""
    cost = json.loads(path.read_text(encoding="utf-8")).get("cost") or []
    return next((c["minutes"] for c in cost if c.get("name") == "RTX 3090"), None)


def test_the_workflow_list_quotes_the_catalogs_minutes():
    text = (REPO / "workflows" / "README.md").read_text(encoding="utf-8")
    wrong = []
    for row in re.findall(r"^\| (?!To \||---).*\|$", text, re.M):
        _, _, workflows, minutes, _ = row.split("|")
        links = LINK.findall(workflows)
        stated = [part.strip() for part in minutes.split(",")]
        if stated == [""]:
            stated = ["-"] * len(links)
        declared = [_minutes(REPO / "workflows" / link) for link in links]
        for link, said, real in zip(links, stated, declared, strict=True):
            if (
                said == "-"
                if real is None
                else said != "-" and abs(float(said) - real) < 0.05
            ):
                continue
            wrong.append((link, said, real))
    assert not wrong, wrong
