"""Every example workflow loads, validates, and points at files that exist.

The example workflows in workflows/ live in subfolders - templates/ (with
ltx2/ and minimax/ beneath it) and models/ - so discovery walks the tree
rather than listing one directory.

The reference check guards what subfolders put at risk: a workflow's path to
another workflow resolves against the referencing file's own directory, so
moving one file without the other silently breaks it. Schema validation does
not follow those references, and nothing else does either until the workflow
is actually run.
"""

import json
import os

import pytest

from dw.argument_media import is_media_reference
from dw.arguments import (
    fetch_constant,
    is_constant_reference,
    is_escaped,
)
from dw.kernel_availability import is_kernel_availability_fault
from dw.quantizer_requirements import missing_from_diffusers
from dw.type_helpers import NON_TYPE_KEYS, load_type_from_name
from dw.workflow import workflow_from_file

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKFLOWS_DIR = os.path.join(REPO_ROOT, "workflows")
BUILTIN_DIR = os.path.join(REPO_ROOT, "dw", "workflows")


def is_workflow_file(path):
    """Whether a JSON file under workflows/ is a workflow rather than data.

    A project keeps its own data beside its workflows - a list of prompts its
    script feeds in, for instance - and those are JSON arrays. A file that does
    not parse counts as a workflow, so a broken one fails a test rather than
    quietly dropping out of the run.
    """
    try:
        with open(path, encoding="utf-8") as file:
            return isinstance(json.load(file), dict)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return True


def get_example_files():
    """Every workflow JSON under the workflows tree, subfolders included.

    Paths are relative to the repository root - they are the test ids, and an
    absolute path makes for an unreadable one.
    """
    return sorted(
        os.path.relpath(path, REPO_ROOT)
        for path in (
            os.path.join(root, name)
            for root, _, files in os.walk(WORKFLOWS_DIR)
            for name in files
            if name.endswith(".json")
        )
        if is_workflow_file(path)
    )


def get_builtin_files():
    """The packaged workflows a 'builtin:' step names, relative as above."""
    return sorted(
        os.path.relpath(os.path.join(BUILTIN_DIR, name), REPO_ROOT)
        for name in os.listdir(BUILTIN_DIR)
        if name.endswith(".json")
    )


def workflow_references(definition):
    """The path of every sub-workflow a definition references, at any depth."""
    if isinstance(definition, dict):
        reference = definition.get("workflow")
        if isinstance(reference, dict) and isinstance(reference.get("path"), str):
            yield reference["path"]
        for value in definition.values():
            yield from workflow_references(value)
    elif isinstance(definition, list):
        for value in definition:
            yield from workflow_references(value)


def resolve_reference(path, base_dir, variables=None):
    """Where a sub-workflow path points, or None when only a run can tell.

    A 'variable:' path is followed to the variable's default when the workflow
    declares one - the shipped templates do, and a default that cannot be
    reached is exactly the kind of break this test exists to catch.
    """
    if path.startswith("variable:"):
        default = (variables or {}).get(path.removeprefix("variable:"))
        if not isinstance(default, str):
            return None  # supplied at run time
        path = default
    if path.startswith("preference:"):
        # The host picks the target; test_preference_defaults pins that every
        # ladder target is in the catalog
        return None
    if path.startswith("builtin:"):
        return os.path.join(BUILTIN_DIR, path.removeprefix("builtin:"))
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(base_dir, path))


@pytest.mark.parametrize("example_file", get_example_files())
def test_example_workflow(example_file):
    """Test that each example workflow file can be loaded and validates"""
    path = os.path.join(REPO_ROOT, example_file)
    try:
        workflow = workflow_from_file(path, ".")
        workflow.validate()
    except Exception as e:
        if is_kernel_availability_fault(str(e)):
            pytest.skip(f"{example_file} needs a kernel this box can't satisfy: {e}")
        pytest.fail(f"Example {example_file} failed validation: {str(e)}")


@pytest.mark.parametrize("example_file", get_example_files() + get_builtin_files())
def test_example_workflow_validates_untrusted(example_file, monkeypatch):
    """And validates on the posture a server actually runs on.

    conftest's autouse fixture trusts workflows for the whole suite, which
    would hide exactly the thing the location policy changed (#114-#117): a
    shipped workflow that names a media location outside the roots it is
    allowed to read would pass every other test here and fail on the box.
    Closing the step object (#118) is checked by the same pass, and so are the
    type names and dtypes (#409) and the task signatures (#141): validate()
    runs those checks, so they need no catalog sweep of their own.
    """
    from dw.trust import TRUST_WORKFLOWS_ENV_VAR

    monkeypatch.setenv(TRUST_WORKFLOWS_ENV_VAR, "0")
    path = os.path.join(REPO_ROOT, example_file)
    try:
        workflow = workflow_from_file(path, ".")
        workflow.validate()
    except Exception as e:
        if is_kernel_availability_fault(str(e)):
            pytest.skip(f"{example_file} needs a kernel this box can't satisfy: {e}")
        pytest.fail(f"Example {example_file} failed untrusted validation: {str(e)}")


@pytest.mark.parametrize("example_file", get_example_files())
def test_example_workflow_references_resolve(example_file):
    """Test that every sub-workflow an example references exists"""
    path = os.path.join(REPO_ROOT, example_file)
    with open(path, encoding="utf-8") as file:
        definition = json.load(file)

    for reference in workflow_references(definition):
        target = resolve_reference(
            reference, os.path.dirname(path), definition.get("variables")
        )
        if target is None:
            continue
        assert os.path.isfile(target), (
            f"{example_file} references '{reference}', which does not resolve "
            f"to a file ({os.path.normpath(target)})"
        )


def type_references(definition):
    """Every '*_type' value in a definition that names a type to load.

    Skips the keys that name a category rather than a type, the values escaped
    with {} for the same reason, the ones a run supplies, and the media
    references whose 'media_type' says what a file holds.
    """
    if isinstance(definition, dict):
        if is_media_reference(definition):
            return
        for key, value in definition.items():
            if (
                isinstance(value, str)
                and key.endswith("_type")
                and key not in NON_TYPE_KEYS
                and not is_escaped(value)
                and not value.startswith("variable:")
            ):
                yield key, value
            yield from type_references(value)
    elif isinstance(definition, list):
        for value in definition:
            yield from type_references(value)


@pytest.mark.parametrize("example_file", get_example_files())
def test_example_type_references_resolve(example_file):
    """Every type an example names is one the installed diffusers actually has.

    Schema validation cannot see this: a '*_type' is a string until a run loads
    it, so a class that moved, was renamed, or is only reachable by its full
    dotted path (LTX2LatentUpsamplerModel was not exported at the top level of
    diffusers before 0.43) fails after the first model has already loaded.
    """
    path = os.path.join(REPO_ROOT, example_file)
    with open(path, encoding="utf-8") as file:
        definition = json.load(file)

    for key, name in type_references(definition):
        if missing_from_diffusers(name):
            # Validation refuses this one with the release that has it
            continue
        try:
            load_type_from_name(name)
        except Exception as error:
            pytest.fail(
                f"{example_file} names '{name}' as its '{key}', which does not "
                f"load: {type(error).__name__}: {error}"
            )


def constant_references(definition):
    """Every 'constant:' value in a definition, wherever it appears."""
    if isinstance(definition, dict):
        for value in definition.values():
            yield from constant_references(value)
    elif isinstance(definition, list):
        for value in definition:
            yield from constant_references(value)
    elif is_constant_reference(definition):
        yield definition


@pytest.mark.parametrize("example_file", get_example_files())
def test_example_constant_references_resolve(example_file):
    """Every constant an example names is one the installed library declares.

    The point of referencing a constant instead of copying it is that the
    library stays the source of truth, which only holds if a constant that
    moved or was renamed fails here rather than mid-run.
    """
    path = os.path.join(REPO_ROOT, example_file)
    with open(path, encoding="utf-8") as file:
        definition = json.load(file)

    for reference in constant_references(definition):
        try:
            fetch_constant(reference)
        except Exception as error:
            pytest.fail(
                f"{example_file} names '{reference}', which does not resolve: "
                f"{type(error).__name__}: {error}"
            )
