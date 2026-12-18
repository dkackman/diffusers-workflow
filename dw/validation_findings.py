"""Validation's findings: the one finding type, the registry entry, and the
one exception policy for every check (`run_checks`).

The request context the checks read, the registries themselves and the entry
points are in dw/validation.py, which re-exports these names.
"""

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable
from .type_helpers import one_import_at_a_time

if TYPE_CHECKING:
    from .validation import ValidationContext

logger = logging.getLogger("dw")


ERROR = "error"


WARNING = "warning"


INTERNAL = "internal"


# "path: message" - how a warning source spells a finding today
_WARNING_SEPARATOR = ": "


@dataclass(frozen=True)
class Finding:
    """One thing a check found. `kind` is the check's registry name, or
    `internal` when the check itself failed; `extra` carries any key a
    legacy error dict held beyond path and message (`variable`, #364)."""

    severity: str
    kind: str
    path: str | None
    message: str
    extra: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Check:
    """A registry entry: `run(context)` returns legacy error dicts or
    warning strings."""

    name: str
    run: Callable[["ValidationContext"], list]


def _finding(item, kind, severity):
    if isinstance(item, dict):
        extra = {k: v for k, v in item.items() if k not in ("path", "message")}
        return Finding(severity, kind, item.get("path"), item.get("message"), extra)
    text = str(item)
    path, separator, message = text.partition(_WARNING_SEPARATOR)
    if not separator:
        return Finding(severity, kind, None, text)
    return Finding(severity, kind, path, message)


def _internal(check, error, severity):
    """The finding a check that raised becomes. It names the exception's
    type only - its text may carry internals (a path, a value) and the log
    has it with the traceback."""
    failure = (
        f"check '{check.name}' failed ({type(error).__name__}) - "
        f"the server log has the detail"
    )
    if severity == ERROR:
        message = failure
    else:
        message = f"{INTERNAL}: {severity} {failure}"
    return Finding(severity, INTERNAL, None, message)


@one_import_at_a_time
def run_checks(context, checks, severity, *, loud=True):
    """Every check's findings, in registry order. A check that raises is
    logged with its traceback and becomes one `internal` finding of the
    pass's own severity; the checks after it still run.

    `loud=False` logs that traceback at DEBUG rather than ERROR - for a
    request already refused, where a check tripping over the arguments it
    was refused for is expected. The internal finding is the same."""
    findings = []
    for check in checks:
        try:
            items = check.run(context)
        except Exception as e:
            logger.log(
                logging.ERROR if loud else logging.DEBUG,
                "validation %s check '%s' failed",
                severity,
                check.name,
                exc_info=True,
            )
            findings.append(_internal(check, e, severity))
            continue
        findings.extend(_finding(item, check.name, severity) for item in items or [])
    return findings


def to_errors(findings):
    """Today's error shape: `{path, message}` plus whatever extra keys the
    finding carried, in that order."""
    return [
        {"path": f.path, "message": f.message, **f.extra}
        for f in findings
        if f.severity == ERROR
    ]


def to_warnings(findings):
    """Today's warning shape: `"path: message"`, or the bare message when
    the finding has no path."""
    return [
        f.message if f.path is None else f"{f.path}{_WARNING_SEPARATOR}{f.message}"
        for f in findings
        if f.severity == WARNING
    ]
