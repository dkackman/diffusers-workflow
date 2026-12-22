"""check_script's compact per-line summary, for the job's manifest (#2082).

The full answer (dw/tasks/script_check.py) is the step's JSON file, read with
MCP's `get_output_text`. Reading it costs a call per check; this summary rides
on the step's manifest entry as `check` instead, beside `selected` and
`timing`, so `get_job` and `wait_for_job` carry it with no extra call.
`record_step` (dw/workflow_run.py) writes whatever `Result.check` holds; the
handler sets it by returning a `Checked` (dw/media_types.py). Any other task
answering findings per line can return the same shape (#1842).

Shape: the counts, then `lines` - one row per expected line, in order:
`{line, shot, start, end, score, finding}`. `line` is the line's index, as
the file's findings name it in `at.line`; `start`/`end` are seconds, null
when nothing was heard for the line; `score` is its similarity, null when it
was never transcribed; `finding` is the rule of the line's first finding in
the file's (time) order, null when it has none. Past `LINES_CAP` lines the
rows are left out and `lines_truncated` is true: the counts still cover every
line, and the file has the rows.
"""

LINES_CAP = 40


def _first_finding_by_line(findings):
    """{line index: rule of its first finding} - findings are in time order."""
    first = {}
    for found in findings:
        line = (found.get("at") or {}).get("line")
        if isinstance(line, int) and line not in first:
            first[line] = found.get("rule")
    return first


def line_summary(answer):
    """The manifest `check` block for a check_script answer."""
    lines = answer.get("lines") or []
    findings = answer.get("findings") or []
    first = _first_finding_by_line(findings)
    by_rule = {}
    for found in findings:
        rule = found.get("rule")
        by_rule[rule] = by_rule.get(rule, 0) + 1
    heard = sum(1 for entry in lines if entry.get("start") is not None)
    summary = {
        "lines_total": len(lines),
        "lines_heard": heard,
        "lines_unheard": len(lines) - heard,
        "lines_flagged": sum(1 for index in range(len(lines)) if index in first),
        "findings": len(findings),
        "findings_by_rule": by_rule,
    }
    if len(lines) > LINES_CAP:
        summary["lines_truncated"] = True
        return summary
    summary["lines"] = [
        {
            "line": index,
            "shot": entry.get("shot"),
            "start": entry.get("start"),
            "end": entry.get("end"),
            "score": entry.get("similarity"),
            "finding": first.get(index),
        }
        for index, entry in enumerate(lines)
    ]
    return summary
