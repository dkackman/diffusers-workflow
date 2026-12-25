"""What a workflow's `chain` block says about its own length, checks, retries
and early stop, read for the cost estimate.

Pure readers over the definition and the caller's arguments; `dw/cost_scaling.py`
turns what they return into minutes and re-exports them.
"""

from . import references

# The declared drivers that set how many segments a chain runs; the count
# itself is the chain's own to tell (`chain_segment_count`), so a figure
# measured per segment scales by it
CHAIN_LENGTH_DRIVERS = ("segments", "duration_seconds")


def _resolved(value, variables):
    """`value` with a `variable:` reference read from `variables`."""
    name = references.ref_name(references.VARIABLE, value)
    return variables.get(name) if name is not None else value


def _chain_blocks(node):
    """Every (chain block, arguments) pair under `node`: a dict holding a
    `chain` beside its `arguments`."""
    if isinstance(node, dict):
        if isinstance(node.get("chain"), dict):
            yield node["chain"], node.get("arguments") or {}
        for value in node.values():
            yield from _chain_blocks(value)
    elif isinstance(node, list):
        for value in node:
            yield from _chain_blocks(value)


def _chain_segments(definition, variables):
    """The segments the workflow's chain runs at `variables`, or None when
    there is no single chain or its count cannot be told."""
    from .pipeline_processors.chain_config import chain_segment_count

    blocks = list(_chain_blocks(definition.get("steps")))
    if len(blocks) != 1:
        return None
    chain, arguments = blocks[0]
    chain = {key: _resolved(value, variables) for key, value in chain.items()}
    arguments = {key: _resolved(value, variables) for key, value in arguments.items()}
    return chain_segment_count(chain, arguments)


def _chain_retries(definition, variables):
    """The re-rolls a checked segment of the workflow's one chain may take
    at `variables`: its `retries` with `check` on, else 0."""
    blocks = list(_chain_blocks(definition.get("steps")))
    if len(blocks) != 1:
        return 0
    chain = blocks[0][0]
    check = _resolved(chain.get("check"), variables)
    retries = _resolved(chain.get("retries", 0), variables)
    if not (check is True or isinstance(check, dict)):
        return 0
    if isinstance(retries, bool) or not isinstance(retries, int):
        return 0
    return max(0, retries)


def _chain_checks_audio(definition, variables):
    """Whether the workflow's one checked chain measures its generated audio
    from segment 1 on (#1221): the floor is on (`check` true, or an object
    whose `audio_dbfs_min` is not null) and the audio is not held - no
    `match_audio`, no step `hold_audio` (a guide carrying its audio holds
    only its head trim, so it is measured).
    The estimate cannot see whether the pipeline makes audio at all, so it
    assumes one that can does, as the worst case. The rule is the run's own,
    `chain_config.chain_checks_segment_1`, asked at `variables`."""
    from .pipeline_processors.chain_config import chain_checks_segment_1

    blocks = list(_chain_blocks(definition.get("steps")))
    if len(blocks) != 1:
        return False
    chain, arguments = blocks[0]
    chain = {key: _resolved(value, variables) for key, value in chain.items()}
    if isinstance(chain.get("check"), dict):
        chain["check"] = {
            key: _resolved(value, variables) for key, value in chain["check"].items()
        }
    arguments = {key: _resolved(value, variables) for key, value in arguments.items()}
    return chain_checks_segment_1(chain, arguments)


def _chain_checks_words(definition, variables):
    """Whether the workflow's one checked chain runs the words measure
    (#1262): `check` an object whose `words_similarity_min` is not null, the
    audio not held. The rule is the run's own,
    `chain_config.chain_checks_words`, asked at `variables`."""
    from .pipeline_processors.chain_config import chain_checks_words

    blocks = list(_chain_blocks(definition.get("steps")))
    if len(blocks) != 1:
        return False
    chain, arguments = blocks[0]
    chain = {key: _resolved(value, variables) for key, value in chain.items()}
    if isinstance(chain.get("check"), dict):
        chain["check"] = {
            key: _resolved(value, variables) for key, value in chain["check"].items()
        }
    arguments = {key: _resolved(value, variables) for key, value in arguments.items()}
    return chain_checks_words(chain, arguments)


def _is_literal_text(value):
    """Whether `value` is text the estimate can read a `<d>` from as it
    stands: a string that is no reference and holds no `{...}` substitution."""
    return (
        isinstance(value, str)
        and not references.is_ref(references.DEFERRED, value)
        and "{" not in value
    )


def _chain_lined_segments(definition, variables, kept, segments):
    """How many of segments kept..segments-1 the words measure checks: those
    with a line, as the run's `chain_config.segment_line` reads it. A segment
    whose line source the estimate cannot read as it stands (a reference, a
    substitution) is counted as having one - the worst case."""
    from .pipeline_processors.chain_config import segment_line

    chain, arguments = list(_chain_blocks(definition.get("steps")))[0]
    lines = _resolved(chain.get("lines"), variables)
    prompts = _resolved(chain.get("prompts"), variables)
    prompt = _resolved(arguments.get("prompt"), variables)
    if isinstance(lines, list) and lines:
        if not all(isinstance(line, str) for line in lines):
            return segments - kept
    elif prompts is not None:
        if not (
            isinstance(prompts, list)
            and prompts
            and all(_is_literal_text(p) for p in prompts)
        ):
            return segments - kept
    elif not _is_literal_text(prompt):
        return segments - kept
    return sum(
        1
        for index in range(kept, segments)
        if segment_line(lines, prompts, prompt, index) is not None
    )


def _chain_kept(definition, variables):
    """(kept, unscaled) for the workflow's one chain at `variables`: the
    segments its `resume_from` keeps (`chain_resume.kept_count`), and the
    plan note when it names a file that does not resolve yet, so the figure
    is priced for every segment. A step that fans out over previous_result
    renders an iteration that finished in full (`chain_resume.load`), so a
    complete set there keeps nothing."""
    blocks = list(_chain_blocks(definition.get("steps")))
    if len(blocks) != 1:
        return 0, []
    value = _resolved(blocks[0][0].get("resume_from"), variables)
    if value is None:
        return 0, []
    from .pipeline_processors.chain_resume import (
        FANOUT_COMPLETE_NOTE,
        FANOUT_NOTE,
        UNRESOLVED_NOTE,
        kept_count,
    )

    kept = kept_count({"resume_from": value})
    if not kept:
        return kept, [UNRESOLVED_NOTE]
    fans_out = any(
        True
        for _ in references.iter_previous_result_references(
            blocks[0][1], descend_into_from=False
        )
    )
    if not fans_out:
        return kept, []
    segments = _chain_segments(definition, variables)
    if segments and kept >= segments:
        return 0, [FANOUT_COMPLETE_NOTE]
    return kept, [FANOUT_NOTE]


# The estimate's note when a chain's stop_after does not resolve at validate
STOP_AFTER_UNRESOLVED_NOTE = (
    "priced for the whole take; stop_after is not resolvable at validate"
)


def _chain_stop_after(definition, variables):
    """(k, unscaled) for the workflow's one chain at `variables`: its
    `stop_after` as a whole number (a digit string read as one, as the run
    reads it - `chain_rules.stop_after_value`), None when absent, null or
    not resolvable, with the plan note for the last, so the take is priced
    whole."""
    from .pipeline_processors.chain_rules import stop_after_value

    blocks = list(_chain_blocks(definition.get("steps")))
    if len(blocks) != 1:
        return None, []
    value = _resolved(blocks[0][0].get("stop_after"), variables)
    if value is None:
        return None, []
    stop = stop_after_value(value)
    if isinstance(stop, bool) or not isinstance(stop, int) or stop < 1:
        return None, [STOP_AFTER_UNRESOLVED_NOTE]
    return stop, []


def matched_chain(definition, variables):
    """Whether the workflow's one chain takes its length from its
    `match_audio` track at `variables`, so its segment count is the run's to
    find and unknown at validate."""
    blocks = list(_chain_blocks(definition.get("steps")))
    return (
        len(blocks) == 1
        and bool(_resolved(blocks[0][0].get("match_audio"), variables))
        and not _chain_segments(definition, variables)
    )


def _chain_check_variables(chain):
    """(check, retries): the variable each of a chain block's two is read
    from, None for one that is not a variable."""
    return tuple(
        references.ref_name(references.VARIABLE, chain.get(key))
        for key in ("check", "retries")
    )


def _unchecked_arguments(definition, arguments):
    """`arguments` with the one chain's `check` off and its `retries` 0, or
    None when the chain's `check` is not a variable an argument can turn
    off (a literal `check` has no unchecked twin to price)."""
    blocks = list(_chain_blocks(definition.get("steps")))
    if len(blocks) != 1:
        return None
    check, retries = _chain_check_variables(blocks[0][0])
    if check is None:
        return None
    twin = {**(arguments or {}), check: False}
    if retries is not None:
        twin[retries] = 0
    return twin
