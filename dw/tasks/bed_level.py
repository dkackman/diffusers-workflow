"""loop_audio's level target: a bed gained to an RMS level, not by a multiplier.

A bed's own loudness depends on where it came from. A slice of the cut's room
tone sits near -60 dBFS; a bed generated with text-to-sound-effect runs 7-25 dB
hot. A fixed `bed_gain` multiplier means something different for each, so
assemble-and-score's `bed_dbfs` names the level instead, and `loop_audio`'s
`rms_dbfs` reaches it (#1967).

The level is read the way find_loop_bed reads a candidate (`dsp.binned_rms_dbfs`,
RMS over 50 ms bins), so `-60` means the same in both places. It is measured
once, on the looped bed, and the bed is gained by the difference: the loop's
crossfades can move a correlated source's level by most of a dB, so reading
the bed itself is what puts it on the target. Two rules hold the gain back:

- the bed's peak is never pushed above BED_PEAK_CEILING_DBFS; a gain that
  would is held there, with a `bed_level_capped` warning naming the level the
  bed did reach;
- a digitally silent bed (its source was silent) has no level to move, so it is returned as it
  came, with a `bed_silent` warning, not an error - a silent bed under a mix
  changes nothing.
"""

from .. import dsp
from ..events import emit_log, emit_warning

COMMAND = "loop_audio"

# The highest peak a levelled bed is allowed: room tone gained this far is
# already far louder than any bed, and the margin keeps a hot generated bed
# from clipping before the mix's own normalize
BED_PEAK_CEILING_DBFS = -1.0


def level_bed(bed, sample_rate, rms_dbfs):
    """`bed` (channels, samples) gained so its binned RMS lands on
    `rms_dbfs`, capped at the peak ceiling; `bed` unchanged when silent.
    Emits `bed_level_capped` or `bed_silent` when either rule held."""
    measured = dsp.binned_rms_dbfs(bed, sample_rate)
    if measured is None:
        emit_warning(
            f"{COMMAND}: the bed is digital silence, so it has no level "
            f"to bring to rms_dbfs {rms_dbfs:g}; it is returned unchanged and "
            "adds nothing to a mix. Pass a source with room tone in it.",
            kind="bed_silent",
            command=COMMAND,
            rms_dbfs=rms_dbfs,
        )
        return bed
    gain_db = rms_dbfs - measured
    peak = dsp.level_dbfs(bed, "peak")
    if peak is not None and peak + gain_db > BED_PEAK_CEILING_DBFS:
        capped_db = BED_PEAK_CEILING_DBFS - peak
        reached = measured + capped_db
        emit_warning(
            f"{COMMAND}: gaining the bed from {measured:.1f} to {rms_dbfs:g} "
            f"dBFS RMS would put its peak at {peak + gain_db:.1f} dBFS, so the "
            f"gain is held at {capped_db:+.1f} dB (peak "
            f"{BED_PEAK_CEILING_DBFS:g} dBFS) and the bed sits at "
            f"{reached:.1f} dBFS RMS. A bed this loud is no longer room tone; "
            "lower rms_dbfs, or use a source with an even level.",
            kind="bed_level_capped",
            command=COMMAND,
            rms_dbfs=rms_dbfs,
            measured_dbfs=round(measured, 2),
            reached_dbfs=round(reached, 2),
            gain_db=round(capped_db, 2),
        )
        gain_db = capped_db
    emit_log(
        f"{COMMAND}: bed levelled from {measured:.1f} to "
        f"{measured + gain_db:.1f} dBFS RMS ({gain_db:+.1f} dB)",
        command=COMMAND,
        measured_dbfs=round(measured, 2),
        gain_db=round(gain_db, 2),
    )
    return (bed * 10.0 ** (gain_db / 20.0)).astype(bed.dtype, copy=False)
