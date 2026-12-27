"""A finished cut as a timeline with one named audio track per part of its sound.

The hand-made bundle of the DaVinci Resolve check (#2291, stage #2292;
`bench/records/2292-resolve-parts.md`). `export_timeline` writes the film's
picture and its finished mix; this keeps that picture track, leaves the mix
out, and lays each part's WAV on its own named track from the film's first
frame. A part shorter than the film is followed by a gap to the film's end;
of a longer one the timeline shows the film's length only.

    DW_ASSET_PATH=$DIR venv/bin/python bench/parts_timeline.py $DIR/film.mp4 \\
        --out $DIR/cut.otioz --shot caverns=0:175 --shot grazers=175:158 \\
        --part Shots=$DIR/shots.wav --part Score=$DIR/score.wav --gain-db -0.7

`export_timeline` reads a film only from a library it is told about, so
`DW_ASSET_PATH` names the folder the film is in.

`--gain-db` is the `gain_db` of the film's `normalize_audio` job event. The
parts are saved before that gain, so with it the script also reports how far
the summed parts are from the film's own sound.

Prints one JSON object: the tracks, each part's length and levels, the match.
"""

import argparse
import json
import math
import os
import sys

import numpy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from dw.media import decode_soundtrack  # noqa: E402
from dw.shots import shot_record  # noqa: E402
from dw.tasks import timeline_export as te  # noqa: E402


def parse_part(text):
    """`Name=path` as a pair."""
    name, _, path = text.partition("=")
    if not name or not path:
        raise argparse.ArgumentTypeError(f"{text!r} is not Name=path")
    return name, path


def parse_shot(text):
    """`name=start:frames` as a shot record."""
    name, _, span = text.rpartition("=")
    start, _, frames = span.partition(":")
    if not name or not start.isdigit() or not frames.isdigit():
        raise argparse.ArgumentTypeError(f"{text!r} is not name=start:frames")
    return shot_record(name, int(start), int(frames))


def whole_frames(samples, sample_rate, fps):
    """The frames `samples` cover. One sample of slack: a length rounded down
    to whole samples would otherwise lose the film's last frame."""
    return math.floor((samples + 1) * fps / sample_rate)


def parts_bundle(film, parts, shots=None, name="timeline"):
    """`film`'s picture track and one named audio track per part.

    Args:
        film: Path of the finished cut
        parts: `(track name, WAV path, samples, sample rate)` per part
        shots: Shot records, as `export_timeline` takes them
        name: The timeline's name
    """
    bundle = te.export_timeline(film, shots=shots, name=name)
    tracks = bundle.document["tracks"]["children"]
    picture = [track for track in tracks if track["kind"] == "Video"]
    spans = [item["source_range"]["duration"] for item in picture[0]["children"]]
    rate = spans[0]["rate"]
    total = sum(span["value"] for span in spans)

    sound = []
    for part, path, samples, sample_rate in parts:
        available = whole_frames(samples, sample_rate, rate)
        shown = min(available, total)
        if shown < 1:
            raise ValueError(f"part {part!r} is shorter than one frame")
        arcname = te._media_name(path, bundle.media)
        bundle.media[arcname] = path
        children = [te._clip(part, 0, shown, arcname, available, rate)]
        if shown < total:
            children.append(te._gap(total - shown, rate))
        track = te._track("Audio", children)
        track["name"] = part
        sound.append(track)
    bundle.document["tracks"]["children"] = picture + sound
    return bundle


def dbfs(value):
    return round(20 * math.log10(value), 2) if value > 0 else None


def levels(samples):
    return {
        "peak_dbfs": dbfs(float(numpy.abs(samples).max())),
        "rms_dbfs": dbfs(float(numpy.sqrt(numpy.mean(numpy.square(samples))))),
    }


def match_film(parts, film, gain_db):
    """How far the summed parts, raised by `gain_db`, are from the film's
    sound. Both are `(channels, samples)`; the shorter length is compared,
    and `best_gain_db` is the gain that would have fitted best."""
    length = min([film.shape[1]] + [part.shape[1] for part in parts])
    summed = sum(part[:, :length].astype(numpy.float64) for part in parts)
    heard = film[:, :length].astype(numpy.float64)
    raised = summed * 10 ** (gain_db / 20)
    energy = float((summed * summed).sum())
    best = float((summed * heard).sum()) / energy if energy else 0.0
    return {
        "samples_compared": length,
        "gain_db": gain_db,
        "best_gain_db": dbfs(best),
        "correlation": round(
            float(numpy.corrcoef(raised.ravel(), heard.ravel())[0, 1]), 6
        ),
        "film": levels(heard),
        "summed": levels(raised),
        "difference": levels(raised - heard),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("film")
    parser.add_argument("--out", required=True, help="the .otioz to write")
    parser.add_argument("--part", action="append", type=parse_part, required=True)
    parser.add_argument("--shot", action="append", type=parse_shot)
    parser.add_argument("--name", default="timeline")
    parser.add_argument("--gain-db", type=float)
    args = parser.parse_args()

    sounds = [(name, path, *decode_soundtrack(path)) for name, path in args.part]
    bundle = parts_bundle(
        args.film,
        [(name, path, wave.shape[1], rate) for name, path, wave, rate in sounds],
        shots=args.shot,
        name=args.name,
    )
    bundle.save(args.out)
    report = {
        "tracks": te.summarize_bundle(args.out)["tracks"],
        "parts": {
            name: {
                "samples": wave.shape[1],
                "sample_rate": rate,
                "seconds": round(wave.shape[1] / rate, 6),
                **levels(wave),
            }
            for name, _, wave, rate in sounds
        },
    }
    if args.gain_db is not None:
        film, film_rate = decode_soundtrack(args.film)
        if any(rate != film_rate for *_, rate in sounds):
            parser.error(f"a part's sample rate is not the film's ({film_rate})")
        report["match"] = match_film([s[2] for s in sounds], film, args.gain_db)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
