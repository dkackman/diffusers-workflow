"""Is a refined take still in step with its source? (#2249 stage 1, #2265)

    python bench/refine_strength.py SOURCE.mp4 ARM.mp4 [ARM.mp4 ...]
        [--speaker-left-of X]

Whole picture, on 336x192 grey thumbnails: the arm's mean frame-to-frame
change over the source's, the correlation of the two per frame and the lag
(+-6 frames) where it peaks, the pixel-by-pixel correlation of the changes,
and how often the source frame an arm's frame most resembles (+-4) is its own.

With `--speaker-left-of X`, the speaker's mouth as well: the largest face
whose centre is left of X, boxed on the SOURCE's frames, and the same boxes
read on every clip, so a detector that boxes an arm a pixel off cannot move
the number. `mouth` is the arm's mouth motion against the source's; `sound` is
each clip's mouth motion against the source's loudness, as
`dw/tasks/lip_sync.py` scores it. Record: bench/records/refine-strength-2249.md.
"""

import argparse
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dw.tasks import lip_sync  # noqa: E402

THUMBNAIL = (336, 192)
MOTION_LAGS = 6
FRAME_REACH = 4
SOUND_LAGS = 24
# A profile's two mouth corners can nearly meet: never a box narrower than this
MIN_MOUTH = 24


def frames(path):
    with av.open(path) as clip:
        return [f.to_ndarray(format="rgb24") for f in clip.decode(video=0)]


def thumbnails(clip):
    return np.stack(
        [
            np.asarray(
                Image.fromarray(f).convert("L").resize(THUMBNAIL, Image.BOX),
                np.float32,
            )
            for f in clip
        ]
    )


def correlation(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def motion_row(source, arm):
    change, arm_change = np.diff(source, axis=0), np.diff(arm, axis=0)
    motion = np.abs(change).mean((1, 2))
    arm_motion = np.abs(arm_change).mean((1, 2))
    lags = lip_sync._lag_correlations(motion, arm_motion, MOTION_LAGS)
    same = [
        min(
            range(-FRAME_REACH, FRAME_REACH + 1),
            key=lambda k: np.abs(arm[i] - source[i + k]).mean(),
        )
        == 0
        for i in range(FRAME_REACH, len(arm) - FRAME_REACH)
    ]
    return {
        "ratio": round(float(arm_motion.mean() / motion.mean()), 3),
        "lag0": round(lags[0], 4),
        "best_lag": max(lags, key=lags.get),
        "pixel": round(correlation(change, arm_change), 4),
        "own_frame": round(float(np.mean(same)), 3),
    }


def speaker_box(rgb, left_of):
    faces = [
        face
        for face in lip_sync._faces(np.ascontiguousarray(rgb), "cpu")
        if face[0] + face[2] / 2 < left_of
    ]
    if not faces:
        return None
    face = max(faces, key=lambda f: f[2] * f[3])
    rx, ry, lx, ly = (float(v) for v in face[lip_sync.MOUTH_CORNERS])
    size = max(float(np.hypot(lx - rx, ly - ry)), MIN_MOUTH)
    centre = (rx + lx) / 2
    return (
        max(0, int(centre - size * 0.8)),
        max(0, int(min(ry, ly) - size * 0.4)),
        int(centre + size * 0.8),
        int(max(ry, ly) + size),
    )


def mouth_signal(clip, boxes):
    signal = np.full(len(clip), np.nan)
    for i in range(1, len(clip)):
        if boxes[i]:
            x0, y0, x1, y1 = boxes[i]
            now, before = (
                clip[j][y0:y1, x0:x1].astype(np.float32).mean(-1) for j in (i, i - 1)
            )
            signal[i] = float(np.abs(now - before).mean())
    return signal


def loudness(path, count):
    with av.open(path) as clip:
        fps = float(clip.streams.video[0].average_rate)
        rate = clip.streams.audio[0].rate
        planar = av.AudioResampler(format="fltp")
        parts = [
            out.to_ndarray()
            for frame in clip.decode(audio=0)
            for out in planar.resample(frame)
        ]
    return lip_sync._envelope(np.concatenate(parts, axis=1), rate, fps, count)


def sound_row(signal, envelope):
    lags = lip_sync._lag_correlations(signal, envelope, SOUND_LAGS)
    near = lip_sync._best(lags, lip_sync.SYNC_WINDOW_FRAMES)
    best = lip_sync._best(lags, SOUND_LAGS)
    return {"near": round(near[1], 3), "best_lag": best[0], "best": round(best[1], 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source")
    parser.add_argument("arms", nargs="+")
    parser.add_argument("--speaker-left-of", type=float)
    options = parser.parse_args()

    source = frames(options.source)
    small = thumbnails(source)
    if options.speaker_left_of is not None:
        boxes = [speaker_box(f, options.speaker_left_of) for f in source]
        mouth = mouth_signal(source, boxes)
        envelope = loudness(options.source, len(source))
        print("speaker found on", sum(b is not None for b in boxes), "frames")
        print("source sound", sound_row(mouth, envelope))
    for path in options.arms:
        arm = frames(path)
        print(path, "motion", motion_row(small, thumbnails(arm)))
        if options.speaker_left_of is not None:
            signal = mouth_signal(arm, boxes)
            lags = lip_sync._lag_correlations(mouth, signal, MOTION_LAGS)
            print(
                "  mouth",
                {"lag0": round(lags[0], 3), "best_lag": max(lags, key=lags.get)},
                "sound",
                sound_row(signal, envelope),
            )


if __name__ == "__main__":
    main()
