"""Scene drift against the still, face blanked (#1645 stage 5, #1868).

The measure is narrated.md's scene MAE: both pictures to grey, down to a 64x36
thumbnail, mean absolute difference (0-255), with the face region blanked in
both so only the scene (background, body, framing) counts. The face region is
the union of YuNet's largest face in the still and in the frame, grown by
MARGIN of its size on each side. Measured at each segment's last frame of a
narrated take: segment 1 is 192 frames and each later one adds 170 (the
chain's trim), so the last frames are 191, 361, 531, ...; --frames overrides.

usage: python -I bench/scene_mae.py <yunet.onnx> <still.png> <label>=<clip.mp4> ...
       [--frames 191,361,...]
"""

import sys

import cv2
import numpy as np

THUMB = (64, 36)
MARGIN = 0.25
FIRST, NEXT = 192, 170


def segment_ends(n_frames):
    """The last frame index of each whole segment in a clip of n_frames."""
    ends, end = [], FIRST - 1
    while end < n_frames:
        ends.append(end)
        end += NEXT
    return ends


def face_box(det, frame):
    """YuNet's largest face as (x, y, w, h), or None."""
    h, w = frame.shape[:2]
    det.setInputSize((w, h))
    _, faces = det.detect(frame)
    if faces is None or len(faces) == 0:
        return None
    f = max(faces, key=lambda f: f[2] * f[3])
    return tuple(float(v) for v in f[:4])


def blank_mask(shape, boxes, margin=MARGIN):
    """True outside every box (grown by margin), at the thumbnail's shape.

    shape is the full frame's (h, w); boxes are in full-frame pixels.
    """
    h, w = shape
    tw, th = THUMB
    keep = np.ones((th, tw), bool)
    for box in boxes:
        if box is None:
            continue
        x, y, bw, bh = box
        x0, x1 = x - margin * bw, x + bw + margin * bw
        y0, y1 = y - margin * bh, y + bh + margin * bh
        c0 = max(int(np.floor(x0 / w * tw)), 0)
        c1 = min(int(np.ceil(x1 / w * tw)), tw)
        r0 = max(int(np.floor(y0 / h * th)), 0)
        r1 = min(int(np.ceil(y1 / h * th)), th)
        keep[r0:r1, c0:c1] = False
    return keep


def thumb(frame):
    grey = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(grey, THUMB, interpolation=cv2.INTER_AREA).astype(np.float64)


def scene_mae(still, frame, boxes=()):
    """Grey 64x36 thumbnail MAE (0-255) of frame against still, boxes blanked.

    The frame is resized to the still's size first, so a still of another
    resolution compares at the same framing. Returns nan if nothing is left.
    """
    sh, sw = still.shape[:2]
    if frame.shape[:2] != (sh, sw):
        frame = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)
    keep = blank_mask((sh, sw), boxes)
    if not keep.any():
        return float("nan")
    return float(np.abs(thumb(still) - thumb(frame))[keep].mean())


def frames_at(path, wanted):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    wanted = sorted(i for i in (wanted or segment_ends(n)) if i < n)
    out, i = {}, 0
    while wanted and i <= wanted[-1]:
        ok, fr = cap.read()
        if not ok:
            break
        if i in wanted:
            out[i] = fr
        i += 1
    return out, n


def main(argv):
    frames = None
    if "--frames" in argv:
        k = argv.index("--frames")
        frames = [int(v) for v in argv[k + 1].split(",")]
        argv = argv[:k] + argv[k + 2 :]
    yunet, still_path = argv[0:2]
    det = cv2.FaceDetectorYN.create(yunet, "", (320, 320), 0.6)
    still = cv2.imread(still_path)
    if still is None:
        sys.exit(f"cannot read {still_path}")
    still_box = face_box(det, still)
    for arg in argv[2:]:
        label, path = arg.split("=", 1)
        got, n = frames_at(path, frames)
        print(f"{label} ({n} frames)")
        for i, fr in sorted(got.items()):
            if fr.shape[:2] != still.shape[:2]:
                fr = cv2.resize(fr, still.shape[1::-1], interpolation=cv2.INTER_AREA)
            mae = scene_mae(still, fr, (still_box, face_box(det, fr)))
            print(f"  frame {i} ({i / 24:.2f} s): scene MAE {mae:.1f}")


if __name__ == "__main__":
    main(sys.argv[1:])
