"""Draw room.py's scene without Blender, to check its framing (#2089 S5, #2260).

    python bench/blockout/preview.py OUT_DIR

writes one sheet per camera (first, middle and last frame, then the empty room).
It casts a ray per pixel at the same solids Blender is given, so what covers what
is exact; the light is only a rough stand-in for Blender's.
"""

import importlib.util
import os
import sys

import numpy as np
from PIL import Image

_spec = importlib.util.spec_from_file_location(
    "blockout_room", os.path.join(os.path.dirname(os.path.abspath(__file__)), "room.py")
)
room = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(room)


def _slab(origin, direction, axes):
    """Entry distance and entry axis of the unit cube, over the named axes."""
    with np.errstate(divide="ignore", invalid="ignore"):
        inverse = 1.0 / direction[..., axes]
        a, b = (-1 - origin[axes]) * inverse, (1 - origin[axes]) * inverse
    near, far = np.minimum(a, b), np.maximum(a, b)
    return near.max(-1), far.min(-1), near.argmax(-1)


def _round(origin, direction, axes):
    """Entry and exit distance of the unit circle or ball, over the named axes."""
    o, d = origin[axes], direction[..., axes]
    a, b, c = (d * d).sum(-1), (d * o).sum(-1), (o * o).sum() - 1
    root = b * b - a * c
    with np.errstate(divide="ignore", invalid="ignore"):
        spread = np.sqrt(np.where(root < 0, np.nan, root))
        near, far = (-b - spread) / a, (-b + spread) / a
    return np.where(np.isnan(near), np.inf, near), np.where(np.isnan(far), -np.inf, far)


def _hit(solid, origin, rays):
    """Distance along each ray to the solid (inf for a miss), and its normal there."""
    axes = np.array(solid.axes) / np.array(solid.half)[:, None]
    o = axes @ (origin - np.array(solid.centre))
    d = rays @ axes.T
    normal = np.zeros(d.shape)
    if solid.kind == "box":
        near, far, axis = _slab(o, d, [0, 1, 2])
        np.put_along_axis(normal, axis[..., None], 1.0, -1)
        normal *= -np.sign(d)
    elif solid.kind == "ball":
        near, far = _round(o, d, [0, 1, 2])
        normal = o + np.where(np.isfinite(near), near, 0)[..., None] * d
    else:
        side_near, side_far = _round(o, d, [0, 1])
        cap_near, cap_far, _ = _slab(o, d, [2])
        near, far = np.maximum(side_near, cap_near), np.minimum(side_far, cap_far)
        point = o + np.where(np.isfinite(near), near, 0)[..., None] * d
        on_side = (side_near >= cap_near)[..., None]
        normal = np.where(on_side, point * [1, 1, 0], [0, 0, 1] * -np.sign(d))
    missed = (near > far) | (far < 0) | ~np.isfinite(near)
    world = normal @ axes
    size = np.linalg.norm(world, axis=-1, keepdims=True)
    return np.where(missed, np.inf, near), world / np.where(size == 0, 1, size)


def cast(name, frame, figures=True, shrink=1):
    """What each pixel shows: its solid's index (-1 for none), and the normal there.

    Also returns the solids the indices point into.
    """
    solids = room.scene_solids(frame, figures)
    position, right, up, forward = (np.array(v) for v in room.camera_pose(name, frame))
    width, height = room.WIDTH // shrink, room.HEIGHT // shrink
    half = np.tan(np.radians(room.CAMERAS[name].hfov) / 2)
    x = ((np.arange(width) + 0.5) / width * 2 - 1) * half
    y = (1 - (np.arange(height) + 0.5) / height * 2) * half * height / width
    rays = forward + x[None, :, None] * right + y[:, None, None] * up
    nearest = np.full((height, width), np.inf)
    index = np.full((height, width), -1)
    normals = np.zeros((height, width, 3))
    for i, solid in enumerate(solids):
        distance, normal = _hit(solid, position, rays)
        closer = distance < nearest
        nearest[closer], index[closer], normals[closer] = (
            distance[closer],
            i,
            normal[closer],
        )
    return index, normals, solids


def draw(name, frame, figures=True):
    index, normals, solids = cast(name, frame, figures)
    greys = np.array([s.grey for s in solids] + [0.0])
    right, up, forward = room.camera_pose(name, frame)[1:]
    lamp = np.array(right) * -0.4 + np.array(up) * 0.7 - np.array(forward) * 0.6
    light = 0.72 + 0.32 * np.clip(normals @ (lamp / np.linalg.norm(lamp)), 0, 1)
    picture = np.clip(greys[index] * light * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(picture)


def main(folder):
    os.makedirs(folder, exist_ok=True)
    w, h = room.WIDTH, room.HEIGHT
    for name in room.CAMERAS:
        sheet = Image.new("L", (w * 2, h * 2))
        for i, frame in enumerate((1, (1 + room.FRAMES) // 2, room.FRAMES)):
            sheet.paste(draw(name, frame), (i % 2 * w, i // 2 * h))
        sheet.paste(draw(name, 1, figures=False), (w, h))
        sheet.save(os.path.join(folder, f"preview-{name}.png"))


if __name__ == "__main__":
    main(sys.argv[1])
