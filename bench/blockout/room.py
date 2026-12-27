"""The block-out room: one plain grey scene, three handheld cameras (#2089 S5, #2260).

    blender -b -P bench/blockout/room.py

renders six files into bench/blockout/outputs/: a clip per camera (141 frames,
24 fps, 640x352) and an empty-room still per camera with the figures hidden.
Written for Blender 4.5 LTS; it also sets what 5.x asks for.

    python bench/blockout/room.py

prints the framing report instead, with no Blender. Everything up to "Blender"
below is plain Python with no third-party import, so the layout and the cameras
can be checked without a render. preview.py draws the same solids.

Metres. x is east, y is north, z is up. Angles are in degrees, anticlockwise
from east. Every solid is a box, a ball or a tube (a cylinder), given by its
centre, three unit axes and three half sizes, so what the preview draws is what
Blender renders.
"""

import math
import os
import sys
from collections import namedtuple

WIDTH, HEIGHT = 640, 352
FPS = 24
FRAMES = 141
OUTPUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")

ROOM_X = (-3.0, 3.0)
ROOM_Y = (-2.5, 3.5)
WALL_HEIGHT = 2.9

# Greys as they should look on screen, 0 black to 1 white.
SEATED_GREY = 0.86
STANDING_GREY = 0.24
# The nose block is off its head's grey, or it is lost when the face is square on.
NOSE_GREYS = {"seated": 0.62, "standing": 0.48}
GREYS = {
    "floor": 0.50,
    "wall": 0.68,
    "skirting": 0.58,
    "sofa": 0.56,
    "table": 0.40,
    "door": 0.50,
    "frame": 0.60,
    "handle": 0.30,
    "pane": 0.80,
}

SEATED_AT = (0.5, -0.32)
SEATED_FACING = 90.0
SLIDE_FROM = (-1.9, -1.4)
SLIDE_TO = (-1.2, 0.5)
SLIDE_FRAMES = (24, 102)
SLIDE_HEADING = math.degrees(
    math.atan2(SLIDE_TO[1] - SLIDE_FROM[1], SLIDE_TO[0] - SLIDE_FROM[0])
)

Camera = namedtuple("Camera", "position target hfov phase")
CAMERAS = {
    "wide": Camera((2.45, -2.2, 1.60), (-0.75, 0.25, 0.80), 64.0, 0.0),
    "side": Camera((2.75, 0.15, 1.45), (-1.0, -0.20, 0.82), 62.0, 2.1),
    "reverse": Camera((0.9, 3.2, 1.40), (-0.40, -0.60, 0.85), 60.0, 4.4),
}

Solid = namedtuple("Solid", "name kind centre axes half grey group")
UNIT_AXES = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


# Vectors


def add(a, b):
    return tuple(p + q for p, q in zip(a, b))


def sub(a, b):
    return tuple(p - q for p, q in zip(a, b))


def scale(a, k):
    return tuple(p * k for p in a)


def dot(a, b):
    return sum(p * q for p, q in zip(a, b))


def cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def unit(a):
    return scale(a, 1.0 / math.sqrt(dot(a, a)))


def turn(a, degrees):
    """The vector turned about the vertical."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return (a[0] * c - a[1] * s, a[0] * s + a[1] * c, a[2])


def placed(solid, position, facing):
    """A figure's solid, moved from its own space (facing east) into the room."""
    return solid._replace(
        centre=add(turn(solid.centre, facing), (position[0], position[1], 0.0)),
        axes=tuple(turn(axis, facing) for axis in solid.axes),
    )


# The room


def _box(name, x, y, z, grey, group="room"):
    """An upright box from its extents."""
    spans = (x, y, z)
    return Solid(
        name,
        "box",
        tuple((low + high) / 2 for low, high in spans),
        UNIT_AXES,
        tuple((high - low) / 2 for low, high in spans),
        grey,
        group,
    )


def room_solids():
    (x0, x1), (y0, y1), top, t = ROOM_X, ROOM_Y, WALL_HEIGHT, 0.15
    g = GREYS
    solids = [
        _box("floor", (x0 - t, x1 + t), (y0 - t, y1 + t), (-t, 0), g["floor"]),
        _box("wall-west", (x0 - t, x0), (y0 - t, y1 + t), (0, top), g["wall"]),
        _box("wall-east", (x1, x1 + t), (y0 - t, y1 + t), (0, top), g["wall"]),
        _box("wall-south", (x0, x1), (y0 - t, y0), (0, top), g["wall"]),
        _box("wall-north", (x0, x1), (y1, y1 + t), (0, top), g["wall"]),
        _box("skirting-west", (x0, x0 + 0.02), (y0, y1), (0, 0.12), g["skirting"]),
        _box("skirting-east", (x1 - 0.02, x1), (y0, y1), (0, 0.12), g["skirting"]),
        _box("skirting-south", (-1.42, x1), (y0, y0 + 0.02), (0, 0.12), g["skirting"]),
        _box("skirting-north", (x0, x1), (y1 - 0.02, y1), (0, 0.12), g["skirting"]),
        # The sofa faces north, its back to the south wall.
        _box("sofa-seat", (-0.42, 1.42), (-0.65, 0.15), (0.06, 0.42), g["sofa"]),
        _box("sofa-back", (-0.60, 1.60), (-0.87, -0.62), (0.06, 0.84), g["sofa"]),
        _box("sofa-arm-west", (-0.60, -0.42), (-0.65, 0.15), (0.06, 0.62), g["sofa"]),
        _box("sofa-arm-east", (1.42, 1.60), (-0.65, 0.15), (0.06, 0.62), g["sofa"]),
        _box("table-top", (0.0, 1.0), (0.75, 1.25), (0.38, 0.43), g["table"]),
        # The door, in the south wall.
        _box("door", (-2.40, -1.50), (y0, y0 + 0.03), (0, 2.05), g["door"]),
        _box("door-jamb-west", (-2.48, -2.40), (y0, y0 + 0.06), (0, 2.13), g["frame"]),
        _box("door-jamb-east", (-1.50, -1.42), (y0, y0 + 0.06), (0, 2.13), g["frame"]),
        _box("door-head", (-2.40, -1.50), (y0, y0 + 0.06), (2.05, 2.13), g["frame"]),
        _box(
            "door-handle",
            (-1.66, -1.54),
            (y0 + 0.03, y0 + 0.08),
            (1.00, 1.03),
            g["handle"],
        ),
        # The window, in the north wall.
        _box("window-pane", (-2.30, -0.90), (y1 - 0.02, y1), (0.95, 2.15), g["pane"]),
        _box("window-sill", (-2.42, -0.78), (y1 - 0.12, y1), (0.87, 0.95), g["frame"]),
        _box("window-head", (-2.38, -0.82), (y1 - 0.06, y1), (2.15, 2.23), g["frame"]),
        _box("window-west", (-2.38, -2.30), (y1 - 0.06, y1), (0.95, 2.15), g["frame"]),
        _box("window-east", (-0.90, -0.82), (y1 - 0.06, y1), (0.95, 2.15), g["frame"]),
        _box("window-bar", (-1.63, -1.57), (y1 - 0.05, y1), (0.95, 2.15), g["frame"]),
        _box("window-rail", (-2.30, -0.90), (y1 - 0.05, y1), (1.52, 1.58), g["frame"]),
    ]
    for x in (0.06, 0.94):
        for y in (0.81, 1.19):
            solids.append(
                _box(
                    f"table-leg-{x}-{y}",
                    (x - 0.03, x + 0.03),
                    (y - 0.03, y + 0.03),
                    (0, 0.38),
                    g["table"],
                )
            )
    return solids


# The figures, each in its own space: facing east, standing or sitting at (0, 0)


class _Figure:
    def __init__(self, group, grey):
        self.group, self.grey, self.solids = group, grey, []

    def solid(self, name, kind, centre, half, axes=UNIT_AXES):
        name = f"{self.group}-{name}"
        self.solids.append(Solid(name, kind, centre, axes, half, self.grey, self.group))

    def limb(self, name, start, end, radius):
        """A tube with a ball on each end."""
        along = unit(sub(end, start))
        side = cross((0.0, 1.0, 0.0), along)
        side = unit(side)
        half = math.sqrt(dot(sub(end, start), sub(end, start))) / 2
        middle = scale(add(start, end), 0.5)
        axes = (side, cross(along, side), along)
        self.solid(name, "tube", middle, (radius, radius, half), axes)
        for tag, point in (("start", start), ("end", end)):
            self.solid(f"{name}-{tag}", "ball", point, (radius,) * 3)

    def head(self, x, z):
        self.solid("head", "ball", (x, 0.0, z), (0.105, 0.085, 0.130))
        # A block, so the way the head faces reads at any size.
        self.solid("nose", "box", (x + 0.115, 0.0, z - 0.01), (0.03, 0.018, 0.028))
        self.solids[-1] = self.solids[-1]._replace(grey=NOSE_GREYS[self.group])
        self.limb("neck", (x - 0.02, 0.0, z - 0.20), (x - 0.01, 0.0, z - 0.09), 0.05)


def standing_figure():
    """1.80 m tall, weight even, arms at the sides."""
    f = _Figure("standing", STANDING_GREY)
    f.solid("hips", "ball", (0.0, 0.0, 0.97), (0.115, 0.165, 0.13))
    f.solid("waist", "ball", (0.0, 0.0, 1.13), (0.105, 0.145, 0.18))
    f.solid("chest", "ball", (0.0, 0.0, 1.31), (0.125, 0.185, 0.19))
    f.head(0.02, 1.67)
    for side, y in (("left", 1), ("right", -1)):
        shoulder, elbow, wrist = (
            (0.0, 0.20 * y, 1.42),
            (-0.02, 0.255 * y, 1.14),
            (0.05, 0.27 * y, 0.89),
        )
        f.limb(f"{side}-upper-arm", shoulder, elbow, 0.048)
        f.limb(f"{side}-forearm", elbow, wrist, 0.038)
        f.solid(f"{side}-hand", "ball", (0.06, 0.27 * y, 0.80), (0.045, 0.025, 0.085))
        f.limb(f"{side}-thigh", (0.0, 0.09 * y, 0.93), (0.01, 0.10 * y, 0.51), 0.072)
        f.limb(f"{side}-shin", (0.01, 0.10 * y, 0.51), (-0.02, 0.10 * y, 0.10), 0.050)
        f.solid(f"{side}-foot", "box", (0.05, 0.105 * y, 0.04), (0.13, 0.045, 0.04))
    return f.solids


def seated_figure():
    """The same person's size, sitting upright with a hand on each thigh."""
    f = _Figure("seated", SEATED_GREY)
    hip = 0.52
    f.solid("hips", "ball", (0.0, 0.0, hip + 0.01), (0.13, 0.175, 0.12))
    f.solid("waist", "ball", (-0.02, 0.0, hip + 0.16), (0.11, 0.145, 0.18))
    f.solid("chest", "ball", (-0.03, 0.0, hip + 0.35), (0.125, 0.185, 0.19))
    f.head(0.0, hip + 0.71)
    for side, y in (("left", 1), ("right", -1)):
        shoulder, elbow, wrist = (
            (-0.03, 0.20 * y, hip + 0.46),
            (0.04, 0.265 * y, hip + 0.19),
            (0.25, 0.15 * y, hip + 0.11),
        )
        f.limb(f"{side}-upper-arm", shoulder, elbow, 0.048)
        f.limb(f"{side}-forearm", elbow, wrist, 0.038)
        f.solid(
            f"{side}-hand", "ball", (0.32, 0.13 * y, hip + 0.09), (0.085, 0.045, 0.025)
        )
        f.limb(f"{side}-thigh", (0.0, 0.09 * y, hip), (0.44, 0.11 * y, 0.51), 0.072)
        f.limb(f"{side}-shin", (0.44, 0.11 * y, 0.51), (0.46, 0.11 * y, 0.10), 0.050)
        f.solid(f"{side}-foot", "box", (0.53, 0.115 * y, 0.04), (0.13, 0.045, 0.04))
    return f.solids


def standing_at(frame):
    """Where the standing figure is at a frame, 1 to FRAMES: a held, eased slide."""
    start, end = SLIDE_FRAMES
    t = min(1.0, max(0.0, (frame - start) / (end - start)))
    t = t * t * (3 - 2 * t)
    return tuple(a + (b - a) * t for a, b in zip(SLIDE_FROM, SLIDE_TO))


def scene_solids(frame, figures=True):
    """Every solid at a frame, in room coordinates."""
    solids = room_solids()
    if figures:
        at = standing_at(frame)
        solids += [placed(s, SEATED_AT, SEATED_FACING) for s in seated_figure()]
        solids += [placed(s, at, SLIDE_HEADING) for s in standing_figure()]
    return solids


# The cameras


def _drift(seconds, phase, slow, fast):
    """A repeatable hand-held wander between about -1 and 1."""
    return 0.7 * math.sin(2 * math.pi * slow * seconds + phase) + 0.3 * math.sin(
        2 * math.pi * fast * seconds + 1.7 * phase + 0.9
    )


def camera_pose(name, frame):
    """The camera at a frame: its position, and its right, up and forward."""
    camera = CAMERAS[name]
    t, p = (frame - 1) / FPS, camera.phase
    aim = sub(camera.target, camera.position)
    yaw = math.atan2(aim[1], aim[0])
    pitch = math.atan2(aim[2], math.hypot(aim[0], aim[1]))
    yaw += math.radians(1.05) * _drift(t, p, 0.27, 0.83)
    pitch += math.radians(0.55) * _drift(t, p + 1.3, 0.33, 0.97)
    roll = math.radians(0.25) * _drift(t, p + 2.6, 0.21, 0.61)
    shift = (
        0.012 * _drift(t, p + 0.4, 0.23, 0.71),
        0.012 * _drift(t, p + 3.1, 0.29, 0.77),
        0.010 * _drift(t, p + 5.2, 0.31, 0.89),
    )
    forward = (
        math.cos(pitch) * math.cos(yaw),
        math.cos(pitch) * math.sin(yaw),
        math.sin(pitch),
    )
    level = unit(cross(forward, (0.0, 0.0, 1.0)))
    raised = cross(level, forward)
    right = add(scale(level, math.cos(roll)), scale(raised, math.sin(roll)))
    return add(camera.position, shift), right, cross(right, forward), forward


def project(name, frame, point):
    """A point's place in the picture, in pixels from the top left, and its depth."""
    position, right, up, forward = camera_pose(name, frame)
    away = sub(point, position)
    depth = dot(away, forward)
    focal = WIDTH / 2 / math.tan(math.radians(CAMERAS[name].hfov) / 2)
    return (
        WIDTH / 2 + focal * dot(away, right) / depth,
        HEIGHT / 2 - focal * dot(away, up) / depth,
        depth,
    )


def sway(name):
    """How far the sway moves the middle of the picture, as shares of its sides."""
    spots = [
        project(name, frame, CAMERAS[name].target) for frame in range(1, FRAMES + 1)
    ]
    xs, ys = [s[0] for s in spots], [s[1] for s in spots]
    return (max(xs) - min(xs)) / WIDTH, (max(ys) - min(ys)) / HEIGHT


def output_names():
    clips = [f"blockout-{name}.mp4" for name in CAMERAS]
    return clips + [f"blockout-{name}-empty.png" for name in CAMERAS]


def report():
    for name in CAMERAS:
        across, down = sway(name)
        print(f"{name}: sway {across:.1%} of the width, {down:.1%} of the height")
        for frame in (1, (1 + FRAMES) // 2, FRAMES):
            for solid in scene_solids(frame):
                if solid.name.endswith("-head") and solid.group != "room":
                    x, y, depth = project(name, frame, solid.centre)
                    print(
                        f"  frame {frame:3d} {solid.group:8s} head at "
                        f"{x:4.0f},{y:4.0f}, {depth:.1f} m away"
                    )


# Blender


def _linear(grey):
    return grey / 12.92 if grey <= 0.04045 else ((grey + 0.055) / 1.055) ** 2.4


def _unit_mesh(bpy, bmesh, kind):
    mesh = bpy.data.meshes.new(kind)
    shape = bmesh.new()
    if kind == "box":
        bmesh.ops.create_cube(shape, size=2.0)
    elif kind == "ball":
        bmesh.ops.create_uvsphere(shape, u_segments=48, v_segments=24, radius=1.0)
    else:
        bmesh.ops.create_cone(
            shape, cap_ends=True, segments=48, radius1=1.0, radius2=1.0, depth=2.0
        )
    for face in shape.faces:
        # The tube's caps stay flat; they sit inside its end balls.
        face.smooth = kind != "box" and len(face.verts) <= 4
    shape.to_mesh(mesh)
    shape.free()
    return mesh


def _build(bpy, bmesh, matrix_type):
    """The scene's objects. Returns the figures' collection and the slide's empty."""
    scene = bpy.context.scene
    figures = bpy.data.collections.new("figures")
    scene.collection.children.link(figures)
    slide = bpy.data.objects.new("slide", None)
    slide.rotation_euler = (0.0, 0.0, math.radians(SLIDE_HEADING))
    figures.objects.link(slide)

    shapes, materials = {}, {}
    seated = [placed(s, SEATED_AT, SEATED_FACING) for s in seated_figure()]
    for solid in room_solids() + seated + standing_figure():
        key = (solid.kind, solid.grey)
        if key not in shapes:
            if solid.grey not in materials:
                value = _linear(solid.grey)
                material = bpy.data.materials.new(f"grey-{solid.grey}")
                material.diffuse_color = (value, value, value, 1.0)
                materials[solid.grey] = material
            mesh = _unit_mesh(bpy, bmesh, solid.kind)
            mesh.materials.append(materials[solid.grey])
            shapes[key] = mesh
        thing = bpy.data.objects.new(solid.name, shapes[key])
        if solid.group == "standing":
            thing.parent = slide
        columns = [scale(axis, half) for axis, half in zip(solid.axes, solid.half)]
        thing.matrix_basis = matrix_type(
            [
                [columns[0][i], columns[1][i], columns[2][i], solid.centre[i]]
                for i in range(3)
            ]
            + [[0.0, 0.0, 0.0, 1.0]]
        )
        home = scene.collection if solid.group == "room" else figures
        home.objects.link(thing)

    for frame in range(1, FRAMES + 1):
        slide.location = (*standing_at(frame), 0.0)
        slide.keyframe_insert("location", frame=frame)
    return figures


def _add_camera(bpy, matrix_type, name):
    data = bpy.data.cameras.new(name)
    data.sensor_fit = "HORIZONTAL"
    data.angle = math.radians(CAMERAS[name].hfov)
    data.clip_start = 0.05
    camera = bpy.data.objects.new(name, data)
    camera.rotation_mode = "QUATERNION"
    bpy.context.scene.collection.objects.link(camera)
    last = None
    for frame in range(1, FRAMES + 1):
        position, right, up, forward = camera_pose(name, frame)
        back = scale(forward, -1.0)
        rows = [[right[i], up[i], back[i]] for i in range(3)]
        rotation = matrix_type(rows).to_quaternion()
        if last is not None and last.dot(rotation) < 0:
            rotation.negate()
        last = rotation
        camera.location = position
        camera.rotation_quaternion = rotation
        camera.keyframe_insert("location", frame=frame)
        camera.keyframe_insert("rotation_quaternion", frame=frame)
    return camera


def _set_look(scene):
    render = scene.render
    render.engine = "BLENDER_WORKBENCH"
    render.resolution_x, render.resolution_y = WIDTH, HEIGHT
    render.resolution_percentage = 100
    render.fps, render.fps_base = FPS, 1.0
    render.use_motion_blur = False
    render.use_file_extension = True
    scene.frame_start, scene.frame_end = 1, FRAMES
    scene.view_settings.view_transform = "Standard"
    scene.display.render_aa = "16"
    # Close to overhead, so each solid's shadow falls at its foot.
    scene.display.light_direction = (0.25, 0.2, 0.95)
    shading = scene.display.shading
    shading.light = "STUDIO"
    shading.color_type = "MATERIAL"
    shading.show_shadows = True
    shading.shadow_intensity = 0.35
    shading.show_cavity = True
    shading.cavity_type = "WORLD"


def _render(bpy, camera, path, clip):
    scene = bpy.context.scene
    scene.camera = camera
    scene.render.filepath = path
    image = scene.render.image_settings
    # From 5.0 a file format can only be picked inside its media type.
    if hasattr(image, "media_type"):
        image.media_type = "VIDEO" if clip else "IMAGE"
    if clip:
        image.file_format = "FFMPEG"
        video = scene.render.ffmpeg
        video.format = "MPEG4"
        video.codec = "H264"
        video.constant_rate_factor = "HIGH"
        video.audio_codec = "NONE"
        video.use_autosplit = False
        bpy.ops.render.render(animation=True)
    else:
        image.file_format = "PNG"
        image.color_mode = "RGB"
        scene.frame_set(1)
        bpy.ops.render.render(write_still=True)
    if not os.path.isfile(path) or not os.path.getsize(path):
        raise RuntimeError(f"Blender reported no error but wrote no {path}")


def _measure_clip(bpy, path):
    clip = bpy.data.movieclips.load(path)
    return (clip.size[0], clip.size[1], clip.frame_duration, round(clip.fps, 3))


def render_all():
    import bmesh
    import bpy
    from mathutils import Matrix

    bpy.ops.wm.read_factory_settings(use_empty=True)
    os.makedirs(OUTPUT, exist_ok=True)
    for name in output_names():
        path = os.path.join(OUTPUT, name)
        if os.path.exists(path):
            os.remove(path)

    scene = bpy.context.scene
    _set_look(scene)
    figures = _build(bpy, bmesh, Matrix)
    paths = []
    for name in CAMERAS:
        camera = _add_camera(bpy, Matrix, name)
        for clip, tail in ((True, ".mp4"), (False, "-empty.png")):
            figures.hide_render = not clip
            path = os.path.join(OUTPUT, f"blockout-{name}{tail}")
            _render(bpy, camera, path, clip)
            paths.append(path)

    # Only once all six are on disk, so a wrong clip doesn't cost the others.
    print("\nAll six files are written:")
    wrong = []
    for path in paths:
        print(f"  {path}")
        if path.endswith(".mp4"):
            found = _measure_clip(bpy, path)
            print(f"    width, height, frames, fps: {found}")
            if found != (WIDTH, HEIGHT, FRAMES, float(FPS)):
                wrong.append(path)
    if wrong:
        raise RuntimeError(
            f"expected {(WIDTH, HEIGHT, FRAMES, float(FPS))} of {', '.join(wrong)}"
        )


def main():
    try:
        import bpy  # noqa: F401
    except ImportError:
        report()
        return
    # Blender exits 0 after a script error unless the script says otherwise.
    try:
        render_all()
    except Exception:
        import traceback

        traceback.print_exc()
        print("\nThe block-out render FAILED; the error is above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
