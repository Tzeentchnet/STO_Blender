"""Render a contact sheet of a ship in every vanity shield: one labelled tile per shield, in a grid.

The ship's collection is linked into a temporary scene with its own camera, lights and world, so the user's
scene keeps its camera, lights and render settings. Each tile is rendered to a PNG, then pasted into the sheet.
The label is a text object parented to the camera, so it sits in the tile's lower right corner whatever the
view. The ship's own vanity shield is put back afterwards, and the materials and images that only the
preview used are removed.
"""

from __future__ import annotations

import math
import os
import shutil
import tempfile
import textwrap
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import bpy
from mathutils import Matrix, Vector

from ..core.vanity_shields import VanityShield

NONE_LABEL = "No Vanity Shield"

# View directions (from the ship towards the camera) in Blender axes. Ships face -Y after import.
VIEW_DIRECTIONS = {
    "FRONT_LEFT": Vector((-1.0, -1.15, 0.75)),
    "FRONT_RIGHT": Vector((1.0, -1.15, 0.75)),
    "REAR_LEFT": Vector((-1.0, 1.15, 0.75)),
    "REAR_RIGHT": Vector((1.0, 1.15, 0.75)),
    "SIDE": Vector((-1.0, 0.0, 0.25)),
    "TOP": Vector((0.0, -0.35, 1.0)),
    "FRONT": Vector((0.0, -1.0, 0.35)),
}


@dataclass
class PreviewOptions:
    tile_width: int = 600
    tile_height: int = 400
    columns: int = 8
    include_none: bool = True
    labels: bool = True
    view: str = "FRONT_LEFT"  # a VIEW_DIRECTIONS key, or "SCENE" for the scene's active camera
    zoom: float = 1.0  # > 1 frames the ship tighter
    engine: str = "EEVEE"  # "EEVEE", "CYCLES" or "SCENE" (the scene's engine)
    samples: int = 32
    transparent: bool = False
    font_path: str = ""
    keep_tiles: bool = False


def _eevee_engine_id() -> str:
    items = bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items.keys()
    return "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in items else "BLENDER_EEVEE"


def _visible_points(collection, depsgraph) -> List[Vector]:
    """World-space vertices of the collection's rendered meshes (bounding box corners for big meshes)."""
    pts: List[Vector] = []
    for obj in collection.all_objects:
        if obj.type != "MESH" or obj.hide_render:
            continue
        ev = obj.evaluated_get(depsgraph)
        mw = ev.matrix_world
        try:
            mesh = ev.to_mesh()
        except RuntimeError:
            mesh = None
        if mesh is not None and len(mesh.vertices) <= 20000:
            pts.extend(mw @ v.co for v in mesh.vertices)
        else:
            pts.extend(mw @ Vector(c) for c in ev.bound_box)
        if mesh is not None:
            ev.to_mesh_clear()
    return pts


def _fit_camera(cam_obj, points: Sequence[Vector], view_dir: Vector, aspect: float, zoom: float) -> None:
    """Point a perspective camera along -`view_dir` and back it off until every point is in frame."""
    d = view_dir.normalized()
    fwd = -d
    right = fwd.cross(Vector((0.0, 0.0, 1.0)))
    if right.length < 1e-6:
        right = Vector((1.0, 0.0, 0.0))
    right.normalize()
    up = right.cross(fwd).normalized()
    cam = cam_obj.data
    tan_x = (cam.sensor_width / 2.0) / cam.lens  # sensor fit AUTO: the width is the wider side
    tan_y = tan_x / aspect if aspect >= 1.0 else tan_x
    if aspect < 1.0:
        tan_x = tan_y * aspect
    tan_x *= zoom / 1.06  # the ship fills `zoom` of the frame, less a margin around its silhouette
    tan_y *= zoom / 1.06

    lo = Vector((min(p.x for p in points), min(p.y for p in points), min(p.z for p in points)))
    hi = Vector((max(p.x for p in points), max(p.y for p in points), max(p.z for p in points)))
    center = (lo + hi) / 2.0
    dist = 1.0
    for _ in range(3):  # recentre on the projected extents, then fit again
        rel = [(p - center) for p in points]
        dist = max(max(q.dot(d) + abs(q.dot(right)) / tan_x, q.dot(d) + abs(q.dot(up)) / tan_y) for q in rel)
        xs = [q.dot(right) / (dist - q.dot(d)) for q in rel]
        ys = [q.dot(up) / (dist - q.dot(d)) for q in rel]
        cx, cy = (min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0
        center = center + right * (cx * dist) + up * (cy * dist)
    rel = [(p - center) for p in points]
    dist = max(max(q.dot(d) + abs(q.dot(right)) / tan_x, q.dot(d) + abs(q.dot(up)) / tan_y) for q in rel)
    cam_obj.matrix_world = Matrix.Translation(center + d * dist) @ fwd.to_track_quat("-Z", "Y").to_matrix().to_4x4()
    radius = max((p - center).length for p in points)
    cam.clip_start = max(0.01, (dist - radius) * 0.05)
    cam.clip_end = dist + radius * 2.0 + 10.0


def _wrap_label(label: str, max_chars: int) -> str:
    """Lines for a tile label: a "Set: Item" label breaks at the colon, then long lines wrap at words."""
    parts = [p.strip() for p in label.split(": ", 1)] if ": " in label else [label]
    lines: List[str] = []
    for part in parts:
        lines.extend(textwrap.wrap(part, width=max(8, max_chars)) or [part])
    return "\n".join(lines)


class _TempScene:
    """The preview scene and the data blocks it creates, removed again by `cleanup`."""

    def __init__(self, src_scene, collection, opts: PreviewOptions) -> None:
        self.src = src_scene
        self.collection = collection
        self.opts = opts
        self.objects: list = []
        self.datas: list = []
        sc = self.scene = bpy.data.scenes.new("STO_Vanity_Preview")
        sc.collection.children.link(collection)
        sc.frame_current = src_scene.frame_current
        for attr in ("view_transform", "look", "exposure", "gamma"):
            try:
                setattr(sc.view_settings, attr, getattr(src_scene.view_settings, attr))
            except (AttributeError, TypeError):
                pass
        r = sc.render
        r.resolution_x, r.resolution_y, r.resolution_percentage = opts.tile_width, opts.tile_height, 100
        r.film_transparent = opts.transparent
        r.image_settings.file_format = "PNG"
        r.image_settings.color_mode = "RGBA"
        r.image_settings.color_depth = "8"
        if opts.engine == "CYCLES":
            r.engine = "CYCLES"
            sc.cycles.samples = opts.samples
            try:
                sc.cycles.device = src_scene.cycles.device
            except AttributeError:
                pass
        elif opts.engine == "SCENE":
            r.engine = src_scene.render.engine
            if r.engine == "CYCLES":
                sc.cycles.samples = src_scene.cycles.samples
        else:
            r.engine = _eevee_engine_id()
            try:
                sc.eevee.taa_render_samples = opts.samples
            except AttributeError:
                pass

        # Camera rays see black (empty sheet cells are black too); the hull still gets a little ambient light.
        world = self.world = bpy.data.worlds.new("STO_Vanity_Preview_World")
        world.use_nodes = True
        nt = world.node_tree
        nt.nodes.clear()
        ambient = nt.nodes.new("ShaderNodeBackground")
        ambient.inputs[0].default_value = (0.02, 0.02, 0.025, 1.0)
        black = nt.nodes.new("ShaderNodeBackground")
        black.inputs[0].default_value = (0.0, 0.0, 0.0, 1.0)
        path = nt.nodes.new("ShaderNodeLightPath")
        mix = nt.nodes.new("ShaderNodeMixShader")
        out = nt.nodes.new("ShaderNodeOutputWorld")
        nt.links.new(path.outputs["Is Camera Ray"], mix.inputs[0])
        nt.links.new(ambient.outputs[0], mix.inputs[1])
        nt.links.new(black.outputs[0], mix.inputs[2])
        nt.links.new(mix.outputs[0], out.inputs["Surface"])
        sc.world = world

    def link(self, obj):
        self.scene.collection.objects.link(obj)
        self.objects.append(obj)
        if obj.data is not None:
            self.datas.append(obj.data)
        return obj

    def cleanup(self) -> None:
        sc = self.scene
        if self.collection.name in sc.collection.children:
            sc.collection.children.unlink(self.collection)
        for obj in self.objects:
            bpy.data.objects.remove(obj, do_unlink=True)
        for data in self.datas:
            for kind, coll in (
                (bpy.types.Camera, bpy.data.cameras),
                (bpy.types.Light, bpy.data.lights),
                (bpy.types.Curve, bpy.data.curves),
                (bpy.types.Material, bpy.data.materials),
            ):
                if isinstance(data, kind):
                    coll.remove(data)
                    break
        bpy.data.scenes.remove(sc)
        bpy.data.worlds.remove(self.world)


def _setup_camera(tmp: _TempScene, opts: PreviewOptions, depsgraph):
    aspect = opts.tile_width / max(1, opts.tile_height)
    src_cam = tmp.src.camera if opts.view == "SCENE" else None
    if src_cam is not None and src_cam.type == "CAMERA":
        cam = tmp.link(bpy.data.objects.new("STO_Vanity_Preview_Camera", src_cam.data.copy()))
        cam.matrix_world = src_cam.matrix_world.copy()
    else:
        cam = tmp.link(bpy.data.objects.new("STO_Vanity_Preview_Camera", bpy.data.cameras.new("STO_Vanity_Preview_Camera")))
        cam.data.lens = 70.0
        points = _visible_points(tmp.collection, depsgraph)
        if not points:
            raise RuntimeError(f"'{tmp.collection.name}' has no visible mesh to frame")
        # With labels the ship fills the upper left of the tile, as in the game's item previews, and the
        # label the lower right: fit it in a smaller frame, then shift the view right and down by the rest.
        fill = 0.84 if opts.labels else 1.0
        _fit_camera(cam, points, VIEW_DIRECTIONS.get(opts.view, VIEW_DIRECTIONS["FRONT_LEFT"]), aspect, opts.zoom * fill)
        cam.data.shift_x = (1.0 - fill) / 2.0 * (1.0 if aspect >= 1.0 else aspect)
        cam.data.shift_y = -(1.0 - fill) / 2.0 * (1.0 / aspect if aspect >= 1.0 else 1.0)
    tmp.scene.camera = cam
    return cam


def _setup_lights(tmp: _TempScene, cam) -> None:
    """A key light from the camera's upper left, a cool fill from its right and a rim light from behind."""
    rot = cam.matrix_world.to_quaternion()
    for name, local_dir, energy, color in (
        ("Key", Vector((-0.6, 0.7, 0.9)), 4.0, (1.0, 0.97, 0.92)),
        ("Fill", Vector((0.9, -0.2, 0.6)), 0.8, (0.8, 0.88, 1.0)),
        ("Rim", Vector((0.2, 0.8, -1.0)), 2.5, (1.0, 1.0, 1.0)),
    ):
        light = bpy.data.lights.new(f"STO_Vanity_Preview_{name}", "SUN")
        light.energy = energy
        light.color = color
        obj = tmp.link(bpy.data.objects.new(light.name, light))
        to_light = (rot @ local_dir).normalized()  # a sun shines along its -Z: point -Z away from the light
        obj.rotation_euler = (-to_light).to_track_quat("-Z", "Y").to_euler()


def _setup_label(tmp: _TempScene, cam, opts: PreviewOptions):
    """A right-aligned white text object in the camera's lower right corner, or None without labels."""
    if not opts.labels:
        return None
    curve = bpy.data.curves.new("STO_Vanity_Preview_Label", "FONT")
    if opts.font_path and os.path.isfile(opts.font_path):
        try:
            curve.font = bpy.data.fonts.load(opts.font_path, check_existing=True)
        except RuntimeError:
            pass
    curve.align_x = "RIGHT"
    curve.align_y = "BOTTOM"
    mat = bpy.data.materials.new("STO_Vanity_Preview_Label")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = 3.0
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(emit.outputs[0], out.inputs["Surface"])
    curve.materials.append(mat)
    tmp.datas.append(mat)
    text = tmp.link(bpy.data.objects.new("STO_Vanity_Preview_Label", curve))
    text.parent = cam
    text.matrix_parent_inverse = Matrix.Identity(4)

    # The view's corners at the label's depth, just past the near clip so the label covers the ship.
    c = cam.data
    frame = c.view_frame(scene=tmp.scene)
    if c.type == "ORTHO":
        depth, k = c.clip_start + 0.01 * max(1.0, c.ortho_scale), 1.0
    else:
        depth = c.clip_start * 4.0
        k = depth / max(1e-9, abs(frame[0].z))
    half_w = max(v.x for v in frame) * k
    half_h = max(v.y for v in frame) * k
    margin = half_h * 0.06
    curve.size = half_h * 2.0 * 0.06
    text.location = (half_w - margin, -half_h + margin, -depth)
    return text


def _tile_pixels(path: str):
    import numpy as np

    img = bpy.data.images.load(path, check_existing=False)
    try:
        w, h = img.size
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        return buf.reshape(h, w, 4)
    finally:
        bpy.data.images.remove(img)


def _remove_new_unused(known_mats: set, known_imgs: set) -> None:
    """Remove materials and images the preview created that nothing uses any more."""
    for mat in list(bpy.data.materials):
        if mat.users == 0 and mat.as_pointer() not in known_mats:
            bpy.data.materials.remove(mat)
    for img in list(bpy.data.images):
        if img.users == 0 and img.as_pointer() not in known_imgs:
            bpy.data.images.remove(img)


def render_vanity_preview(
    context,
    collection,
    shields: Sequence[VanityShield],
    apply_shield: Callable[[Optional[VanityShield]], None],
    restore: Callable[[], None],
    filepath: str,
    opts: PreviewOptions,
    progress: Optional[Callable[[int, int, str], None]] = None,
) -> Tuple[int, List[str]]:
    """Render `collection` once per shield (and bare, with `include_none`) and save the sheet to `filepath`.

    `apply_shield` puts a shield on the ship (None: none); `restore` puts back the ship's own vanity shield.
    Returns the number of tiles and the labels of shields that failed to apply.
    """
    import numpy as np

    entries: List[Optional[VanityShield]] = ([None] if opts.include_none else []) + list(shields)
    if not entries:
        raise ValueError("No vanity shields to render")
    known_mats = {m.as_pointer() for m in bpy.data.materials}
    known_imgs = {i.as_pointer() for i in bpy.data.images}

    filepath = bpy.path.abspath(filepath)
    if not filepath.lower().endswith(".png"):
        filepath += ".png"
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    stem = os.path.splitext(filepath)[0]
    tile_dir = f"{stem}_tiles" if opts.keep_tiles else tempfile.mkdtemp(prefix="sto_vanity_")
    os.makedirs(tile_dir, exist_ok=True)

    cols = max(1, min(opts.columns, len(entries)))
    rows = math.ceil(len(entries) / cols)
    tw, th = opts.tile_width, opts.tile_height
    sheet = np.zeros((rows * th, cols * tw, 4), dtype=np.float32)
    if not opts.transparent:
        sheet[..., 3] = 1.0

    failed: List[str] = []
    tmp = _TempScene(context.scene, collection, opts)
    sheet_img = None
    try:
        cam = _setup_camera(tmp, opts, context.evaluated_depsgraph_get())
        _setup_lights(tmp, cam)
        label_obj = _setup_label(tmp, cam, opts)
        chars = int(0.6 * tw / max(1.0, th * 0.06 * 0.55))  # label characters across 60% of a tile
        for i, shield in enumerate(entries):
            label = shield.label if shield is not None else NONE_LABEL
            if progress is not None:
                progress(i, len(entries), label)
            try:
                apply_shield(shield)
            except Exception as exc:  # noqa: BLE001 - one bad material must not stop the sheet
                print(f"[STO] vanity preview: {label} failed: {exc}")
                failed.append(label)
                label = f"{label} (failed)"
            if label_obj is not None:
                label_obj.data.body = _wrap_label(label, chars)
            tile_path = os.path.join(tile_dir, f"{i:03d}.png")
            tmp.scene.render.filepath = tile_path
            bpy.ops.render.render(write_still=True, scene=tmp.scene.name)
            tile = _tile_pixels(tile_path)
            r, c = divmod(i, cols)
            y0 = (rows - 1 - r) * th  # image rows run bottom-up
            sheet[y0 : y0 + tile.shape[0], c * tw : c * tw + tile.shape[1]] = tile[:th, :tw]
            _remove_new_unused(known_mats, known_imgs)

        sheet_img = bpy.data.images.new("STO_Vanity_Preview_Sheet", cols * tw, rows * th, alpha=True)
        sheet_img.pixels.foreach_set(sheet.ravel())
        sheet_img.filepath_raw = filepath
        sheet_img.file_format = "PNG"
        sheet_img.save()
    finally:
        if sheet_img is not None:
            bpy.data.images.remove(sheet_img)
        try:
            restore()
        finally:
            tmp.cleanup()
            _remove_new_unused(known_mats, known_imgs)
            if not opts.keep_tiles:
                shutil.rmtree(tile_dir, ignore_errors=True)
    return len(entries), failed
