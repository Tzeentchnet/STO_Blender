"""Blender assembler for STO maps / zones (binned world cells -> linked-duplicate mesh objects).

Collection layout (one sub-tree per imported layer)::

    STO_Zone_<zone>
    └── <zone>:<layer>
        ├── .../Terrain                 the layer's heightfield terrain (one welded mesh, layered material)
        ├── .../Geometry                static models (shared meshes)
        │   └── .../Geometry/Interactive  models owned by an interactable (doors, consoles, ...)
        ├── .../Animation               pivots and keyframed empties of looping animations; the
        │                               models, lights and FX they move are parented to them
        ├── .../Lights/<type>           Blender lights, split by Cryptic light type
        ├── .../Volumes/<type>          water / sky fade / FX / occluder ... volumes (empties)
        ├── .../Gameplay/Interactables  interaction nodes (empties); owned entries are parented to them
        ├── .../Gameplay/Volumes/<type> playable area, duel and beacon volumes
        ├── .../FX                      FX emitter markers
        └── .../Sounds                  sound emitter markers
"""

from __future__ import annotations

import colorsys
import json
import math
import os
import re
from types import MappingProxyType
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..core.hogg import StoVfs
from ..core.material_db import MaterialOverrides
from ..core.materials import StoMaterialResolver
from ..core.mset import MsetFile, MsetLod, parse_mset_bytes
from ..core.zones import (
    GAMEPLAY_VOLUME_TYPES,
    TECHNICAL_VOLUME_TYPES,
    VOLUME_SPHERE,
    Mat3x4,
    StoZone,
    StoZoneCatalog,
    ZoneAnimation,
    ZoneEmitter,
    ZoneEntry,
    ZoneInteractable,
    ZoneLight,
    ZonePlacement,
    ZoneVolume,
    ZoneVolumeElement,
)
from ..core.terrain import TerrainMaterialDef, list_terrain_blocks, load_terrain, resolve_terrain_material
from .material_builder import resolve_and_build_materials
from .mesh_builder import build_blender_mesh
from .ship_assembler import _filter_mset_models
from .terrain_builder import build_terrain_object
from .texture_loader import load_vfs_texture
from .world_anim_builder import build_anim_chain

# Cryptic (x, y, z) Y-up -> Blender (x, -z, y) Z-up
_BASIS = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)

# LightData.light_type -> (Blender light type, sub-collection)
_LIGHT_TYPES = {
    1: ("SUN", "Directional"),
    2: ("POINT", "Point"),
    3: ("SPOT", "Spot"),
    4: ("SPOT", "Projector"),
    6: ("SPOT", "Aux Spot"),
}

# Order of the category collections inside a layer collection
_CATEGORY_ORDER = ("Terrain", "Geometry", "Animation", "Lights", "Volumes", "Gameplay", "FX", "Sounds")
_GAMEPLAY_ORDER = ("Interactables", "Volumes")


def cryptic_mat3x4_to_blender(m: Mat3x4, scale: float = 0.3048) -> np.ndarray:
    """Row-major Cryptic ``[R*S | t]`` (Y-up, feet) -> 4x4 Blender world matrix (Z-up, metres)."""
    a = np.asarray(m, dtype=np.float64)
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = _BASIS @ a[:, :3] @ _BASIS.T
    t = a[:, 3]
    out[:3, 3] = (t[0] * scale, -t[2] * scale, t[1] * scale)
    return out


def _clean(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.\- ()]+", "_", name).strip()[:63]


def zone_collection_name(zone: str, layer: str, path: Sequence[str] = ()) -> str:
    """``<zone>:<layer>[/<path>...]``, shortening the zone part so the name fits Blender's 63 chars."""
    tail = "/".join([layer, *path])
    room = 63 - len(tail) - 1
    if room < len(zone):
        zone = zone[: max(8, room)]
    return f"{zone}:{tail}"[:63]


def volume_collection_path(vol: ZoneVolume) -> Tuple[str, ...]:
    """Collection path below the layer collection for a volume (gameplay volumes go under Gameplay)."""
    cat = vol.category
    if cat.lower() in GAMEPLAY_VOLUME_TYPES:
        return ("Gameplay", "Volumes", cat)
    return ("Volumes", cat)


def volume_element_matrix(el: ZoneVolumeElement, scale: float = 0.3048) -> np.ndarray:
    """Blender world matrix for an empty drawing one volume element: a CUBE empty (display size 1,
    spanning -1..1) for boxes, a SPHERE empty (radius 1) for spheres."""
    a = np.asarray(el.matrix, dtype=np.float64)
    rot, pos = a[:, :3], a[:, 3]
    lo, hi = np.asarray(el.local_min, dtype=np.float64), np.asarray(el.local_max, dtype=np.float64)
    centre = (lo + hi) * 0.5
    if el.shape == VOLUME_SPHERE:
        half = np.full(3, max(el.radius, 1e-3))
    else:
        half = np.maximum(np.abs(hi - lo) * 0.5, 1e-3)
    m = np.empty((3, 4), dtype=np.float64)
    m[:, :3] = rot @ np.diag(half * scale)
    m[:, 3] = pos + rot @ centre
    return cryptic_mat3x4_to_blender(m, scale)


def interactable_label(it: ZoneInteractable) -> str:
    """Readable object name part: the display-name message key's last segment, else the model, else Node."""
    msg = it.display_name_msg.rsplit(".", 1)[-1] if it.display_name_msg else ""
    return msg or it.model_name or "Node"


def _set_custom_props(ob, props: Dict[str, Any]) -> None:
    """Store values as ``sto_*`` custom properties; nested data is kept as a JSON string."""
    for k, v in props.items():
        if v is None or v == "" or v == [] or v == {}:
            continue
        key = f"sto_{k}"[:63]
        try:
            if isinstance(v, bool):
                ob[key] = int(v)
            elif isinstance(v, (int, float, str)):
                ob[key] = v
            elif isinstance(v, (list, tuple)) and 0 < len(v) <= 16 and all(isinstance(x, (int, float)) for x in v):
                ob[key] = [float(x) for x in v]
            else:
                ob[key] = json.dumps(v, default=str)[:4096]
        except (TypeError, OverflowError, ValueError):
            ob[key] = str(v)[:4096]


def _flatten_props(props: Dict[str, Any]) -> Dict[str, Any]:
    """``{"WaterVolume": {"WaterDef": x}}`` -> ``{"WaterVolume_WaterDef": x}`` (one level deep)."""
    out: Dict[str, Any] = {}
    for group, data in props.items():
        if isinstance(data, dict):
            for k, v in data.items():
                out[f"{group}_{k}"] = v
        else:
            out[group] = data
    return out


class _ZoneCollections:
    """Lazily created, consistently named collection tree for one zone import."""

    def __init__(self, bpy, root, zone_name: str) -> None:
        self.bpy = bpy
        self.root = root
        self.zone = zone_name
        self._cols: Dict[Tuple[str, ...], object] = {}

    def get(self, layer: str, *path: str):
        key = (layer, *path)
        col = self._cols.get(key)
        if col is None:
            parent = self.root if not path else self.get(layer, *path[:-1])
            col = self.bpy.data.collections.new(name=zone_collection_name(self.zone, layer, path))
            parent.children.link(col)
            self._cols[key] = col
        return col

    def tidy(self, view_layer=None, hide_technical: bool = True) -> None:
        """Put category collections in a fixed order and hide engine-internal volume types."""

        def rank(order: Sequence[str], name: str) -> Tuple[int, str]:
            return (order.index(name) if name in order else len(order), name)

        for key, col in list(self._cols.items()):
            children = [(k[-1], c) for k, c in self._cols.items() if len(k) == len(key) + 1 and k[:-1] == key]
            if len(children) < 2:
                continue
            depth = len(key)
            order: Sequence[str] = ()
            if depth == 1:
                order = _CATEGORY_ORDER
            elif key[1:] == ("Gameplay",):
                order = _GAMEPLAY_ORDER
            children.sort(key=lambda kc: rank(order, kc[0]))
            for _, c in children:
                col.children.unlink(c)
            for _, c in children:
                col.children.link(c)

        if hide_technical and view_layer is not None:
            hidden = {
                c.name
                for k, c in self._cols.items()
                if len(k) == 3 and k[1] == "Volumes" and k[2].lower() in TECHNICAL_VOLUME_TYPES
            }
            if hidden:
                stack = [view_layer.layer_collection]
                while stack:
                    lc = stack.pop()
                    if lc.name in hidden:
                        lc.hide_viewport = True
                    stack.extend(lc.children)


def zone_materials_for(
    lod: MsetLod,
    subobject_materials: Sequence[Tuple[int, List[str]]],
    subobject_textures: Mapping[int, Tuple[str, ...]] = MappingProxyType({}),
) -> Dict[str, Tuple[str, Tuple[str, ...]]]:
    """What the zone draws in place of the model's own materials, from its per-subobject draw list.

    Maps the lowercase name of an original material to ``(material, textures)``; ``textures`` is empty
    unless the map swapped some. Materials drawn unchanged are left out.
    """
    drawn: Dict[str, Tuple[str, Tuple[str, ...]]] = {}
    if not lod.subobjects or not lod.materials:
        return drawn
    for sub_idx, mats in subobject_materials:
        if not mats or not (0 <= sub_idx < len(lod.subobjects)):
            continue
        mi = lod.subobjects[sub_idx].material_index
        if not (0 <= mi < len(lod.materials)):
            continue
        orig = lod.materials[mi].strip().lower()
        textures = subobject_textures.get(sub_idx, ())
        if textures or mats[0].strip().lower() != orig:
            drawn[orig] = (mats[0], textures)
    return drawn


def import_zone(
    vfs: StoVfs,
    resolver: StoMaterialResolver,
    catalog: StoZoneCatalog,
    zone_entry: ZoneEntry,
    *,
    layers: Optional[Iterable[str]] = None,
    lod_index: int = 0,
    scale: float = 0.3048,
    import_materials: bool = True,
    import_normals: bool = True,
    import_uvs: bool = True,
    import_vertex_colors: bool = True,
    prefer_htex: bool = True,
    pack_textures: bool = True,
    crunch_exe: Optional[str] = None,
    skip_hidden: bool = True,
    import_lights: bool = True,
    import_volumes: bool = True,
    import_interactables: bool = True,
    import_fx: bool = True,
    import_sounds: bool = True,
    hide_technical_volumes: bool = True,
    import_terrain: bool = True,
    terrain_lod: int = 0,
    terrain_layered: bool = True,
    max_placements: int = 0,
    import_animations: bool = True,
    progress: Optional[Callable[[int, int], None]] = None,
) -> Tuple[object, List[object], StoZone]:
    """Import a binned zone. Each unique (model, LOD, material swaps) gets one Mesh shared by all
    of its placements. Lights, volumes, interactables and FX / sound emitters go into their own
    collections (see the module docstring). Returns ``(root_collection, mesh_objects, zone)``."""
    import bpy
    import mathutils

    if layers is not None:
        layers = list(layers)
    zone = catalog.load_zone(
        zone_entry,
        layers=layers,
        include_lights=import_lights,
        include_volumes=import_volumes,
        include_interactables=import_interactables,
        include_fx=import_fx,
        include_sounds=import_sounds,
    )

    root = bpy.data.collections.new(name=f"STO_Zone_{_clean(zone_entry.name)}"[:63])
    bpy.context.scene.collection.children.link(root)
    cols = _ZoneCollections(bpy, root, _clean(zone_entry.name))

    # Interactables first, so that the entries they own can be parented to them as they are made
    owners: Dict[int, object] = {}
    owner_inv: Dict[int, object] = {}
    if import_interactables:
        for it in zone.interactables:
            ob = bpy.data.objects.new(f"Int_{interactable_label(it)}"[:63], None)
            ob.empty_display_type = "ARROWS"
            ob.empty_display_size = 0.5
            ob.matrix_world = mathutils.Matrix(cryptic_mat3x4_to_blender(it.matrix, scale).tolist())
            _set_custom_props(
                ob,
                {
                    "uid": it.uid,
                    "parent_uid": it.parent_uid,
                    "child_index": it.child_index if it.child_index >= 0 else None,
                    "model": it.model_name,
                    "interaction_class": it.interaction_class,
                    "display_name_msg": it.display_name_msg,
                    "override_fx": it.override_fx,
                    "additional_fx": it.additional_fx,
                    "interact_dist": it.interact_dist or None,
                    "target_dist": it.target_dist or None,
                    **it.flags,
                },
            )
            cols.get(it.layer, "Gameplay", "Interactables").objects.link(ob)
            if it.uid:
                owners[it.uid] = ob
        for it in zone.interactables:  # nested nodes (door states, console options, ...)
            if it.parent_uid and it.uid in owners and it.parent_uid in owners and it.parent_uid != it.uid:
                _parent_keep_world(owners[it.uid], it.parent_uid, owners, owner_inv)

    def attach(ob, parent_uid: int) -> None:
        if parent_uid and parent_uid in owners:
            _parent_keep_world(ob, parent_uid, owners, owner_inv)

    # Looping animations: a pivot empty per animation entry, with its keyframed chain below it
    anim_holders: Dict[Tuple[str, int], Tuple[object, object]] = {}  # -> (holder, rest world inverse)
    if import_animations and zone.animations:
        anim_holders = _build_zone_animations(bpy, mathutils, zone.animations, cols, scale, attach)

    def animate(ob, layer: str, animation_id: int) -> bool:
        """Parent ``ob`` into the chain of its animation without moving it at rest."""
        hit = anim_holders.get((layer, animation_id)) if animation_id else None
        if hit is None:
            return False
        holder, rest_inv = hit
        world = ob.matrix_world.copy()
        ob.parent = holder
        ob.matrix_parent_inverse = rest_inv
        ob.matrix_basis = world
        return True

    mset_cache: Dict[str, Optional[MsetFile]] = {}
    mesh_cache: Dict[Tuple[object, ...], object] = {}
    mat_cache: Dict[Tuple[str, Optional[MaterialOverrides]], object] = {}
    swap_cache: Dict[Tuple[str, Tuple[str, ...]], Optional[MaterialOverrides]] = {}
    tex_cache: Dict[object, object] = {}
    objs: List[object] = []
    failed: Dict[str, str] = {}

    def get_mset(path: str) -> Optional[MsetFile]:
        if path not in mset_cache:
            try:
                mset_cache[path] = parse_mset_bytes(vfs.read_bytes(path), convert_coords=True, max_lod=max(lod_index, 4))
            except Exception as exc:  # noqa: BLE001 - one bad model must not abort the map
                failed[path] = repr(exc)[:200]
                mset_cache[path] = None
        return mset_cache[path]

    def texture_swaps(material: str, textures: Tuple[str, ...]) -> Optional[MaterialOverrides]:
        if not textures:
            return None
        key = (material.lower(), textures)
        if key not in swap_cache:
            swap_cache[key] = resolver.baked_overrides(material, textures)
        return swap_cache[key]

    def get_mesh(p: ZonePlacement):
        mset = get_mset(p.mset_path)
        if mset is None:
            return None
        want_lod = max(lod_index, p.lod_index)
        selected = _filter_mset_models(
            mset.models, lod_index=want_lod, target_model_name=p.model_exact, skip_hidden=skip_hidden, skip_sub_lods=True
        )
        if not selected or not selected[0].lods:
            return None
        mod = selected[0]
        eff_lod = min(want_lod, len(mod.lods) - 1)
        lod = mod.lods[eff_lod]
        drawn = zone_materials_for(lod, p.subobject_materials, p.subobject_textures) if import_materials else {}
        key = (p.mset_path.lower(), (mod.name or p.model_exact).lower(), eff_lod, tuple(sorted(drawn.items())))
        if key in mesh_cache:
            return mesh_cache[key]

        mat_map = None
        if import_materials and lod.materials:
            model_stem = os.path.basename(p.mset_path).rsplit(".", 1)[0]
            mat_map = {}
            for raw in lod.materials:
                eff, textures = drawn.get(raw.strip().lower(), (raw, ()))
                overrides = texture_swaps(eff, textures)
                mat = mat_cache.get((eff.lower(), overrides))
                if mat is None:
                    built = resolve_and_build_materials(
                        [eff],
                        resolver,
                        vfs,
                        model_stem=model_stem,
                        model_name=mod.name or model_stem,
                        prefer_htex=prefer_htex,
                        pack_textures=pack_textures,
                        crunch_exe=crunch_exe,
                        tex_cache=tex_cache,
                        overrides=overrides,
                        as_costume=False,
                    )
                    mat = built.get(eff)
                    if mat is not None:
                        mat_cache[(eff.lower(), overrides)] = mat
                if mat is not None:
                    mat_map[raw] = mat

        mesh = build_blender_mesh(
            lod,
            (mod.name or p.model_exact)[:63],
            scale=scale,
            import_normals=import_normals,
            import_uvs=import_uvs,
            import_vertex_colors=import_vertex_colors,
            material_map=mat_map,
        )
        mesh_cache[key] = mesh
        return mesh

    placements = zone.placements
    if max_placements > 0:
        placements = placements[:max_placements]
    total = len(placements)
    for i, p in enumerate(placements):
        if progress is not None and (i % 200 == 0):
            progress(i, total)
        if not p.mset_path:
            continue
        mesh = get_mesh(p)
        if mesh is None or not mesh.vertices:
            continue
        ob = bpy.data.objects.new(p.model_name[:63], mesh)
        ob.matrix_world = mathutils.Matrix(cryptic_mat3x4_to_blender(p.matrix, scale).tolist())
        if p.tint and tuple(p.tint) != (1.0, 1.0, 1.0, 1.0):
            ob.color = tuple(p.tint)
        if p.parent_uid:
            ob["sto_interactable_uid"] = p.parent_uid
            cols.get(p.layer, "Geometry", "Interactive").objects.link(ob)
            if not animate(ob, p.layer, p.animation_id):
                attach(ob, p.parent_uid)
        else:
            cols.get(p.layer, "Geometry").objects.link(ob)
            animate(ob, p.layer, p.animation_id)
        objs.append(ob)

    n_terrain_tris = 0
    if import_terrain:
        wanted = {name.lower() for name in (layers if layers is not None else zone_entry.layers)}
        terrain_mats: Dict[str, TerrainMaterialDef] = {}

        def terrain_material(name: str) -> TerrainMaterialDef:
            if name not in terrain_mats:
                terrain_mats[name] = resolve_terrain_material(resolver, name, prefer_htex=prefer_htex)
            return terrain_mats[name]

        def terrain_texture(vfs_path: str):
            try:
                return load_vfs_texture(
                    vfs,
                    vfs_path,
                    colorspace="Non-Color",
                    pack_into_blend=pack_textures,
                    crunch_exe=crunch_exe,
                    session_cache=tex_cache,
                )
            except Exception as exc:  # noqa: BLE001 - one bad texture should not stop the import
                zone.warnings.append(f"terrain texture {vfs_path}: {exc}")
                return None

        for blk in list_terrain_blocks(vfs, zone_entry.path):
            if blk.name.lower() not in wanted:
                continue
            res = load_terrain(vfs, zone_entry.path, blk.name, terrain_lod, load_colors=import_materials)
            zone.warnings.extend(f"terrain '{blk.name}': {w}" for w in res.warnings[:10])
            ob = build_terrain_object(
                res,
                f"Terrain_{_clean(zone_entry.name)}_{blk.name}",
                scale=scale,
                import_materials=import_materials,
                import_normals=import_normals,
                pack_textures=pack_textures,
                material_lookup=terrain_material if terrain_layered else None,
                texture_loader=terrain_texture if terrain_layered else None,
            )
            if ob is None:
                continue
            cols.get(blk.name, "Terrain").objects.link(ob)
            n_terrain_tris += len(ob.data.polygons)
            zone.stats["terrain_tiles"] = zone.stats.get("terrain_tiles", 0) + len(res.tiles)
    zone.stats["terrain_triangles"] = n_terrain_tris

    n_lights = 0
    if import_lights:
        for lt in zone.lights:
            ob = _spawn_light(bpy, mathutils, lt, scale)
            if ob is None:
                continue
            cols.get(lt.layer, "Lights", _LIGHT_TYPES[lt.light_type][1]).objects.link(ob)
            if not animate(ob, lt.layer, lt.animation_id):
                attach(ob, lt.parent_uid)
            n_lights += 1

    n_volumes = 0
    if import_volumes:
        for vol in zone.volumes:
            col = cols.get(vol.layer, *volume_collection_path(vol))
            for ob in _spawn_volume(bpy, mathutils, vol, scale):
                col.objects.link(ob)
                attach(ob, vol.parent_uid)
                n_volumes += 1

    for enabled, emitters, cat, display in (
        (import_fx, zone.fx, "FX", "PLAIN_AXES"),
        (import_sounds, zone.sounds, "Sounds", "SPHERE"),
    ):
        if not enabled:
            continue
        for em in emitters:
            ob = _spawn_emitter(bpy, mathutils, em, display, scale)
            cols.get(em.layer, cat).objects.link(ob)
            if not animate(ob, em.layer, em.animation_id):
                attach(ob, em.parent_uid)

    cols.tidy(bpy.context.view_layer, hide_technical=hide_technical_volumes)

    if failed:
        zone.warnings.append(f"{len(failed)} model file(s) failed to parse: " + ", ".join(list(failed)[:5]))
    zone.stats["objects"] = len(objs)
    zone.stats["unique_meshes"] = sum(1 for m in mesh_cache.values() if m is not None)
    zone.stats["light_objects"] = n_lights
    zone.stats["volume_objects"] = n_volumes
    zone.stats["animated_pivots"] = len(anim_holders)
    if progress is not None:
        progress(total, total)
    return root, objs, zone


def _build_zone_animations(bpy, mathutils, animations: Sequence[ZoneAnimation], cols, scale: float, attach):
    """Create a pivot empty per animation entry and keyframe its chain. A nested animation
    (``parent_id``) rides on its parent's chain; a top-level one goes to its interactable.
    Returns ``{(layer, id): (innermost chain object, inverse of the pivot's rest world matrix)}``."""
    by_key = {(a.layer, a.id): a for a in animations}
    worlds = {k: mathutils.Matrix(cryptic_mat3x4_to_blender(a.matrix, scale).tolist()) for k, a in by_key.items()}
    out: Dict[Tuple[str, int], Tuple[object, object]] = {}
    building: set = set()

    def build(key) -> Optional[Tuple[object, object]]:
        if key in out:
            return out[key]
        if key in building:  # cyclic parent ids: build without the parent
            return None
        building.add(key)
        a = by_key[key]
        pivot = bpy.data.objects.new(f"Anim_{a.id}"[:63], None)
        pivot.empty_display_type = "ARROWS"
        pivot.empty_display_size = 0.25
        pivot.hide_render = True
        cols.get(a.layer, "Animation").objects.link(pivot)
        pivot.matrix_world = worlds[key]
        parent = by_key.get((a.layer, a.parent_id)) if a.parent_id else None
        hit = build((a.layer, a.parent_id)) if parent is not None else None
        if hit is not None:
            holder, rest_inv = hit
            pivot.parent = holder
            pivot.matrix_parent_inverse = rest_inv
            pivot.matrix_basis = worlds[key]
        else:
            attach(pivot, a.parent_uid)
        pivot["sto_animation_id"] = a.id
        holder = build_anim_chain(bpy, pivot, a.anim, cols.get(a.layer, "Animation"), scale=scale)
        out[key] = (holder, worlds[key].inverted())
        building.discard(key)
        return out[key]

    for key in by_key:
        build(key)
    return out


def _parent_keep_world(ob, parent_uid: int, owners: Dict[int, object], owner_inv: Dict[int, object]) -> None:
    """Parent ``ob`` to the interactable ``parent_uid`` without moving it (no-op if it would loop)."""
    parent = owners[parent_uid]
    p = parent
    while p is not None:  # refuse cycles (ob is already an ancestor of the parent)
        if p is ob:
            return
        p = p.parent
    inv = owner_inv.get(parent_uid)
    if inv is None:
        inv = owner_inv[parent_uid] = parent.matrix_world.inverted()
    world = ob.matrix_world.copy()
    ob.parent = parent
    ob.matrix_parent_inverse = inv
    ob.matrix_basis = world


def _spawn_volume(bpy, mathutils, vol: ZoneVolume, scale: float) -> List[object]:
    out = []
    cat = vol.category
    for i, el in enumerate(vol.elements):
        name = f"Vol_{cat}" if len(vol.elements) == 1 else f"Vol_{cat}_{i}"
        ob = bpy.data.objects.new(name[:63], None)
        ob.empty_display_type = "SPHERE" if el.shape == VOLUME_SPHERE else "CUBE"
        ob.empty_display_size = 1.0
        ob.matrix_world = mathutils.Matrix(volume_element_matrix(el, scale).tolist())
        ob.hide_render = True
        _set_custom_props(
            ob,
            {
                "volume_types": ", ".join(vol.types),
                "shape": "sphere" if el.shape == VOLUME_SPHERE else "box",
                "radius_ft": el.radius if el.shape == VOLUME_SPHERE else None,
                "face_bits": el.face_bits or None,
                "indoor": vol.indoor or None,
                "occluder": vol.occluder or None,
                "water_condition": vol.water_condition,
                **_flatten_props(vol.properties),
            },
        )
        out.append(ob)
    return out


def _spawn_emitter(bpy, mathutils, em: ZoneEmitter, display: str, scale: float):
    prefix = "FX" if em.kind == "fx" else "Snd"
    label = em.name.replace("\\", "/").rsplit("/", 1)[-1] or em.props.get("editor_group") or "Unnamed"
    ob = bpy.data.objects.new(f"{prefix}_{label}"[:63], None)
    ob.empty_display_type = display
    ob.empty_display_size = 0.25
    ob.matrix_world = mathutils.Matrix(cryptic_mat3x4_to_blender(em.matrix, scale).tolist())
    ob.hide_render = True
    _set_custom_props(ob, {("fx" if em.kind == "fx" else "event"): em.name, **em.props})
    return ob


def _spawn_light(bpy, mathutils, lt: ZoneLight, scale: float):
    if lt.light_type not in _LIGHT_TYPES:
        return None
    ltype, kind = _LIGHT_TYPES[lt.light_type]
    data = bpy.data.lights.new(name=f"STO_Light_{kind.replace(' ', '')}", type=ltype)
    h, s, v = lt.diffuse_hsv
    r, g, b = colorsys.hsv_to_rgb((h % 360.0) / 360.0, max(0.0, min(1.0, s)), 1.0)
    data.color = (r, g, b)
    if ltype == "SUN":
        data.energy = max(0.0, v) * lt.intensity * 3.0
    else:
        radius_m = max(lt.outer_radius, 1.0) * scale
        # Rough match of the engine's falloff-to-zero at outer_radius: about `v` irradiance at R/2
        data.energy = max(0.0, v) * lt.intensity * math.pi * radius_m * radius_m * 0.25
        data.use_custom_distance = True
        data.cutoff_distance = radius_m
        data.shadow_soft_size = min(0.25, radius_m * 0.05)
    if ltype == "SPOT":
        # Cone angles are stored in degrees (half-angles)
        outer = math.radians(lt.outer_cone_angle if lt.outer_cone_angle > 0 else 45.0)
        inner = math.radians(max(0.0, lt.inner_cone_angle))
        data.spot_size = max(0.01, min(math.pi, outer * 2.0))
        data.spot_blend = max(0.0, min(1.0, 1.0 - inner / outer)) if outer > 0 else 0.15
    data.use_shadow = lt.cast_shadows
    ob = bpy.data.objects.new(data.name, data)
    mw = cryptic_mat3x4_to_blender(lt.matrix, scale)
    # Assumed: lights shine along their local -Y (Cryptic, Y-up), which the basis change maps to
    # Blender's local -Z. Most ESD ceiling spots fit this (see docs/formats/zones.md).
    ob.matrix_world = mathutils.Matrix(mw.tolist())
    return ob
