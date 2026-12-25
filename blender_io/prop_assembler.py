"""Blender assembler for STO Props, Objlib.Bin Prefabs, Weapons, and Animated Objects."""

from __future__ import annotations

import math
import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..core.hogg import StoVfs
from ..core.materials import StoMaterialResolver
from ..core.modelheaders import StoModelHeaders
from ..core.mset import MsetFile, parse_mset_bytes
from ..core.props import (
    DEFAULT_MAX_TREE_DEPTH,
    DEFAULT_MAX_TREE_INSTANCES,
    ObjlibInstanceNode,
    ObjlibTreeStats,
    PropEntry,
    StoPropCatalog,
)
from .character_assembler import assemble_rigged_costume
from .material_builder import resolve_and_build_materials
from .mesh_builder import build_blender_mesh
from .ship_assembler import _filter_mset_models
from .world_anim_builder import build_anim_chain


def cryptic_trs_to_blender_matrix_4x4(
    pos: Tuple[float, float, float],
    rot_pyr: Tuple[float, float, float],
    scl: Tuple[float, float, float],
    scale: float = 0.3048,
) -> np.ndarray:
    """Convert Cryptic `(pos, PYR_radians, scale)` to a 4x4 Blender-space local matrix.

    Cryptic coordinates `(x, y, z)` map to Blender `(x, -z, y)` via basis matrix `B`:
    `R_b = B @ (R_y(yaw) @ R_x(pitch) @ R_z(roll)) @ B^T`.
    """
    pitch, yaw, roll = float(rot_pyr[0]), float(rot_pyr[1]), float(rot_pyr[2])
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cr, sr = math.cos(roll), math.sin(roll)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    r_c = ry @ rx @ rz

    basis = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    r_b = basis @ r_c @ basis.T

    sx = float(scl[0]) if abs(scl[0]) > 1e-6 else 1.0
    sy = float(scl[2]) if abs(scl[2]) > 1e-6 else 1.0
    sz = float(scl[1]) if abs(scl[1]) > 1e-6 else 1.0

    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = r_b * np.array([sx, sy, sz], dtype=np.float64)
    mat[:3, 3] = np.array(
        [float(pos[0]) * scale, -float(pos[2]) * scale, float(pos[1]) * scale],
        dtype=np.float64,
    )
    return mat


def _to_mathutils_matrix(mat4: np.ndarray):
    import mathutils

    return mathutils.Matrix(mat4.tolist())


def import_prop(
    vfs: StoVfs,
    resolver: StoMaterialResolver,
    catalog: StoPropCatalog,
    entry: PropEntry,
    *,
    model_headers: Optional[StoModelHeaders] = None,
    skip_collision: bool = True,
    import_skeleton: bool = True,
    import_animations: bool = True,
    max_animations: int = 25,
    lod_index: int = 0,
    scale: float = 0.3048,
    import_materials: bool = True,
    import_normals: bool = True,
    import_uvs: bool = True,
    import_vertex_colors: bool = True,
    import_weights: bool = True,
    prefer_htex: bool = True,
    pack_textures: bool = True,
    crunch_exe: Optional[str] = None,
    skip_hidden: bool = True,
    max_instances: int = DEFAULT_MAX_TREE_INSTANCES,
    max_depth: int = DEFAULT_MAX_TREE_DEPTH,
    tree_stats: Optional[ObjlibTreeStats] = None,
    import_loop_animations: bool = True,
) -> Tuple[object, List[object]]:
    """Import an STO Prop, Weapon, Prefab tree, or Animated Object into Blender.

    For Objlib prefabs, ``max_instances`` / ``max_depth`` bound the tree expansion
    (``0`` = unlimited). Pass an ``ObjlibTreeStats`` as ``tree_stats`` to find out
    whether the prefab was truncated; the result is also stored on the collection as
    ``sto_tree_truncated`` / ``sto_tree_summary`` custom properties.

    With ``import_loop_animations``, groups that carry a looping animation (spinning rings,
    swaying or pulsing parts) get keyframes that repeat forever; see ``world_anim_builder``.
    The number of animated nodes is stored on the collection as ``sto_animated_parts``.
    """
    if entry.source in ("dyncostume", "costume_prop"):
        parts, skel_path = catalog.resolve_animated_prop_parts(entry)
        if not parts:
            raise FileNotFoundError(f"No animated prop parts found for '{entry.display_name}' ({entry.prop_id})")
        return assemble_rigged_costume(
            vfs,
            resolver,
            entry.display_name,
            parts,
            skel_path,
            collection_prefix="STO_Prop_",
            default_bone="Base",
            model_headers=model_headers,
            import_skeleton=import_skeleton,
            import_animations=import_animations,
            max_animations=max_animations,
            lod_index=lod_index,
            scale=scale,
            import_materials=import_materials,
            import_normals=import_normals,
            import_uvs=import_uvs,
            import_vertex_colors=import_vertex_colors,
            import_weights=import_weights,
            prefer_htex=prefer_htex,
            pack_textures=pack_textures,
            crunch_exe=crunch_exe,
            skip_hidden=skip_hidden,
        )

    import bpy

    if tree_stats is None:
        tree_stats = ObjlibTreeStats()
    root_node = catalog.resolve_objlib_tree(
        entry.uid,
        skip_collision=skip_collision,
        max_depth=max_depth,
        max_instances=max_instances,
        stats=tree_stats,
    )
    if root_node is None:
        raise FileNotFoundError(f"No prop geometry found for '{entry.display_name}' ({entry.prop_id})")

    clean_name = re.sub(r"[^A-Za-z0-9_.\- ()]+", "_", entry.display_name).strip()
    col = bpy.data.collections.new(name=f"STO_Prop_{clean_name}"[:63])
    bpy.context.scene.collection.children.link(col)
    col["sto_tree_instances"] = tree_stats.instances
    col["sto_tree_truncated"] = tree_stats.truncated
    if tree_stats.truncated:
        col["sto_tree_summary"] = tree_stats.summary()

    mset_cache: Dict[str, MsetFile] = {}
    mesh_cache: Dict[Tuple[object, ...], object] = {}
    tex_cache: Dict[object, object] = {}
    all_objs: List[object] = []

    def _get_or_build_mesh(node: ObjlibInstanceNode):
        mset_path, model_name = node.mset_path, node.model_name
        mset = mset_cache.get(mset_path)
        if mset is None:
            mset = parse_mset_bytes(vfs.read_bytes(mset_path), convert_coords=True, max_lod=lod_index)
            mset_cache[mset_path] = mset

        selected = _filter_mset_models(
            mset.models,
            lod_index=lod_index,
            target_model_name=model_name or None,
            skip_hidden=skip_hidden,
            skip_sub_lods=True,
        )
        if not selected or not selected[0].lods:
            return None
        mod = selected[0]
        eff_lod_idx = min(lod_index, len(mod.lods) - 1)
        lod = mod.lods[eff_lod_idx]
        model_stem = os.path.basename(mset_path).rsplit(".", 1)[0]

        # (material, what the prefab changes in it) per material slot of the model
        used = []
        for raw_m in lod.materials if import_materials else ():
            eff_m = node.material_swaps.get(raw_m.strip().lower(), raw_m)
            if eff_m != raw_m and not resolver.has_material_def(eff_m):
                eff_m = raw_m
            used.append((raw_m, eff_m, resolver.relevant_overrides(eff_m, node.overrides)))
        cache_key = (mset_path.lower(), (mod.name or model_stem).lower(), eff_lod_idx, tuple(used))
        cached_mesh = mesh_cache.get(cache_key)
        if cached_mesh is not None:
            return cached_mesh

        mat_map = None
        if used:
            mat_map = {}
            for raw_m, eff_m, overrides in used:
                built = resolve_and_build_materials(
                    [eff_m],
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
                if eff_m in built:
                    mat_map[raw_m] = built[eff_m]

        mesh = build_blender_mesh(
            lod,
            mod.name or model_stem,
            scale=scale,
            import_normals=import_normals,
            import_uvs=import_uvs,
            import_vertex_colors=import_vertex_colors,
            material_map=mat_map,
        )
        mesh_cache[cache_key] = mesh
        return mesh

    identity_mat = _to_mathutils_matrix(np.eye(4, dtype=np.float64))
    animated = [0]

    def _add_mesh(node: ObjlibInstanceNode, name: str, parent_obj, local_mat) -> None:
        mesh = _get_or_build_mesh(node)
        if mesh is None:
            return
        mesh_obj = bpy.data.objects.new(name[:63], mesh)
        col.objects.link(mesh_obj)
        if parent_obj is not None:
            mesh_obj.parent = parent_obj
        if tuple(node.model_scale) != (1.0, 1.0, 1.0):
            local_mat = local_mat @ _to_mathutils_matrix(
                cryptic_trs_to_blender_matrix_4x4((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), node.model_scale)
            )
        mesh_obj.matrix_local = local_mat
        if node.tint is not None:
            mesh_obj.color = (*node.tint, 1.0)  # read by the materials (Object Info), as on maps
        all_objs.append(mesh_obj)

    def _spawn(node: ObjlibInstanceNode, parent_obj=None, is_root: bool = False, path: str = "") -> None:
        local_mat = (
            identity_mat
            if is_root
            else _to_mathutils_matrix(
                cryptic_trs_to_blender_matrix_4x4(node.pos, node.rot_pyr, node.scale, scale=scale)
            )
        )
        path = f"{path}/{node.name}"
        animate = import_loop_animations and node.anim is not None
        if node.children or animate:
            empty_obj = bpy.data.objects.new(node.name[:63], None)
            col.objects.link(empty_obj)
            if parent_obj is not None:
                empty_obj.parent = parent_obj
            empty_obj.matrix_local = local_mat
            holder = empty_obj
            if animate:
                holder = build_anim_chain(bpy, empty_obj, node.anim, col, scale=scale, phase_key=path)
                animated[0] += 1

            if node.mset_path:
                _add_mesh(node, node.model_name or node.name, holder, identity_mat)

            for i, child in enumerate(node.children):
                _spawn(child, parent_obj=holder, is_root=False, path=f"{path}#{i}")
        elif node.mset_path:
            _add_mesh(node, node.name, parent_obj, local_mat)

    _spawn(root_node, parent_obj=None, is_root=True)
    col["sto_animated_parts"] = animated[0]
    return col, all_objs
