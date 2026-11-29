"""NumPy-accelerated Blender 5.2 Mesh builder for STO MSET models."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..core.mset import MsetLod, MsetModel

_TAIL_NUM_RE = re.compile(r"^tail\d+$")
_EXACT_BONE_FALLBACKS: Dict[str, tuple[str, ...]] = {
    "teethu": ("head",),
    "teethl": ("jaw", "head"),
    "nosebridge": ("head",),
    "breastl": ("chest",),
    "breastr": ("chest",),
    "stomach": ("waist", "hips"),
    "earings": ("head",),
    "helmet": ("head",),
    "mouth": ("head",),
    "temple": ("head",),
}
_PREFIX_BONE_FALLBACKS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("cloth", ("hips",)),
    ("hair_", ("head",)),
    ("app_antenna", ("head",)),
    ("app_cait_", ("head",)),
    ("floater_head", ("head",)),
    ("ev_head", ("head",)),
    ("ev_chest", ("chest",)),
    ("muscle_head_jaw", ("jaw", "head")),
    ("muscle_head", ("head",)),
    ("muscle_neck", ("neck", "head")),
)


def _resolve_weight_bone(raw_name: str, skel_bone_lookup: Dict[str, str]) -> Optional[str]:
    low = raw_name.strip().lower()
    if not low:
        return None
    direct = skel_bone_lookup.get(low)
    if direct is not None:
        return direct

    cands = _EXACT_BONE_FALLBACKS.get(low)
    if cands is None:
        if _TAIL_NUM_RE.match(low):
            cands = ("tail", "hips")
        else:
            for px, px_cands in _PREFIX_BONE_FALLBACKS:
                if low.startswith(px):
                    cands = px_cands
                    break
    if cands:
        for cand in cands:
            hit = skel_bone_lookup.get(cand)
            if hit is not None:
                return hit
    return None


def build_blender_mesh(
    lod: MsetLod,
    mesh_name: str,
    *,
    scale: float = 0.3048,
    import_normals: bool = True,
    import_uvs: bool = True,
    import_vertex_colors: bool = True,
    material_map: Optional[Dict[str, object]] = None,
):
    """Create a Blender Mesh datablock from an MsetLod using vectorized foreach_set."""
    import bpy

    mesh = bpy.data.meshes.new(name=mesh_name)
    vert_count = int(lod.vert_count)
    tri_count = int(lod.tri_count)

    if vert_count == 0 or tri_count == 0:
        return mesh

    # 1. Vertices (flattened float32 XYZ)
    verts = lod.verts
    if scale != 1.0:
        verts = (verts * np.float32(scale)).astype(np.float32, copy=False)
    else:
        verts = np.ascontiguousarray(verts, dtype=np.float32)

    mesh.vertices.add(vert_count)
    mesh.vertices.foreach_set("co", verts.ravel())

    # 2. Loops & Polygons (all triangles)
    tris_flat = np.ascontiguousarray(lod.tris, dtype=np.int32).ravel()
    mesh.loops.add(tri_count * 3)
    mesh.loops.foreach_set("vertex_index", tris_flat)

    mesh.polygons.add(tri_count)
    mesh.polygons.foreach_set("loop_start", np.arange(0, tri_count * 3, 3, dtype=np.int32))
    mesh.polygons.foreach_set("loop_total", np.full(tri_count, 3, dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(tri_count, dtype=bool))

    # 3. Materials & per-polygon material_index from subobjects
    for mat_name in lod.materials:
        mat = material_map.get(mat_name) if material_map else bpy.data.materials.get(mat_name)
        if mat is None:
            mat = bpy.data.materials.new(name=mat_name)
        mesh.materials.append(mat)

    if lod.subobjects:
        mat_indices = np.zeros(tri_count, dtype=np.int32)
        for sub in lod.subobjects:
            end = min(tri_count, sub.tri_start + sub.tri_count)
            if sub.tri_start < end:
                mat_indices[sub.tri_start:end] = sub.material_index
        mesh.polygons.foreach_set("material_index", mat_indices)

    # 4. UV Maps (indexed per loop via tris_flat)
    if import_uvs and lod.uv0 is not None and len(lod.uv0) == vert_count:
        uv_layer = mesh.uv_layers.new(name="UVMap")
        uv_loops = np.ascontiguousarray(lod.uv0[tris_flat], dtype=np.float32).ravel()
        uv_layer.data.foreach_set("uv", uv_loops)

    if import_uvs and lod.uv1 is not None and len(lod.uv1) == vert_count:
        uv_layer2 = mesh.uv_layers.new(name="UVMap_2")
        uv_loops2 = np.ascontiguousarray(lod.uv1[tris_flat], dtype=np.float32).ravel()
        uv_layer2.data.foreach_set("uv", uv_loops2)

    # 5. Vertex Colors (BYTE_COLOR on CORNER domain)
    if import_vertex_colors and lod.colors is not None and len(lod.colors) == vert_count:
        col_attr = mesh.color_attributes.new(name="Color", type="BYTE_COLOR", domain="CORNER")
        col_loops = np.ascontiguousarray(lod.colors[tris_flat], dtype=np.float32).ravel()
        col_attr.data.foreach_set("color", col_loops)
    elif vert_count:
        # Without a colour stream the engine's Color0 is white (shader-graph materials read it,
        # e.g. Federation_Ship_01 window pods: LitColor = Diffuse * Color0). Blender would read black.
        col_attr = mesh.color_attributes.new(name="Color", type="BYTE_COLOR", domain="POINT")
        col_attr.data.foreach_set("color", np.ones(vert_count * 4, dtype=np.float32))

    mesh.update(calc_edges=True)

    # 6. Custom Split Normals (Blender 4.1+/5.2 sets custom normals directly without use_auto_smooth)
    if import_normals and lod.norms is not None and len(lod.norms) == vert_count:
        norms = np.ascontiguousarray(lod.norms, dtype=np.float32)
        lengths = np.linalg.norm(norms, axis=1, keepdims=True)
        valid = lengths[:, 0] > 1e-6
        norms[valid] /= lengths[valid]
        norms[~valid] = (0.0, 0.0, 1.0)
        mesh.normals_split_custom_set_from_vertices(norms)

    mesh.validate(verbose=False)
    return mesh


def apply_skin_weights(
    obj,
    lod: MsetLod,
    bone_names: Optional[Sequence[str]] = None,
    skel_bone_lookup: Optional[Dict[str, str]] = None,
    fallback_bone: Optional[str] = None,
) -> None:
    """Create Blender Vertex Groups on `obj` from MSET bone weights and matrix indices."""
    if lod.weights is None or lod.mat_indices is None:
        return

    weights = lod.weights
    mat_idxs = lod.mat_indices
    # Find all bone indices actually referenced with positive weight
    mask = weights > 1e-4
    used_bones = np.unique(mat_idxs[mask])
    if len(used_bones) == 0:
        return

    groups: Dict[int, object] = {}
    resolved_names: Dict[int, str] = {}
    head_related_missing = False

    for bi in used_bones:
        b_idx = int(bi)
        raw_name = bone_names[b_idx] if (bone_names and b_idx < len(bone_names)) else f"Bone_{b_idx:03d}"
        if skel_bone_lookup:
            gname = _resolve_weight_bone(raw_name, skel_bone_lookup)
            if gname is None:
                low_raw = raw_name.lower()
                if any(tok in low_raw for tok in ("head", "teeth", "jaw", "brow", "eye", "lip", "nose", "chin", "cheek", "hair", "ear", "cranium")):
                    head_related_missing = True
                continue
        else:
            gname = raw_name
        resolved_names[b_idx] = gname
        groups[b_idx] = obj.vertex_groups.get(gname) or obj.vertex_groups.new(name=gname)

    vert_count = int(lod.vert_count)
    valid_weight_sum = np.zeros(vert_count, dtype=np.float32)

    # Accumulate weights per resolved Blender bone name (summing when multiple source bones share a fallback)
    for b_idx, vg in groups.items():
        b_mask = (mat_idxs == b_idx) & mask
        rows, cols = np.nonzero(b_mask)
        if len(rows) == 0:
            continue
        vals = weights[rows, cols]
        np.add.at(valid_weight_sum, rows, vals)
        for v_idx, w in zip(rows.tolist(), vals.tolist()):
            vg.add([v_idx], float(w), "ADD")

    if skel_bone_lookup and vert_count > 0:
        unweighted = np.nonzero(valid_weight_sum <= 1e-4)[0]
        if len(unweighted) > 0:
            fb_name = None
            if fallback_bone:
                fb_name = skel_bone_lookup.get(fallback_bone.strip().lower())
            if fb_name is None and head_related_missing:
                fb_name = skel_bone_lookup.get("head")
            if fb_name is None:
                fb_name = skel_bone_lookup.get("base") or next(iter(skel_bone_lookup.values()), None)
            if fb_name is not None:
                fb_vg = obj.vertex_groups.get(fb_name) or obj.vertex_groups.new(name=fb_name)
                fb_vg.add(unweighted.tolist(), 1.0, "REPLACE")


def create_mesh_object(
    lod: MsetLod,
    name: str,
    *,
    collection=None,
    scale: float = 0.3048,
    import_normals: bool = True,
    import_uvs: bool = True,
    import_vertex_colors: bool = True,
    import_weights: bool = True,
    material_map: Optional[Dict[str, object]] = None,
    bone_names: Optional[Sequence[str]] = None,
    skel_bone_lookup: Optional[Dict[str, str]] = None,
    fallback_bone: Optional[str] = None,
):
    """Build a Blender Mesh and link an Object into the target collection."""
    import bpy

    mesh = build_blender_mesh(
        lod,
        name,
        scale=scale,
        import_normals=import_normals,
        import_uvs=import_uvs,
        import_vertex_colors=import_vertex_colors,
        material_map=material_map,
    )
    obj = bpy.data.objects.new(name, mesh)
    target_col = collection if collection is not None else bpy.context.collection
    target_col.objects.link(obj)

    if import_weights:
        apply_skin_weights(
            obj,
            lod,
            bone_names=bone_names,
            skel_bone_lookup=skel_bone_lookup,
            fallback_bone=fallback_bone,
        )

    return obj
