"""Blender assembler for preassembled STO Characters and rigged costume props."""

from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

from ..core.characters import CharacterEntry, StoCharacterCatalog
from ..core.hogg import StoVfs
from ..core.materials import StoMaterialResolver
from ..core.modelheaders import StoModelHeaders
from ..core.skel import parse_skel_bytes
from .anim_builder import import_animations_for_armature
from .armature_builder import (
    attach_armature_modifier,
    bind_rigid_mesh_to_bone,
    build_blender_armature,
    compute_skel_world_matrices,
)
from .ship_assembler import import_mset_from_vfs


def assemble_rigged_costume(
    vfs: StoVfs,
    resolver: StoMaterialResolver,
    display_name: str,
    parts: Sequence[object],
    skel_path: Optional[str],
    *,
    collection_prefix: str = "STO_Char_",
    default_bone: str = "Base",
    model_headers: Optional[StoModelHeaders] = None,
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
) -> Tuple[object, List[object]]:
    """Assemble a rigged STO character or animated prop from resolved parts and `.skel`."""
    import bpy

    if model_headers is None:
        model_headers = StoModelHeaders(vfs)

    clean_name = re.sub(r"[^A-Za-z0-9_.\- ()]+", "_", display_name).strip()
    col = bpy.data.collections.new(name=f"{collection_prefix}{clean_name}"[:63])
    bpy.context.scene.collection.children.link(col)

    skel_data = None
    arm_obj = None
    skel_world_mats: Dict[str, object] = {}
    skel_bone_lookup: Dict[str, str] = {}
    if import_skeleton and skel_path and vfs.exists(skel_path):
        skel_data = parse_skel_bytes(vfs.read_bytes(skel_path))
        arm_obj = build_blender_armature(
            skel_data,
            os.path.basename(skel_path).rsplit(".", 1)[0],
            collection=col,
            scale=scale,
            skel_path=skel_path,
        )
        skel_world_mats = compute_skel_world_matrices(skel_data, scale=scale)
        skel_bone_lookup = {b.name.lower(): b.name for b in skel_data.bones}

    tex_cache: Dict[object, object] = {}
    all_objs: List[object] = []

    for part in parts:
        part_bone_name = None
        rest_mat = None
        if arm_obj is not None:
            part_bone_name = model_headers.resolve_skeleton_bone(part.bone, skel_bone_lookup.values())
            rest_mat = skel_world_mats.get(part_bone_name.lower()) if part_bone_name else None

        objs = import_mset_from_vfs(
            vfs,
            resolver,
            part.mset_path,
            collection=col,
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
            tex_cache=tex_cache,
            skip_hidden=skip_hidden,
            target_model_name=part.model_name or None,
            material_override=part.material_name,
            model_headers=model_headers,
            skel_bone_lookup=skel_bone_lookup or None,
            fallback_bone=part_bone_name or default_bone,
            preferred_ctexs=getattr(part, "ctex_names", ()),
            tint_colors=getattr(part, "colors", None),
            skin_color=getattr(part, "skin_color", None),
            overrides=getattr(part, "overrides", None),
            as_costume=getattr(part, "as_costume", True),
        )
        if arm_obj is not None and objs:
            for obj in objs:
                if getattr(obj, "vertex_groups", None) and len(obj.vertex_groups) > 0:
                    attach_armature_modifier(obj, arm_obj, rest_matrix=rest_mat)
                else:
                    bind_rigid_mesh_to_bone(obj, arm_obj, part_bone_name or default_bone, rest_mat)
        all_objs.extend(objs)

    if arm_obj is not None and import_animations and skel_path:
        import_animations_for_armature(
            vfs,
            arm_obj,
            skel_data,
            skel_path,
            scale=scale,
            max_animations=max_animations,
        )

    if arm_obj is not None:
        # Make the rig the selected, active object so the Action Editor immediately shows its clips
        try:
            for o in bpy.context.view_layer.objects:
                if o.select_get():
                    o.select_set(False)
            arm_obj.select_set(True)
            bpy.context.view_layer.objects.active = arm_obj
        except (AttributeError, RuntimeError):
            pass

    return col, all_objs


def import_character(
    vfs: StoVfs,
    resolver: StoMaterialResolver,
    catalog: StoCharacterCatalog,
    entry: CharacterEntry,
    *,
    model_headers: Optional[StoModelHeaders] = None,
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
) -> Tuple[object, List[object]]:
    """Import an assembled STO character with exact parts, materials, skeleton, and animations."""
    parts, skel_path = catalog.resolve_character_parts(entry)
    if not parts:
        raise FileNotFoundError(f"No character geometry parts found for '{entry.display_name}' ({entry.costume_id})")

    return assemble_rigged_costume(
        vfs,
        resolver,
        entry.display_name,
        parts,
        skel_path,
        collection_prefix="STO_Char_",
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
