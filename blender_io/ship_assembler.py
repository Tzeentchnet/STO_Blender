"""High-level importer, assembled Retail Ship importer, and multi-part STO Ship Kit assembler."""

from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from ..core.atrk import parse_atrk_bytes
from ..core.hogg import StoVfs
from ..core.material_db import MaterialOverrides
from ..core.materials import StoMaterialResolver
from ..core.modelheaders import Mountpoint, StoModelHeaders
from ..core.mset import MsetFile, MsetModel, parse_mset_bytes, read_mset_model_names
from ..core.ships import (
    RetailShipEntry,
    ShipFxCostume,
    StoShipCatalog,
    _skel_path_priority,
    classify_ship_part_kind,
    is_ship_root_proxy,
)
from ..core.skel import apply_mountpoint_overrides, parse_skel_bytes
from .anim_builder import build_blender_action, import_animations_for_armature
from .armature_builder import (
    _cryptic_quat_to_blender,
    _cryptic_vec3_to_blender,
    attach_armature_modifier,
    bind_rigid_mesh_to_bone,
    build_blender_armature,
    compute_skel_world_matrices,
)
from .material_builder import resolve_and_build_materials
from .mesh_builder import create_mesh_object
from .ship_skins import PART_BONE_KEY, PART_MSET_KEY, PART_STYLE_KEY, record_kit_skins, tag_part_object

FX_COSTUME_KEY = "sto_fx_costume"  # set on the armatures and meshes of a costume an FX spawns on the ship

# Sub-LOD models end in _L1.._L4, sometimes zero-padded or with a stray underscore (_L002, _L2_).
_SUB_LOD_SUFFIX_RE = re.compile(r"_l0*([1-4])_?$", re.IGNORECASE)
# Models never drawn in game: hidden copies (_HIDDEN, _HIDDEN_0) and collision meshes (_COLL, _L2_COLL).
_UNDRAWN_SUFFIX_RE = re.compile(r"(_hidden(_\d+)?|_coll)$", re.IGNORECASE)
_SLOT_TOKEN_RE = re.compile(
    r"_(saucer[a-z]*winpods|hullwinpods|missionpodwinpods|saucer[a-z]*|hull|nacelle[a-z]*|stanchion[a-z]*|missionpod|pylon[a-z]*|winpods|bridge|neck|deflector)",
    re.IGNORECASE,
)


def _models_at_lod(models: List[MsetModel], lod_index: int) -> List[MsetModel]:
    """One model per piece, at the wanted detail level.

    A piece keeps its lower detail either in the model itself (extra LODs) or in models of their own named
    `<piece>_L1`, `<piece>_L2`, ... Importing those next to the piece would stack every level on it, so
    each piece is replaced by its most reduced version that is not beyond `lod_index`.
    """
    base = [m for m in models if not _SUB_LOD_SUFFIX_RE.search(m.name.strip())]
    if not base:
        return models
    if lod_index <= 0:
        return base
    subs: Dict[str, Dict[int, MsetModel]] = {}
    for m in models:
        hit = _SUB_LOD_SUFFIX_RE.search(m.name.strip())
        if hit and m.lods:
            subs.setdefault(m.name.strip()[: hit.start()].lower(), {}).setdefault(int(hit.group(1)), m)
    out: List[MsetModel] = []
    for m in base:
        own = len(m.lods) - 1  # the lowest detail level the model holds itself
        levels = [k for k in subs.get(m.name.strip().lower(), ()) if own < k <= lod_index]
        out.append(subs[m.name.strip().lower()][max(levels)] if levels else m)
    return out


def _filter_mset_models(
    models: List[MsetModel],
    *,
    lod_index: int = 0,
    target_model_name: Optional[str] = None,
    skip_hidden: bool = True,
    skip_sub_lods: bool = True,
    exclude_model_names: Optional[Set[str]] = None,
) -> List[MsetModel]:
    if exclude_model_names:
        # A model's sub-LODs go with it: left behind, they would stand in for it below.
        models = [m for m in models if _SUB_LOD_SUFFIX_RE.sub("", m.name.strip()).lower() not in exclude_model_names]
    if not models:
        return []

    if target_model_name:
        low_target = target_model_name.strip().lower()
        exact = [m for m in models if m.name.strip().lower() == low_target]
        if exact:
            if skip_sub_lods and lod_index > 0 and not _SUB_LOD_SUFFIX_RE.search(low_target):
                family = [m for m in models if _SUB_LOD_SUFFIX_RE.sub("", m.name.strip()).lower() == low_target]
                return _models_at_lod(family, lod_index)
            return exact

    filtered = list(models)
    if skip_hidden:
        non_hidden = [m for m in filtered if not _UNDRAWN_SUFFIX_RE.search(m.name.strip())]
        if non_hidden:
            filtered = non_hidden

    return _models_at_lod(filtered, lod_index) if skip_sub_lods else filtered


def _part_x_extent_lookup(vfs: StoVfs, part_meshes: Dict[str, Tuple[str, Optional[str]]]):
    """Return `bone_lower -> (min_x, max_x)` of a part's LOD0 mesh in raw Cryptic space, read on first use.

    `apply_mountpoint_overrides` asks for it only when a mountpoint would move a part across the centerline.
    """
    cache: Dict[str, Optional[Tuple[float, float]]] = {}

    def lookup(bone_lower: str) -> Optional[Tuple[float, float]]:
        if bone_lower in cache:
            return cache[bone_lower]
        extent = None
        hit = part_meshes.get(bone_lower)
        if hit is not None:
            mset_path, model_name = hit
            try:
                mset = parse_mset_bytes(vfs.read_bytes(mset_path), convert_coords=False, max_lod=0)
                xs = [
                    m.lods[0].verts[:, 0]
                    for m in _filter_mset_models(mset.models, target_model_name=model_name)
                    if m.lods and len(m.lods[0].verts)
                ]
                if xs:
                    extent = (float(min(x.min() for x in xs)), float(max(x.max() for x in xs)))
            except Exception:
                extent = None
        cache[bone_lower] = extent
        return extent

    return lookup


def import_mset_from_vfs(
    vfs: StoVfs,
    resolver: StoMaterialResolver,
    vfs_path: str,
    *,
    collection=None,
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
    tex_cache: Optional[Dict[object, object]] = None,
    skip_hidden: bool = True,
    target_model_name: Optional[str] = None,
    material_override: str = "",
    skip_sub_lods: bool = True,
    bone_names: Optional[List[str]] = None,
    model_headers: Optional[StoModelHeaders] = None,
    skel_bone_lookup: Optional[Dict[str, str]] = None,
    fallback_bone: Optional[str] = None,
    preferred_ctexs: Sequence[str] = (),
    tint_colors: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    skin_color: Optional[Tuple[int, int, int, int]] = None,
    overrides: Optional[MaterialOverrides] = None,
    as_costume: bool = True,
    exclude_model_names: Optional[Set[str]] = None,
) -> List[object]:
    """Import an .mset from StoVfs into Blender objects.

    `exclude_model_names` (lowercase) are skipped: a kit part's copies of models another part imports.
    `as_costume`: the materials may be costume materials (see `MaterialDatabase.resolve_graph`).
    """
    raw = vfs.read_bytes(vfs_path)
    mset: MsetFile = parse_mset_bytes(raw, convert_coords=True, max_lod=lod_index)
    model_stem = os.path.basename(vfs_path).rsplit(".", 1)[0]
    if model_headers is None and import_weights:
        model_headers = StoModelHeaders(vfs)

    selected_models = _filter_mset_models(
        mset.models,
        lod_index=lod_index,
        target_model_name=target_model_name,
        skip_hidden=skip_hidden,
        skip_sub_lods=skip_sub_lods,
        exclude_model_names=exclude_model_names,
    )

    created: List[object] = []
    for mod in selected_models:
        if not mod.lods:
            continue
        lod = mod.lods[min(lod_index, len(mod.lods) - 1)]
        mat_map = None
        if import_materials and lod.materials:
            mat_map = resolve_and_build_materials(
                lod.materials,
                resolver,
                vfs,
                model_stem=model_stem,
                model_name=mod.name or model_stem,
                material_override=material_override,
                prefer_htex=prefer_htex,
                pack_textures=pack_textures,
                crunch_exe=crunch_exe,
                tex_cache=tex_cache,
                preferred_ctexs=preferred_ctexs,
                tint_colors=tint_colors,
                skin_color=skin_color,
                overrides=overrides,
                as_costume=as_costume,
            )

        mod_bone_names = bone_names
        if mod_bone_names is None and import_weights and model_headers is not None:
            mod_bone_names = model_headers.get_bone_names(mod.name or model_stem, model_stem)

        obj = create_mesh_object(
            lod,
            mod.name or model_stem,
            collection=collection,
            scale=scale,
            import_normals=import_normals,
            import_uvs=import_uvs,
            import_vertex_colors=import_vertex_colors,
            import_weights=import_weights,
            material_map=mat_map,
            bone_names=mod_bone_names,
            skel_bone_lookup=skel_bone_lookup,
            fallback_bone=fallback_bone,
        )
        tag_part_object(obj, vfs_path, mod.name or model_stem, lod.materials)
        created.append(obj)
    return created


def import_retail_ship(
    vfs: StoVfs,
    resolver: StoMaterialResolver,
    catalog: StoShipCatalog,
    entry: RetailShipEntry,
    *,
    model_headers: Optional[StoModelHeaders] = None,
    include_winpods: bool = True,
    include_decals: bool = False,
    import_skeleton: bool = True,
    import_animations: bool = True,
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
) -> tuple[object, List[object]]:
    """Import an assembled STO retail ship with exact parts, materials, skeleton, and animations."""
    import bpy

    parts, skel_path = catalog.resolve_retail_ship_parts(entry)
    if not parts:
        raise FileNotFoundError(f"No ship geometry parts found for '{entry.display_name}' ({entry.costume_id})")

    if model_headers is None:
        model_headers = StoModelHeaders(vfs)

    clean_name = re.sub(r"[^A-Za-z0-9_.\- ()]+", "_", entry.display_name).strip()
    col = bpy.data.collections.new(name=f"STO_{clean_name}"[:63])
    bpy.context.scene.collection.children.link(col)

    skel_data = None
    arm_obj = None
    skel_world_mats: Dict[str, object] = {}
    skel_bone_lookup: Dict[str, str] = {}
    if import_skeleton and skel_path:
        skel_data = parse_skel_bytes(vfs.read_bytes(skel_path))
        skel_bone_names = [b.name for b in skel_data.bones]
        part_bones: List[str] = []
        part_mountpoints: Dict[str, Dict[str, Mountpoint]] = {}
        part_meshes: Dict[str, Tuple[str, Optional[str]]] = {}
        skinned_bones: set[str] = set()
        for part in parts:
            if part.part_kind != "hull":
                continue
            pbone = model_headers.resolve_skeleton_bone(part.bone, skel_bone_names)
            if not pbone:
                continue
            pbone_l = pbone.lower()
            part_bones.append(pbone_l)
            part_meshes.setdefault(pbone_l, (part.mset_path, part.model_name or None))
            mset_stem = os.path.basename(part.mset_path).rsplit(".", 1)[0]
            mod_name = part.model_name or mset_stem
            mps = model_headers.get_mountpoints(mod_name, mset_stem)
            if mps:
                part_mountpoints[pbone_l] = mps
            sb = model_headers.get_bone_names(mod_name, mset_stem)
            if sb and len(sb) > 1:
                skinned_bones.update(bn.lower() for bn in sb[1:])
        if part_mountpoints:
            skel_data = apply_mountpoint_overrides(
                skel_data,
                part_mountpoints,
                part_bones=part_bones,
                skinned_bones=skinned_bones,
                part_x_extent=_part_x_extent_lookup(vfs, part_meshes),
            )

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
        if part.part_kind == "winpod" and not include_winpods:
            continue
        if part.part_kind == "decal" and not include_decals:
            continue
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
            skip_hidden=True,
            target_model_name=part.model_name or None,
            material_override=part.material_name,
            preferred_ctexs=part.ctex_names,
            tint_colors=part.colors,
            overrides=part.overrides,
            model_headers=model_headers,
            skel_bone_lookup=skel_bone_lookup or None,
            fallback_bone=part_bone_name or "Hull",
        )
        for obj in objs:
            obj[PART_STYLE_KEY] = part.cgeo_name.lower()  # skins restyle retail parts by Costumegeometry name
            obj[PART_BONE_KEY] = part.bone  # vanity shields re-skin the parts on the bones they list
        if arm_obj is not None and objs:
            for obj in objs:
                if getattr(obj, "vertex_groups", None) and len(obj.vertex_groups) > 0:
                    attach_armature_modifier(obj, arm_obj, rest_matrix=rest_mat)
                else:
                    bind_rigid_mesh_to_bone(obj, arm_obj, part_bone_name or "Hull", rest_mat)
        all_objs.extend(objs)

    all_objs.extend(
        attach_fx_costumes(
            vfs,
            resolver,
            resolve_ship_fx_costumes(catalog, arm_obj, entry.skeleton_name),
            arm_obj,
            col,
            scale=scale,
            import_animations=import_animations,
            lod_index=lod_index,
            import_materials=import_materials,
            import_normals=import_normals,
            import_uvs=import_uvs,
            import_vertex_colors=import_vertex_colors,
            import_weights=import_weights,
            prefer_htex=prefer_htex,
            pack_textures=pack_textures,
            crunch_exe=crunch_exe,
            tex_cache=tex_cache,
            model_headers=model_headers,
        )
    )

    if import_materials:
        # The ship imports in its own costume's look, the first skin; the rest are recorded for swapping later.
        skins = catalog.resolve_retail_skins(entry)
        if skins:
            record_kit_skins(col, skins, skins[0].skin_id, prefer_htex=prefer_htex, pack_textures=pack_textures)

    if arm_obj is not None and import_animations and skel_path:
        import_animations_for_armature(vfs, arm_obj, skel_data, skel_path, scale=scale)

    return col, all_objs


def resolve_ship_fx_costumes(catalog: Optional[StoShipCatalog], arm_obj, costume_skeleton: str) -> List[ShipFxCostume]:
    """The costumes the FX of the ship's costume skeleton spawn on the armature's bones (none without one)."""
    if catalog is None or arm_obj is None or not costume_skeleton:
        return []
    return catalog.resolve_fx_costumes(costume_skeleton, [b.name for b in arm_obj.data.bones])


def fx_placement_matrix(transforms, scale: float):
    """Blender matrix of an FX chain's keyframe placements (`ShipFxCostume.transforms`), outermost first.

    Each is translate, rotate, scale in its parent's space; rotations convert as skeleton rotations do. The
    Aetherian Dreadnought's bottom spinner comes out upside down and its corner spinners on their sides.
    """
    import mathutils

    out = mathutils.Matrix.Identity(4)
    for tf in transforms:
        sx, sy, sz = tf.scale
        out = (
            out
            @ mathutils.Matrix.Translation(_cryptic_vec3_to_blender(tf.position, scale))
            @ _cryptic_quat_to_blender(tf.orientation).to_matrix().to_4x4()
            @ mathutils.Matrix.Diagonal((sx, sz, sy, 1.0))  # Cryptic Y up is Blender Z
        )
    return out


def attach_fx_costumes(
    vfs: StoVfs,
    resolver: StoMaterialResolver,
    fx_costumes: Sequence[ShipFxCostume],
    arm_obj,
    collection,
    *,
    scale: float,
    import_animations: bool,
    **mesh_options,
) -> List[object]:
    """Import costumes the ship's FX spawn on its bones (`resolve_ship_fx_costumes`), each on its own skeleton.

    The Aetherian ships' spinning, resizing pieces are such costumes: they run on Core_Uberobject and play
    its looping clip, while the ship's bone carries them (and scales them, as in the Dreadnought's warp).
    `mesh_options` go to `import_mset_from_vfs`. Returns the meshes, which ship skins leave alone.
    """
    import bpy
    import mathutils

    if arm_obj is None or not fx_costumes:
        return []

    fx_col = bpy.data.collections.new(name=f"{collection.name}_FX"[:63])
    collection.children.link(fx_col)
    skels: Dict[str, object] = {}
    actions: Dict[str, Tuple[object, object]] = {}
    created: List[object] = []
    for fxc in fx_costumes:
        bone = arm_obj.data.bones.get(fxc.bone)
        if bone is None:
            continue
        skel = skels.get(fxc.skeleton_path)
        if skel is None:
            skel = skels[fxc.skeleton_path] = parse_skel_bytes(vfs.read_bytes(fxc.skeleton_path))
        sub_arm = build_blender_armature(
            skel, f"{fxc.costume_id}_{fxc.bone}"[:63], collection=fx_col, scale=scale, skel_path=fxc.skeleton_path
        )
        sub_arm[FX_COSTUME_KEY] = fxc.costume_id
        # Bone parenting places a child at the bone's tail; the parent inverse moves it back to the bone's head,
        # so the costume's root sits on the bone and follows its full pose (scale included).
        sub_arm.parent = arm_obj
        sub_arm.parent_type = "BONE"
        sub_arm.parent_bone = bone.name
        sub_arm.matrix_parent_inverse = mathutils.Matrix.Translation((0.0, -bone.length, 0.0))
        sub_arm.matrix_basis = fx_placement_matrix(fxc.transforms, scale)

        sub_lookup = {b.name.lower(): b.name for b in skel.bones}
        sub_world = compute_skel_world_matrices(skel, scale=scale)
        for spec in fxc.parts:
            # Costume bones of a sub-skeleton read "Core_Uberobject.Head".
            sub_bone = sub_lookup.get(spec.bone.rsplit(".", 1)[-1].strip().lower(), skel.bones[0].name)
            objs = import_mset_from_vfs(
                vfs,
                resolver,
                spec.mset_path,
                collection=fx_col,
                scale=scale,
                skip_hidden=True,
                target_model_name=spec.model_name or None,
                material_override=spec.material_name,
                preferred_ctexs=spec.ctex_names,
                tint_colors=spec.colors,
                overrides=spec.overrides,
                skel_bone_lookup=sub_lookup,
                fallback_bone=sub_bone,
                **mesh_options,
            )
            for obj in objs:
                if PART_MSET_KEY in obj:
                    del obj[PART_MSET_KEY]  # skins restyle the ship's own parts only
                obj[FX_COSTUME_KEY] = fxc.costume_id
                if len(obj.vertex_groups) > 0:
                    attach_armature_modifier(obj, sub_arm)
                else:
                    bind_rigid_mesh_to_bone(obj, sub_arm, sub_bone, sub_world.get(sub_bone.lower()))
            created.extend(objs)

        if import_animations and fxc.clip_path:
            hit = actions.get(fxc.clip_path)
            if hit is None:
                try:
                    anim = parse_atrk_bytes(vfs.read_bytes(fxc.clip_path), source_path=fxc.clip_path)
                except Exception:
                    continue
                # The game loops it for as long as the ship lives: it cycles past its last frame.
                hit = actions[fxc.clip_path] = build_blender_action(anim, sub_arm, skel=skel, scale=scale, cyclic=True)
            action, slot = hit
            if sub_arm.animation_data is None:
                sub_arm.animation_data_create()
            sub_arm.animation_data.action = action
            if slot is not None and hasattr(sub_arm.animation_data, "action_slot"):
                sub_arm.animation_data.action_slot = slot
    return created


def _infer_kit_slot(part_path: str, resolver: StoMaterialResolver) -> str:
    stem = os.path.basename(part_path).rsplit(".", 1)[0]
    resolver.ensure_loaded()
    cgeo = resolver._find_cgeo(stem, stem)
    if cgeo is not None and cgeo.bone:
        bone = cgeo.bone
        if "_" in bone:
            return bone.split("_", 1)[1].title()
        return bone.title()
    m = _SLOT_TOKEN_RE.search(stem)
    if m:
        return m.group(1).title()
    return "Other"


def assemble_ship_kit(
    vfs: StoVfs,
    resolver: StoMaterialResolver,
    ship_prefix: str,
    *,
    catalog: Optional[StoShipCatalog] = None,
    model_headers: Optional[StoModelHeaders] = None,
    include_decals: bool = False,
    import_skeleton: bool = True,
    import_animations: bool = True,
    hide_alternate_variants: bool = True,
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
) -> tuple[object, List[object]]:
    """Find all .mset parts of a kit, organize them into slot collections, and attach the skeleton.

    `ship_prefix` is a catalog `kit_id` (what the browser passes) or a prefix such as `Ship_Fed_Fe5`.
    """
    import bpy

    if model_headers is None:
        model_headers = StoModelHeaders(vfs)

    parts: List[str] = []
    kit_skeleton = ""
    col_label = ship_prefix
    kit = None
    if catalog is not None:
        kit = catalog.get_ship_kit(ship_prefix)
        if kit is not None:
            ship_prefix = kit.prefix
            # Kits sharing a prefix (the Odyssey's separated sections) are named by their kit id instead.
            col_label = kit.prefix if catalog.get_ship_kit(kit.prefix) is kit else kit.kit_id
            kit_skeleton = kit.skeleton_name
            for p in kit.mset_paths:
                low = p.lower()
                if not include_decals and any(tag in low for tag in ("idname", "idnumber", "decal", "fleetlogo")):
                    continue
                parts.append(p)

    if not parts:
        parts = vfs.find_ship_parts(ship_prefix, include_decals=include_decals)
    if not parts:
        raise FileNotFoundError(f"No ship .mset parts matched prefix: {ship_prefix}")

    # The kit imports in its first skin (the default preset); the rest are recorded for swapping later. A preset
    # also names the parts it wears: those show and the kit's others are hidden. They go first, so each slot's
    # mountpoints come from the part the ship wears (the Aetherian Dreadnought's own mission pod, not the
    # Nirvana's that sorts ahead of it).
    skins = catalog.resolve_kit_skins(kit) if kit is not None else []
    part_styles = skins[0].styles if skins else {}
    preset_parts = skins[0].parts if skins else None
    if preset_parts:
        parts.sort(key=lambda p: p.lower() not in preset_parts)

    root_col = bpy.data.collections.new(name=f"STO_Kit_{col_label}"[:63])
    bpy.context.scene.collection.children.link(root_col)

    skel_match = None
    skel_data = None
    arm_obj = None
    skel_world_mats: Dict[str, object] = {}
    skel_bone_lookup: Dict[str, str] = {}
    if import_skeleton:
        if catalog is not None and kit_skeleton:
            skel_match = catalog.resolve_skeleton_path(kit_skeleton, fallback_code=ship_prefix)
        if skel_match is None:
            q = ship_prefix.lower()
            tokens = [t for t in q.replace("geo_", "").split("_") if t]
            best_score = -10**9
            for sk in vfs.skel_paths:
                low_sk = sk.lower()
                if q in low_sk or (len(tokens) >= 2 and tokens[-1] in low_sk and "ship" in low_sk):
                    sc = _skel_path_priority(sk)
                    if skel_match is None or sc > best_score:
                        skel_match = sk
                        best_score = sc
        if skel_match:
            skel_data = parse_skel_bytes(vfs.read_bytes(skel_match))
            skel_bone_names = [b.name for b in skel_data.bones]
            part_bones: List[str] = []
            part_mountpoints: Dict[str, Dict[str, Mountpoint]] = {}
            part_meshes: Dict[str, Tuple[str, Optional[str]]] = {}
            skinned_bones: set[str] = set()
            seen_slots: set[str] = set()
            for part_path in parts:
                slot = _infer_kit_slot(part_path, resolver)
                if slot in seen_slots:
                    continue
                seen_slots.add(slot)
                stem = os.path.basename(part_path).rsplit(".", 1)[0]
                cgeo = resolver._find_cgeo(stem, stem)
                raw_bone = cgeo.bone if (cgeo is not None and cgeo.bone) else slot
                if classify_ship_part_kind(cgeo.name if cgeo is not None else stem, raw_bone, part_path) != "hull":
                    continue
                pbone = model_headers.resolve_skeleton_bone(raw_bone, skel_bone_names)
                if not pbone:
                    continue
                pbone_l = pbone.lower()
                part_bones.append(pbone_l)
                mod_name = cgeo.model_name if (cgeo is not None and cgeo.model_name) else stem
                part_meshes.setdefault(pbone_l, (part_path, cgeo.model_name if cgeo is not None else None))
                mps = model_headers.get_mountpoints(mod_name, stem)
                if mps:
                    part_mountpoints[pbone_l] = mps
                sb = model_headers.get_bone_names(mod_name, stem)
                if sb and len(sb) > 1:
                    skinned_bones.update(bn.lower() for bn in sb[1:])
            if part_mountpoints:
                skel_data = apply_mountpoint_overrides(
                    skel_data,
                    part_mountpoints,
                    part_bones=part_bones,
                    skinned_bones=skinned_bones,
                    part_x_extent=_part_x_extent_lookup(vfs, part_meshes),
                )

            arm_obj = build_blender_armature(
                skel_data,
                os.path.basename(skel_match).rsplit(".", 1)[0],
                collection=root_col,
                scale=scale,
                skel_path=skel_match,
            )
            skel_world_mats = compute_skel_world_matrices(skel_data, scale=scale)
            skel_bone_lookup = {b.name.lower(): b.name for b in skel_data.bones}

    slot_cols: Dict[str, object] = {}
    slot_counts: Dict[str, int] = {}
    tex_cache: Dict[object, object] = {}
    all_objs: List[object] = []

    # A part's .mset can carry copies of other parts: Geo_Ship_Rmn_Rica1_Probedoor_Type1 holds the hull,
    # nacelles and saucer next to its 36-vertex door, and imported whole they doubled the ship. A model that
    # another part of the kit owns (its Costumegeometry model, found in its own .mset) is left to that part.
    # Parts with no Costumegeometry record keep every model: bundles among them become the hidden Prebuilt slot.
    part_own_model: Dict[str, str] = {}
    for part_path in parts:
        stem = os.path.basename(part_path).rsplit(".", 1)[0]
        cgeo = resolver._find_cgeo(stem, stem)
        if cgeo is None or not cgeo.model_name:
            continue
        own = cgeo.model_name.strip().lower()
        try:
            names = {n.strip().lower() for n in read_mset_model_names(vfs.read_bytes(part_path))}
        except Exception:
            continue
        if own in names:
            part_own_model[part_path] = own
    owned_models = set(part_own_model.values())

    # A model an FX costume spawns is left to it: the kit also holds a static copy of the Nirvana's mission pod,
    # which in game only its Squares costume wears, animated.
    fx_costumes = resolve_ship_fx_costumes(catalog, arm_obj, kit_skeleton)
    fx_models = {p.model_name.strip().lower() for fxc in fx_costumes for p in fxc.parts if p.model_name}

    def _slot_collection(slot_name: str):
        sub_col = slot_cols.get(slot_name)
        if sub_col is None:
            sub_col = bpy.data.collections.new(name=f"{col_label}_{slot_name}"[:63])
            root_col.children.link(sub_col)
            slot_cols[slot_name] = sub_col
            slot_counts[slot_name] = 0
        return sub_col

    for part_path in parts:
        stem = os.path.basename(part_path).rsplit(".", 1)[0]
        cgeo = resolver._find_cgeo(stem, stem)
        # A piece worn on a sub-skeleton ("Core_Uberobject.Head": the Aetherian spinners) is no ship part: the
        # ship's FX spawn it on its own skeleton (`attach_fx_costumes`). Here it would sit frozen on the hull.
        if cgeo is not None and "." in (cgeo.bone or ""):
            continue
        slot = _infer_kit_slot(part_path, resolver)
        part_bone_name = None
        rest_mat = None
        if arm_obj is not None:
            raw_bone = cgeo.bone if (cgeo is not None and cgeo.bone) else slot
            part_bone_name = model_headers.resolve_skeleton_bone(raw_bone, skel_bone_lookup.values())
            rest_mat = skel_world_mats.get(part_bone_name.lower()) if part_bone_name else None
        style = part_styles.get(part_path.lower())
        objs = import_mset_from_vfs(
            vfs,
            resolver,
            part_path,
            collection=root_col,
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
            skip_hidden=True,
            exclude_model_names=((owned_models - {part_own_model.get(part_path)}) if cgeo is not None else set()) | fx_models,
            model_headers=model_headers,
            skel_bone_lookup=skel_bone_lookup or None,
            fallback_bone=part_bone_name or "Hull",
            material_override=style.material_name if style is not None else "",
            preferred_ctexs=style.ctex_names if style is not None else (),
            overrides=style.overrides if style is not None else None,
            tint_colors=style.colors if style is not None else None,
        )
        if not objs:
            continue

        # An .mset with no Costumegeometry record that holds several models is not one kit piece: it is a
        # bundle of every piece (Ship_Rmn_Re3v_Type2_Current) or a ground-scale / destroyed set. Shown, it
        # overlaps the kit, so it is kept apart and hidden like an alternate variant.
        prebuilt = cgeo is None and len(objs) > 1
        if prebuilt:
            slot = "Prebuilt"
        # A ship's untextured root proxy (the grey Geo_Ship_Fed_Fc1_Type4 dome that only carries ship-wide
        # mountpoints) is never drawn in game. It is hidden but keeps its place as the slot's first part, so
        # no other part of the slot is shown in its stead.
        proxy = (
            not prebuilt
            and cgeo is None
            and slot == "Other"
            and is_ship_root_proxy(vfs, resolver, model_headers, part_path)
        )
        sub_col = _slot_collection(slot)
        for obj in objs:
            root_col.objects.unlink(obj)
            sub_col.objects.link(obj)
            if cgeo is not None and cgeo.bone:
                obj[PART_BONE_KEY] = cgeo.bone  # vanity shields re-skin the parts on the bones they list
        variant_idx = slot_counts[slot]
        slot_counts[slot] += 1

        if arm_obj is not None:
            for obj in objs:
                if getattr(obj, "vertex_groups", None) and len(obj.vertex_groups) > 0:
                    attach_armature_modifier(obj, arm_obj, rest_matrix=rest_mat)
                else:
                    bind_rigid_mesh_to_bone(obj, arm_obj, part_bone_name or "Hull", rest_mat)
        if preset_parts:
            hidden = part_path.lower() not in preset_parts
        else:
            hidden = variant_idx > 0 or prebuilt or proxy
        if hide_alternate_variants and hidden:
            for obj in objs:
                try:
                    obj.hide_viewport = True
                    obj.hide_render = True
                except AttributeError:
                    pass
        all_objs.extend(objs)

    if import_materials and skins:
        record_kit_skins(
            root_col, skins, skins[0].skin_id, prefer_htex=prefer_htex, pack_textures=pack_textures
        )

    all_objs.extend(
        attach_fx_costumes(
            vfs,
            resolver,
            fx_costumes,
            arm_obj,
            root_col,
            scale=scale,
            import_animations=import_animations,
            lod_index=lod_index,
            import_materials=import_materials,
            import_normals=import_normals,
            import_uvs=import_uvs,
            import_vertex_colors=import_vertex_colors,
            import_weights=import_weights,
            prefer_htex=prefer_htex,
            pack_textures=pack_textures,
            crunch_exe=crunch_exe,
            tex_cache=tex_cache,
            model_headers=model_headers,
        )
    )

    if arm_obj is not None and import_animations and skel_match:
        import_animations_for_armature(vfs, arm_obj, skel_data, skel_match, scale=scale)

    return root_col, all_objs
