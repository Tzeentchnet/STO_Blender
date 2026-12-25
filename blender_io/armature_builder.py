"""Blender Armature builder for STO .skel skeletons."""

from __future__ import annotations

from typing import Dict, List

import mathutils

from ..core.skel import SkeletonData


def _cryptic_vec3_to_blender(v: tuple[float, float, float], scale: float) -> mathutils.Vector:
    return mathutils.Vector((v[0] * scale, -v[2] * scale, v[1] * scale))


def _cryptic_quat_to_blender(q: tuple[float, float, float, float]) -> mathutils.Quaternion:
    # Cryptic stores conjugate (x, y, z, w); active Blender Z-up Quaternion takes (w, -x, z, -y)
    qx, qy, qz, qw = q
    return mathutils.Quaternion((qw, -qx, qz, -qy)).normalized()


def compute_skel_world_matrices(
    skel: SkeletonData,
    scale: float = 0.3048,
) -> Dict[str, mathutils.Matrix]:
    """Compute Blender-space rest world matrices keyed by lowercase bone name."""
    world_mats: List[mathutils.Matrix] = []
    by_name: Dict[str, mathutils.Matrix] = {}
    for bone in skel.bones:
        pos = _cryptic_vec3_to_blender(bone.local_pos, scale)
        rot = _cryptic_quat_to_blender(bone.local_quat)
        local_mat = mathutils.Matrix.Translation(pos) @ rot.to_matrix().to_4x4()
        if bone.parent_index >= 0:
            world_mat = world_mats[bone.parent_index] @ local_mat
        else:
            world_mat = local_mat
        world_mats.append(world_mat)
        by_name[bone.name.lower()] = world_mat
    return by_name


# On a bone placed by a mountpoint (see `apply_mountpoint_overrides`): the way back to the skeleton's own rest
# pose, which clips start from: the move (feet, Cryptic axes), then the turn (Blender quaternion w, x, y, z).
CLIP_REST_KEY = "sto_clip_rest"
# The bone that mountpoint names. It is this bone, or a part bone below it.
MOUNTED_BONE_KEY = "sto_mounted_bone"


def build_blender_armature(
    skel: SkeletonData,
    name: str,
    *,
    collection=None,
    scale: float = 0.3048,
    skel_path: str = "",
):
    """Create a Blender Armature object from parsed STO SkeletonData."""
    import bpy

    arm_data = bpy.data.armatures.new(name=name)
    arm_obj = bpy.data.objects.new(name, arm_data)
    target_col = collection if collection is not None else bpy.context.collection
    target_col.objects.link(arm_obj)

    prev_active = bpy.context.view_layer.objects.active
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    bone_len = 0.15 * max(scale, 0.1)
    try:
        world_mats: List[mathutils.Matrix] = []
        edit_bones: List[object] = []

        for bone in skel.bones:
            pos = _cryptic_vec3_to_blender(bone.local_pos, scale)
            rot = _cryptic_quat_to_blender(bone.local_quat)
            local_mat = mathutils.Matrix.Translation(pos) @ rot.to_matrix().to_4x4()

            if bone.parent_index >= 0:
                world_mat = world_mats[bone.parent_index] @ local_mat
            else:
                world_mat = local_mat
            world_mats.append(world_mat)

            eb = arm_data.edit_bones.new(bone.name)
            eb.head = mathutils.Vector((0.0, 0.0, 0.0))
            eb.tail = mathutils.Vector((0.0, bone_len, 0.0))
            eb.matrix = world_mat
            if bone.parent_index >= 0:
                eb.parent = edit_bones[bone.parent_index]
            edit_bones.append(eb)
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
        bpy.context.view_layer.objects.active = prev_active

    if getattr(arm_obj, "pose", None) is not None:
        for pb in arm_obj.pose.bones:
            pb.rotation_mode = "QUATERNION"
    for bone in skel.bones:
        if bone.skel_pos is None or bone.skel_quat is None:
            continue
        turn = _cryptic_quat_to_blender(bone.local_quat).inverted() @ _cryptic_quat_to_blender(bone.skel_quat)
        move = (own - here for own, here in zip(bone.skel_pos, bone.local_pos))
        arm_data.bones[bone.name][CLIP_REST_KEY] = [float(v) for v in (*move, *turn)]
        arm_data.bones[bone.name][MOUNTED_BONE_KEY] = bone.mounted_bone

    arm_obj["sto_import_scale"] = float(scale)
    if skel_path:
        arm_obj["sto_skel_path"] = skel_path

    return arm_obj


def attach_armature_modifier(mesh_obj, arm_obj, rest_matrix=None) -> None:
    mesh_obj.parent = arm_obj
    if rest_matrix is not None:
        mesh_obj.matrix_local = rest_matrix
    mod = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj


def bind_rigid_mesh_to_bone(mesh_obj, arm_obj, bone_name: str, bone_world_mat=None) -> None:
    """Bind an unskinned mesh part to a single skeleton bone at its rest transform."""
    if bone_name and getattr(mesh_obj, "data", None) is not None:
        vert_count = len(mesh_obj.data.vertices)
        if vert_count > 0:
            vg = mesh_obj.vertex_groups.get(bone_name) or mesh_obj.vertex_groups.new(name=bone_name)
            vg.add(list(range(vert_count)), 1.0, "REPLACE")
    attach_armature_modifier(mesh_obj, arm_obj, rest_matrix=bone_world_mat)
