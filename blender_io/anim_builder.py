"""Blender 5.2 Slotted Action builder for STO .Atrk animations."""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.atrk import STO_FPS, AnimTrackData, AtrkCompressedError, find_animations_for_skeleton, parse_atrk_bytes
from ..core.hogg import StoVfs
from ..core.skel import SkeletonData
from .anim_sync import apply_action_frame_range, remember_action
from .armature_builder import CLIP_REST_KEY, MOUNTED_BONE_KEY, _cryptic_quat_to_blender

_LOG = logging.getLogger(__name__)


def _escape_bone_name(name: str) -> str:
    return name.replace("\\", "\\\\").replace('"', '\\"')


def _get_or_create_fcurves_collection(action, arm_obj):
    """Return (fcurves_collection, action_slot) compatible with Blender 5.2 Slotted Actions."""
    if not hasattr(action, "slots"):
        return action.fcurves, None

    slot = action.slots.new(id_type="OBJECT", name=arm_obj.name)
    cb = None
    try:
        from bpy_extras import anim_utils

        cb = anim_utils.action_ensure_channelbag_for_slot(action, slot)
    except Exception:
        cb = None

    if cb is None:
        layer = action.layers[0] if len(action.layers) > 0 else action.layers.new("Layer")
        strip = layer.strips[0] if len(layer.strips) > 0 else layer.strips.new(type="KEYFRAME")
        cb = strip.channelbag(slot, ensure=True)

    return cb.fcurves, slot


def _ensure_fcurve(fcurves, data_path: str, index: int, group_name: str):
    if hasattr(fcurves, "ensure"):
        try:
            return fcurves.ensure(data_path=data_path, index=index, group_name=group_name)
        except TypeError:
            return fcurves.ensure(data_path, index=index)
    try:
        return fcurves.new(data_path=data_path, index=index, action_group=group_name)
    except TypeError:
        return fcurves.new(data_path=data_path, index=index)


def _populate_fcurve(fc, frames: np.ndarray, values: np.ndarray) -> None:
    count = int(len(frames))
    if count <= 0:
        return
    co = np.empty(count * 2, dtype=np.float32)
    co[0::2] = frames.astype(np.float32) + 1.0
    co[1::2] = values.astype(np.float32)
    fc.keyframe_points.add(count)
    fc.keyframe_points.foreach_set("co", co.tolist())
    for kp in fc.keyframe_points:
        if hasattr(kp, "interpolation"):
            kp.interpolation = "LINEAR"
    if hasattr(fc, "update"):
        fc.update()


def _get_rest_local_quats(arm_obj, skel: Optional[SkeletonData]):
    import mathutils

    if skel is not None:
        return {b.name.lower(): _cryptic_quat_to_blender(b.local_quat) for b in skel.bones}

    out: Dict[str, mathutils.Quaternion] = {}
    bones = getattr(getattr(arm_obj, "data", None), "bones", None)
    if bones:
        for bone in bones:
            if bone.parent is not None:
                local_m = bone.parent.matrix_local.inverted() @ bone.matrix_local
            else:
                local_m = bone.matrix_local
            out[bone.name.lower()] = local_m.to_quaternion().normalized()
    return out


def _clip_rests(arm_obj, in_clip: set) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """``{bone name: (move, turn)}`` back to the skeleton's rest pose, for the mounted bones a clip places.

    A clip places a bone that a mountpoint moved when it has that bone, or a bone from there down to the
    part the mountpoint names. The other mounted bones stay where their mountpoint put them.
    """
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    bones = arm_obj.data.bones
    for bone in bones:
        rest = bone.get(CLIP_REST_KEY)
        if rest is None:
            continue
        cur = bones.get(bone.get(MOUNTED_BONE_KEY, ""))
        chain = {bone.name.lower()}
        while cur is not None and cur.name != bone.name:
            chain.add(cur.name.lower())
            cur = cur.parent
        if chain & in_clip:
            values = np.array(rest, dtype=np.float32)
            out[bone.name.lower()] = (values[:3], values[3:])
    return out


def _convert_pos_array(pos_values: np.ndarray, scale: float, q_rest_inv) -> np.ndarray:
    out = np.empty_like(pos_values, dtype=np.float32)
    out[:, 0] = pos_values[:, 0] * scale
    out[:, 1] = -pos_values[:, 2] * scale
    out[:, 2] = pos_values[:, 1] * scale

    # Rotate parent-space delta into bone-local space when rest rotation is non-identity
    if q_rest_inv is not None and abs(q_rest_inv.w) < 0.999999:
        rot_m = np.asarray(q_rest_inv.to_matrix(), dtype=np.float32)
        out = out @ rot_m.T
    return out


def _convert_quat_array(rot_values: np.ndarray, start: Optional[Sequence[float]] = None) -> np.ndarray:
    """Clip rotations as Blender quaternions. ``start`` (w, x, y, z): the rotation they are relative to."""
    # Cryptic stores conjugate (x, y, z, w) quaternions; active Blender Z-up conversion is (w, -x, z, -y)
    out = np.empty_like(rot_values, dtype=np.float32)
    out[:, 0] = rot_values[:, 3]
    out[:, 1] = -rot_values[:, 0]
    out[:, 2] = rot_values[:, 2]
    out[:, 3] = -rot_values[:, 1]

    norms = np.linalg.norm(out, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-8
    out[valid] /= norms[valid]
    out[~valid] = (1.0, 0.0, 0.0, 0.0)
    if start is not None:
        aw, ax, ay, az = (float(c) for c in start)
        left = np.array(
            ((aw, -ax, -ay, -az), (ax, aw, -az, ay), (ay, az, aw, -ax), (az, -ay, ax, aw)), dtype=np.float32
        )
        out = out @ left.T

    for i in range(1, len(out)):
        if float(np.dot(out[i - 1], out[i])) < 0.0:
            out[i] = -out[i]
    return out


def _convert_scale_array(scale_values: np.ndarray) -> np.ndarray:
    out = np.empty_like(scale_values, dtype=np.float32)
    out[:, 0] = scale_values[:, 0]
    out[:, 1] = scale_values[:, 2]
    out[:, 2] = scale_values[:, 1]
    return out


def build_blender_action(
    anim: AnimTrackData,
    arm_obj,
    skel: Optional[SkeletonData] = None,
    *,
    scale: float = 0.3048,
    action_name: Optional[str] = None,
    assign_to_armature: bool = False,
    cyclic: bool = False,
) -> Tuple[object, Optional[object]]:
    """Create a Blender 5.2 Slotted Action from parsed STO AnimTrackData.

    `cyclic` puts a Cycles modifier on every curve, so the clip repeats outside its frame range.
    """
    import bpy

    if action_name:
        act_name = action_name
    elif anim.source_path:
        act_name = os.path.basename(anim.source_path).rsplit(".", 1)[0]
    else:
        act_name = anim.name.replace("\\", "/").rsplit("/", 1)[-1] or "STO_Action"

    action = bpy.data.actions.new(name=act_name)
    action.use_fake_user = True
    fcurves, slot = _get_or_create_fcurves_collection(action, arm_obj)

    pose_bones = {pb.name.lower(): pb for pb in arm_obj.pose.bones}
    rest_quats = _get_rest_local_quats(arm_obj, skel)

    clip_rests = _clip_rests(arm_obj, {t.bone_name.lower() for t in anim.tracks})
    # A bone placed by a mountpoint that the clip has, or whose part it has, but without keys of its own: the
    # clip leaves it in the skeleton's rest pose.
    keyed = {(t.bone_name.lower(), kind) for t in anim.tracks for kind in ("pos", "rot") if len(getattr(t, f"{kind}_frames"))}
    first = np.zeros(1, dtype=np.float32)
    for name, (move, turn) in clip_rests.items():
        pb = pose_bones[name]
        pb.rotation_mode = "QUATERNION"
        bpath = f'pose.bones["{_escape_bone_name(pb.name)}"]'
        if (name, "pos") not in keyed:
            q_rest = rest_quats.get(name)
            loc = _convert_pos_array(move[None, :], scale, q_rest.inverted() if q_rest is not None else None)
            for idx in range(3):
                _populate_fcurve(_ensure_fcurve(fcurves, f"{bpath}.location", idx, pb.name), first, loc[:, idx])
        if (name, "rot") not in keyed:
            for idx in range(4):
                fc = _ensure_fcurve(fcurves, f"{bpath}.rotation_quaternion", idx, pb.name)
                _populate_fcurve(fc, first, turn[idx : idx + 1])

    for track in anim.tracks:
        pb = pose_bones.get(track.bone_name.lower())
        if pb is None:
            continue
        pb.rotation_mode = "QUATERNION"
        bpath = f'pose.bones["{_escape_bone_name(pb.name)}"]'
        move, turn = clip_rests.get(pb.name.lower(), (None, None))

        if len(track.pos_frames) > 0:
            q_rest = rest_quats.get(pb.name.lower())
            q_inv = q_rest.inverted() if q_rest is not None else None
            pos = track.pos_values if move is None else track.pos_values + move
            pos_bl = _convert_pos_array(pos, scale, q_inv)
            for idx in range(3):
                fc = _ensure_fcurve(fcurves, f"{bpath}.location", idx, pb.name)
                _populate_fcurve(fc, track.pos_frames, pos_bl[:, idx])

        if len(track.rot_frames) > 0:
            rot_bl = _convert_quat_array(track.rot_values, turn)
            for idx in range(4):
                fc = _ensure_fcurve(fcurves, f"{bpath}.rotation_quaternion", idx, pb.name)
                _populate_fcurve(fc, track.rot_frames, rot_bl[:, idx])

        if len(track.scale_frames) > 0:
            scl_bl = _convert_scale_array(track.scale_values)
            for idx in range(3):
                fc = _ensure_fcurve(fcurves, f"{bpath}.scale", idx, pb.name)
                _populate_fcurve(fc, track.scale_frames, scl_bl[:, idx])

    if cyclic:
        for fc in fcurves:
            if not any(m.type == "CYCLES" for m in fc.modifiers):
                fc.modifiers.new(type="CYCLES")

    try:
        action.use_frame_range = True
        action.frame_start = 1.0
        action.frame_end = float(max(1, anim.total_frames))
    except AttributeError:
        pass

    if assign_to_armature:
        if arm_obj.animation_data is None:
            arm_obj.animation_data_create()
        arm_obj.animation_data.action = action
        if slot is not None and hasattr(arm_obj.animation_data, "action_slot"):
            arm_obj.animation_data.action_slot = slot

    return action, slot


_LOW_PRIORITY_ANIM_TAGS = ("scale_bulk", "scale_physique", "bodysock", "_scale_")


def _pick_preferred_action_index(anims: List[AnimTrackData]) -> int:
    for i, a in enumerate(anims):
        low = (a.source_path or a.name).lower()
        if any(tag in low for tag in ("siegemode", "combatmode", "separate")):
            return i
    for i, a in enumerate(anims):
        low = (a.source_path or a.name).lower()
        if not any(tag in low for tag in _LOW_PRIORITY_ANIM_TAGS) and "idle" not in low:
            return i
    for i, a in enumerate(anims):
        low = (a.source_path or a.name).lower()
        if not any(tag in low for tag in _LOW_PRIORITY_ANIM_TAGS):
            return i
    return 0


def _prioritize_atrk_paths(atrk_paths: List[str]) -> List[str]:
    priority_tags = ("idle", "combat", "stand", "walk", "run", "attack", "emote", "siegemode", "separate")
    hi: List[str] = []
    mid: List[str] = []
    lo: List[str] = []
    for ap in atrk_paths:
        low = ap.lower()
        if any(tag in low for tag in _LOW_PRIORITY_ANIM_TAGS):
            lo.append(ap)
        elif any(tag in low for tag in priority_tags):
            hi.append(ap)
        else:
            mid.append(ap)
    return hi + mid + lo


def use_game_fps(scene) -> None:
    """Run the scene at the game's 30 fps, which every imported clip and loop is keyed for.

    Materials animate on the scene's own clock (their drivers read its frame rate), so they keep their speed.
    """
    scene.render.fps = int(STO_FPS)
    scene.render.fps_base = 1.0


def import_animations_for_armature(
    vfs: StoVfs,
    arm_obj,
    skel: Optional[SkeletonData],
    skel_path: str,
    *,
    scale: float = 0.3048,
    set_scene_fps: bool = True,
    max_animations: int = 0,
) -> List[object]:
    """Find and import uncompressed .Atrk animations for `skel_path` as Blender Actions."""
    import bpy

    atrk_paths = find_animations_for_skeleton(vfs, skel_path)
    if not atrk_paths:
        return []
    if max_animations > 0 and len(atrk_paths) > max_animations:
        atrk_paths = _prioritize_atrk_paths(atrk_paths)

    parsed_anims: List[AnimTrackData] = []
    for ap in atrk_paths:
        if max_animations > 0 and len(parsed_anims) >= max_animations:
            break
        try:
            anim = parse_atrk_bytes(vfs.read_bytes(ap), source_path=ap)
            parsed_anims.append(anim)
        except AtrkCompressedError as exc:
            _LOG.info("Skipping compressed STO animation %s: %s", ap, exc)
        except Exception as exc:
            _LOG.warning("Failed to parse STO animation %s: %s", ap, exc)

    if not parsed_anims:
        return []

    active_idx = _pick_preferred_action_index(parsed_anims)
    actions: List[object] = []
    for i, anim in enumerate(parsed_anims):
        act, _slot = build_blender_action(
            anim,
            arm_obj,
            skel=skel,
            scale=scale,
            assign_to_armature=(i == active_idx),
        )
        actions.append(act)

    # Select every pose bone: the Dope Sheet/Action Editor "Only Show Selected" filter (on by default)
    # hides the channels of unselected bones, which made imported clips look like they had no keyframes.
    for pb in arm_obj.pose.bones:
        if hasattr(pb, "select"):
            pb.select = True
        elif getattr(pb, "bone", None) is not None and hasattr(pb.bone, "select"):
            pb.bone.select = True

    active_action = actions[active_idx] if actions else None
    scene = getattr(bpy.context, "scene", None)
    if scene is not None:
        try:
            if set_scene_fps:
                use_game_fps(scene)
            # Match the scene range to the active clip exactly so playback loops at the clip's real end
            apply_action_frame_range(scene, active_action)
        except AttributeError:
            pass
    remember_action(arm_obj, active_action)

    return actions
