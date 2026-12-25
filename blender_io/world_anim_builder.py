"""Blender looping keyframes for ``AnimLoop`` (Objlib prefab groups and map animation entries).

An animated node gets a chain of empties below it, one per kind of motion, so that each
F-curve repeats on its own period without mixing with the others::

    <node>                       static transform (and parent-space translation, if any)
    └── <node>_Move              local translation
        └── <node>_Sway          rotation_euler: sway
            └── <node>_Spin      rotation_euler: continuous spin
                └── <node>_Pulse scale
                    └── meshes / child groups

Only the stages a node uses are created. Each F-curve holds one period of keys and a Cycles
modifier (``REPEAT_OFFSET`` for spins, so the angle keeps growing). Keys are placed for 30 fps, and
the scene is set to it: a later import of rigged clips does the same, so loops keep their speed.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from ..core.atrk import STO_FPS
from ..core.world_anim import AnimLoop, LoopCurve, loop_curves, phase_seconds
from .anim_builder import _ensure_fcurve, _get_or_create_fcurves_collection, use_game_fps

_STAGES = (("translate", "Move"), ("sway", "Sway"), ("spin", "Spin"), ("scale", "Pulse"))


def _apply_curves(bpy, ob, curves: List[LoopCurve]) -> None:
    if not curves:
        return
    action = bpy.data.actions.new(name=f"{ob.name}_Loop"[:63])
    fcurves, slot = _get_or_create_fcurves_collection(action, ob)
    ad = ob.animation_data_create()
    ad.action = action
    if slot is not None and hasattr(ad, "action_slot"):
        ad.action_slot = slot
    group = "Loop"
    for c in curves:
        fc = _ensure_fcurve(fcurves, c.data_path, c.index, group)
        n = len(c.frames)
        co = [0.0] * (2 * n)
        co[0::2] = [float(x) for x in c.frames]
        co[1::2] = [float(x) for x in c.values]
        fc.keyframe_points.add(n)
        fc.keyframe_points.foreach_set("co", co)
        for kp in fc.keyframe_points:
            kp.interpolation = c.interpolation
            if c.interpolation == "BEZIER":
                kp.handle_left_type = kp.handle_right_type = "AUTO_CLAMPED"
        fc.update()
        mod = fc.modifiers.new(type="CYCLES")
        mod.mode_before = mod.mode_after = c.cycle


def build_anim_chain(
    bpy,
    node_ob,
    anim: AnimLoop,
    collection,
    *,
    scale: float = 0.3048,
    phase_key: str = "",
    start_frame: Optional[float] = None,
):
    """Animate ``node_ob`` with ``anim``. Returns the object that the node's contents should be
    parented to (the innermost chain empty, or ``node_ob`` itself if it needs no chain)."""
    scene = bpy.context.scene
    use_game_fps(scene)
    start = float(scene.frame_start if start_frame is None else start_frame)
    rest = tuple(node_ob.location)
    curves = loop_curves(
        anim,
        fps=STO_FPS,
        scale=scale,
        phase=phase_seconds(anim, phase_key or node_ob.name),
        rest_location=rest,  # type: ignore[arg-type]
        start_frame=start,
    )
    by_stage: Dict[str, List[LoopCurve]] = {}
    for c in curves:
        by_stage.setdefault(c.stage, []).append(c)

    node_ob["sto_anim"] = anim.summary()
    node_ob["sto_anim_time_offset"] = anim.time_offset
    node_ob["sto_anim_local_space"] = int(anim.local_space)
    _apply_curves(bpy, node_ob, by_stage.get("node", []))

    parent = node_ob
    base = node_ob.name[:50]
    for stage, label in _STAGES:
        stage_curves = by_stage.get(stage)
        if not stage_curves:
            continue
        empty = bpy.data.objects.new(f"{base}_{label}", None)
        empty.empty_display_type = "PLAIN_AXES"
        empty.empty_display_size = 0.1
        empty.hide_render = True
        collection.objects.link(empty)
        empty.parent = parent
        _apply_curves(bpy, empty, stage_curves)
        parent = empty
    return parent
