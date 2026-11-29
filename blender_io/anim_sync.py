"""Keep the scene frame range in step with the active Action of imported STO armatures.

Blender plays the *scene* range, not the Action's. Without this, switching clips in the Action Editor
keeps the old (or default 1-250) range, so short STO clips never loop/restart at their real end.
"""

from __future__ import annotations

from typing import Dict, Optional

# Object name -> last Action name seen; objects seen for the first time are recorded without syncing so
# opening a .blend never silently rewrites a range the user set by hand.
_LAST_ACTION: Dict[str, str] = {}
_IN_SYNC = False


def is_sto_armature(obj) -> bool:
    return getattr(obj, "type", "") == "ARMATURE" and "sto_skel_path" in obj.keys()


def apply_action_frame_range(scene, action) -> None:
    """Set scene start/end to `action`'s frame range (its Manual Frame Range when enabled)."""
    if scene is None or action is None:
        return
    try:
        fs, fe = action.frame_range
    except (AttributeError, TypeError, ValueError):
        return
    start = int(round(fs))
    end = max(int(round(fe)), start)
    if scene.frame_start != start:
        scene.frame_start = start
    if scene.frame_end != end:
        scene.frame_end = end
    if not (start <= scene.frame_current <= end):
        scene.frame_current = start


def remember_action(obj, action: Optional[object]) -> None:
    """Record `action` as already synced for `obj` (used by the importer after it sets the range itself)."""
    if obj is not None:
        _LAST_ACTION[obj.name] = action.name if action is not None else ""


def _sync_scene(scene) -> None:
    global _IN_SYNC
    if _IN_SYNC or scene is None:
        return
    _IN_SYNC = True
    try:
        for obj in scene.objects:
            if not is_sto_armature(obj):
                continue
            ad = obj.animation_data
            act = ad.action if ad is not None else None
            name = act.name if act is not None else ""
            prev = _LAST_ACTION.get(obj.name)
            _LAST_ACTION[obj.name] = name
            if prev is None or prev == name or act is None:
                continue
            apply_action_frame_range(scene, act)
    finally:
        _IN_SYNC = False


def _make_handlers():
    import bpy

    try:
        from bpy.app.handlers import persistent
    except ImportError:  # stripped/mocked bpy (unit tests): no handler support

        def persistent(fn):
            return fn

    @persistent
    def sto_sync_frame_range(scene, _depsgraph=None):
        _sync_scene(scene)

    @persistent
    def sto_reset_action_cache(*_args):
        _LAST_ACTION.clear()

    return bpy, sto_sync_frame_range, sto_reset_action_cache


_HANDLERS: Optional[tuple] = None


def register() -> None:
    global _HANDLERS
    if _HANDLERS is not None:
        return
    bpy, sync_fn, reset_fn = _make_handlers()
    handlers = getattr(getattr(bpy, "app", None), "handlers", None)
    if handlers is None or not hasattr(handlers, "depsgraph_update_post"):
        return
    bpy.app.handlers.depsgraph_update_post.append(sync_fn)
    bpy.app.handlers.load_post.append(reset_fn)
    _HANDLERS = (sync_fn, reset_fn)


def unregister() -> None:
    global _HANDLERS
    if _HANDLERS is None:
        return
    import bpy

    sync_fn, reset_fn = _HANDLERS
    if sync_fn in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(sync_fn)
    if reset_fn in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(reset_fn)
    _HANDLERS = None
    _LAST_ACTION.clear()
