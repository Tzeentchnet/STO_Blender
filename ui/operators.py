"""Blender operators for browsing and importing STO assets from .hogg archives and files."""

from __future__ import annotations

import os
import struct
import time
import zlib
from typing import Dict

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty
from bpy.types import Operator
from bpy_extras.io_utils import ExportHelper, ImportHelper

from ..blender_io.anim_builder import build_blender_action, use_game_fps
from ..blender_io.armature_builder import build_blender_armature
from ..blender_io.character_assembler import import_character
from ..blender_io.mesh_builder import create_mesh_object
from ..blender_io.prop_assembler import import_prop
from ..core.props import ObjlibTreeStats
from ..blender_io.ship_assembler import assemble_ship_kit, import_mset_from_vfs, import_retail_ship
from ..blender_io.ship_skins import (
    KIT_SKIN_ACTIVE_KEY,
    VANITY_KEY,
    active_skin_id,
    apply_kit_skin,
    apply_vanity_shield,
    kit_collection_of,
    kit_skin_list,
    vanity_shield_of,
)
from ..blender_io.texture_loader import create_blender_image, load_vfs_texture
from ..blender_io.zone_assembler import import_zone
from ..core.atrk import AtrkCompressedError, parse_atrk_bytes, parse_atrk_file
from ..core.hogg import find_sto_installs
from ..core.index_cache import clear_cache_dir
from ..core.mset import parse_mset_file
from ..core.skel import parse_skel_file
from ..core.wtex import decode_texture_file
from .preferences import (
    close_vfs,
    get_addon_prefs,
    get_cache_dir,
    get_character_catalog,
    get_model_headers,
    get_prop_catalog,
    get_resolver,
    get_ship_catalog,
    get_vfs,
    get_zone_catalog,
    peek_ship_catalog,
)


_NO_ARCHIVES = "The STO piggs directory does not exist or holds no .hogg archives"


def _apply_material_options(context, resolver, props) -> None:
    """Copy the panel's material options onto the resolver used by the import.

    Refraction needs EEVEE ray tracing: without it the dithered Refraction BSDF looks worse than
    blended transparency, so the option turns ray tracing on for the scene.
    """
    resolver.use_shader_graphs = bool(getattr(props, "game_shader_graphs", True))
    resolver.use_refraction = resolver.use_shader_graphs and bool(getattr(props, "refraction", False))
    if resolver.use_refraction:
        eevee = getattr(context.scene, "eevee", None)
        if eevee is not None and hasattr(eevee, "use_raytracing"):
            eevee.use_raytracing = True


def _scene_fps(context) -> float:
    render = context.scene.render
    return render.fps / (render.fps_base or 1.0)


def _fps_note(context, before: float) -> str:
    """Tells the user when an import changed the scene's frame rate."""
    now = _scene_fps(context)
    return "" if abs(now - before) < 1e-3 else f"; scene set to {now:g} fps (was {before:g})"


def _find_target_armature(context):
    obj = getattr(context, "active_object", None)
    if obj is not None:
        if getattr(obj, "type", None) == "ARMATURE":
            return obj
        parent = getattr(obj, "parent", None)
        if parent is not None and getattr(parent, "type", None) == "ARMATURE":
            return parent
    return None


def sync_browser_list(context) -> None:
    """Populate scene.sto_browser_items from the active VFS mode, category, and search filter."""
    scene = context.scene
    props = scene.sto_importer
    vfs = get_vfs()
    items = scene.sto_browser_items
    items.clear()
    if vfs is None:
        scene.sto_browser_index = -1
        return

    q = props.search_query.strip().lower()
    limit = 0  # no cap: filling even 100,000+ rows takes well under a second

    if props.browser_mode == "RETAIL_SHIPS":
        catalog = get_ship_catalog()
        if catalog is not None:
            ships = catalog.search_retail_ships(
                query=q,
                include_npc=props.include_npc_ships,
                only_animated=props.only_animated_ships,
                limit=limit,
            )
            for ship in ships:
                entry = items.add()
                entry.name = ship.display_name
                entry.vfs_path = ship.costume_id
                entry.anim_count = ship.anim_count
                sub = f"{ship.faction} • {ship.class_name}" if ship.class_name else ship.faction
                if ship.anim_count > 0:
                    sub = f"{sub} • {ship.anim_count} anim{'s' if ship.anim_count != 1 else ''}"
                entry.subtitle = sub
    elif props.browser_mode == "SHIP_KIT":
        catalog = get_ship_catalog()
        if catalog is not None:
            kits = catalog.search_ship_kits(
                query=q,
                only_animated=props.only_animated_ships,
                limit=limit,
            )
            for kit in kits:
                entry = items.add()
                entry.name = f"{kit.display_name} ({kit.part_count} parts)"
                entry.vfs_path = kit.kit_id  # unique; several kits can share one prefix
                entry.anim_count = kit.anim_count
                sub = kit.skeleton_name or kit.species_id or kit.prefix
                if kit.anim_count > 0:
                    sub = f"{sub} • {kit.anim_count} anim{'s' if kit.anim_count != 1 else ''}"
                entry.subtitle = sub
    elif props.browser_mode == "CHARACTERS":
        catalog = get_character_catalog()
        if catalog is not None:
            chars = catalog.search_characters(
                query=q,
                category=props.character_category,
                include_overlays=(props.character_category == "OUTFITS" or props.include_character_overlays),
                include_test=props.include_test_characters,
                only_animated=props.only_animated_characters,
                limit=limit,
            )
            for ch in chars:
                entry = items.add()
                entry.name = ch.display_name
                entry.vfs_path = ch.costume_id
                entry.anim_count = ch.anim_count
                sub = f"{ch.category} • {ch.costume_skeleton}" if ch.costume_skeleton else ch.category
                if ch.anim_count > 0:
                    sub = f"{sub} • {ch.anim_count} anim{'s' if ch.anim_count != 1 else ''}"
                entry.subtitle = sub
    elif props.browser_mode == "PREFABS":
        catalog = get_prop_catalog()
        if catalog is not None:
            for pr in catalog.search_props(
                query=q, category="PREFABS", only_animated=props.only_animated_prefabs, limit=limit
            ):
                entry = items.add()
                entry.name = f"{pr.display_name} ({pr.mesh_count} meshes)" if pr.mesh_count > 1 else pr.display_name
                entry.vfs_path = pr.prop_id
                entry.anim_count = pr.animated_parts
                sub = pr.scope or pr.source
                if pr.animated_parts > 0:
                    sub = f"{sub} • {pr.animated_parts} animated part{'s' if pr.animated_parts != 1 else ''}"
                entry.subtitle = sub
    elif props.browser_mode == "PROPS":
        catalog = get_prop_catalog()
        if catalog is not None:
            props_list = catalog.search_props(
                query=q,
                category=props.prop_category,
                only_animated=props.only_animated_props,
                limit=limit,
            )
            for pr in props_list:
                entry = items.add()
                if pr.mesh_count > 1:
                    entry.name = f"{pr.display_name} ({pr.mesh_count} meshes)"
                else:
                    entry.name = pr.display_name
                entry.vfs_path = pr.prop_id
                entry.anim_count = pr.anim_count
                sub = f"{pr.category} • {pr.source}"
                if pr.scope:
                    sub = f"{sub} • {pr.scope}"
                if pr.anim_count > 0:
                    sub = f"{sub} • {pr.anim_count} anim{'s' if pr.anim_count != 1 else ''}"
                entry.subtitle = sub
    elif props.browser_mode == "MAPS":
        catalog = get_zone_catalog()
        if catalog is not None:
            for zone in catalog.search_zones(query=q, category=props.zone_category, limit=limit):
                entry = items.add()
                entry.name = zone.display_name
                entry.vfs_path = zone.path
                main = zone.main_layers
                shown = main + [s for s in zone.layers if s not in main and zone.layer_has_cells(s)]
                layers = ", ".join(shown[:4]) + (" …" if len(shown) > 4 else "")
                entry.subtitle = f"{zone.entries_size / 1e6:.1f} MB • layers: {layers}"
    elif props.browser_mode == "MODELS":
        paths = vfs.search_msets(query=q, category=props.model_category, limit=limit)
        for p in paths:
            entry = items.add()
            entry.vfs_path = p
            entry.name = os.path.basename(p)
            entry.subtitle = p
    elif props.browser_mode == "TEXTURES":
        count = 0
        for p in vfs.texture_paths:
            if q and q not in p.lower():
                continue
            entry = items.add()
            entry.vfs_path = p
            entry.name = os.path.basename(p)
            entry.subtitle = p
            count += 1
            if limit > 0 and count >= limit:
                break
    elif props.browser_mode == "SKELETONS":
        count = 0
        for p in vfs.skel_paths:
            if q and q not in p.lower():
                continue
            entry = items.add()
            entry.vfs_path = p
            entry.name = os.path.basename(p)
            entry.subtitle = p
            count += 1
            if limit > 0 and count >= limit:
                break
    elif props.browser_mode == "ANIMATIONS":
        paths = vfs.search_atrks(query=q, limit=limit)
        for p in paths:
            entry = items.add()
            entry.vfs_path = p
            entry.name = os.path.basename(p)
            entry.subtitle = p

    scene.sto_browser_index = 0 if len(items) > 0 else -1
    if props.browser_mode == "SHIP_KIT" and len(items) > 0:
        props.ship_prefix = items[0].vfs_path


def _select_imported_ship(context, col, objs) -> None:
    """Select an imported ship's shown parts and make its armature (else its first part) active.

    An active part is what shows the Ship Skin panel, so the skins are at hand right after the import.
    """
    view_layer = context.view_layer
    for ob in view_layer.objects:
        if ob.select_get():
            ob.select_set(False)
    in_layer = set(view_layer.objects)
    arm = next((ob for ob in col.objects if ob.type == "ARMATURE"), None)
    if arm is not None and arm not in in_layer:
        arm = None
    shown = [ob for ob in objs if ob in in_layer and not ob.hide_viewport and not ob.hide_get()]
    for ob in shown + ([arm] if arm is not None else []):
        ob.select_set(True)
    active = arm if arm is not None else (shown[0] if shown else None)
    if active is not None:
        view_layer.objects.active = active


class STO_OT_autodetect_piggs(Operator):
    bl_idname = "sto.autodetect_piggs"
    bl_label = "Auto-Detect STO Piggs"
    bl_description = "Locate Star Trek Online's Live\\piggs directory automatically"

    def execute(self, context):
        installs = find_sto_installs()
        if not installs:
            self.report({"WARNING"}, "Could not find a Star Trek Online install (looked in Steam, Arc and common folders)")
            return {"CANCELLED"}
        prefs = get_addon_prefs(context)
        want = prefs.preferred_shard.lower() if prefs else "live"
        chosen = next((i for i in installs if i.shard.lower() == want), installs[0])
        if prefs:
            close_vfs()  # so that changing the folder does not load it a first time
            prefs.piggs_dir = chosen.piggs_dir
        get_vfs(piggs_dir=chosen.piggs_dir, force_reload=True)
        sync_browser_list(context)
        others = [f"{i.shard}: {i.piggs_dir}" for i in installs if i is not chosen]
        msg = f"Detected STO {chosen.shard} ({chosen.source}): {chosen.piggs_dir}"
        if others:
            msg += " | Also found " + "; ".join(others)
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class STO_OT_refresh_index(Operator):
    bl_idname = "sto.refresh_index"
    bl_label = "Refresh Archive Index"
    bl_description = "Scan all .hogg archives in the configured STO piggs directory"

    def execute(self, context):
        vfs = get_vfs(force_reload=True)
        if vfs is None:
            sync_browser_list(context)  # empties the list
            self.report({"ERROR"}, f"{_NO_ARCHIVES}. Check Add-on Preferences.")
            return {"CANCELLED"}
        sync_browser_list(context)
        self.report(
            {"INFO"},
            f"Indexed {len(vfs.mset_paths):,} models, {len(vfs.texture_paths):,} textures, "
            f"{len(vfs.skel_paths):,} skeletons, {len(vfs.atrk_paths):,} animations",
        )
        return {"FINISHED"}


class STO_OT_clear_index_cache(Operator):
    bl_idname = "sto.clear_index_cache"
    bl_label = "Clear Catalog Cache"
    bl_description = "Delete the cached ship, character and prop catalogs. They are rebuilt on next use"

    def execute(self, context):
        cache_dir = get_cache_dir()
        close_vfs()  # the loaded catalogs would otherwise keep serving the old state
        clear_cache_dir(cache_dir)
        self.report({"INFO"}, f"Cleared catalog cache in {cache_dir}")
        return {"FINISHED"}


class STO_OT_verify_archives(Operator):
    bl_idname = "sto.verify_archives"
    bl_label = "Check All Archives"
    bl_description = (
        "Read every file in every .hogg and compare it with its stored checksum to find corrupted data. "
        "Reads the whole install (tens of GB); press Esc to stop"
    )

    _SLICE_SECONDS = 0.1

    def _start(self, context) -> bool:
        vfs = get_vfs()
        if vfs is None:
            self.report({"ERROR"}, f"{_NO_ARCHIVES}. Check Add-on Preferences.")
            return False
        self._queue = [
            (arc, entry)
            for arc in vfs.archives.values()
            for entry in sorted(arc.entries.values(), key=lambda e: e.offset)  # sequential disk reads
        ]
        self._pos = 0
        self._bad = []
        self._timer = None
        return True

    def _step(self, deadline: float) -> None:
        queue = self._queue
        while self._pos < len(queue) and time.perf_counter() < deadline:
            arc, entry = queue[self._pos]
            if not arc.verify_entry(entry):
                self._bad.append(f"{arc.name}: {entry.path}")
            self._pos += 1

    def _finish(self, context, cancelled: bool) -> set:
        if self._timer is not None:
            wm = context.window_manager
            wm.event_timer_remove(self._timer)
            self._timer = None
            wm.progress_end()
            context.workspace.status_text_set(None)
        checked = f"{self._pos:,} of {len(self._queue):,} files"
        if self._bad:
            print(f"[STO] {len(self._bad)} corrupt archive entries:")
            for line in self._bad:
                print(f"[STO]   {line}")
            self.report(
                {"WARNING"},
                f"{len(self._bad):,} corrupt files in {checked} (listed in the system console). "
                "Verify the game files in the launcher",
            )
        else:
            self.report({"INFO"}, f"{'Stopped: ' if cancelled else ''}No corruption in {checked}")
        return {"CANCELLED"} if cancelled else {"FINISHED"}

    def execute(self, context):  # scripted use: runs to completion
        if not self._start(context):
            return {"CANCELLED"}
        self._step(float("inf"))
        return self._finish(context, cancelled=False)

    def invoke(self, context, _event):
        if not self._start(context):
            return {"CANCELLED"}
        wm = context.window_manager
        wm.progress_begin(0, max(1, len(self._queue)))
        self._timer = wm.event_timer_add(0.01, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type == "ESC":
            return self._finish(context, cancelled=True)
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        self._step(time.perf_counter() + self._SLICE_SECONDS)
        context.window_manager.progress_update(self._pos)
        pct = 100.0 * self._pos / max(1, len(self._queue))
        context.workspace.status_text_set(f"Checking STO archives: {pct:.1f}% (Esc to stop)")
        if self._pos >= len(self._queue):
            return self._finish(context, cancelled=False)
        return {"RUNNING_MODAL"}


class STO_OT_import_mset_vfs(Operator):
    bl_idname = "sto.import_mset_vfs"
    bl_label = "Import Selected Model"
    bl_description = "Import the selected .mset model from STO archives"
    bl_options = {"REGISTER", "UNDO"}

    vfs_path: StringProperty(name="VFS Path", default="")

    def execute(self, context):
        vfs = get_vfs()
        resolver = get_resolver()
        if vfs is None or resolver is None:
            self.report({"ERROR"}, "STO archives are not indexed yet")
            return {"CANCELLED"}

        path = self.vfs_path
        if not path:
            idx = context.scene.sto_browser_index
            items = context.scene.sto_browser_items
            if 0 <= idx < len(items):
                path = items[idx].vfs_path
        if not path:
            self.report({"WARNING"}, "No .mset selected")
            return {"CANCELLED"}

        props = context.scene.sto_importer
        _apply_material_options(context, resolver, props)
        prefs = get_addon_prefs(context)
        crunch_exe = prefs.crunch_exe_path if prefs else ""

        objs = import_mset_from_vfs(
            vfs,
            resolver,
            path,
            lod_index=props.lod_index,
            scale=props.import_scale,
            import_materials=props.import_materials,
            import_normals=props.import_normals,
            import_uvs=props.import_uvs,
            import_vertex_colors=props.import_vertex_colors,
            import_weights=props.import_weights,
            prefer_htex=props.prefer_htex,
            pack_textures=props.pack_textures,
            crunch_exe=crunch_exe or None,
            skip_hidden=props.skip_hidden_meshes,
            model_headers=get_model_headers(),
        )
        self.report({"INFO"}, f"Imported {len(objs)} mesh object(s) from {os.path.basename(path)}")
        return {"FINISHED"}


class STO_OT_import_retail_ship(Operator):
    bl_idname = "sto.import_retail_ship"
    bl_label = "Import Assembled Ship"
    bl_description = "Import an assembled retail/NPC starship with exact parts, materials, and skeleton"
    bl_options = {"REGISTER", "UNDO"}

    costume_id: StringProperty(name="Costume ID", default="")

    def execute(self, context):
        vfs = get_vfs()
        resolver = get_resolver()
        catalog = get_ship_catalog()
        if vfs is None or resolver is None or catalog is None:
            self.report({"ERROR"}, "STO archives are not indexed yet")
            return {"CANCELLED"}

        cid = self.costume_id.strip()
        if not cid:
            idx = context.scene.sto_browser_index
            items = context.scene.sto_browser_items
            if 0 <= idx < len(items):
                cid = items[idx].vfs_path.strip()
        if not cid:
            self.report({"WARNING"}, "No ship selected")
            return {"CANCELLED"}

        entry = catalog.get_retail_ship(cid)
        if entry is None:
            self.report({"WARNING"}, f"Ship preset '{cid}' not found")
            return {"CANCELLED"}

        props = context.scene.sto_importer
        _apply_material_options(context, resolver, props)
        prefs = get_addon_prefs(context)
        crunch_exe = prefs.crunch_exe_path if prefs else ""

        fps = _scene_fps(context)
        try:
            col, objs = import_retail_ship(
                vfs,
                resolver,
                catalog,
                entry,
                model_headers=get_model_headers(),
                include_winpods=props.include_winpods,
                include_decals=props.include_decals,
                import_skeleton=props.import_skeleton,
                import_animations=props.import_animations,
                lod_index=props.lod_index,
                scale=props.import_scale,
                import_materials=props.import_materials,
                import_normals=props.import_normals,
                import_uvs=props.import_uvs,
                import_vertex_colors=props.import_vertex_colors,
                import_weights=props.import_weights,
                prefer_htex=props.prefer_htex,
                pack_textures=props.pack_textures,
                crunch_exe=crunch_exe or None,
            )
        except FileNotFoundError as exc:
            self.report({"WARNING"}, str(exc))
            return {"CANCELLED"}

        _select_imported_ship(context, col, objs)
        self.report({"INFO"}, f"Imported {len(objs)} parts into '{col.name}'{_fps_note(context, fps)}")
        return {"FINISHED"}


class STO_OT_import_ship_kit(Operator):
    bl_idname = "sto.import_ship_kit"
    bl_label = "Assemble Ship Kit"
    bl_description = "Find and import all hull/saucer/nacelle .mset parts matching a ship kit prefix"
    bl_options = {"REGISTER", "UNDO"}

    ship_prefix: StringProperty(name="Ship Prefix", default="")

    def execute(self, context):
        vfs = get_vfs()
        resolver = get_resolver()
        catalog = get_ship_catalog()
        if vfs is None or resolver is None:
            self.report({"ERROR"}, "STO archives are not indexed yet")
            return {"CANCELLED"}

        props = context.scene.sto_importer
        _apply_material_options(context, resolver, props)
        prefs = get_addon_prefs(context)
        crunch_exe = prefs.crunch_exe_path if prefs else ""

        prefix = self.ship_prefix.strip() or props.ship_prefix.strip()
        if not prefix and props.browser_mode == "SHIP_KIT":
            idx = context.scene.sto_browser_index
            items = context.scene.sto_browser_items
            if 0 <= idx < len(items):
                prefix = items[idx].vfs_path.strip()
        if not prefix:
            self.report({"WARNING"}, "No ship kit selected or prefix specified")
            return {"CANCELLED"}

        try:
            col, objs = assemble_ship_kit(
                vfs,
                resolver,
                prefix,
                catalog=catalog,
                model_headers=get_model_headers(),
                include_decals=props.include_decals,
                import_skeleton=props.import_skeleton,
                import_animations=props.import_animations,
                hide_alternate_variants=props.hide_alternate_variants,
                lod_index=props.lod_index,
                scale=props.import_scale,
                import_materials=props.import_materials,
                import_normals=props.import_normals,
                import_uvs=props.import_uvs,
                import_vertex_colors=props.import_vertex_colors,
                import_weights=props.import_weights,
                prefer_htex=props.prefer_htex,
                pack_textures=props.pack_textures,
                crunch_exe=crunch_exe or None,
            )
        except FileNotFoundError as exc:
            self.report({"WARNING"}, str(exc))
            return {"CANCELLED"}

        _select_imported_ship(context, col, objs)
        self.report({"INFO"}, f"Assembled {len(objs)} parts into collection '{col.name}'")
        return {"FINISHED"}


_skin_items_cache: list = []  # enum items must outlive the callback: Blender keeps no reference to them


def _ship_skin_items(_self, context):
    col = kit_collection_of(getattr(context, "active_object", None)) if context else None
    items = []
    for i, (skin_id, label, desc) in enumerate(kit_skin_list(col) if col is not None else ()):
        icon = "PRESET" if skin_id.startswith("preset:") else "MATERIAL"
        items.append((skin_id, label, desc, icon, i))
    if not items:
        items.append(("NONE", "No skins", "", "BLANK1", 0))
    _skin_items_cache[:] = items
    return _skin_items_cache


class STO_OT_set_ship_skin(Operator):
    """Re-skin the selected assembled ship or ship kit with a preset costume or a hull material from the
    ship tailor (materials are rebuilt in place; on a kit a preset also shows the parts it wears and hides the
    rest; armature and animation are kept)"""

    bl_idname = "sto.set_ship_skin"
    bl_label = "Set Ship Skin"
    bl_options = {"REGISTER", "UNDO"}
    bl_property = "skin"

    skin: EnumProperty(name="Skin", items=_ship_skin_items)

    @classmethod
    def poll(cls, context):
        return kit_collection_of(context.active_object) is not None

    def execute(self, context):
        col = kit_collection_of(context.active_object)
        if col is None or self.skin == "NONE":
            return {"CANCELLED"}
        vfs = get_vfs()
        resolver = get_resolver()
        if vfs is None or resolver is None:
            self.report({"ERROR"}, "Skins are built from the STO archives: load them first (Refresh Index)")
            return {"CANCELLED"}
        _apply_material_options(context, resolver, context.scene.sto_importer)
        prefs = get_addon_prefs(context)
        crunch_exe = (prefs.crunch_exe_path if prefs else "") or None
        label = dict((k, lbl) for k, lbl, _d in kit_skin_list(col)).get(self.skin, self.skin)
        t0 = time.perf_counter()
        try:
            changed = apply_kit_skin(col, self.skin, vfs, resolver, crunch_exe=crunch_exe)
        except Exception as exc:  # noqa: BLE001 - reported to the user
            import traceback

            traceback.print_exc()
            self.report({"ERROR"}, f"Skin failed: {exc}")
            return {"CANCELLED"}
        self.report({"INFO"}, f"{col.name}: {label} ({changed} parts, {time.perf_counter() - t0:.1f}s)")
        return {"FINISHED"}


class STO_OT_cycle_ship_skin(Operator):
    """Step to the previous / next skin of the selected assembled ship or ship kit"""

    bl_idname = "sto.cycle_ship_skin"
    bl_label = "Cycle Ship Skin"
    bl_options = {"REGISTER", "UNDO"}

    step: IntProperty(default=1)

    @classmethod
    def poll(cls, context):
        return kit_collection_of(context.active_object) is not None

    def execute(self, context):
        col = kit_collection_of(context.active_object)
        keys = [k for k, _l, _d in kit_skin_list(col)]
        if not keys:
            return {"CANCELLED"}
        cur = col.get(KIT_SKIN_ACTIVE_KEY, keys[0])
        i = keys.index(cur) if cur in keys else 0
        return bpy.ops.sto.set_ship_skin(skin=keys[(i + self.step) % len(keys)])


_vanity_items_cache: list = []


def _vanity_shield_items(_self, _context):
    items = [("NONE", "No Vanity Shield", "The ship's own skin", "BLANK1", 0)]
    catalog = peek_ship_catalog()
    if catalog is not None:
        for i, sh in enumerate(catalog.vanity_shields(), start=1):
            items.append((sh.shield_id, sh.label, sh.description, "MATSHADERBALL", i))
    _vanity_items_cache[:] = items
    return _vanity_items_cache


def _skin_session(op, context):
    """`(vfs, resolver, catalog, crunch_exe)` for rebuilding materials, or None after reporting why."""
    vfs = get_vfs()
    resolver = get_resolver()
    catalog = get_ship_catalog()
    if vfs is None or resolver is None or catalog is None:
        op.report({"ERROR"}, "Vanity shields are read from the STO archives: load them first (Refresh Index)")
        return None
    _apply_material_options(context, resolver, context.scene.sto_importer)
    prefs = get_addon_prefs(context)
    return vfs, resolver, catalog, (prefs.crunch_exe_path if prefs else "") or None


class STO_OT_set_vanity_shield(Operator):
    """Show the selected assembled ship or ship kit with a vanity shield's hull material, over its current
    skin, as the game does while the shield is equipped (windows, decals and glass keep their own)"""

    bl_idname = "sto.set_vanity_shield"
    bl_label = "Set Vanity Shield"
    bl_options = {"REGISTER", "UNDO"}
    bl_property = "shield"

    shield: EnumProperty(name="Vanity Shield", items=_vanity_shield_items)

    @classmethod
    def poll(cls, context):
        return kit_collection_of(context.active_object) is not None

    def invoke(self, context, _event):
        if get_ship_catalog() is None:  # loads the archives, so the search lists the shields
            self.report({"ERROR"}, "Vanity shields are read from the STO archives: load them first (Refresh Index)")
            return {"CANCELLED"}
        context.window_manager.invoke_search_popup(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        col = kit_collection_of(context.active_object)
        session = _skin_session(self, context) if col is not None else None
        if session is None:
            return {"CANCELLED"}
        vfs, resolver, catalog, crunch_exe = session
        shield = None if self.shield == "NONE" else catalog.get_vanity_shield(self.shield)
        if self.shield != "NONE" and shield is None:
            self.report({"ERROR"}, f"Unknown vanity shield '{self.shield}'")
            return {"CANCELLED"}
        t0 = time.perf_counter()
        try:
            changed = apply_vanity_shield(col, shield, vfs, resolver, crunch_exe=crunch_exe)
        except Exception as exc:  # noqa: BLE001 - reported to the user
            import traceback

            traceback.print_exc()
            self.report({"ERROR"}, f"Vanity shield failed: {exc}")
            return {"CANCELLED"}
        label = shield.label if shield is not None else "No Vanity Shield"
        self.report({"INFO"}, f"{col.name}: {label} ({changed} parts, {time.perf_counter() - t0:.1f}s)")
        return {"FINISHED"}


class STO_OT_cycle_vanity_shield(Operator):
    """Step to the previous / next vanity shield on the selected assembled ship or ship kit"""

    bl_idname = "sto.cycle_vanity_shield"
    bl_label = "Cycle Vanity Shield"
    bl_options = {"REGISTER", "UNDO"}

    step: IntProperty(default=1)

    @classmethod
    def poll(cls, context):
        return kit_collection_of(context.active_object) is not None

    def execute(self, context):
        col = kit_collection_of(context.active_object)
        catalog = get_ship_catalog()
        if catalog is None:
            self.report({"ERROR"}, "Vanity shields are read from the STO archives: load them first (Refresh Index)")
            return {"CANCELLED"}
        keys = ["NONE"] + [sh.shield_id for sh in catalog.vanity_shields()]
        cur = (vanity_shield_of(col) or {}).get("id", "NONE")
        i = keys.index(cur) if cur in keys else 0
        return bpy.ops.sto.set_vanity_shield(shield=keys[(i + self.step) % len(keys)])


class STO_OT_export_vanity_preview(Operator, ExportHelper):
    """Render the selected assembled ship or ship kit in every vanity shield and save one labelled grid
    image (rendered in a temporary scene: the scene's camera, lights and settings are left alone)"""

    bl_idname = "sto.export_vanity_preview"
    bl_label = "Export Vanity Shield Preview"
    bl_options = {"REGISTER"}

    filename_ext = ".png"
    filter_glob: StringProperty(default="*.png", options={"HIDDEN"})

    view: EnumProperty(
        name="View",
        items=[
            ("FRONT_LEFT", "Front Left", "Three-quarter view from the front left, above"),
            ("FRONT_RIGHT", "Front Right", "Three-quarter view from the front right, above"),
            ("REAR_LEFT", "Rear Left", "Three-quarter view from the rear left, above"),
            ("REAR_RIGHT", "Rear Right", "Three-quarter view from the rear right, above"),
            ("FRONT", "Front", "From the front, slightly above"),
            ("SIDE", "Side", "From the left side"),
            ("TOP", "Top", "From above"),
            ("SCENE", "Scene Camera", "The scene's active camera, as it is placed"),
        ],
        default="FRONT_LEFT",
    )
    zoom: FloatProperty(name="Zoom", default=1.0, min=0.3, max=4.0, description="Above 1 frames the ship tighter")
    tile_width: IntProperty(name="Tile Width", default=600, min=64, max=4096, subtype="PIXEL")
    tile_height: IntProperty(name="Tile Height", default=400, min=64, max=4096, subtype="PIXEL")
    columns: IntProperty(name="Columns", default=8, min=1, max=32)
    include_none: BoolProperty(name="Include No Vanity Shield", default=True, description="Lead with the ship as it is")
    labels: BoolProperty(name="Labels", default=True, description="Write each shield's name in its tile")
    font_path: StringProperty(name="Label Font", default="", subtype="FILE_PATH", description="A font file (default: Blender's)")
    name_filter: StringProperty(name="Only Names With", default="", description="Render only shields whose name contains this")
    engine: EnumProperty(
        name="Engine",
        items=[
            ("EEVEE", "EEVEE", "Fast"),
            ("CYCLES", "Cycles", "Path traced (slow for a full sheet)"),
            ("SCENE", "Scene Engine", "The scene's render engine and samples"),
        ],
        default="EEVEE",
    )
    samples: IntProperty(name="Samples", default=32, min=1, max=4096)
    transparent: BoolProperty(name="Transparent Background", default=False)
    keep_tiles: BoolProperty(name="Keep Tiles", default=False, description="Also keep each tile as a PNG, in a folder next to the sheet")

    @classmethod
    def poll(cls, context):
        return kit_collection_of(context.active_object) is not None

    def invoke(self, context, event):
        col = kit_collection_of(context.active_object)
        if not self.filepath and col is not None:
            base = os.path.dirname(bpy.data.filepath) if bpy.data.filepath else os.path.expanduser("~")
            clean = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in col.name)
            self.filepath = os.path.join(base, f"{clean}_vanity_shields.png")
        return ExportHelper.invoke(self, context, event)

    def draw(self, _context):
        layout = self.layout
        layout.use_property_split = True
        col = layout.column()
        col.prop(self, "view")
        sub = col.row()
        sub.active = self.view != "SCENE"
        sub.prop(self, "zoom")
        col.prop(self, "tile_width")
        col.prop(self, "tile_height")
        col.prop(self, "columns")
        col.prop(self, "include_none")
        col.prop(self, "name_filter")
        col.separator()
        col.prop(self, "labels")
        sub = col.row()
        sub.active = self.labels
        sub.prop(self, "font_path")
        col.separator()
        col.prop(self, "engine")
        sub = col.row()
        sub.active = self.engine != "SCENE"
        sub.prop(self, "samples")
        col.prop(self, "transparent")
        col.prop(self, "keep_tiles")

    def execute(self, context):
        col = kit_collection_of(context.active_object)
        session = _skin_session(self, context) if col is not None else None
        if session is None:
            return {"CANCELLED"}
        vfs, resolver, catalog, crunch_exe = session
        if self.view == "SCENE" and context.scene.camera is None:
            self.report({"ERROR"}, "The scene has no active camera: pick another view")
            return {"CANCELLED"}
        needle = self.name_filter.strip().lower()
        shields = [sh for sh in catalog.vanity_shields() if not needle or needle in sh.label.lower()]
        if not shields and not self.include_none:
            self.report({"ERROR"}, f"No vanity shield matches '{self.name_filter}'")
            return {"CANCELLED"}

        from ..blender_io.vanity_preview import PreviewOptions, render_vanity_preview

        own_raw = col.get(VANITY_KEY, "")  # the ship's own vanity shield, put back afterwards

        def apply(shield):
            apply_vanity_shield(col, shield, vfs, resolver, crunch_exe=crunch_exe)

        def restore():
            if own_raw:
                col[VANITY_KEY] = own_raw
            elif VANITY_KEY in col:
                del col[VANITY_KEY]
            apply_kit_skin(col, active_skin_id(col), vfs, resolver, crunch_exe=crunch_exe)

        opts = PreviewOptions(
            tile_width=self.tile_width,
            tile_height=self.tile_height,
            columns=self.columns,
            include_none=self.include_none,
            labels=self.labels,
            view=self.view,
            zoom=self.zoom,
            engine=self.engine,
            samples=self.samples,
            transparent=self.transparent,
            font_path=bpy.path.abspath(self.font_path) if self.font_path else "",
            keep_tiles=self.keep_tiles,
        )
        wm = context.window_manager
        total = len(shields) + int(self.include_none)
        wm.progress_begin(0, total)
        t0 = time.perf_counter()

        def progress(i, n, label):
            wm.progress_update(i)
            print(f"[STO] vanity preview {i + 1}/{n}: {label}")

        try:
            count, failed = render_vanity_preview(context, col, shields, apply, restore, self.filepath, opts, progress)
        except Exception as exc:  # noqa: BLE001 - reported to the user
            import traceback

            traceback.print_exc()
            self.report({"ERROR"}, f"Vanity preview failed: {exc}")
            return {"CANCELLED"}
        finally:
            wm.progress_end()
        msg = f"Saved {count} tiles to {bpy.path.abspath(self.filepath)} ({time.perf_counter() - t0:.0f}s)"
        if failed:
            msg += f"; {len(failed)} failed: {', '.join(failed[:5])}"
        self.report({"WARNING"} if failed else {"INFO"}, msg)
        return {"FINISHED"}


class STO_OT_import_character(Operator):
    bl_idname = "sto.import_character"
    bl_label = "Import Assembled Character"
    bl_description = "Import a preassembled STO character/NPC/species with parts, materials, and skeleton"
    bl_options = {"REGISTER", "UNDO"}

    costume_id: StringProperty(name="Costume ID", default="")

    def execute(self, context):
        vfs = get_vfs()
        resolver = get_resolver()
        catalog = get_character_catalog()
        if vfs is None or resolver is None or catalog is None:
            self.report({"ERROR"}, "STO archives are not indexed yet")
            return {"CANCELLED"}

        cid = self.costume_id.strip()
        if not cid:
            idx = context.scene.sto_browser_index
            items = context.scene.sto_browser_items
            if 0 <= idx < len(items):
                cid = items[idx].vfs_path.strip()
        if not cid:
            self.report({"WARNING"}, "No character selected")
            return {"CANCELLED"}

        entry = catalog.get_character(cid)
        if entry is None:
            self.report({"WARNING"}, f"Character '{cid}' not found")
            return {"CANCELLED"}

        props = context.scene.sto_importer
        _apply_material_options(context, resolver, props)
        prefs = get_addon_prefs(context)
        crunch_exe = prefs.crunch_exe_path if prefs else ""

        fps = _scene_fps(context)
        try:
            col, objs = import_character(
                vfs,
                resolver,
                catalog,
                entry,
                model_headers=get_model_headers(),
                import_skeleton=props.import_skeleton,
                import_animations=props.import_animations,
                max_animations=props.max_character_anims,
                lod_index=props.lod_index,
                scale=props.import_scale,
                import_materials=props.import_materials,
                import_normals=props.import_normals,
                import_uvs=props.import_uvs,
                import_vertex_colors=props.import_vertex_colors,
                import_weights=props.import_weights,
                prefer_htex=props.prefer_htex,
                pack_textures=props.pack_textures,
                crunch_exe=crunch_exe or None,
                skip_hidden=props.skip_hidden_meshes,
            )
        except FileNotFoundError as exc:
            self.report({"WARNING"}, str(exc))
            return {"CANCELLED"}

        self.report({"INFO"}, f"Imported {len(objs)} parts into '{col.name}'{_fps_note(context, fps)}")
        return {"FINISHED"}


class STO_OT_import_prop(Operator):
    bl_idname = "sto.import_prop"
    bl_label = "Import Prop / Prefab"
    bl_description = "Import an assembled Object Library prefab, weapon, or animated prop"
    bl_options = {"REGISTER", "UNDO"}

    prop_id: StringProperty(name="Prop ID", default="")

    def execute(self, context):
        vfs = get_vfs()
        resolver = get_resolver()
        catalog = get_prop_catalog()
        if vfs is None or resolver is None or catalog is None:
            self.report({"ERROR"}, "STO archives are not indexed yet")
            return {"CANCELLED"}

        pid = self.prop_id.strip()
        if not pid:
            idx = context.scene.sto_browser_index
            items = context.scene.sto_browser_items
            if 0 <= idx < len(items):
                pid = items[idx].vfs_path.strip()
        if not pid:
            self.report({"WARNING"}, "No prop or prefab selected")
            return {"CANCELLED"}

        entry = catalog.get_prop(pid)
        if entry is None:
            self.report({"WARNING"}, f"Prop '{pid}' not found")
            return {"CANCELLED"}

        props = context.scene.sto_importer
        _apply_material_options(context, resolver, props)
        prefs = get_addon_prefs(context)
        crunch_exe = prefs.crunch_exe_path if prefs else ""

        tree_stats = ObjlibTreeStats()
        fps = _scene_fps(context)
        try:
            col, objs = import_prop(
                vfs,
                resolver,
                catalog,
                entry,
                model_headers=get_model_headers(),
                skip_collision=props.skip_collision_meshes,
                import_skeleton=props.import_skeleton,
                import_animations=props.import_animations,
                max_animations=props.max_character_anims,
                lod_index=props.lod_index,
                scale=props.import_scale,
                import_materials=props.import_materials,
                import_normals=props.import_normals,
                import_uvs=props.import_uvs,
                import_vertex_colors=props.import_vertex_colors,
                import_weights=props.import_weights,
                prefer_htex=props.prefer_htex,
                pack_textures=props.pack_textures,
                crunch_exe=crunch_exe or None,
                skip_hidden=props.skip_hidden_meshes,
                max_instances=props.max_prefab_instances,
                tree_stats=tree_stats,
                import_loop_animations=props.import_loop_animations,
            )
        except FileNotFoundError as exc:
            self.report({"WARNING"}, str(exc))
            return {"CANCELLED"}

        if tree_stats.truncated:
            msg = f"'{col.name}' is incomplete: {tree_stats.summary()}"
            print(f"[STO] {msg}")
            self.report({"WARNING"}, f"{msg}. Raise 'Max Prefab Instances' (0 = unlimited) to import all of it.")
        else:
            n_anim = int(col.get("sto_animated_parts", 0)) if hasattr(col, "get") else 0
            extra = f", {n_anim} animated part(s) looping" if n_anim else ""
            note = _fps_note(context, fps)
            self.report({"INFO"}, f"Imported {len(objs)} mesh object(s){extra} into '{col.name}'{note}")
        return {"FINISHED"}


class STO_OT_import_zone(Operator):
    bl_idname = "sto.import_zone"
    bl_label = "Import Map / Zone"
    bl_description = (
        "Import a map's terrain and placed static geometry from its binned world cells, with lights, "
        "volumes, interactables and FX / sound markers sorted into their own collections"
    )
    bl_options = {"REGISTER", "UNDO"}

    zone_path: StringProperty(name="Zone Path", default="")

    def execute(self, context):
        vfs = get_vfs()
        resolver = get_resolver()
        catalog = get_zone_catalog()
        if vfs is None or resolver is None or catalog is None:
            self.report({"ERROR"}, "STO archives are not indexed yet")
            return {"CANCELLED"}

        path = self.zone_path.strip()
        if not path:
            idx = context.scene.sto_browser_index
            items = context.scene.sto_browser_items
            if 0 <= idx < len(items):
                path = items[idx].vfs_path.strip()
        zone = catalog.get_zone(path) if path else None
        if zone is None:
            self.report({"WARNING"}, "No map selected" if not path else f"Map '{path}' not found")
            return {"CANCELLED"}

        props = context.scene.sto_importer
        _apply_material_options(context, resolver, props)
        prefs = get_addon_prefs(context)
        crunch_exe = prefs.crunch_exe_path if prefs else ""
        layers = None if props.zone_layers == "ALL" else zone.main_layers

        fps = _scene_fps(context)
        wm = context.window_manager
        wm.progress_begin(0, 100)

        def _progress(done: int, total: int) -> None:
            wm.progress_update(int(100 * done / max(1, total)))

        try:
            root, objs, loaded = import_zone(
                vfs,
                resolver,
                catalog,
                zone,
                layers=layers,
                lod_index=props.lod_index,
                scale=props.import_scale,
                import_materials=props.import_materials,
                import_normals=props.import_normals,
                import_uvs=props.import_uvs,
                import_vertex_colors=props.import_vertex_colors,
                prefer_htex=props.prefer_htex,
                pack_textures=props.pack_textures,
                crunch_exe=crunch_exe or None,
                skip_hidden=props.skip_hidden_meshes,
                import_lights=props.import_zone_lights,
                import_volumes=props.import_zone_volumes,
                import_interactables=props.import_zone_interactables,
                import_fx=props.import_zone_fx,
                import_sounds=props.import_zone_sounds,
                hide_technical_volumes=props.hide_technical_volumes,
                import_terrain=props.import_zone_terrain,
                terrain_lod=props.terrain_lod,
                terrain_layered=props.terrain_shading == "LAYERED",
                max_placements=props.max_zone_objects,
                import_animations=props.import_loop_animations,
                progress=_progress,
            )
        except (FileNotFoundError, ValueError) as exc:
            self.report({"ERROR"}, f"Could not read map '{zone.name}': {exc}")
            return {"CANCELLED"}
        finally:
            wm.progress_end()

        for w in loaded.warnings[:5]:
            print(f"[STO Importer] {zone.name}: {w}")
        st = loaded.stats
        extras = [
            f"{st.get('terrain_tiles', 0):,} terrain tiles" if st.get("terrain_tiles") else "",
            f"{st.get('light_objects', 0):,} lights" if props.import_zone_lights else "",
            f"{st.get('volume_objects', 0):,} volumes" if props.import_zone_volumes else "",
            f"{st.get('interactables', 0):,} interactables" if props.import_zone_interactables else "",
            f"{st.get('fx', 0):,} FX" if props.import_zone_fx else "",
            f"{st.get('sounds', 0):,} sounds" if props.import_zone_sounds else "",
            f"{st.get('animated_pivots', 0):,} looping animations" if st.get("animated_pivots") else "",
        ]
        msg = f"Imported {len(objs):,} objects ({st.get('unique_meshes', 0):,} unique meshes"
        msg += "".join(f", {e}" for e in extras if e) + f") into '{root.name}'"
        if layers is not None and layers != ["default"]:
            msg += f" from layer(s) {', '.join(layers)}"
        msg += _fps_note(context, fps)
        if loaded.warnings:
            msg += f"; {len(loaded.warnings)} warning(s), see console"
        self.report({"WARNING"} if loaded.warnings else {"INFO"}, msg)
        return {"FINISHED"}


class STO_OT_import_texture_vfs(Operator):
    bl_idname = "sto.import_texture_vfs"
    bl_label = "Import Selected Texture"
    bl_description = "Import the selected .wtex/.htex directly into Blender Images (in-memory)"
    bl_options = {"REGISTER", "UNDO"}

    vfs_path: StringProperty(name="VFS Path", default="")

    def execute(self, context):
        vfs = get_vfs()
        if vfs is None:
            self.report({"ERROR"}, "STO archives are not indexed yet")
            return {"CANCELLED"}

        path = self.vfs_path
        if not path:
            idx = context.scene.sto_browser_index
            items = context.scene.sto_browser_items
            if 0 <= idx < len(items):
                path = items[idx].vfs_path
        if not path:
            self.report({"WARNING"}, "No texture selected")
            return {"CANCELLED"}

        props = context.scene.sto_importer
        prefs = get_addon_prefs(context)
        crunch_exe = prefs.crunch_exe_path if prefs else ""

        if props.prefer_htex:
            path = vfs.resolve_texture_path(path, prefer_htex=True) or path

        low = path.lower()
        cs = "Non-Color" if any(low.endswith(s) for s in ("_n.wtex", "_n.htex", "_nx.wtex", "_nx.htex", "_s.wtex", "_s.htex", "_l.wtex", "_l.htex")) else "sRGB"
        img = load_vfs_texture(
            vfs,
            path,
            colorspace=cs,
            pack_into_blend=props.pack_textures,
            crunch_exe=crunch_exe or None,
        )
        self.report({"INFO"}, f"Loaded image '{img.name}' ({img.size[0]}x{img.size[1]})")
        return {"FINISHED"}


class STO_OT_import_skel_vfs(Operator):
    bl_idname = "sto.import_skel_vfs"
    bl_label = "Import Selected Skeleton"
    bl_description = "Import the selected .skel as a Blender Armature"
    bl_options = {"REGISTER", "UNDO"}

    vfs_path: StringProperty(name="VFS Path", default="")

    def execute(self, context):
        vfs = get_vfs()
        if vfs is None:
            self.report({"ERROR"}, "STO archives are not indexed yet")
            return {"CANCELLED"}

        path = self.vfs_path
        if not path:
            idx = context.scene.sto_browser_index
            items = context.scene.sto_browser_items
            if 0 <= idx < len(items):
                path = items[idx].vfs_path
        if not path:
            self.report({"WARNING"}, "No .skel selected")
            return {"CANCELLED"}

        from ..core.skel import parse_skel_bytes

        props = context.scene.sto_importer
        skel = parse_skel_bytes(vfs.read_bytes(path))
        arm = build_blender_armature(
            skel,
            os.path.basename(path).rsplit(".", 1)[0],
            scale=props.import_scale,
            skel_path=path,
        )
        self.report({"INFO"}, f"Imported Armature '{arm.name}' ({len(skel.bones)} bones)")
        return {"FINISHED"}


def _import_clip(op, context, anim, arm_obj, scale: float) -> set:
    """Build ``anim`` as the armature's Action and make the scene play it at the right speed and length."""
    fps = _scene_fps(context)
    act, _slot = build_blender_action(anim, arm_obj, scale=scale, assign_to_armature=True)
    scene = context.scene
    use_game_fps(scene)
    scene.frame_start = 1
    scene.frame_end = max(int(scene.frame_end), int(anim.total_frames))
    note = _fps_note(context, fps)
    op.report({"INFO"}, f"Imported Action '{act.name}' ({anim.total_frames} frames) onto '{arm_obj.name}'{note}")
    return {"FINISHED"}


class STO_OT_import_atrk_vfs(Operator):
    bl_idname = "sto.import_atrk_vfs"
    bl_label = "Import Animation as Action"
    bl_description = "Import the selected .atrk animation as a Blender Action onto the active Armature"
    bl_options = {"REGISTER", "UNDO"}

    vfs_path: StringProperty(name="VFS Path", default="")

    def execute(self, context):
        vfs = get_vfs()
        if vfs is None:
            self.report({"ERROR"}, "STO archives are not indexed yet")
            return {"CANCELLED"}

        arm_obj = _find_target_armature(context)
        if arm_obj is None:
            self.report({"WARNING"}, "Select an Armature object (or rigged mesh) to import an Action onto")
            return {"CANCELLED"}

        path = self.vfs_path
        if not path:
            idx = context.scene.sto_browser_index
            items = context.scene.sto_browser_items
            if 0 <= idx < len(items):
                path = items[idx].vfs_path
        if not path:
            self.report({"WARNING"}, "No .atrk animation selected")
            return {"CANCELLED"}

        try:
            anim = parse_atrk_bytes(vfs.read_bytes(path), source_path=path)
        except AtrkCompressedError as exc:
            self.report({"WARNING"}, str(exc))
            return {"CANCELLED"}

        scale = float(arm_obj.get("sto_import_scale", context.scene.sto_importer.import_scale))
        return _import_clip(self, context, anim, arm_obj, scale)


class _FileImport(ImportHelper):
    """File > Import operator whose options start at the add-on preferences (``_pref_options``)."""

    _pref_options = {"scale": "import_scale"}

    def _use_pref_defaults(self, context) -> None:
        prefs = get_addon_prefs(context)
        for option, pref in self._pref_options.items():
            if prefs is not None and not self.properties.is_property_set(option):
                setattr(self, option, getattr(prefs, pref))

    def invoke(self, context, event):
        self._use_pref_defaults(context)
        return super().invoke(context, event)


def _scale_property():
    # SKIP_SAVE: start at the preference each time, not at the last import's value
    return FloatProperty(name="Scale", default=0.3048, min=0.0001, max=100.0, options={"SKIP_SAVE"})


class STO_OT_import_mset_file(Operator, _FileImport):
    bl_idname = "import_mesh.sto_mset"
    bl_label = "Star Trek Online (.mset)"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".mset"
    filter_glob: StringProperty(default="*.mset", options={"HIDDEN"})
    scale: _scale_property()
    lod_index: IntProperty(name="LOD Index", default=0, min=0, max=4)
    import_normals: BoolProperty(name="Import Normals", default=True)
    import_uvs: BoolProperty(name="Import UVs", default=True)
    import_vertex_colors: BoolProperty(name="Import Vertex Colors", default=True)
    import_weights: BoolProperty(name="Import Bone Weights", default=True)

    def execute(self, context):
        self._use_pref_defaults(context)
        filename = os.path.basename(self.filepath)
        try:
            mset = parse_mset_file(self.filepath, convert_coords=True, max_lod=self.lod_index)
        except (OSError, ValueError, IndexError, struct.error, zlib.error) as exc:
            self.report({"ERROR"}, f"Could not read {filename}; it may be damaged ({exc})")
            return {"CANCELLED"}
        stem = filename.rsplit(".", 1)[0]
        count = 0
        for mod in mset.models:
            if not mod.lods:
                continue
            lod = mod.lods[min(self.lod_index, len(mod.lods) - 1)]
            create_mesh_object(
                lod,
                mod.name or stem,
                scale=self.scale,
                import_normals=self.import_normals,
                import_uvs=self.import_uvs,
                import_vertex_colors=self.import_vertex_colors,
                import_weights=self.import_weights,
            )
            count += 1
        if not count:
            self.report({"ERROR"}, f"No readable model in {filename}; it may be cut short")
            return {"CANCELLED"}
        if mset.truncated_lods:
            self.report(
                {"WARNING"},
                f"{filename} is cut short: imported {count} model(s), but {mset.truncated_lods} detail level(s) are missing",
            )
        else:
            self.report({"INFO"}, f"Imported {count} model(s) from {filename}")
        return {"FINISHED"}


class STO_OT_import_texture_file(Operator, _FileImport):
    bl_idname = "import_image.sto_wtex"
    bl_label = "Star Trek Online Texture (.wtex/.htex)"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".wtex"
    filter_glob: StringProperty(default="*.wtex;*.htex", options={"HIDDEN"})
    pack_textures: BoolProperty(name="Pack into .blend", default=True, options={"SKIP_SAVE"})
    _pref_options = {"pack_textures": "pack_textures"}

    def execute(self, context):
        self._use_pref_defaults(context)
        prefs = get_addon_prefs(context)
        crunch_exe = prefs.crunch_exe_path if prefs else ""
        tex = decode_texture_file(self.filepath, crunch_exe=crunch_exe or None, decode_pixels=False)
        cs = "Non-Color" if tex.is_normal_map else "sRGB"
        img = create_blender_image(tex, colorspace=cs, pack_into_blend=self.pack_textures)
        self.report({"INFO"}, f"Imported texture '{img.name}' ({img.size[0]}x{img.size[1]})")
        return {"FINISHED"}


class STO_OT_import_skel_file(Operator, _FileImport):
    bl_idname = "import_armature.sto_skel"
    bl_label = "Star Trek Online Skeleton (.skel)"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".skel"
    filter_glob: StringProperty(default="*.skel", options={"HIDDEN"})
    scale: _scale_property()

    def execute(self, context):
        self._use_pref_defaults(context)
        skel = parse_skel_file(self.filepath)
        arm = build_blender_armature(
            skel,
            os.path.basename(self.filepath).rsplit(".", 1)[0],
            scale=self.scale,
            skel_path=self.filepath,
        )
        self.report({"INFO"}, f"Imported Armature '{arm.name}' ({len(skel.bones)} bones)")
        return {"FINISHED"}


class STO_OT_import_atrk_file(Operator, _FileImport):
    bl_idname = "import_anim.sto_atrk"
    bl_label = "Star Trek Online Animation (.atrk)"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".atrk"
    filter_glob: StringProperty(default="*.atrk", options={"HIDDEN"})
    scale: _scale_property()

    def execute(self, context):
        self._use_pref_defaults(context)
        arm_obj = _find_target_armature(context)
        if arm_obj is None:
            self.report({"WARNING"}, "Select an Armature object (or rigged mesh) to import an Action onto")
            return {"CANCELLED"}
        try:
            anim = parse_atrk_file(self.filepath)
        except AtrkCompressedError as exc:
            self.report({"WARNING"}, str(exc))
            return {"CANCELLED"}
        scale = float(arm_obj.get("sto_import_scale", self.scale))
        return _import_clip(self, context, anim, arm_obj, scale)


def _menu_func_import(self, context) -> None:
    self.layout.operator(STO_OT_import_mset_file.bl_idname, text="Star Trek Online Model (.mset)")
    self.layout.operator(STO_OT_import_texture_file.bl_idname, text="Star Trek Online Texture (.wtex/.htex)")
    self.layout.operator(STO_OT_import_skel_file.bl_idname, text="Star Trek Online Skeleton (.skel)")
    self.layout.operator(STO_OT_import_atrk_file.bl_idname, text="Star Trek Online Animation (.atrk)")


_CLASSES = (
    STO_OT_autodetect_piggs,
    STO_OT_refresh_index,
    STO_OT_clear_index_cache,
    STO_OT_verify_archives,
    STO_OT_import_retail_ship,
    STO_OT_import_ship_kit,
    STO_OT_set_ship_skin,
    STO_OT_cycle_ship_skin,
    STO_OT_set_vanity_shield,
    STO_OT_cycle_vanity_shield,
    STO_OT_export_vanity_preview,
    STO_OT_import_character,
    STO_OT_import_prop,
    STO_OT_import_zone,
    STO_OT_import_mset_vfs,
    STO_OT_import_texture_vfs,
    STO_OT_import_skel_vfs,
    STO_OT_import_atrk_vfs,
    STO_OT_import_mset_file,
    STO_OT_import_texture_file,
    STO_OT_import_skel_file,
    STO_OT_import_atrk_file,
)


def register() -> None:
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.TOPBAR_MT_file_import.append(_menu_func_import)


def unregister() -> None:
    bpy.types.TOPBAR_MT_file_import.remove(_menu_func_import)
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
