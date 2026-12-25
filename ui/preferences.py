"""AddonPreferences and cached VFS/material resolver session state."""

from __future__ import annotations

import os
from typing import Dict, Optional

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, StringProperty
from bpy.types import AddonPreferences

from ..core.characters import StoCharacterCatalog
from ..core.hogg import CANDIDATE_PIGGS_DIRS, StoVfs, autodetect_piggs_dir
from ..core.index_cache import default_cache_dir
from ..core.materials import StoMaterialResolver
from ..core.modelheaders import StoModelHeaders
from ..core.props import StoPropCatalog
from ..core.ships import StoShipCatalog
from ..core.sto_install import patch_trivia
from ..core.zones import StoZoneCatalog

_CACHED_VFS: Optional[StoVfs] = None
_CACHED_RESOLVER: Optional[StoMaterialResolver] = None
_CACHED_CATALOG: Optional[StoShipCatalog] = None
_CACHED_CHARACTER_CATALOG: Optional[StoCharacterCatalog] = None
_CACHED_PROP_CATALOG: Optional[StoPropCatalog] = None
_CACHED_MODEL_HEADERS: Optional[StoModelHeaders] = None
_CACHED_ZONE_CATALOG: Optional[StoZoneCatalog] = None
_CACHED_PIGGS_DIR: str = ""
# The launcher's patch_trivia.txt for the loaded install (patch name, completeness).
_CACHED_PATCH_INFO: Dict[str, str] = {}


_BASE_PACKAGE = (__package__ or "").rpartition(".")[0]


def get_addon_prefs(context=None) -> Optional["StoImporterPreferences"]:
    ctx = context or bpy.context
    addon = ctx.preferences.addons.get(_BASE_PACKAGE)
    return addon.preferences if addon else None


def get_cache_dir() -> str:
    """Folder for the on-disk catalog cache: the extension's user folder, else a per-user cache folder."""
    try:
        return bpy.utils.extension_path_user(_BASE_PACKAGE, path="index_cache", create=True)
    except Exception:  # not installed as an extension (legacy add-on, tests)
        return str(default_cache_dir())


def has_archives(folder: str) -> bool:
    """Whether ``folder`` exists and holds at least one ``.hogg``."""
    try:
        with os.scandir(folder or "") as it:
            return any(e.name.lower().endswith(".hogg") for e in it)
    except OSError:
        return False


def get_vfs(piggs_dir: Optional[str] = None, force_reload: bool = False) -> Optional[StoVfs]:
    global _CACHED_VFS, _CACHED_RESOLVER, _CACHED_CATALOG, _CACHED_MODEL_HEADERS, _CACHED_PIGGS_DIR, _CACHED_PATCH_INFO

    if piggs_dir is None:
        prefs = get_addon_prefs()
        piggs_dir = prefs.piggs_dir if prefs else (autodetect_piggs_dir() or CANDIDATE_PIGGS_DIRS[0])

    if not force_reload and _CACHED_VFS is not None and _CACHED_PIGGS_DIR == piggs_dir:
        return _CACHED_VFS

    if not has_archives(piggs_dir):
        return None

    close_vfs()
    prefs = get_addon_prefs()
    use_cache = prefs.use_index_cache if prefs else True
    _CACHED_VFS = StoVfs(
        piggs_dir,
        cache_dir=get_cache_dir() if use_cache else None,
        verify_checksums=prefs.verify_checksums if prefs else False,
    )
    _CACHED_RESOLVER = StoMaterialResolver(_CACHED_VFS)
    _CACHED_CATALOG = StoShipCatalog(_CACHED_VFS, _CACHED_RESOLVER)
    _CACHED_MODEL_HEADERS = StoModelHeaders(_CACHED_VFS)
    _CACHED_PIGGS_DIR = piggs_dir
    _CACHED_PATCH_INFO = patch_trivia(piggs_dir)
    return _CACHED_VFS


def get_resolver(piggs_dir: Optional[str] = None) -> Optional[StoMaterialResolver]:
    vfs = get_vfs(piggs_dir=piggs_dir)
    return _CACHED_RESOLVER if vfs is not None else None


def get_ship_catalog(piggs_dir: Optional[str] = None) -> Optional[StoShipCatalog]:
    global _CACHED_CATALOG
    vfs = get_vfs(piggs_dir=piggs_dir)
    if vfs is None or _CACHED_RESOLVER is None:
        return None
    if _CACHED_CATALOG is None:
        _CACHED_CATALOG = StoShipCatalog(vfs, _CACHED_RESOLVER)
    return _CACHED_CATALOG


def peek_ship_catalog() -> Optional[StoShipCatalog]:
    """The session's ship catalog if the archives are already loaded, without loading them (for UI callbacks)."""
    return _CACHED_CATALOG if _CACHED_VFS is not None else None


def get_model_headers(piggs_dir: Optional[str] = None) -> Optional[StoModelHeaders]:
    global _CACHED_MODEL_HEADERS
    vfs = get_vfs(piggs_dir=piggs_dir)
    if vfs is None:
        return None
    if _CACHED_MODEL_HEADERS is None:
        _CACHED_MODEL_HEADERS = StoModelHeaders(vfs)
    return _CACHED_MODEL_HEADERS


def get_character_catalog(piggs_dir: Optional[str] = None) -> Optional[StoCharacterCatalog]:
    global _CACHED_CHARACTER_CATALOG
    vfs = get_vfs(piggs_dir=piggs_dir)
    if vfs is None or _CACHED_RESOLVER is None:
        return None
    if _CACHED_CHARACTER_CATALOG is None:
        shared_pc = None
        if _CACHED_CATALOG is not None and _CACHED_CATALOG._player_costumes is not None:
            shared_pc = _CACHED_CATALOG._player_costumes
        elif _CACHED_PROP_CATALOG is not None and _CACHED_PROP_CATALOG._player_costumes is not None:
            shared_pc = _CACHED_PROP_CATALOG._player_costumes
        _CACHED_CHARACTER_CATALOG = StoCharacterCatalog(vfs, _CACHED_RESOLVER, player_costumes=shared_pc)
    return _CACHED_CHARACTER_CATALOG


def get_prop_catalog(piggs_dir: Optional[str] = None) -> Optional[StoPropCatalog]:
    global _CACHED_PROP_CATALOG
    vfs = get_vfs(piggs_dir=piggs_dir)
    mh = get_model_headers(piggs_dir=piggs_dir)
    if vfs is None or _CACHED_RESOLVER is None or mh is None:
        return None
    if _CACHED_PROP_CATALOG is None:
        shared_pc = None
        if _CACHED_CATALOG is not None and _CACHED_CATALOG._player_costumes is not None:
            shared_pc = _CACHED_CATALOG._player_costumes
        elif _CACHED_CHARACTER_CATALOG is not None and _CACHED_CHARACTER_CATALOG._player_costumes is not None:
            shared_pc = _CACHED_CHARACTER_CATALOG._player_costumes
        _CACHED_PROP_CATALOG = StoPropCatalog(vfs, _CACHED_RESOLVER, mh, player_costumes=shared_pc)
    return _CACHED_PROP_CATALOG


def get_zone_catalog(piggs_dir: Optional[str] = None) -> Optional[StoZoneCatalog]:
    global _CACHED_ZONE_CATALOG
    vfs = get_vfs(piggs_dir=piggs_dir)
    mh = get_model_headers(piggs_dir=piggs_dir)
    if vfs is None or mh is None:
        return None
    if _CACHED_ZONE_CATALOG is None:
        _CACHED_ZONE_CATALOG = StoZoneCatalog(vfs, mh)
    return _CACHED_ZONE_CATALOG


def peek_zone_catalog() -> Optional[StoZoneCatalog]:
    """Return the zone catalog only if the archives are already indexed (safe to call while drawing)."""
    if _CACHED_VFS is None:
        return None
    return get_zone_catalog()


def close_vfs() -> None:
    global _CACHED_VFS, _CACHED_RESOLVER, _CACHED_CATALOG, _CACHED_CHARACTER_CATALOG, _CACHED_PROP_CATALOG, _CACHED_MODEL_HEADERS, _CACHED_PIGGS_DIR
    global _CACHED_ZONE_CATALOG, _CACHED_PATCH_INFO
    if _CACHED_VFS is not None:
        _CACHED_VFS.close()
    _CACHED_VFS = None
    _CACHED_RESOLVER = None
    _CACHED_CATALOG = None
    _CACHED_CHARACTER_CATALOG = None
    _CACHED_PROP_CATALOG = None
    _CACHED_MODEL_HEADERS = None
    _CACHED_ZONE_CATALOG = None
    _CACHED_PIGGS_DIR = ""
    _CACHED_PATCH_INFO = {}


def install_is_required_only() -> bool:
    """True when the loaded install holds only the launcher's required files, so most maps are missing."""
    return _CACHED_VFS is not None and _CACHED_PATCH_INFO.get("PatchComplete", "").lower() == "requiredonly"


def draw_required_only_warning(layout) -> None:
    """Explain why most maps are missing from a launcher install of only the required files (no-op otherwise)."""
    if not install_is_required_only():
        return
    col = layout.box().column(align=True)
    col.label(text="Most maps are not downloaded", icon="ERROR")
    col.label(text="The launcher installed only")
    col.label(text="the files needed to start.")
    col.label(text="A map downloads (and can be")
    col.label(text="imported) once visited in game.")


def _on_piggs_dir_changed(_prefs, context) -> None:
    """Forget the old folder's archives, and list the new folder's assets if a list was showing."""
    from .operators import sync_browser_list  # noqa: PLC0415  (operators imports this module)

    was_loaded = _CACHED_VFS is not None
    close_vfs()
    for scene in bpy.data.scenes:
        scene.sto_browser_items.clear()
    if not was_loaded:
        return
    props = context.scene.sto_importer
    if props.zone_category != "ALL":
        props.zone_category = "ALL"  # the new folder may lack the old category; this also fills the list
    else:
        sync_browser_list(context)


def _apply_verify_checksums(prefs) -> None:
    if _CACHED_VFS is not None:
        _CACHED_VFS.verify_checksums = prefs.verify_checksums


class StoImporterPreferences(AddonPreferences):
    bl_idname = _BASE_PACKAGE

    piggs_dir: StringProperty(
        name="STO Piggs Directory",
        description="Path to Star Trek Online\\Live\\piggs containing .hogg archives",
        subtype="DIR_PATH",
        default=CANDIDATE_PIGGS_DIRS[0],
        update=_on_piggs_dir_changed,
    )
    prefer_htex: BoolProperty(
        name="Prefer High-Res (.htex)",
        description="Automatically upgrade .wtex textures to .htex when available",
        default=True,
    )
    pack_textures: BoolProperty(
        name="Pack Textures into .blend",
        description=(
            "Embed generated textures (rebuilt normal maps, terrain colour maps) inside the .blend as PNG. "
            "Textures Blender reads directly are always packed as their original DDS"
        ),
        default=True,
    )
    import_scale: FloatProperty(
        name="Default Import Scale",
        description="Scale factor from Cryptic units (feet) to Blender meters (0.3048 = 1 ft)",
        default=0.3048,
        min=0.0001,
        max=100.0,
    )
    preferred_shard: EnumProperty(
        name="Shard",
        description="Which game shard Auto-Detect picks when several are installed",
        items=(
            ("Live", "Live", "The live game"),
            ("Playtest", "Playtest (Tribble)", "The Tribble test server"),
        ),
        default="Live",
    )
    use_index_cache: BoolProperty(
        name="Cache Catalogs on Disk",
        description=(
            "Save the ship, character and prop catalogs after they are built and reuse them next session. "
            "The cache is rebuilt automatically after a game patch or an add-on update"
        ),
        default=True,
    )
    verify_checksums: BoolProperty(
        name="Verify Archive Checksums",
        description=(
            "Check every file read from the archives against its stored checksum and fail on a mismatch. "
            "Slightly slower; use it to diagnose a corrupted install"
        ),
        default=False,
        update=lambda self, _ctx: _apply_verify_checksums(self),
    )
    crunch_exe_path: StringProperty(
        name="External crunch.exe (Optional)",
        description="Optional external crunch CLI executable to accelerate 2K+ .crn transcoding",
        subtype="FILE_PATH",
        default="",
    )

    def draw(self, context) -> None:
        layout = self.layout
        box = layout.box()
        box.label(text="Star Trek Online Game Files", icon="FILE_FOLDER")
        row = box.row(align=True)
        row.prop(self, "piggs_dir")
        row.operator("sto.autodetect_piggs", text="Auto-Detect", icon="VIEWZOOM")
        box.prop(self, "preferred_shard")
        box.operator("sto.refresh_index", text="Load / Refresh Archive Index", icon="FILE_REFRESH")
        if not has_archives(self.piggs_dir):
            box.label(text="This folder has no .hogg archives", icon="ERROR")

        if _CACHED_VFS is not None:
            info = box.row()
            info.label(
                text=f"Indexed: {len(_CACHED_VFS.mset_paths):,} models | "
                     f"{len(_CACHED_VFS.texture_paths):,} textures | "
                     f"{len(_CACHED_VFS.skel_paths):,} skeletons | "
                     f"{len(_CACHED_VFS.atrk_paths):,} anims",
                icon="CHECKMARK",
            )
            if _CACHED_PATCH_INFO.get("PatchName"):
                when = _CACHED_PATCH_INFO.get("PatchTimeReadable", "")
                box.label(text=f"Game patch: {_CACHED_PATCH_INFO['PatchName']}" + (f" ({when})" if when else ""), icon="INFO")
            draw_required_only_warning(box)
            for name, reason in sorted(_CACHED_VFS.failed_archives.items()):
                box.label(text=f"Skipped {name}: {reason}", icon="ERROR")
            for name in _CACHED_VFS.archives_with_pending_journal:
                box.label(text=f"{name}: unfinished write in its journal; the install may be damaged", icon="ERROR")

        cache = layout.box()
        cache.label(text="Archive Cache & Integrity", icon="DISK_DRIVE")
        row = cache.row(align=True)
        row.prop(self, "use_index_cache")
        row.operator("sto.clear_index_cache", text="Clear Cache", icon="TRASH")
        row = cache.row(align=True)
        row.prop(self, "verify_checksums")
        row.operator("sto.verify_archives", text="Check All Archives", icon="CHECKMARK")

        opts = layout.box()
        opts.label(text="Import Defaults", icon="PREFERENCES")
        opts.label(text="Used by the sidebar until a scene sets its own value, and by File > Import")
        opts.prop(self, "prefer_htex")
        opts.prop(self, "pack_textures")
        opts.prop(self, "import_scale")
        opts.prop(self, "crunch_exe_path")


def register() -> None:
    bpy.utils.register_class(StoImporterPreferences)


def unregister() -> None:
    close_vfs()
    bpy.utils.unregister_class(StoImporterPreferences)
