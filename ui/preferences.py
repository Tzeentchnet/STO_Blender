"""AddonPreferences and cached VFS/material resolver session state."""

from __future__ import annotations

import os
from typing import Optional

import bpy
from bpy.props import BoolProperty, FloatProperty, StringProperty
from bpy.types import AddonPreferences

from ..core.characters import StoCharacterCatalog
from ..core.hogg import CANDIDATE_PIGGS_DIRS, StoVfs, autodetect_piggs_dir
from ..core.materials import StoMaterialResolver
from ..core.modelheaders import StoModelHeaders
from ..core.props import StoPropCatalog
from ..core.ships import StoShipCatalog
from ..core.zones import StoZoneCatalog

_CACHED_VFS: Optional[StoVfs] = None
_CACHED_RESOLVER: Optional[StoMaterialResolver] = None
_CACHED_CATALOG: Optional[StoShipCatalog] = None
_CACHED_CHARACTER_CATALOG: Optional[StoCharacterCatalog] = None
_CACHED_PROP_CATALOG: Optional[StoPropCatalog] = None
_CACHED_MODEL_HEADERS: Optional[StoModelHeaders] = None
_CACHED_ZONE_CATALOG: Optional[StoZoneCatalog] = None
_CACHED_PIGGS_DIR: str = ""


_BASE_PACKAGE = (__package__ or "").rpartition(".")[0]


def get_addon_prefs(context=None) -> Optional["StoImporterPreferences"]:
    ctx = context or bpy.context
    addon = ctx.preferences.addons.get(_BASE_PACKAGE)
    return addon.preferences if addon else None


def get_vfs(piggs_dir: Optional[str] = None, force_reload: bool = False) -> Optional[StoVfs]:
    global _CACHED_VFS, _CACHED_RESOLVER, _CACHED_CATALOG, _CACHED_MODEL_HEADERS, _CACHED_PIGGS_DIR

    if piggs_dir is None:
        prefs = get_addon_prefs()
        piggs_dir = prefs.piggs_dir if prefs else (autodetect_piggs_dir() or CANDIDATE_PIGGS_DIRS[0])

    if not piggs_dir or not os.path.isdir(piggs_dir):
        return None

    if not force_reload and _CACHED_VFS is not None and _CACHED_PIGGS_DIR == piggs_dir:
        return _CACHED_VFS

    close_vfs()
    _CACHED_VFS = StoVfs(piggs_dir)
    _CACHED_RESOLVER = StoMaterialResolver(_CACHED_VFS)
    _CACHED_CATALOG = StoShipCatalog(_CACHED_VFS, _CACHED_RESOLVER)
    _CACHED_MODEL_HEADERS = StoModelHeaders(_CACHED_VFS)
    _CACHED_PIGGS_DIR = piggs_dir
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
    global _CACHED_ZONE_CATALOG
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


class StoImporterPreferences(AddonPreferences):
    bl_idname = _BASE_PACKAGE

    piggs_dir: StringProperty(
        name="STO Piggs Directory",
        description="Path to Star Trek Online\\Live\\piggs containing .hogg archives",
        subtype="DIR_PATH",
        default=CANDIDATE_PIGGS_DIRS[0],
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
        box.operator("sto.refresh_index", text="Load / Refresh Archive Index", icon="FILE_REFRESH")

        if _CACHED_VFS is not None:
            info = box.row()
            info.label(
                text=f"Indexed: {len(_CACHED_VFS.mset_paths):,} models | "
                     f"{len(_CACHED_VFS.texture_paths):,} textures | "
                     f"{len(_CACHED_VFS.skel_paths):,} skeletons | "
                     f"{len(_CACHED_VFS.atrk_paths):,} anims",
                icon="CHECKMARK",
            )

        opts = layout.box()
        opts.label(text="Import Defaults (Blender 5.2)", icon="PREFERENCES")
        opts.prop(self, "prefer_htex")
        opts.prop(self, "pack_textures")
        opts.prop(self, "import_scale")
        opts.prop(self, "crunch_exe_path")


def register() -> None:
    bpy.utils.register_class(StoImporterPreferences)


def unregister() -> None:
    close_vfs()
    bpy.utils.unregister_class(StoImporterPreferences)
