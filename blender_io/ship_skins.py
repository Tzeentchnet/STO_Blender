"""Skins of an assembled ship or ship kit: recorded at import, swapped in place afterwards.

The ship's or kit's root collection keeps every skin the catalog offers (`StoShipCatalog.resolve_kit_skins`,
`resolve_retail_skins`) as JSON
under `sto_kit_skins`, and the active one under `sto_kit_skin`. Each imported part object keeps its .mset
path, model name and material slot names, so a skin's materials can be rebuilt for it later. A kit's
preset skin also records the parts its costume wears (`ShipKitSkin.parts`): applying it shows those and
hides the kit's others. Geometry, armature and animation are untouched.

A vanity shield (`core/vanity_shields.py`) is a layer on top of the skin, as in game: the collection keeps
it under `sto_vanity_shield`, and every skin applied while it is set gives its material to the parts on the
bones it lists. Each part keeps its costume bone under `sto_costume_bone` for this.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

from ..core.hogg import StoVfs
from ..core.material_db import MaterialOverrides
from ..core.materials import StoMaterialResolver
from ..core.ships import ShipKitSkin, ShipPartSpec
from ..core.vanity_shields import VanityShield, costume_bone_key
from .material_builder import resolve_and_build_materials

KIT_SKINS_KEY = "sto_kit_skins"
KIT_SKIN_ACTIVE_KEY = "sto_kit_skin"
PART_MSET_KEY = "sto_mset_path"
PART_MODEL_KEY = "sto_model_name"
PART_SLOTS_KEY = "sto_slot_materials"
PART_STYLE_KEY = "sto_style_key"  # set on retail ship parts: their Costumegeometry name; kit parts use the path
PART_BONE_KEY = "sto_costume_bone"  # the part's costume bone ("Fc4_Saucer"), which vanity shields select by
VANITY_KEY = "sto_vanity_shield"  # JSON {"id", "label", "material", "bones"} of the collection's vanity shield

_parsed_cache: Dict[str, Tuple[str, dict]] = {}


def tag_part_object(obj, mset_path: str, model_name: str, slot_materials: Sequence[str]) -> None:
    """Remember what a part was built from, so its materials can be rebuilt for another skin."""
    obj[PART_MSET_KEY] = mset_path
    obj[PART_MODEL_KEY] = model_name
    obj[PART_SLOTS_KEY] = json.dumps(list(slot_materials))


def _style_row(spec: ShipPartSpec) -> list:
    colors = [list(c) for c in spec.colors] if spec.colors else None
    row = [spec.material_name, list(spec.ctex_names), colors]
    return row + [spec.overrides.to_json()] if spec.overrides else row


def encode_kit_skins(skins: Sequence[ShipKitSkin]) -> str:
    """Skins as compact JSON: every part path and distinct style once, each skin a list of style indices
    and, for a preset that sets which parts show, the indices of those parts (`show`)."""
    parts: List[str] = []
    part_idx: Dict[str, int] = {}
    for skin in skins:
        for path in list(skin.styles) + sorted(skin.parts or ()):
            if path not in part_idx:
                part_idx[path] = len(parts)
                parts.append(path)
    styles: List[list] = []
    style_idx: Dict[str, int] = {}
    out_skins = []
    for skin in skins:
        idx_map = [-1] * len(parts)
        for path, spec in skin.styles.items():
            row = _style_row(spec)
            key = json.dumps(row)
            si = style_idx.get(key)
            if si is None:
                si = style_idx[key] = len(styles)
                styles.append(row)
            idx_map[part_idx[path]] = si
        row = {"id": skin.skin_id, "label": skin.label, "desc": skin.description, "map": idx_map}
        if skin.parts is not None:
            row["show"] = sorted(part_idx[path] for path in skin.parts)
        out_skins.append(row)
    return json.dumps({"parts": parts, "styles": styles, "skins": out_skins}, separators=(",", ":"))


def record_kit_skins(
    collection,
    skins: Sequence[ShipKitSkin],
    active_id: str,
    *,
    prefer_htex: bool,
    pack_textures: bool,
) -> None:
    collection[KIT_SKINS_KEY] = encode_kit_skins(skins)
    collection[KIT_SKIN_ACTIVE_KEY] = active_id
    collection["sto_prefer_htex"] = bool(prefer_htex)
    collection["sto_pack_textures"] = bool(pack_textures)


def _decoded(collection) -> dict:
    raw = collection.get(KIT_SKINS_KEY, "")
    key = collection.name_full
    hit = _parsed_cache.get(key)
    if hit is not None and hit[0] == raw:
        return hit[1]
    try:
        data = json.loads(raw) if raw else {}
    except (TypeError, ValueError):
        data = {}
    _parsed_cache[key] = (raw, data)
    return data


def kit_skin_list(collection) -> List[Tuple[str, str, str]]:
    """`(skin id, label, description)` of every skin recorded on a kit collection, in menu order."""
    return [(s["id"], s.get("label", s["id"]), s.get("desc", "")) for s in _decoded(collection).get("skins", ())]


def vanity_shield_of(collection) -> Optional[dict]:
    """The vanity shield set on a ship or kit collection, as stored (`set_vanity_shield`), or None."""
    raw = collection.get(VANITY_KEY, "") if collection is not None else ""
    try:
        data = json.loads(raw) if raw else None
    except (TypeError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("material") else None


def set_vanity_shield(collection, shield: Optional[VanityShield]) -> None:
    """Record (or with None, clear) the collection's vanity shield; the next `apply_kit_skin` shows it."""
    if shield is None:
        if VANITY_KEY in collection:
            del collection[VANITY_KEY]
        return
    collection[VANITY_KEY] = json.dumps(
        {"id": shield.shield_id, "label": shield.label, "material": shield.material, "bones": sorted(shield.bones)},
        separators=(",", ":"),
    )


def _part_costume_bone(obj, resolver: StoMaterialResolver) -> str:
    """The costume bone a part was imported on. Parts imported before it was recorded find it again from their
    Costumegeometry record: by name for retail parts, by model for kit parts."""
    bone = obj.get(PART_BONE_KEY, "")
    if bone:
        return bone
    style = obj.get(PART_STYLE_KEY, "")
    cg = resolver.get_cgeo(style) if style else None
    if cg is None:
        stem = os.path.basename(obj.get(PART_MSET_KEY, "")).rsplit(".", 1)[0]
        cg = resolver._find_cgeo(obj.get(PART_MODEL_KEY, "") or stem, stem)
    return cg.bone if cg is not None else ""


def kit_collection_of(obj):
    """The assembled ship or kit collection (one carrying recorded skins) that holds `obj`, or None."""
    if obj is None:
        return None
    import bpy

    for col in bpy.data.collections:
        if KIT_SKINS_KEY in col and col.all_objects.get(obj.name) is obj:
            return col
    return None


def apply_kit_skin(
    collection,
    skin_id: str,
    vfs: StoVfs,
    resolver: StoMaterialResolver,
    *,
    crunch_exe: Optional[str] = None,
) -> int:
    """Rebuild every part's materials of a ship or kit collection for one skin, and for a preset that sets
    which parts show, show those and hide the rest. Parts the collection's vanity shield (`set_vanity_shield`)
    covers take its material instead. Returns how many parts changed."""
    data = _decoded(collection)
    skin = next((s for s in data.get("skins", ()) if s["id"] == skin_id), None)
    if skin is None:
        raise KeyError(f"{collection.name} has no skin '{skin_id}'")
    styles = data.get("styles", [])
    paths = data.get("parts", [])
    by_path = {path: styles[si] for path, si in zip(paths, skin.get("map", ())) if 0 <= si < len(styles)}
    show = skin.get("show")
    shown = {paths[i] for i in show if 0 <= i < len(paths)} if show is not None else None
    prefer_htex = bool(collection.get("sto_prefer_htex", True))
    pack_textures = bool(collection.get("sto_pack_textures", True))
    vanity = vanity_shield_of(collection)
    vanity_bones = frozenset(vanity.get("bones", ())) if vanity else frozenset()

    tex_cache: Dict[object, object] = {}
    changed = 0
    # A snapshot: hiding an object rebuilds the collection's object cache, which `all_objects` walks.
    for obj in list(collection.all_objects):
        if obj.type != "MESH" or PART_MSET_KEY not in obj:
            continue
        mset_path = obj[PART_MSET_KEY]
        key = obj.get(PART_STYLE_KEY) or mset_path.lower()
        toggled = False
        if shown is not None:
            hide = key not in shown
            if obj.hide_viewport != hide or obj.hide_render != hide:
                obj.hide_viewport = hide
                obj.hide_render = hide
                toggled = True
        try:
            slot_names = json.loads(obj.get(PART_SLOTS_KEY, "[]"))
        except (TypeError, ValueError):
            slot_names = []
        if not slot_names:
            changed += toggled
            continue
        row = by_path.get(key)
        material, ctexs, colors = row[:3] if row is not None else ("", [], None)
        overrides = MaterialOverrides.from_json(row[3]) if row is not None and len(row) > 3 else None
        if vanity_bones and costume_bone_key(_part_costume_bone(obj, resolver)) in vanity_bones:
            material, ctexs, colors, overrides = vanity["material"], [], None, None
        tint = tuple(tuple(int(v) for v in c) for c in colors) if colors else None
        mat_map = resolve_and_build_materials(
            slot_names,
            resolver,
            vfs,
            model_stem=os.path.basename(mset_path).rsplit(".", 1)[0],
            model_name=obj.get(PART_MODEL_KEY, ""),
            material_override=material,
            prefer_htex=prefer_htex,
            pack_textures=pack_textures,
            crunch_exe=crunch_exe,
            tex_cache=tex_cache,
            preferred_ctexs=tuple(ctexs),
            tint_colors=tint,
            overrides=overrides,
        )
        slots = obj.data.materials
        swapped = False
        for i, name in enumerate(slot_names):
            mat = mat_map.get(name)
            if mat is not None and i < len(slots) and slots[i] != mat:
                slots[i] = mat
                swapped = True
        changed += swapped or toggled
    collection[KIT_SKIN_ACTIVE_KEY] = skin_id
    return changed


def active_skin_id(collection) -> str:
    """The skin a ship or kit collection shows: the one last applied, else its first."""
    skins = kit_skin_list(collection)
    return collection.get(KIT_SKIN_ACTIVE_KEY, "") or (skins[0][0] if skins else "")


def apply_vanity_shield(
    collection,
    shield: Optional[VanityShield],
    vfs: StoVfs,
    resolver: StoMaterialResolver,
    *,
    crunch_exe: Optional[str] = None,
) -> int:
    """Put a vanity shield on a ship or kit collection (None takes it off) over its active skin.

    Returns how many parts changed.
    """
    set_vanity_shield(collection, shield)
    return apply_kit_skin(collection, active_skin_id(collection), vfs, resolver, crunch_exe=crunch_exe)
