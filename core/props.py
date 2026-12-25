"""STO Prop, Prefab, Weapon, and Animated Object catalog and resolver (Objlib.Bin + Dyncostume.Bin + Playercostume.Bin).

Objlib and Dyncostume records are read field by field with the client's ParseTables
(``core/object_schema.py``), costume props with ``core/player_costume.py``.
"""

from __future__ import annotations

import colorsys
import logging
import re
import zlib
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Mapping, Optional, Tuple

from .atrk import count_importable_animations_for_skeletons
from .characters import _build_skel_stem_index, costume_parts, resolve_skeleton_by_name
from .cryptic_bin import PackedStructBin, get_parsen_payload_start, iter_inline_records
from .cryptic_struct import FieldReader, StructDecodeError
from .hogg import StoVfs
from .index_cache import restore_catalog_state, save_catalog_state
from .material_db import MaterialOverrides
from .materials import StoMaterialResolver
from .modelheaders import StoModelHeaders
from .object_schema import OBJECT_SCHEMA
from .player_costume import CostumePart, decode_costume
from .skeletons import load_costume_skeleton_map
from .world_anim import AnimLoop

_LOG = logging.getLogger(__name__)

Vec3 = Tuple[float, float, float]
ModelLookup = Callable[[str], Optional[Tuple[str, str]]]  # model name -> (mset path, exact model name)

# "_coll" marks collision proxies (and typos like "_Collison", "_Colll"), but must not catch
# real words: Collector (Tzenkethi asteroid collectors, Dyson waste collectors), Collect, Collar,
# Collapse(d). "No_Coll", "No_Collision" and "Collision_Removal" say the opposite: drawn geometry
# that nobody collides with.
_COLLISION_TOKEN_RE = re.compile(r"(?:^|(?<!no)_)coll(?!ect|ar|aps|ision_removal)")

_HELPER_TOKENS = ("_occluder", "diffuse_probe", "light_probe", "specular_probe", "sound_emitter", "invisible")

# WorldPhysicalProperties: a group with one of these set does not draw its own model.
_HIDING_FLAGS = ("EditorVisibleOnly", "OnlyAVolume", "OcclusionOnly", "ShadowMapOnly")

# Editor markers for light kits (Bin/Geobin/Ol/S/L/Lights.Mset, material Light_Objects): the
# engine draws a light there, not this mesh. Matched on the model name only, as the group
# holding one is named after the light (e.g. Gen_Weapons_Platform_Green_Ulight_01).
_LIGHT_MARKER_MODELS = frozenset(
    (
        "omni_light",
        "omni_light_character",
        "spot_light",
        "spot_light_character",
        "spot_light_shadowson",
        "vertex_light",
    )
)


@dataclass(slots=True)
class ObjlibChildRef:
    child_uid: int
    name: str
    pos: Vec3
    rot_pyr: Vec3
    scale: Vec3


@dataclass(slots=True)
class ObjlibGroupDef:
    uid: int
    name: str
    scope: str
    tags: str
    children: List[ObjlibChildRef]
    model_name: str
    mset_path: str
    material_swaps: Dict[str, str] = field(default_factory=dict)
    anim: Optional[AnimLoop] = None  # looping animation (WorldAnimationProperties), if any
    model_scale: Vec3 = (1.0, 1.0, 1.0)  # scales the group's own model, not its children
    texture_swaps: Dict[str, str] = field(default_factory=dict)
    material_values: Dict[str, Tuple[float, ...]] = field(default_factory=dict)  # named material constants
    tint_hsv: Optional[Vec3] = None  # hue in degrees; replaces the tint of the groups above
    tint_offset_hsv: Optional[Vec3] = None  # added to the tint
    hidden: bool = False  # the game never draws the group's own model (editor, volume or occlusion helper)
    random_select: bool = False  # shows one of its children


@dataclass(slots=True)
class ObjlibInstanceNode:
    """One placed group. Swaps, constants and tint are those of the whole chain down to this group."""

    name: str
    uid: int
    pos: Vec3
    rot_pyr: Vec3
    scale: Vec3
    mset_path: str
    model_name: str
    material_swaps: Dict[str, str] = field(default_factory=dict)
    children: List["ObjlibInstanceNode"] = field(default_factory=list)
    anim: Optional[AnimLoop] = None
    model_scale: Vec3 = (1.0, 1.0, 1.0)
    texture_swaps: Dict[str, str] = field(default_factory=dict)
    material_values: Dict[str, Tuple[float, ...]] = field(default_factory=dict)
    tint: Optional[Vec3] = None  # RGB (can pass 1), None = untinted

    @property
    def overrides(self) -> Optional[MaterialOverrides]:
        if not self.texture_swaps and not self.material_values:
            return None
        return MaterialOverrides(
            textures=tuple(sorted(self.texture_swaps.items())), values=tuple(sorted(self.material_values.items()))
        )


# Defaults for Objlib tree expansion. The largest live prefab (a Shuttlebay wall kit)
# expands to ~12,200 mesh instances and the deepest GroupDef chain is 17 levels, so both
# defaults leave headroom while still guarding against runaway or corrupt data.
DEFAULT_MAX_TREE_DEPTH = 64
DEFAULT_MAX_TREE_INSTANCES = 25000


@dataclass(slots=True)
class ObjlibTreeStats:
    """What one ``resolve_objlib_tree`` call expanded, and what it had to leave out."""

    instances: int = 0
    deepest_level: int = 0
    max_instances: int = 0
    max_depth: int = 0
    # Mesh instances dropped because the instance cap was reached (best-effort count).
    skipped_by_instance_limit: int = 0
    # Child subtrees not expanded because they sat deeper than ``max_depth``.
    skipped_by_depth_limit: int = 0
    # References back into a GroupDef that was already being expanded (cyclic data).
    cycles_skipped: int = 0

    @property
    def truncated(self) -> bool:
        return self.skipped_by_instance_limit > 0 or self.skipped_by_depth_limit > 0

    def summary(self) -> str:
        parts = []
        if self.skipped_by_instance_limit:
            total = self.instances + self.skipped_by_instance_limit
            parts.append(
                f"instance limit {self.max_instances:,} reached: imported {self.instances:,} "
                f"of ~{total:,} mesh instances"
            )
        if self.skipped_by_depth_limit:
            parts.append(
                f"depth limit {self.max_depth} reached: {self.skipped_by_depth_limit:,} nested group(s) skipped"
            )
        return "; ".join(parts)


@dataclass(slots=True)
class PropPartSpec:
    bone: str
    mset_path: str
    model_name: str
    material_name: str
    # Costume props: read by blender_io/character_assembler.py
    ctex_names: Tuple[str, ...] = ()
    colors: Optional[Tuple[Tuple[int, int, int, int], ...]] = None
    skin_color: Optional[Tuple[int, int, int, int]] = None
    overrides: Optional[MaterialOverrides] = None
    as_costume: bool = True  # material_name may be a costume material (see MaterialDatabase.resolve_graph)


@dataclass(slots=True)
class PropEntry:
    prop_id: str  # "objlib:<uid>", "dyncostume:<name>", "costume:<name>"
    display_name: str
    category: str  # "PREFABS", "ANIMATED", "WEAPONS", "ENVIRONMENT"
    source: str  # "objlib", "dyncostume", "costume_prop"
    scope: str
    mesh_count: int
    child_count: int
    skeleton_name: str
    skel_path: str
    anim_count: int = 0
    uid: int = 0
    animated_parts: int = 0  # Objlib: animated groups in the expanded tree (looping animations)

    @property
    def is_prefab(self) -> bool:
        """Listed in the Prefabs browser: multi-part Objlib groups, and any with animated parts."""
        return self.source == "objlib" and self.category != "WEAPONS" and (
            self.category == "PREFABS" or self.animated_parts > 0
        )


def is_collision_or_helper_name(name: str, model_name: str = "") -> bool:
    """Return True if an Objlib GroupDef / model is a collision proxy or lighting/sound helper.

    Of about 6,000 models with such names that the game's flags leave visible, 4 are placed on any of the
    177 installed maps. Volumes, triggers and spawn points are not judged by name: the flags mark them
    (:class:`ObjlibGroupDef` ``hidden``), and groups like ``Room_Volume`` hold real rooms.
    """
    if model_name.strip().lower() in _LIGHT_MARKER_MODELS:
        return True
    for part in (name.strip().lower(), model_name.strip().lower()):
        if _COLLISION_TOKEN_RE.search(part) or part.endswith("_col") or any(tok in part for tok in _HELPER_TOKENS):
            return True
    return False


def compose_swaps(inner: Mapping[str, str], outer: Mapping[str, str]) -> Dict[str, str]:
    """One ``{old lower: new}`` map that applies ``inner``, then ``outer`` to the result."""
    if not outer:
        return dict(inner)
    out = dict(outer)
    for old, new in inner.items():
        out[old] = outer.get(new.lower(), new)
    return out


def hsv_to_tint(hsv: Vec3) -> Vec3:
    """A ``TintColorHSV`` (hue in degrees, value may pass 1) as linear RGB, as baked into the maps."""
    h, s, v = hsv
    return colorsys.hsv_to_rgb((h % 360.0) / 360.0, min(1.0, max(0.0, s)), max(0.0, v))


def _fields(struct_name: str, *names: str, **subs: FieldReader) -> FieldReader:
    return FieldReader(OBJECT_SCHEMA, struct_name, {**dict.fromkeys(names), **subs})


def _group_reader() -> FieldReader:
    return _fields(
        "GroupDef",
        "nameuid", "Name", "Scope", "ModelScale", "Model",
        "HasTint0", "TintColorHSV0", "HasTintOffset0", "TintColorOffsetHSV0",
        Group=_fields("GroupChild", "nameuid", "Name", "DebugName", "Pos", "Rot", "VScale"),
        MaterialProperty=_fields("MaterialNamedConstant", "name", "value"),
        Animation=_fields(
            "WorldAnimationProperties",
            "TimeOffset", "SwayAngle", "SwayTime", "RotationTime", "ScaleAmount", "ScaleTime",
            "TranslationAmount", "TranslationTime", "TranslationLoop", "LocalSpace",
        ),
        Physical=_fields("WorldPhysicalProperties", "Visible", "RandomSelect", *_HIDING_FLAGS),
        TexSwap=_fields("TexSwapLoad", "origswapname", "repswapname", "ismaterial"),
    )  # fmt: skip


def _group_from_record(d: dict, find_model: ModelLookup) -> ObjlibGroupDef:
    swaps: Tuple[Dict[str, str], Dict[str, str]] = ({}, {})  # texture, material
    for t in d["TexSwap"] or ():
        old, new = t["origswapname"].strip().lower(), t["repswapname"].strip()
        if old and new:
            swaps[1 if t["ismaterial"] else 0][old] = new
    mset_path, model_name = (find_model(d["Model"]) if d["Model"] else None) or ("", "")
    if d["Model"] and not mset_path:
        _LOG.debug("Objlib group %s: model %s is not in Modelheaders", d["Name"], d["Model"])
    phys = d["Physical"] or {}
    anim = AnimLoop.from_dict(d["Animation"])
    return ObjlibGroupDef(
        uid=d["nameuid"],
        name=d["Name"],
        scope=d["Scope"],
        tags="",
        # Refs name the instance in one of two strings and leave the other empty
        children=[
            ObjlibChildRef(c["nameuid"], c["DebugName"] or c["Name"], c["Pos"], c["Rot"], c["VScale"])
            for c in d["Group"] or ()
        ],
        model_name=model_name,
        mset_path=mset_path,
        material_swaps=swaps[1],
        anim=anim if anim is not None and anim.is_animated else None,
        model_scale=d["ModelScale"],
        texture_swaps=swaps[0],
        material_values={m["name"].lower(): m["value"] for m in d["MaterialProperty"] or () if m["name"]},
        tint_hsv=d["TintColorHSV0"] if d["HasTint0"] else None,
        tint_offset_hsv=d["TintColorOffsetHSV0"] if d["HasTintOffset0"] and any(d["TintColorOffsetHSV0"]) else None,
        hidden=not phys.get("Visible", 1) or any(phys.get(k) for k in _HIDING_FLAGS),
        random_select=bool(phys.get("RandomSelect")),
    )


def parse_objlib_bin(blob: bytes, find_model: ModelLookup) -> Dict[int, ObjlibGroupDef]:
    """Every GroupDef of ``Bin/Objlib.Bin`` by uid."""
    reader = _group_reader()
    groups: Dict[int, ObjlibGroupDef] = {}
    bad = 0
    for rec in iter_inline_records(blob, get_parsen_payload_start(blob)):
        try:
            gd = _group_from_record(reader.read(rec), find_model)
        except (StructDecodeError, UnicodeDecodeError) as exc:
            bad += 1
            _LOG.debug("Objlib record %d: %s", len(groups) + bad, exc)
            continue
        groups[gd.uid] = gd
    if bad:
        _LOG.warning("Objlib.Bin: %d of %d prefab records do not decode", bad, bad + len(groups))
    return groups


def parse_dyncostume_bin(blob: bytes, find_model: ModelLookup) -> List[Tuple[str, str, List[PropPartSpec]]]:
    """Parse `Bin/Dyncostume.Bin` into `(name, skeleton_name, parts)` tuples."""
    reader = _fields(
        "DynCostumeInfo",
        "Name", "SkelInfo",
        CostumePart=_fields(
            "DynCostumePart",
            "BoneName", "ClickedBoneName", "Geometry", "Model", "Material",
            TextureSwap=_fields("DynCostumePartTextureSwap", "OldTexture", "NewTexture"),
            UseColor=_fields("DynCostumePartColorSwap", "Name", "Value", "glow"),
        ),
    )  # fmt: skip
    out: List[Tuple[str, str, List[PropPartSpec]]] = []
    for rec in iter_inline_records(blob):
        try:
            d = reader.read(rec)
        except (StructDecodeError, UnicodeDecodeError) as exc:
            _LOG.debug("Dyncostume record: %s", exc)
            continue
        parts = [part for p in d["CostumePart"] or () if (part := _dyncostume_part(p, find_model)) is not None]
        if d["Name"] and parts:
            out.append((d["Name"].strip(), d["SkelInfo"].strip(), parts))
    return out


def _dyncostume_part(p: dict, find_model: ModelLookup) -> Optional[PropPartSpec]:
    geometry, model = p["Geometry"].strip(), p["Model"].strip()
    if not geometry or geometry.lower() == "none":
        return None
    hit = find_model(f"{geometry}.{model}" if model else geometry)
    if hit is None:
        return None
    material = p["Material"].strip()
    colors = [(255, 255, 255, 255)] * 4
    for c in p["UseColor"] or ():
        slot = c["Name"][-1:]
        if c["Name"].lower().startswith("color") and slot in "0123":
            r, g, b, a = (max(0, v) for v in c["Value"])
            k = max(1, c["glow"])
            colors[int(slot)] = (r * k, g * k, b * k, a)
    swaps = tuple((t["OldTexture"], t["NewTexture"]) for t in p["TextureSwap"] or () if t["OldTexture"] and t["NewTexture"])
    return PropPartSpec(
        bone=p["BoneName"].strip() or p["ClickedBoneName"].strip() or "Base",
        mset_path=hit[0],
        model_name=hit[1],
        material_name="" if material.lower() in ("white", "none", "default") else material,
        colors=tuple(colors) if p["UseColor"] else None,
        overrides=MaterialOverrides(textures=swaps) if swaps else None,
    )


def mesh_counter(groups: Mapping[int, ObjlibGroupDef], skip_helpers: bool = True) -> Callable[[int], int]:
    """``count(uid)``: the meshes a group expands to (memoized, cycle-safe).

    A ``RandomSelect`` group counts as its largest alternative.
    """
    memo: Dict[int, int] = {}
    visiting: set[int] = set()

    def count(uid: int) -> int:
        cached = memo.get(uid)
        if cached is not None:
            return cached
        gd = groups.get(uid)
        if gd is None or uid in visiting:
            return 0
        visiting.add(uid)
        below = [count(ch.child_uid) for ch in _shown_children(gd, skip_helpers)]
        visiting.remove(uid)
        total = int(_draws_model(gd, skip_helpers)) + (max(below, default=0) if gd.random_select else sum(below))
        memo[uid] = total
        return total

    return count


def _draws_model(gd: ObjlibGroupDef, skip_helpers: bool) -> bool:
    if not gd.mset_path:
        return False
    return not (skip_helpers and (gd.hidden or is_collision_or_helper_name(gd.name, gd.model_name)))


def _shown_children(gd: ObjlibGroupDef, skip_helpers: bool) -> List[ObjlibChildRef]:
    if not skip_helpers:
        return gd.children
    return [ch for ch in gd.children if not is_collision_or_helper_name(ch.name)]


@dataclass(slots=True, frozen=True)
class _Inherited:
    """What a chain of nested groups passes down to its models."""

    material_swaps: Dict[str, str] = field(default_factory=dict)
    texture_swaps: Dict[str, str] = field(default_factory=dict)
    material_values: Dict[str, Tuple[float, ...]] = field(default_factory=dict)
    tint_hsv: Optional[Vec3] = None
    tint_offset: Vec3 = (0.0, 0.0, 0.0)

    def under(self, gd: ObjlibGroupDef) -> "_Inherited":
        """Add one nested group. Swaps chain from the inside out; for the rest the inner group wins."""
        offset = self.tint_offset
        if gd.tint_offset_hsv is not None:
            offset = tuple(a + b for a, b in zip(offset, gd.tint_offset_hsv))  # type: ignore[assignment]
        return _Inherited(
            compose_swaps(gd.material_swaps, self.material_swaps) if gd.material_swaps else self.material_swaps,
            compose_swaps(gd.texture_swaps, self.texture_swaps) if gd.texture_swaps else self.texture_swaps,
            {**self.material_values, **gd.material_values} if gd.material_values else self.material_values,
            gd.tint_hsv if gd.tint_hsv is not None else self.tint_hsv,
            offset,
        )

    def tint(self) -> Optional[Vec3]:
        if self.tint_hsv is None and not any(self.tint_offset):
            return None
        h, s, v = self.tint_hsv or (0.0, 0.0, 1.0)
        dh, ds, dv = self.tint_offset
        return hsv_to_tint((h + dh, s + ds, v + dv))


class StoPropCatalog:
    """Indexes Objlib.Bin prefabs/weapons/props, Dyncostume.Bin, and animated Playercostume.Bin props."""

    def __init__(
        self,
        vfs: StoVfs,
        resolver: StoMaterialResolver,
        model_headers: StoModelHeaders,
        *,
        player_costumes: Optional[PackedStructBin] = None,
    ) -> None:
        self.vfs = vfs
        self.resolver = resolver
        self.model_headers = model_headers
        self._player_costumes = player_costumes
        self.props: List[PropEntry] = []
        self._by_id: Dict[str, PropEntry] = {}
        self._objlib_groups: Dict[int, ObjlibGroupDef] = {}
        self._dyncostume_parts: Dict[str, Tuple[str, List[PropPartSpec]]] = {}
        self._mset_by_stem: Dict[str, str] = {}
        self._skel_by_stem: Dict[str, str] = {}
        self._costume_skel_map: Dict[str, str] = {}
        self._loaded = False

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        self.resolver.ensure_loaded()
        self.model_headers.ensure_loaded()
        if restore_catalog_state(self, "props"):
            self._load_player_costumes()
            return
        self._build()
        save_catalog_state(self, "props")

    def _load_player_costumes(self) -> None:
        if self._player_costumes is None and self.vfs.exists("Bin/Playercostume.Bin"):
            try:
                self._player_costumes = PackedStructBin(self.vfs.read_bytes("Bin/Playercostume.Bin"))
            except Exception:
                self._player_costumes = None

    def _part_model(self, name: str) -> Optional[Tuple[str, str]]:
        """``(mset path, model)`` of a Dyncostume part's ``Geometry`` or ``Geometry.Model``."""
        stem, _dot, model = name.partition(".")
        hit = self.model_headers.resolve_model_mset(name if model else f"{stem}.{stem}")
        if hit is None:  # not in Modelheaders: the file itself may still hold the model
            path = self._mset_by_stem.get(stem.strip().lower())
            hit = (path, (model or stem).strip()) if path else None
        return hit

    def _build(self) -> None:
        mset_by_stem: Dict[str, str] = {}
        for p in self.vfs.mset_paths:
            stem = p.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()
            mset_by_stem.setdefault(stem, p)
        self._mset_by_stem = mset_by_stem
        self._skel_by_stem = _build_skel_stem_index(self.vfs)
        self._costume_skel_map = load_costume_skeleton_map(self.vfs)

        entries: List[PropEntry] = []

        # 1. Objlib.Bin hierarchical prefabs, weapons, and static environment props
        if self.vfs.exists("Bin/Objlib.Bin"):
            self._load_objlib(entries)

        # 2. Dyncostume.Bin animated props/drones/FX objects
        if self.vfs.exists("Bin/Dyncostume.Bin"):
            dc_blob = self.vfs.read_bytes("Bin/Dyncostume.Bin")
            for name, skel_name, parts in parse_dyncostume_bin(dc_blob, self._part_model):
                low_n = name.lower()
                self._dyncostume_parts[low_n] = (skel_name, parts)
                skel_path = (
                    resolve_skeleton_by_name(self.vfs, skel_name, self._costume_skel_map, self._skel_by_stem)
                    if skel_name
                    else None
                )
                entries.append(
                    PropEntry(
                        prop_id=f"dyncostume:{name}",
                        display_name=f"{name.replace('_', ' ')} [{name}]",
                        category="ANIMATED",
                        source="dyncostume",
                        scope="Dyncostume",
                        mesh_count=len(parts),
                        child_count=len(parts),
                        skeleton_name=skel_name,
                        skel_path=skel_path or "",
                    )
                )

        # 3. Playercostume.Bin animated Objects, Turrets, and Drones
        self._load_player_costumes()
        if self._player_costumes is not None:
            for name, filepath, _ofs in self._player_costumes.entries:
                low_fp = filepath.replace("\\", "/").lower()
                if not any(tag in low_fp for tag in ("/objects/", "/turret/", "/drones/")):
                    continue
                if name.lower().endswith("_unlock"):
                    continue
                parts, skel_name, skel_path = self._costume_prop_parts(name)
                if not parts:
                    continue
                scope = filepath.replace("\\", "/").rsplit("/", 1)[0]
                entries.append(
                    PropEntry(
                        prop_id=f"costume:{name}",
                        display_name=f"{name.replace('_', ' ')} [{name}]",
                        category="ANIMATED",
                        source="costume_prop",
                        scope=scope,
                        mesh_count=len(parts),
                        child_count=len(parts),
                        skeleton_name=skel_name,
                        skel_path=skel_path or "",
                    )
                )

        # Populate animation counts for animated props
        unique_skels = list(dict.fromkeys(e.skel_path for e in entries if e.skel_path))
        if unique_skels:
            anim_counts = count_importable_animations_for_skeletons(self.vfs, unique_skels)
            for e in entries:
                if e.skel_path:
                    e.anim_count = anim_counts.get(e.skel_path.replace("\\", "/").lower(), 0)

        entries.sort(
            key=lambda e: (
                {"PREFABS": 0, "ANIMATED": 1, "WEAPONS": 2, "ENVIRONMENT": 3}.get(e.category, 9),
                e.display_name.lower(),
            )
        )
        self.props = entries
        self._by_id = {e.prop_id.lower(): e for e in entries}

    def _load_objlib(self, entries: List[PropEntry]) -> None:
        groups = parse_objlib_bin(self.vfs.read_bytes("Bin/Objlib.Bin"), self.model_headers.resolve_model_mset)
        self._objlib_groups = groups

        count_meshes = mesh_counter(groups)
        memo_anim: Dict[int, int] = {}
        visiting: set[int] = set()

        def _count_animated(g_uid: int) -> int:
            """Animated groups (with geometry below them) in the expanded tree, with repeats."""
            cached = memo_anim.get(g_uid)
            if cached is not None:
                return cached
            gd = groups.get(g_uid)
            if gd is None or g_uid in visiting:
                return 0
            visiting.add(g_uid)
            below = [_count_animated(ch.child_uid) for ch in _shown_children(gd, True)]
            visiting.remove(g_uid)
            total = 1 if gd.anim is not None and count_meshes(g_uid) > 0 else 0
            total += max(below, default=0) if gd.random_select else sum(below)
            memo_anim[g_uid] = total
            return total

        for uid, gd in groups.items():
            if not gd.name or is_collision_or_helper_name(gd.name):
                continue
            low_scope = gd.scope.lower()
            if low_scope.startswith("encounters/ugc/"):
                continue
            mcnt = count_meshes(uid)
            if mcnt <= 0:
                continue
            low_name = gd.name.lower()
            if low_scope.startswith("weapons/") or low_name.startswith("wep_"):
                cat = "WEAPONS"
            elif gd.children and mcnt >= 2:
                cat = "PREFABS"
            else:
                cat = "ENVIRONMENT"
            disp = f"{gd.name} [{gd.scope}]" if gd.scope else gd.name
            entries.append(
                PropEntry(
                    prop_id=f"objlib:{uid}",
                    display_name=disp,
                    category=cat,
                    source="objlib",
                    scope=gd.scope,
                    mesh_count=mcnt,
                    child_count=len(gd.children),
                    skeleton_name="",
                    skel_path="",
                    uid=uid,
                    animated_parts=_count_animated(uid),
                )
            )

    def _skin_color_of(self, costume_id: str) -> Tuple[int, int, int, int]:
        """The skin colour for a dynamic costume. It stores none, and the ``Color0`` of its skin parts is
        their clothing colour. Most humanoids share their name with a player costume that has it; the
        others stay untinted (white).
        """
        record = decode_costume(self._player_costumes, costume_id) if self._player_costumes is not None else None
        return (record.skin_color if record is not None else None) or (255, 255, 255, 255)

    def _costume_prop_parts(self, costume_id: str) -> Tuple[List[PropPartSpec], str, Optional[str]]:
        """``(parts, skeleton name, .skel path)`` of a costume from Playercostume.Bin."""
        if self._player_costumes is None:
            return [], "", None
        record = decode_costume(self._player_costumes, costume_id, self.resolver.material_db.costume_texture)
        if record is None:
            return [], "", None
        if not record.parts:
            # Two objects have no parts: an effect named like a costume geometry brings the model in
            white = ((255, 255, 255, 255),) * 4
            names = [s for s in self._player_costumes.get_strings(costume_id) if self.resolver.get_cgeo(s) is not None]
            record.parts = [CostumePart("", s, "", (), white) for s in names]
        parts = [
            PropPartSpec(
                bone=p.bone,
                mset_path=p.mset_path,
                model_name=p.model_name,
                material_name=p.material_name,
                ctex_names=p.ctex_names,
                colors=p.colors,
                skin_color=p.skin_color,
                overrides=p.overrides,
            )
            for p in costume_parts(record, self.resolver, self._mset_by_stem)
        ]
        skel = record.skeleton.strip()
        skel_path = (
            resolve_skeleton_by_name(self.vfs, skel, self._costume_skel_map, self._skel_by_stem) if skel else None
        )
        return parts, skel, skel_path

    def resolve_objlib_tree(
        self,
        uid: int,
        *,
        skip_collision: bool = True,
        max_depth: int = DEFAULT_MAX_TREE_DEPTH,
        max_instances: int = DEFAULT_MAX_TREE_INSTANCES,
        stats: Optional[ObjlibTreeStats] = None,
    ) -> Optional[ObjlibInstanceNode]:
        """Expand an Objlib GroupDef into a transformed, material-swapped instance tree.

        ``max_depth`` and ``max_instances`` bound the expansion; ``0`` (or less) means no
        limit. Pass an ``ObjlibTreeStats`` as ``stats`` to learn whether, and how much,
        the tree was truncated.
        """
        self.ensure_loaded()
        groups = self._objlib_groups
        if stats is None:
            stats = ObjlibTreeStats()
        stats.max_depth = max(0, max_depth)
        stats.max_instances = max(0, max_instances)
        depth_cap = max_depth if max_depth > 0 else None
        inst_cap = max_instances if max_instances > 0 else None
        visiting: set[int] = set()
        count_meshes = mesh_counter(groups, skip_collision)

        def _build(ref: ObjlibChildRef, above: _Inherited, path: str, depth: int) -> Optional[ObjlibInstanceNode]:
            gd = groups.get(ref.child_uid)
            if gd is None:
                return None
            if gd.uid in visiting:
                stats.cycles_skipped += 1
                return None
            if depth_cap is not None and depth > depth_cap:
                stats.skipped_by_depth_limit += 1
                return None
            if inst_cap is not None and stats.instances >= inst_cap:
                stats.skipped_by_instance_limit += count_meshes(gd.uid)
                return None
            stats.deepest_level = max(stats.deepest_level, depth)

            own = above.under(gd)
            draws = _draws_model(gd, skip_collision)
            if draws:
                stats.instances += 1

            shown = list(enumerate(_shown_children(gd, skip_collision)))
            if gd.random_select:
                # The game picks an alternative at random; here the same place always gets the same one.
                shown = [ic for ic in shown if count_meshes(ic[1].child_uid) > 0]
                if shown:
                    shown = [shown[zlib.crc32(path.encode("utf-8", "replace")) % len(shown)]]
            visiting.add(gd.uid)
            nodes = [
                node
                for i, ch in shown
                if (node := _build(ch, own, f"{path}/{i}:{ch.child_uid}", depth + 1)) is not None
            ]
            visiting.remove(gd.uid)
            if not draws and not nodes:
                return None
            return ObjlibInstanceNode(
                name=ref.name or gd.name,
                uid=gd.uid,
                pos=ref.pos,
                rot_pyr=ref.rot_pyr,
                scale=ref.scale,
                mset_path=gd.mset_path if draws else "",
                model_name=gd.model_name if draws else "",
                material_swaps=own.material_swaps,
                children=nodes,
                anim=gd.anim,
                model_scale=gd.model_scale,
                texture_swaps=own.texture_swaps,
                material_values=own.material_values,
                tint=own.tint(),
            )

        root_gd = groups.get(uid)
        if root_gd is None or (skip_collision and is_collision_or_helper_name(root_gd.name)):
            return None
        root = ObjlibChildRef(uid, root_gd.name, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
        return _build(root, _Inherited(), str(uid), 0)

    def resolve_animated_prop_parts(self, entry: PropEntry) -> Tuple[List[PropPartSpec], Optional[str]]:
        self.ensure_loaded()
        if entry.source == "dyncostume":
            raw_name = entry.prop_id.split(":", 1)[-1].lower()
            hit = self._dyncostume_parts.get(raw_name)
            if hit is None:
                return [], None
            _skel_name, parts = hit
            skin = self._skin_color_of(raw_name)
            return [replace(p, skin_color=skin, as_costume=False) for p in parts], entry.skel_path or None
        if entry.source == "costume_prop":
            raw_name = entry.prop_id.split(":", 1)[-1]
            parts, _cskel, skel_path = self._costume_prop_parts(raw_name)
            return parts, skel_path
        return [], None

    def search_props(
        self,
        query: str = "",
        *,
        category: str = "ALL",
        only_animated: bool = False,
        limit: int = 0,
    ) -> List[PropEntry]:
        """Search props. ``category`` "PREFABS" lists the Prefabs browser (``PropEntry.is_prefab``);
        "ALL" lists every entry outside category PREFABS (single animated objects are in both). ``only_animated`` means skeletal (.Atrk) animations for props,
        and looping animated parts for prefabs. ``limit`` 0 = no limit."""
        self.ensure_loaded()
        q = query.strip().lower()
        cat = category.strip().upper()
        out: List[PropEntry] = []
        for entry in self.props:
            if cat == "PREFABS":
                if not entry.is_prefab:
                    continue
                if only_animated and entry.animated_parts <= 0:
                    continue
            else:
                if entry.is_prefab and entry.category == "PREFABS":
                    continue
                if cat and cat != "ALL" and entry.category != cat:
                    continue
                if only_animated and entry.anim_count <= 0:
                    continue
            if q:
                hay = f"{entry.display_name} {entry.prop_id} {entry.scope} {entry.category}".lower()
                if q not in hay:
                    continue
            out.append(entry)
            if limit > 0 and len(out) >= limit:
                break
        return out

    def get_prop(self, prop_id: str) -> Optional[PropEntry]:
        self.ensure_loaded()
        return self._by_id.get(prop_id.strip().lower())
