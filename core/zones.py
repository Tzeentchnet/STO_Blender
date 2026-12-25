"""STO map / zone reader: binned world cells (``bin/geobin/maps/**/<zone>.zone/``) -> placed models.

A binned zone directory holds:

* ``world_cells_shared.info``  - ``WorldStreamingPooledInfo``: the zone's string table plus a
  bit-packed ``WorldStreamingPackedInfo`` (shared bounds, drawable lists, model/material draws).
* ``world_cells.info``         - ``WorldStreamingInfo``: layer names/bounds, cell size, bin CRCs.
* ``world_<layer>_entries.hogg`` - nested archive per layer; ``d<cell>`` blobs are
  ``WorldCellClientDataParsed`` (model, light, FX, sound, volume, ... entries) and ``w<cell>`` blobs
  are ``WorldCellWeldedDataParsed`` (far-LOD welded copies of the same models; not needed for import).

See ``docs/formats/zones.md``.
"""

from __future__ import annotations

import math
import re
import struct
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .cryptic_struct import (
    StructDecodeError,
    read_binary_file_struct,
    unpack_bitpacked_struct,
)
from .hogg import HoggArchive, StoVfs
from .modelheaders import StoModelHeaders
from .world_anim import AnimLoop
from .world_schema import WORLD_SCHEMA

# What reading a damaged cell or layer archive raises: the rest of the map is still imported
_DAMAGED = (StructDecodeError, ValueError, IndexError, zlib.error, struct.error)

ZONE_ROOT = "bin/geobin/maps/"
SHARED_INFO = "world_cells_shared.info"
CELLS_INFO = "world_cells.info"

# A layer archive with no cells is a bare 94-byte hogg; the smallest one holding a cell is ~1 KB.
EMPTY_LAYER_MAX_BYTES = 256
# Layers generated at bin time by Genesis (interiors, solar systems, shoebox rooms, points of
# interest). In zones built this way the "default" layer is empty and these hold the playable map.
_GENESIS_LAYER_RE = re.compile(r"^(genesis|autogen|shoeboxr_|poir_)")

# SerializablePackedStructStream.method
PSS_METHOD_BITPACK, PSS_METHOD_ZIP, PSS_METHOD_LARGE_STRINGTABLE = 0, 1, 2
_PSS_HEADER_BITS = {PSS_METHOD_BITPACK: 24, PSS_METHOD_ZIP: 24, PSS_METHOD_LARGE_STRINGTABLE: 28}

Mat3x4 = Tuple[Tuple[float, float, float, float], Tuple[float, float, float, float], Tuple[float, float, float, float]]


@dataclass(slots=True)
class ZoneEntry:
    """One binned zone found in the VFS."""

    path: str  # e.g. "bin/geobin/maps/planets/kfr_sol_esd_ground_02/kfr_sol_esd_ground_02.zone"
    name: str  # zone stem, e.g. "kfr_sol_esd_ground_02"
    category: str  # first folder below maps/, e.g. "planets", "space", "missions"
    layers: List[str]  # layer names from world_<layer>_entries.hogg
    entries_size: int  # total bytes of the layer entry archives (rough size indicator)
    layer_sizes: Dict[str, int] = field(default_factory=dict)  # layer -> entry archive bytes

    @property
    def display_name(self) -> str:
        return f"{self.name} [{self.category}]"

    def layer_has_cells(self, layer: str) -> bool:
        size = self.layer_sizes.get(layer)
        return size is None or size > EMPTY_LAYER_MAX_BYTES

    @property
    def main_layers(self) -> List[str]:
        """The layers that make up the zone's main map.

        Normally just ``default``. In about a third of zones ``default`` is empty: Genesis-built
        maps keep their content in generated layers (``genesisinterior_1``, ``autogensolarsystem``,
        ``shoeboxr_N``, ``poir_N``), and hand-built multi-region maps split it into named layers
        (decks, bridges, mission stages). Then the generated layers are used, or failing that every
        non-empty layer except cutscene ones.
        """
        if "default" in self.layers and self.layer_has_cells("default"):
            return ["default"]
        full = [s for s in self.layers if self.layer_has_cells(s)]
        genesis = [s for s in full if _GENESIS_LAYER_RE.match(s.lower())]
        if genesis:
            return genesis
        return [s for s in full if "cutscene" not in s.lower()] or full or self.layers[:1]


@dataclass(slots=True)
class ZonePlacement:
    """One placed model in a zone, in Cryptic world space (Y-up, feet)."""

    model_name: str  # as referenced by the zone (Modelheaders name)
    mset_path: str  # resolved .mset archive path ("" if unresolved)
    model_exact: str  # exact model name inside the .mset
    matrix: Mat3x4  # row-major [R*S | t]
    layer: str
    cell: str
    kind: str = "model"  # "model", "instance" (model_instance_entries), "spline"
    lod_index: int = 0
    # Per-subobject material list as drawn in the zone: [(subobject_idx, [material, ...]), ...]
    subobject_materials: List[Tuple[int, List[str]]] = field(default_factory=list)
    # {subobject_idx: the textures its first material is drawn with}, only where the map lists them
    # because they were swapped (see MaterialGraph.shader_textures for the order)
    subobject_textures: Dict[int, Tuple[str, ...]] = field(default_factory=dict)
    tint: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    flags: Dict[str, int] = field(default_factory=dict)
    parent_uid: int = 0  # uid of the owning interactable (doors, consoles, ...), 0 if none
    animation_id: int = 0  # ZoneAnimation.id that moves this model, 0 if static


@dataclass(slots=True)
class ZoneLight:
    layer: str
    matrix: Mat3x4
    light_type: int
    diffuse_hsv: Tuple[float, float, float]
    inner_radius: float
    outer_radius: float
    inner_cone_angle: float
    outer_cone_angle: float
    intensity: float
    cast_shadows: bool
    parent_uid: int = 0
    animation_id: int = 0


@dataclass(slots=True)
class ZoneVolumeElement:
    """One shape of a volume, in its own Cryptic frame (Y-up, feet)."""

    shape: int  # VOLUME_BOX (local_min/local_max) or VOLUME_SPHERE (radius)
    matrix: Mat3x4  # element frame [R | pos]
    local_min: Tuple[float, float, float]
    local_max: Tuple[float, float, float]
    radius: float
    face_bits: int = 0


@dataclass(slots=True)
class ZoneVolume:
    """A ``WorldVolumeEntryClientParsed``: typed box/sphere volumes (water, sky fade, playable area, ...)."""

    layer: str
    cell: str
    types: List[str]  # volume type tags, e.g. ["FX", "Water"]
    elements: List[ZoneVolumeElement]
    properties: Dict[str, Any]  # present GroupVolumePropertiesClient sub-structs (WaterVolume, SkyVolume, ...)
    indoor: bool = False
    occluder: bool = False
    water_condition: str = ""
    parent_uid: int = 0

    @property
    def category(self) -> str:
        return volume_category(self.types)


@dataclass(slots=True)
class ZoneInteractable:
    """A ``WorldInteractionEntryClientParsed``: a clickable / door / console node that owns child entries."""

    layer: str
    cell: str
    uid: int
    parent_uid: int  # owning interactable for nested nodes, 0 if top-level
    child_index: int  # interaction_child_idx (-1 if not a child option)
    matrix: Mat3x4
    model_name: str  # model named by the shared bounds ("" for pure nodes)
    interaction_class: Optional[int]  # raw InteractionClass bits (None: no base properties)
    display_name_msg: str = ""
    override_fx: str = ""
    additional_fx: str = ""
    interact_dist: int = 0
    target_dist: int = 0
    flags: Dict[str, int] = field(default_factory=dict)


@dataclass(slots=True)
class ZoneEmitter:
    """A placed FX (``WorldFXEntryParsed``) or sound (``WorldSoundEntryParsed``) emitter."""

    kind: str  # "fx" or "sound"
    layer: str
    cell: str
    name: str  # FX name or sound event name ("" if not set)
    matrix: Mat3x4
    parent_uid: int = 0
    props: Dict[str, Any] = field(default_factory=dict)
    animation_id: int = 0


@dataclass(slots=True)
class ZoneAnimation:
    """A ``WorldAnimationEntryParsed``: a looping motion that models, lights and FX link to by
    ``animation_entry_id``. ``matrix`` is the pivot frame the motion happens in; it matches the
    frame of the animated group (e.g. a ring of the Tzenkethi accelerator)."""

    layer: str
    id: int
    parent_id: int  # parent_animation_entry_id: the animation this one rides on, 0 if none
    matrix: Mat3x4
    anim: AnimLoop
    parent_uid: int = 0  # owning interactable


@dataclass(slots=True)
class StoZone:
    entry: ZoneEntry
    strings: List[str]
    placements: List[ZonePlacement]
    lights: List[ZoneLight]
    stats: Dict[str, int]
    warnings: List[str]
    layer_names: List[str] = field(default_factory=list)
    volumes: List[ZoneVolume] = field(default_factory=list)
    interactables: List[ZoneInteractable] = field(default_factory=list)
    fx: List[ZoneEmitter] = field(default_factory=list)
    sounds: List[ZoneEmitter] = field(default_factory=list)
    animations: List[ZoneAnimation] = field(default_factory=list)


# WorldVolumeElement.volume_shape
VOLUME_BOX, VOLUME_SPHERE = 0, 1

# Volume type tags (lower case) that matter for gameplay rather than rendering
GAMEPLAY_VOLUME_TYPES = frozenset({"playable", "duelenable", "dueldisable", "beacon", "beaconizerrules"})
# Engine-internal volumes (visibility, audio, terrain, generator) that are usually only clutter
TECHNICAL_VOLUME_TYPES = frozenset({"occluder", "ignoresound", "terrainfilter", "debrisfieldexclusion", "genesisnode"})
# When a volume carries several tags, the first one found in this order names it
_VOLUME_TYPE_PRIORITY = (
    "playable", "duelenable", "dueldisable", "beacon", "beaconizerrules",
    "water", "skyfade", "fx", "ignoresound", "occluder", "debrisfieldexclusion", "terrainfilter", "genesisnode",
)


def volume_category(types: Sequence[str]) -> str:
    """Primary type of a volume's tag list (e.g. ``["FX", "Water"]`` -> ``"Water"``); ``"Untyped"`` if none."""
    tags = [t for t in types if t]
    by_lower = {t.lower(): t for t in tags}
    for key in _VOLUME_TYPE_PRIORITY:
        if key in by_lower:
            return by_lower[key]
    return tags[0] if tags else "Untyped"


def int_list(v: Any) -> List[int]:
    """INT EARRAYs come back from the binary reader as raw little-endian bytes; decode them."""
    if isinstance(v, (bytes, bytearray, memoryview)):
        b = bytes(v)
        return list(struct.unpack(f"<{len(b) // 4}i", b[: len(b) // 4 * 4]))
    return [int(x or 0) for x in (v or [])]


def plain_value(v: Any) -> Any:
    """Decoded struct values -> plain JSON-friendly data (raw int arrays become lists)."""
    if isinstance(v, (bytes, bytearray, memoryview)):
        return int_list(v)
    if isinstance(v, dict):
        return {k: plain_value(x) for k, x in v.items() if x is not None}
    if isinstance(v, (list, tuple)):
        return [plain_value(x) for x in v]
    return v


def pyr_to_mat3(pyr: Sequence[float]) -> List[List[float]]:
    """Cryptic ``(pitch, yaw, roll)`` radians -> 3x3 rotation ``R_y(yaw) @ R_x(pitch) @ R_z(roll)``."""
    p, y, r = (float(pyr[0]), float(pyr[1]), float(pyr[2]))
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    cr, sr = math.cos(r), math.sin(r)
    # ry @ rx
    a = [[cy, sy * sp, sy * cp], [0.0, cp, -sp], [-sy, cy * sp, cy * cp]]
    rz = [[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]]
    return [[sum(a[i][k] * rz[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def trs_to_mat3x4(pos: Sequence[float], pyr: Sequence[float], scale: Sequence[float] = (1.0, 1.0, 1.0)) -> Mat3x4:
    r = pyr_to_mat3(pyr)
    s = [float(scale[i]) if abs(float(scale[i])) > 1e-9 else 1.0 for i in range(3)]
    return tuple(  # type: ignore[return-value]
        (r[i][0] * s[0], r[i][1] * s[1], r[i][2] * s[2], float(pos[i])) for i in range(3)
    )


def parse_pooled_info(blob: bytes) -> Tuple[List[str], Dict[str, Any]]:
    """Decode ``world_cells_shared.info`` into ``(string_table, WorldStreamingPackedInfo dict)``."""
    pooled = read_binary_file_struct(WORLD_SCHEMA, "WorldStreamingPooledInfo", blob)
    strings = list((pooled.get("strings") or {}).get("strings") or [])
    pss = pooled.get("packed_data_serialize")
    if not pss:
        return strings, {}
    block = pss.get("binary_block") or {}
    data = block.get("Ints") or b""
    if block.get("SizeBeforeZipping"):
        data = zlib.decompress(data)
    method = int(pss.get("method") or 0)
    flags = int(pss.get("flags") or 0)
    global_strings = list(pss.get("globalStringTable") or []) or strings
    packed = unpack_bitpacked_struct(
        WORLD_SCHEMA,
        "WorldStreamingPackedInfo",
        data,
        header_bits=_PSS_HEADER_BITS.get(method, 24),
        has_crc=bool(flags & 1),
        string_table=global_strings,
    )
    return strings, packed


def _get(seq: Optional[Sequence[Any]], idx: Any) -> Any:
    if seq is None or not isinstance(idx, int) or idx < 0 or idx >= len(seq):
        return None
    return seq[idx]


class StoZoneCatalog:
    """Lists binned zones in the VFS and decodes them into model placements."""

    def __init__(self, vfs: StoVfs, model_headers: StoModelHeaders) -> None:
        self.vfs = vfs
        self.model_headers = model_headers
        self.zones: List[ZoneEntry] = []
        self._by_path: Dict[str, ZoneEntry] = {}
        self._loaded = False

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        found: Dict[str, Dict[str, Any]] = {}
        for norm, (_arc, entry) in self.vfs.files.items():
            if not norm.startswith(ZONE_ROOT):
                continue
            zdir, _, fname = norm.rpartition("/")
            if not zdir.endswith(".zone"):
                continue
            info = found.setdefault(zdir, {"layers": [], "sizes": {}, "size": 0, "shared": False, "orig": entry.path})
            if fname == SHARED_INFO:
                info["shared"] = True
                info["orig"] = entry.path
            elif fname.startswith("world_") and fname.endswith("_entries.hogg"):
                layer = fname[len("world_") : -len("_entries.hogg")]
                size = int(entry.unpacked_size or entry.size)
                info["layers"].append(layer)
                info["sizes"][layer] = size
                info["size"] += size

        zones: List[ZoneEntry] = []
        for zdir, info in found.items():
            if not info["shared"] or not info["layers"]:
                continue
            orig_dir = info["orig"].replace("\\", "/").rsplit("/", 1)[0]
            stem = orig_dir.rsplit("/", 1)[-1]
            stem = stem[: -len(".zone")] if stem.lower().endswith(".zone") else stem
            rel = zdir[len(ZONE_ROOT) :]
            category = rel.split("/", 1)[0] if "/" in rel else ""
            layers = sorted(info["layers"], key=lambda s: (s != "default", s))
            zones.append(ZoneEntry(orig_dir, stem, category, layers, int(info["size"]), info["sizes"]))
        zones.sort(key=lambda z: (z.category.lower(), z.name.lower()))
        self.zones = zones
        self._by_path = {z.path.lower(): z for z in zones}

    def search_zones(self, query: str = "", category: str = "ALL", limit: int = 500) -> List[ZoneEntry]:
        self.ensure_loaded()
        q = query.strip().lower()
        cat = category.strip().lower()
        out: List[ZoneEntry] = []
        for z in self.zones:
            if cat and cat != "all" and z.category.lower() != cat:
                continue
            if q and q not in z.path.lower():
                continue
            out.append(z)
            if limit > 0 and len(out) >= limit:
                break
        return out

    def categories(self) -> List[str]:
        self.ensure_loaded()
        return sorted({z.category for z in self.zones if z.category})

    def get_zone(self, path: str) -> Optional[ZoneEntry]:
        self.ensure_loaded()
        return self._by_path.get(path.replace("\\", "/").strip().lower().rstrip("/"))

    # -----------------------------------------------------------------------------------------

    def load_zone(
        self,
        zone: ZoneEntry,
        *,
        layers: Optional[Iterable[str]] = None,
        include_lights: bool = True,
        include_volumes: bool = True,
        include_interactables: bool = True,
        include_fx: bool = True,
        include_sounds: bool = True,
    ) -> StoZone:
        """Decode a zone's layers into model placements, lights, volumes, interactables and FX /
        sound emitters (welded far-LOD bins are skipped)."""
        vfs = self.vfs
        mh = self.model_headers
        mh.ensure_loaded()
        base = zone.path.rstrip("/") + "/"
        warnings: List[str] = []
        stats: Dict[str, int] = {}

        strings, packed = parse_pooled_info(vfs.read_bytes(base + SHARED_INFO))
        layer_names: List[str] = []
        try:
            info = read_binary_file_struct(WORLD_SCHEMA, "WorldStreamingInfo", vfs.read_bytes(base + CELLS_INFO))
            layer_names = [s for s in (info.get("layer_names") or []) if s]
        except (FileNotFoundError, StructDecodeError) as exc:
            warnings.append(f"world_cells.info: {exc}")

        shared_bounds = packed.get("shared_bounds") or []
        draw_lists = packed.get("drawable_lists_parsed") or []
        subobjects = packed.get("subobjects_parsed") or []
        model_draws = packed.get("model_draws_parsed") or []
        material_draws = packed.get("material_draws_parsed") or []

        def string_at(idx: Any) -> str:
            s = _get(strings, idx)
            return s if isinstance(s, str) else ""

        def entry_matrix(base_data: Dict[str, Any], scale=None) -> Mat3x4:
            eb = base_data.get("entry_bounds") or {}
            return trs_to_mat3x4(
                eb.get("pos_world_matrix") or (0, 0, 0), eb.get("rot_world_matrix") or (0, 0, 0), scale or (1, 1, 1)
            )

        resolve_cache: Dict[str, Tuple[str, str]] = {}

        def resolve_model(name: str) -> Tuple[str, str]:
            key = name.lower()
            hit = resolve_cache.get(key)
            if hit is None:
                r = mh.resolve_model_mset(name) or mh.resolve_model_mset(name.lstrip("_"))
                hit = (r[0], r[1]) if r else ("", "")
                resolve_cache[key] = hit
            return hit

        def drawable_info(
            bd: Dict[str, Any],
        ) -> Tuple[str, List[Tuple[int, List[str]]], Dict[int, Tuple[str, ...]]]:
            base_data = bd.get("base_data") or {}
            sb = _get(shared_bounds, base_data.get("shared_bounds_idx", 0)) or {}
            name = string_at(sb.get("model_idx", -1))
            sub_mats: List[Tuple[int, List[str]]] = []
            sub_textures: Dict[int, Tuple[str, ...]] = {}
            dl = _get(draw_lists, bd.get("draw_list_idx", 0)) or {}
            lods = dl.get("drawable_lods") or []
            lod0 = lods[0] if lods else None
            for so_idx in (lod0 or {}).get("subobject_idxs") or []:
                so = _get(subobjects, so_idx or 0) or {}
                md = _get(model_draws, so.get("modeldraw_idx", 0)) or {}
                if not name:
                    name = string_at(md.get("model_idx", 0))
                mats: List[str] = []
                sub_idx = int(so.get("subobject_idx", 0) or 0)
                for m in so.get("materialdraw_idxs") or []:
                    mdraw = _get(material_draws, m or 0) or {}
                    mat = string_at(mdraw.get("material_name_idx", 0))
                    if not mat:
                        continue
                    if not mats and mdraw.get("has_swaps") and not mdraw.get("fallback_idx"):
                        textures = tuple(string_at(t or 0) for t in mdraw.get("texture_idxs") or [])
                        if textures:
                            sub_textures[sub_idx] = textures
                    mats.append(mat)
                sub_mats.append((sub_idx, mats))
            return name, sub_mats, sub_textures

        placements: List[ZonePlacement] = []
        lights: List[ZoneLight] = []
        volumes: List[ZoneVolume] = []
        interactables: List[ZoneInteractable] = []
        fx: List[ZoneEmitter] = []
        sounds: List[ZoneEmitter] = []
        animations: List[ZoneAnimation] = []
        unresolved: Dict[str, int] = {}
        wanted = {s.lower() for s in layers} if layers is not None else None

        def add_placement(bd: Dict[str, Any], matrix: Mat3x4, layer: str, cell: str, kind: str, lod: int, tint) -> None:
            name, sub_mats, sub_textures = drawable_info(bd)
            if not name:
                stats["no_model"] = stats.get("no_model", 0) + 1
                return
            mset_path, exact = resolve_model(name)
            if not mset_path:
                unresolved[name] = unresolved.get(name, 0) + 1
            flags = {
                k: int(bd.get(k) or 0)
                for k in ("map_snap_hidden", "low_detail", "high_detail", "occluder", "camera_facing", "unlit")
                if bd.get(k)
            }
            col = tint or bd.get("color") or (1.0, 1.0, 1.0, 1.0)
            placements.append(
                ZonePlacement(
                    model_name=name,
                    mset_path=mset_path,
                    model_exact=exact or name,
                    matrix=matrix,
                    layer=layer,
                    cell=cell,
                    kind=kind,
                    lod_index=lod,
                    subobject_materials=sub_mats,
                    subobject_textures=sub_textures,
                    tint=tuple(float(c if c is not None else 1.0) for c in col),  # type: ignore[arg-type]
                    flags=flags,
                    parent_uid=int((bd.get("base_data") or {}).get("parent_entry_uid") or 0),
                    animation_id=int(bd.get("animation_entry_id") or 0),
                )
            )

        for layer in zone.layers:
            if wanted is not None and layer.lower() not in wanted:
                continue
            try:
                blob = vfs.read_bytes(f"{base}world_{layer}_entries.hogg")
            except FileNotFoundError:
                warnings.append(f"missing layer archive for {layer!r}")
                continue
            try:
                arc = HoggArchive.from_bytes(blob, f"world_{layer}_entries.hogg")
            except _DAMAGED as exc:
                warnings.append(f"layer {layer!r} is damaged and was left out: {exc!r}")
                continue
            try:
                for key, hentry in arc.entries.items():
                    if not key.startswith("d"):
                        continue  # "w" = welded far-LOD copies, "?datalist" = archive metadata
                    try:
                        cell = read_binary_file_struct(WORLD_SCHEMA, "WorldCellClientDataParsed", arc.read_entry(hentry))
                    except _DAMAGED as exc:
                        warnings.append(f"{layer}/{key}: {exc!r}")
                        continue
                    stats["cells"] = stats.get("cells", 0) + 1
                    for k in (
                        "collision_entries", "sound_entries", "fx_entries", "volume_entries", "interaction_entries",
                        "animation_entries",
                    ):
                        n = len(cell.get(k) or [])
                        if n:
                            stats[k] = stats.get(k, 0) + n
                    dd = cell.get("drawables") or {}
                    for me in dd.get("model_entries") or []:
                        bd = me.get("base_drawable") or {}
                        eb = (bd.get("base_data") or {}).get("entry_bounds") or {}
                        m = trs_to_mat3x4(
                            eb.get("pos_world_matrix") or (0, 0, 0),
                            eb.get("rot_world_matrix") or (0, 0, 0),
                            me.get("model_scale") or (1, 1, 1),
                        )
                        add_placement(bd, m, layer, key, "model", 0, None)
                    for se in dd.get("spline_entries") or []:
                        bd = se.get("base_drawable") or {}
                        eb = (bd.get("base_data") or {}).get("entry_bounds") or {}
                        m = trs_to_mat3x4(eb.get("pos_world_matrix") or (0, 0, 0), eb.get("rot_world_matrix") or (0, 0, 0))
                        add_placement(bd, m, layer, key, "spline", 0, None)
                    for mi in dd.get("model_instance_entries") or []:
                        bd = mi.get("base_drawable") or {}
                        for inst in mi.get("instances") or []:
                            if not inst:
                                continue
                            rows = [inst.get(k) or [0.0, 0.0, 0.0, 0.0] for k in ("world_matrix_x", "world_matrix_y", "world_matrix_z")]
                            m = tuple(tuple(float(v or 0.0) for v in r) for r in rows)  # type: ignore[assignment]
                            add_placement(bd, m, layer, key, "instance", int(mi.get("lod_idx") or 0), inst.get("tint_color"))
                    if include_lights:
                        for le in cell.get("light2_entries") or []:
                            ld = ((le.get("base_light_data") or {}).get("light_data")) or {}
                            l2 = le.get("light2_data") or {}
                            if not ld:
                                continue
                            m = trs_to_mat3x4(ld.get("pos_world_mat") or (0, 0, 0), ld.get("rot_world_mat") or (0, 0, 0))
                            lb = (le.get("base_light_data") or {}).get("base_data") or {}
                            lights.append(
                                ZoneLight(
                                    layer=layer,
                                    matrix=m,
                                    light_type=int(ld.get("light_type") or 0),
                                    diffuse_hsv=tuple(ld.get("diffuse_hsv") or (0.0, 0.0, 1.0)),  # type: ignore[arg-type]
                                    inner_radius=float(ld.get("inner_radius") or 0.0),
                                    outer_radius=float(ld.get("outer_radius") or 0.0),
                                    inner_cone_angle=float(ld.get("inner_cone_angle") or 0.0),
                                    outer_cone_angle=float(ld.get("outer_cone_angle") or 0.0),
                                    intensity=float(l2.get("intensity") or 0.0) if l2 else 1.0,
                                    cast_shadows=bool(ld.get("cast_shadows")),
                                    parent_uid=int(lb.get("parent_entry_uid") or 0),
                                    animation_id=int((le.get("base_light_data") or {}).get("animation_entry_id") or 0),
                                )
                            )
                    if include_volumes:
                        for ve in cell.get("volume_entries") or []:
                            vol = _decode_volume(ve, string_at, layer, key)
                            if vol is not None:
                                volumes.append(vol)
                    if include_interactables:
                        for ie in cell.get("interaction_entries") or []:
                            interactables.append(_decode_interactable(ie, string_at, shared_bounds, entry_matrix, layer, key))
                    if include_fx:
                        for fe in cell.get("fx_entries") or []:
                            fx.append(_decode_fx(fe, string_at, entry_matrix, layer, key))
                    for ae in cell.get("animation_entries") or []:
                        anim = AnimLoop.from_dict(ae.get("animation_properties"))
                        if anim is None or not anim.is_animated or not ae.get("id"):
                            continue
                        ab = ae.get("base_data") or {}
                        animations.append(
                            ZoneAnimation(
                                layer=layer,
                                id=int(ae["id"]),
                                parent_id=int(ae.get("parent_animation_entry_id") or 0),
                                matrix=entry_matrix(ab),
                                anim=anim,
                                parent_uid=int(ab.get("parent_entry_uid") or 0),
                            )
                        )
                    if include_sounds:
                        for se in cell.get("sound_entries") or []:
                            sounds.append(_decode_sound(se, string_at, entry_matrix, layer, key))
            finally:
                arc.close()

        stats["placements"] = len(placements)
        stats["lights"] = len(lights)
        stats["unresolved_models"] = len(unresolved)
        stats["volumes"] = len(volumes)
        stats["interactables"] = len(interactables)
        stats["fx"] = len(fx)
        stats["sounds"] = len(sounds)
        stats["animations"] = len(animations)
        if unresolved:
            top = sorted(unresolved.items(), key=lambda kv: -kv[1])[:10]
            warnings.append("unresolved models: " + ", ".join(f"{n} x{c}" for n, c in top))
        return StoZone(
            zone, strings, placements, lights, stats, warnings, layer_names,
            volumes=volumes, interactables=interactables, fx=fx, sounds=sounds, animations=animations,
        )


# ---------------------------------------------------------------------------------------------
# Non-mesh cell entries


def _vec3(v: Any, default: float = 0.0) -> Tuple[float, float, float]:
    v = list(v or [])
    return tuple(float(v[i] if i < len(v) and v[i] is not None else default) for i in range(3))  # type: ignore[return-value]


def _decode_volume(ve: Dict[str, Any], string_at, layer: str, cell: str) -> Optional[ZoneVolume]:
    elements: List[ZoneVolumeElement] = []
    for el in ve.get("elements") or []:
        if not el:
            continue
        elements.append(
            ZoneVolumeElement(
                shape=int(el.get("volume_shape") or 0),
                matrix=trs_to_mat3x4(el.get("pos_world_mat") or (0, 0, 0), el.get("rot_world_mat") or (0, 0, 0)),
                local_min=_vec3(el.get("local_min")),
                local_max=_vec3(el.get("local_max")),
                radius=float(el.get("radius") or 0.0),
                face_bits=int(el.get("face_bits") or 0),
            )
        )
    if not elements:
        return None
    props = {k: plain_value(v) for k, v in (ve.get("properties") or {}).items() if v}
    base = ve.get("base_data") or {}
    return ZoneVolume(
        layer=layer,
        cell=cell,
        types=[t for t in (string_at(i) for i in int_list(ve.get("volume_type_string_idxs"))) if t],
        elements=elements,
        properties=props,
        indoor=bool(ve.get("indoor")),
        occluder=bool(ve.get("occluder")),
        water_condition=string_at(ve.get("water_condition_idx", -1)),
        parent_uid=int(base.get("parent_entry_uid") or 0),
    )


def _decode_interactable(ie: Dict[str, Any], string_at, shared_bounds, entry_matrix, layer: str, cell: str) -> ZoneInteractable:
    base = ie.get("base_data") or {}
    sb = _get(shared_bounds, base.get("shared_bounds_idx", -1)) or {}
    bip = ie.get("base_interaction_properties")
    props = bip or {}
    flags: Dict[str, int] = {}
    for k in ("NeedsCostume", "StartsHidden", "VisiblePerEnt", "TabSelect", "OnlyOverrideFXWhenUseable", "AlwaysHasLos"):
        if props.get(k):
            flags[k] = int(props[k])
    child_idx = base.get("interaction_child_idx")
    return ZoneInteractable(
        layer=layer,
        cell=cell,
        uid=int(ie.get("uid") or 0),
        parent_uid=int(base.get("parent_entry_uid") or 0),
        child_index=-1 if child_idx is None else int(child_idx),
        matrix=entry_matrix(base, ie.get("scale")),
        model_name=string_at(sb.get("model_idx", -1)),
        interaction_class=None if bip is None else int(props.get("InteractionClass") or 0),
        display_name_msg=props.get("DisplayNameMsg") or "",
        override_fx=props.get("OverrideFX") or "",
        additional_fx=props.get("AdditionalUniqueFX") or "",
        interact_dist=int(props.get("uInteractDist") or 0),
        target_dist=int(props.get("uTargetDist") or 0),
        flags=flags,
    )


def _decode_fx(fe: Dict[str, Any], string_at, entry_matrix, layer: str, cell: str) -> ZoneEmitter:
    base = fe.get("base_data") or {}
    props: Dict[str, Any] = {}
    for k, src in (("condition", "fx_condition_idx"), ("params", "fx_params_idx"), ("faction", "fx_faction_idx")):
        v = string_at(fe.get(src, -1))
        if v:
            props[k] = v
    if fe.get("fx_hue"):
        props["hue"] = float(fe["fx_hue"])
    for k in ("low_detail", "high_detail", "high_fill_detail", "interaction_node_owned"):
        if fe.get(k):
            props[k] = int(fe[k])
    return ZoneEmitter(
        kind="fx",
        layer=layer,
        cell=cell,
        name=string_at(fe.get("fx_name_idx", -1)),
        matrix=entry_matrix(base, fe.get("fx_scale")),
        parent_uid=int(base.get("parent_entry_uid") or 0),
        props=props,
        animation_id=int(fe.get("animation_entry_id") or 0),
    )


def _decode_sound(se: Dict[str, Any], string_at, entry_matrix, layer: str, cell: str) -> ZoneEmitter:
    base = se.get("base_data") or {}
    props: Dict[str, Any] = {}
    for k, src in (
        ("editor_group", "editor_group_str_idx"),
        ("sound_group", "sound_group_str_idx"),
        ("dsp", "dsp_str_idx"),
        ("excluder", "excluder_str_idx"),
    ):
        v = string_at(se.get(src, -1))
        if v:
            props[k] = v
    ord_idx = se.get("sound_group_ord_idx")
    if ord_idx is not None and ord_idx >= 0:
        props["sound_group_ord"] = int(ord_idx)
    return ZoneEmitter(
        kind="sound",
        layer=layer,
        cell=cell,
        name=string_at(se.get("event_name_idx", -1)),
        matrix=entry_matrix(base),
        parent_uid=int(base.get("parent_entry_uid") or 0),
        props=props,
    )
