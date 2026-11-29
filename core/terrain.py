"""STO binned terrain reader: ``terrain_<block>_*`` archives in a zone folder -> heightfield tiles.

A zone with terrain holds, per terrain *block* (``default`` for the main layer; some zones add
blocks such as ``mycelium`` or ``academy``):

* ``terrain_<block>_models_<lod>.hogg``   - one ``X<i>_Z<j>.Mset`` per tile. LOD 0 tiles hold a
  "Terrain Tile" model (plus a coarse "Terrain Tile Occlusion" hull); LOD 1-3 tiles hold a
  "Terrain Atlas" model. Tile indices are in LOD-0 units of 256 ft, so a LOD *L* tile steps by
  ``2**L`` and covers ``256 * 2**L`` ft.
* ``terrain_<block>_atlases_<lod>.hogg``  - per tile, ``X<i>_Z<j>.Atl`` (material names and the
  per-subobject material sets) and ``X<i>_Z<j>.Color`` (a baked DXT1 colour map of the tile).
* ``terrain_<block>_collision.hogg``     - PhysX-cooked (``NXS\\x01MESH``) copies of the LOD 0 tiles.

The terrain ``.mset`` models use the ordinary ModelData layout, but the streams mean different
things than in a normal model:

* ``BLK_VERTS`` x is the **height** (y, in feet). Its y component is the LOD morph height (the
  game's ``terrain_inc.hlsl`` lerps x -> y as the tile fades to the next LOD) and z is always 0.
* ``BLK_STS`` (UV 0) is the vertex's **position in the tile**, normalized to ``0..1`` over the tile's
  span. It doubles as the UV of the tile's colour map.
* ``BLK_STS3`` (UV 1) is the **detail-texture UV**: a per-triangle planar projection in 256 ft units
  (``(-x, z)/256`` on flat ground, height/256 on one axis for cliffs). Each detail texture is sampled
  at ``UV1 * Scale`` (the material's ``Scale`` op input, default 16).
* ``BLK_COLORS`` RGBA are **material blend weights** (they sum to 1). Each subobject *k* uses
  material set *k* of the tile's ``.Atl``, which names up to three materials and the colour channel
  that weights each of them.

The ``.Color`` map is a **tint**: the game's ``Terrain_<n>Detail`` pixel shader computes
``detail.rgb + 2 * detail.a * tint`` (``TerrainNX_<n>Detail``: ``2 * tint * detail.rgb``).

Positions decoded here are in Cryptic world space (Y-up, feet). See ``docs/formats/terrain.md``.
"""

from __future__ import annotations

import io
import re
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .dds import decode_bc1
from .hogg import HoggArchive, StoVfs
from .mset import parse_mset_bytes

TILE_FEET = 256.0
ATL_MAGIC = 0x0001FE3D
COLOR_HEADER_SIZE = 56
TERRAIN_MODEL_NAMES = ("terrain tile", "terrain atlas")

# Defaults of the TerrainMaterial_Preview shader op (shaders/operations/terrainmaterial_preview.op).
DEFAULT_DETAIL_SCALE = 16.0
DEFAULT_SPECULAR_VALUE = 1.0
DEFAULT_SPECULAR_EXPONENT = 0.0625  # x128 = Phong exponent 8

# Materials.Bin op-input value entries: a 13-bit header whose first 10 bits (stream order) are
# 1011101100, then one ``01`` + f32 pair per component, closed by ``00`` (no components = default).
_OP_INPUT_HEADER = int("1011101100"[::-1], 2)
_OP_INPUT_HEADER_BITS = 13
_OP_INPUTS_START = 50  # bit of the first op-input entry in a Terrainmaterial record
_FLOAT_OP_INPUTS = {"Scale": 2, "SpecularValue": 1, "SpecularExponent": 1}

_ARCHIVE_RE = re.compile(r"^terrain_(.+?)_(light_models|models|atlases)_(\d+)\.hogg$")
_TILE_RE = re.compile(r"^x(-?\d+)_z(-?\d+)\.(mset|atl|color)$", re.IGNORECASE)


@dataclass(slots=True)
class TerrainBlockInfo:
    """One terrain block of a zone and the LODs it ships."""

    name: str  # "default", "mycelium", ...
    model_lods: List[int] = field(default_factory=list)
    atlas_lods: List[int] = field(default_factory=list)


@dataclass(slots=True)
class TerrainMaterialSet:
    """Up to three materials blended on one tile subobject, each weighted by one RGBA channel."""

    materials: Tuple[str, ...]
    channels: Tuple[int, ...]  # 0..3 = R, G, B, A of the vertex colour, parallel to ``materials``


@dataclass(slots=True)
class TerrainAtlas:
    """Parsed ``.Atl``: the tile's material list and per-subobject material sets."""

    materials: List[str]
    sets: List[TerrainMaterialSet]
    # Trailing 40-byte per-model records: (sub_count, tri_count, vert_count, 6 floats)
    model_records: List[Tuple[int, int, int, Tuple[float, ...]]] = field(default_factory=list)


@dataclass(slots=True)
class TerrainTile:
    """One decoded terrain tile, in Cryptic world space (Y-up, feet)."""

    x: int  # tile index (LOD-0 units of 256 ft)
    z: int
    lod: int
    positions: np.ndarray  # (V, 3) float32
    normals: Optional[np.ndarray]  # (V, 3) float32
    tris: np.ndarray  # (T, 3) int32
    tile_uv: np.ndarray  # (V, 2) float32, 0..1 over the tile, v down (colour-map space)
    weights: Optional[np.ndarray]  # (V, 4) float32 RGBA blend weights
    face_set: np.ndarray  # (T,) int32 material-set index of each triangle
    atlas: Optional[TerrainAtlas] = None
    color_rgba: Optional[np.ndarray] = None  # (H, W, 4) float32, top-down
    detail_uv: Optional[np.ndarray] = None  # (V, 2) float32 UV 1: planar detail projection, 256 ft units

    @property
    def span(self) -> float:
        return TILE_FEET * (1 << self.lod)

    @property
    def origin(self) -> Tuple[float, float]:
        return (self.x * TILE_FEET, self.z * TILE_FEET)


@dataclass(slots=True)
class TerrainMosaic:
    """Colour maps of all tiles of one block/LOD pasted into one image."""

    rgba: np.ndarray  # (H, W, 4) float32, top-down; row 0 = min z
    min_x: float  # world feet covered by the image
    min_z: float
    size_x: float
    size_z: float

    def uv_for(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Blender UVs (v up) of world positions on the mosaic."""
        u = (x - self.min_x) / self.size_x
        v = 1.0 - (z - self.min_z) / self.size_z
        return np.stack([u, v], axis=1).astype(np.float32)


@dataclass(slots=True)
class TerrainMaterialDef:
    """One terrain material (a ``Terrainmaterial`` template record of Materials.Bin)."""

    name: str
    detail_texture: Optional[str] = None  # archive path of the detail (colour) texture, *_Ter / *_D
    normal_texture: Optional[str] = None  # archive path of the normal (+ specular in A) texture, *_Ns / *_N
    scale: Tuple[float, float] = (DEFAULT_DETAIL_SCALE, DEFAULT_DETAIL_SCALE)
    specular_value: float = DEFAULT_SPECULAR_VALUE
    specular_exponent: float = DEFAULT_SPECULAR_EXPONENT
    scale_decoded: bool = False  # False when the record could not be read and defaults are used


@dataclass(slots=True)
class TerrainLoadResult:
    block: str
    lod: int
    tiles: List[TerrainTile]
    warnings: List[str] = field(default_factory=list)

    @property
    def bounds(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        pts = [t.positions for t in self.tiles if len(t.positions)]
        if not pts:
            return None
        allp = np.concatenate(pts)
        return allp.min(0), allp.max(0)


# ---------------------------------------------------------------------------------------------
# Low-level parsers
# ---------------------------------------------------------------------------------------------


def parse_tile_name(name: str) -> Optional[Tuple[int, int, str]]:
    """``X-1_Z3.Mset`` -> (-1, 3, "mset")."""
    m = _TILE_RE.match(name.rsplit("/", 1)[-1])
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), m.group(3).lower()


def parse_atl_bytes(data: bytes) -> TerrainAtlas:
    """Parse a terrain ``.Atl`` atlas description."""
    if len(data) < 6:
        raise ValueError("Atl buffer too small")
    (magic,) = struct.unpack_from("<I", data, 0)
    if magic != ATL_MAGIC:
        raise ValueError(f"Not a terrain atlas (magic 0x{magic:08x})")
    o = 4
    n_mats = data[o]
    o += 1
    mats: List[str] = []
    for _ in range(n_mats):
        end = data.index(b"\0", o)
        mats.append(data[o:end].decode("latin1"))
        o = end + 1
    n_sets = data[o]
    o += 1
    if o + n_sets * 6 > len(data):
        raise ValueError("Atl material-set table truncated")
    sets: List[TerrainMaterialSet] = []
    for i in range(n_sets):
        raw = data[o + i * 6 : o + i * 6 + 6]
        names, chans = [], []
        for mi, ch in zip(raw[:3], raw[3:]):
            if mi == 0xFF or ch == 0xFF or mi >= len(mats):
                continue
            names.append(mats[mi])
            chans.append(int(ch) & 3)
        sets.append(TerrainMaterialSet(tuple(names), tuple(chans)))
    o += n_sets * 6
    records = []
    while o + 40 <= len(data):
        size, subs, tris, verts = struct.unpack_from("<4I", data, o)
        if size != 40:
            break
        records.append((subs, tris, verts, struct.unpack_from("<6f", data, o + 16)))
        o += 40
    return TerrainAtlas(materials=mats, sets=sets, model_records=records)


def decode_leading_float_inputs(bits: int, bit_count: int, input_names: Sequence[str]) -> Dict[str, Tuple[float, ...]]:
    """Read the values of the float op inputs at the start of a material record's op-input list.

    ``input_names`` are the strings that follow the op name in the record's string list (for
    example ``["SpecularExponent", "SpecularValue", "Scale", "DetailTexture", ...]``). Values are
    stored in the same order. Only float inputs (``_FLOAT_OP_INPUTS``) have a known layout, so the
    walk stops at the first other input. An input stored with no components maps to ``()`` (it keeps
    the op's default). Checked on all 270 ``Terrainmaterial`` records: every header matches.
    """
    out: Dict[str, Tuple[float, ...]] = {}
    p = _OP_INPUTS_START
    for name in input_names:
        if name not in _FLOAT_OP_INPUTS:
            break
        if p + _OP_INPUT_HEADER_BITS > bit_count or (bits >> p) & 0x3FF != _OP_INPUT_HEADER:
            break
        p += _OP_INPUT_HEADER_BITS
        comps: List[float] = []
        while p + 2 <= bit_count:
            code = (bits >> p) & 3
            p += 2
            if code == 0:
                break
            if code != 1 or p + 32 > bit_count:
                return out
            comps.append(struct.unpack("<f", struct.pack("<I", (bits >> p) & 0xFFFFFFFF))[0])
            p += 32
        out[name] = tuple(comps)
    return out


def _texture_after(strings: Sequence[str], label: str, resolve) -> Optional[str]:
    """Texture named right after ``label`` in a record's string list (resolved to an archive path)."""
    try:
        i = strings.index(label, 4)
    except ValueError:
        return None
    if i + 1 < len(strings):
        return resolve(strings[i + 1])
    return None


def resolve_terrain_material(resolver, name: str, *, prefer_htex: bool = True) -> TerrainMaterialDef:
    """Look up a terrain material (an ``.Atl`` material name) in Materials.Bin.

    ``resolver`` is a :class:`core.materials.StoMaterialResolver`. A Terrainmaterial record lists
    the op name, then its inputs in any order, each texture input followed by the texture's name.
    The record's strings are de-duplicated, so a detail texture named exactly like the material
    is not repeated: ``DetailTexture`` is then followed by the next input name.
    """
    mdef = TerrainMaterialDef(name=name)

    def resolve(stem: str) -> Optional[str]:
        return resolver.resolve_texture_vpath(stem, prefer_htex=prefer_htex) if stem else None

    rec = resolver.materials_bin_record(name)
    strings: List[str] = list(rec[0]) if rec else []
    if len(strings) >= 4 and strings[2].lower() == "terrainmaterial":
        mdef.detail_texture = _texture_after(strings, "DetailTexture", resolve) or resolve(name)
        mdef.normal_texture = _texture_after(strings, "DetailNormalTexture", resolve)
        bits, bit_count = rec[1]
        vals = decode_leading_float_inputs(bits, bit_count, strings[4:])
        if "Scale" in vals:
            sc = vals["Scale"]
            if sc:
                mdef.scale = (sc[0], sc[1] if len(sc) > 1 else sc[0])
            mdef.scale_decoded = True
        if vals.get("SpecularValue"):
            mdef.specular_value = vals["SpecularValue"][0]
        if vals.get("SpecularExponent"):
            mdef.specular_exponent = vals["SpecularExponent"][0]
    else:
        # Other templates (a handful): take the first colour and normal textures the record names.
        for s in strings[2:] or [name]:
            vp = resolve(s)
            if vp is None:
                continue
            stem = vp.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()
            if stem.endswith(("_n", "_ns", "_nx", "_normal")):
                mdef.normal_texture = mdef.normal_texture or vp
            else:
                mdef.detail_texture = mdef.detail_texture or vp
    if mdef.normal_texture is None and mdef.detail_texture is not None:
        base = name[:-4] if name.lower().endswith("_ter") else name
        for cand in (f"{name}_Ns", f"{base}_Ns", f"{name}_N"):
            mdef.normal_texture = resolve(cand)
            if mdef.normal_texture:
                break
    return mdef


def decode_color_map(data: bytes) -> np.ndarray:
    """Decode a terrain ``.Color`` (56-byte header + square DXT1 payload) to RGBA float32, top-down."""
    if len(data) < COLOR_HEADER_SIZE:
        raise ValueError("Color buffer too small")
    width, _one, size = struct.unpack_from("<3I", data, 24)
    if width < 4 or width & 3 or size == 0 or COLOR_HEADER_SIZE + size > len(data):
        raise ValueError(f"Unexpected terrain colour header (width={width}, size={size})")
    blocks_x = width // 4
    blocks_y = size // (blocks_x * 8)
    height = blocks_y * 4
    payload = data[COLOR_HEADER_SIZE : COLOR_HEADER_SIZE + blocks_x * blocks_y * 8]
    return decode_bc1(payload, width, height)


def decode_terrain_tile_mset(data: bytes, x: int, z: int, lod: int) -> Optional[TerrainTile]:
    """Decode the render model of one terrain tile ``.mset`` into world-space geometry."""
    mset = parse_mset_bytes(data, convert_coords=False)
    model = next((m for m in mset.models if m.name.strip().lower() in TERRAIN_MODEL_NAMES and m.lods), None)
    if model is None:
        return None
    ld = model.lods[0]
    if ld.uv0 is None or ld.verts is None or ld.tri_count == 0:
        return None
    span = TILE_FEET * (1 << lod)
    # Raw (convert_coords=False) UVs: u = tile-space x, v = tile-space z, both 0..1.
    uv = ld.uv0.astype(np.float64)
    pos = np.empty((ld.vert_count, 3), dtype=np.float32)
    pos[:, 0] = x * TILE_FEET + uv[:, 0] * span
    pos[:, 1] = ld.verts[:, 0]
    pos[:, 2] = z * TILE_FEET + uv[:, 1] * span

    face_set = np.zeros(ld.tri_count, dtype=np.int32)
    start = 0
    for k, sub in enumerate(ld.subobjects):
        face_set[start : start + sub.tri_count] = k
        start += sub.tri_count

    return TerrainTile(
        x=x,
        z=z,
        lod=lod,
        positions=pos,
        normals=None if ld.norms is None else ld.norms.astype(np.float32),
        tris=ld.tris.astype(np.int32),
        tile_uv=uv.astype(np.float32),
        weights=None if ld.colors is None else ld.colors.astype(np.float32),
        face_set=face_set,
        detail_uv=None if ld.uv1 is None else ld.uv1.astype(np.float32),
    )


# ---------------------------------------------------------------------------------------------
# Zone-level access
# ---------------------------------------------------------------------------------------------


def _zone_dir(zone_path: str) -> str:
    return zone_path.replace("\\", "/").rstrip("/").lower() + "/"


def list_terrain_blocks(vfs: StoVfs, zone_path: str) -> List[TerrainBlockInfo]:
    """Terrain blocks available in a binned zone folder (``default`` first)."""
    base = _zone_dir(zone_path)
    blocks: Dict[str, TerrainBlockInfo] = {}
    for norm in vfs.files:
        if not norm.startswith(base):
            continue
        fname = norm[len(base) :]
        if "/" in fname:
            continue
        m = _ARCHIVE_RE.match(fname)
        if not m:
            continue
        name, kind, lod = m.group(1), m.group(2), int(m.group(3))
        info = blocks.setdefault(name, TerrainBlockInfo(name))
        if kind == "models":
            info.model_lods.append(lod)
        elif kind == "atlases":
            info.atlas_lods.append(lod)
    for info in blocks.values():
        info.model_lods.sort()
        info.atlas_lods.sort()
    return sorted((b for b in blocks.values() if b.model_lods), key=lambda b: (b.name != "default", b.name))


def _open_nested(vfs: StoVfs, path: str) -> Optional[HoggArchive]:
    if not vfs.exists(path):
        return None
    return HoggArchive.from_bytes(vfs.read_bytes(path), path.rsplit("/", 1)[-1])


def _tile_entries(arc: HoggArchive) -> Dict[Tuple[int, int, str], object]:
    out: Dict[Tuple[int, int, str], object] = {}
    for ent in arc.entries.values():
        parsed = parse_tile_name(ent.path)
        if parsed is not None:
            out[parsed] = ent
    return out


def load_terrain(
    vfs: StoVfs,
    zone_path: str,
    block: str = "default",
    lod: int = 0,
    *,
    load_atlases: bool = True,
    load_colors: bool = True,
) -> TerrainLoadResult:
    """Decode every tile of one terrain block at one LOD (clamped to the LODs the zone ships)."""
    base = _zone_dir(zone_path)
    infos = {b.name: b for b in list_terrain_blocks(vfs, zone_path)}
    info = infos.get(block)
    result = TerrainLoadResult(block=block, lod=lod, tiles=[])
    if info is None:
        result.warnings.append(f"zone has no terrain block '{block}'")
        return result
    if lod not in info.model_lods:
        lod = min(info.model_lods, key=lambda v: abs(v - lod))
        result.lod = lod

    models = _open_nested(vfs, f"{base}terrain_{block}_models_{lod}.hogg")
    atlases = _open_nested(vfs, f"{base}terrain_{block}_atlases_{lod}.hogg") if (load_atlases or load_colors) else None
    if models is None:
        result.warnings.append(f"missing terrain_{block}_models_{lod}.hogg")
        return result
    atlas_entries = _tile_entries(atlases) if atlases is not None else {}

    try:
        for (tx, tz, ext), ent in sorted(_tile_entries(models).items()):
            if ext != "mset":
                continue
            try:
                tile = decode_terrain_tile_mset(models.read_entry(ent), tx, tz, lod)
            except Exception as exc:  # noqa: BLE001 - keep going, report per tile
                result.warnings.append(f"tile X{tx}_Z{tz}: {exc}")
                continue
            if tile is None:
                result.warnings.append(f"tile X{tx}_Z{tz}: no terrain model")
                continue
            if load_atlases and (tx, tz, "atl") in atlas_entries:
                try:
                    tile.atlas = parse_atl_bytes(atlases.read_entry(atlas_entries[(tx, tz, "atl")]))
                except Exception as exc:  # noqa: BLE001
                    result.warnings.append(f"atlas X{tx}_Z{tz}: {exc}")
            if load_colors and (tx, tz, "color") in atlas_entries:
                try:
                    tile.color_rgba = decode_color_map(atlases.read_entry(atlas_entries[(tx, tz, "color")]))
                except Exception as exc:  # noqa: BLE001
                    result.warnings.append(f"colour map X{tx}_Z{tz}: {exc}")
            result.tiles.append(tile)
    finally:
        models.close()
        if atlases is not None:
            atlases.close()
    return result


def build_color_mosaic(tiles: Sequence[TerrainTile], max_size: int = 8192) -> Optional[TerrainMosaic]:
    """Paste the tiles' colour maps into one image covering the whole block (row 0 = min z)."""
    tiles = [t for t in tiles if t.color_rgba is not None]
    if not tiles:
        return None
    lod = tiles[0].lod
    step = 1 << lod
    res = max(t.color_rgba.shape[0] for t in tiles)
    xs = [t.x for t in tiles]
    zs = [t.z for t in tiles]
    nx = (max(xs) - min(xs)) // step + 1
    nz = (max(zs) - min(zs)) // step + 1
    # Keep the image within max_size by halving the per-tile resolution.
    while res > 4 and max(nx, nz) * res > max_size:
        res //= 2
    img = np.zeros((nz * res, nx * res, 4), dtype=np.float32)
    img[..., 3] = 1.0
    for t in tiles:
        c = t.color_rgba
        if c.shape[0] != res or c.shape[1] != res:
            f = max(1, c.shape[0] // res)
            c = c[::f, ::f][:res, :res]
            if c.shape[0] != res:
                c = np.repeat(np.repeat(c, res // c.shape[0], axis=0), res // c.shape[1], axis=1)
        col = (t.x - min(xs)) // step
        row = (t.z - min(zs)) // step
        img[row * res : (row + 1) * res, col * res : (col + 1) * res] = c
    span = TILE_FEET * step
    return TerrainMosaic(
        rgba=img,
        min_x=min(xs) * TILE_FEET,
        min_z=min(zs) * TILE_FEET,
        size_x=nx * span,
        size_z=nz * span,
    )
