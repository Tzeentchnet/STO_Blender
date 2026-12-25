"""NumPy-accelerated Cryptic Engine .mset (v13/v14) model parser."""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .cryptic_bin import read_pstr

# PackData block slot indices inside ModelData
BLK_TRIS = 0
BLK_VERTS = 1
BLK_NORMS = 2
BLK_BINORMS = 3
BLK_TANGENTS = 4
BLK_STS = 5
BLK_STS3 = 6
BLK_COLORS = 7
BLK_WEIGHTS = 8
BLK_MATIDXS = 9
BLK_VERTS2 = 10
BLK_NORMS2 = 11

_BIT_SHIFTS = np.array([0, 2, 4, 6], dtype=np.uint8)
_CODE_SIZES = np.array([0, 1, 2, 4], dtype=np.int64)
_ARANGE_2 = np.arange(2, dtype=np.int64)
_ARANGE_4 = np.arange(4, dtype=np.int64)


@dataclass(slots=True)
class SubObject:
    material_index: int
    tri_count: int
    tri_start: int


@dataclass(slots=True)
class MsetLod:
    lod_index: int
    vert_count: int
    tri_count: int
    tris: np.ndarray              # (T, 3) int32
    verts: np.ndarray             # (V, 3) float32 (Blender Z-up if converted)
    norms: Optional[np.ndarray] = None       # (V, 3) float32
    uv0: Optional[np.ndarray] = None         # (V, 2) float32
    uv1: Optional[np.ndarray] = None         # (V, 2) float32
    colors: Optional[np.ndarray] = None      # (V, 4) float32 [0..1]
    weights: Optional[np.ndarray] = None     # (V, 4) float32 [0..1]
    mat_indices: Optional[np.ndarray] = None # (V, 4) uint8
    subobjects: List[SubObject] = field(default_factory=list)
    materials: List[str] = field(default_factory=list)


@dataclass(slots=True)
class MsetModel:
    name: str
    lods: List[MsetLod] = field(default_factory=list)


@dataclass(slots=True)
class MsetFile:
    version: int
    crc: int
    models: List[MsetModel] = field(default_factory=list)
    dependencies: List[str] = field(default_factory=list)  # source files (Files1), e.g. "….Geo2"
    truncated_lods: int = 0  # LODs left out because their data lies past the end of the file


def cryptic_to_blender_vec3(arr: np.ndarray) -> np.ndarray:
    """Convert Cryptic Y-up (x, y, z) -> Blender Z-up (x, -z, y) (det=+1 rotation)."""
    out = np.empty_like(arr, dtype=np.float32)
    out[:, 0] = arr[:, 0]
    out[:, 1] = -arr[:, 2]
    out[:, 2] = arr[:, 1]
    return out


def unpack_packdata_block(
    raw: bytes,
    unpack_size: int,
    count: int,
    stride: int,
    *,
    is_float: bool,
    is_tris: bool = False,
    raw_dtype: str = "<f4",
) -> np.ndarray:
    """Decode a single Cryptic PackData block using vectorized NumPy operations.

    ``is_tris`` is kept for callers; integer streams all decode the same way.
    """
    if count == 0:
        return np.zeros((0, stride), dtype=np.float32 if is_float else np.int32)

    # Negative unpack_size indicates raw uncompressed binary array
    if unpack_size < 0:
        dt = np.dtype(raw_dtype)
        expected = count * stride * dt.itemsize
        if len(raw) < expected:
            raise ValueError(f"Raw PackData block truncated: {len(raw)} < {expected}")
        return np.frombuffer(raw, dtype=dt, count=count * stride).reshape(count, stride).copy()

    n = count * stride
    cb = (n * 2 + 7) // 8
    if len(raw) < cb + 1:
        raise ValueError(f"Delta PackData block truncated: {len(raw)} < {cb + 1}")

    code_bytes = np.frombuffer(raw, dtype=np.uint8, count=cb, offset=0)
    codes = ((code_bytes[:, None] >> _BIT_SHIFTS) & 3).ravel()[:n]

    scale_exp = raw[cb]
    dpos = cb + 1
    payload = np.frombuffer(raw, dtype=np.uint8, offset=dpos)

    sizes = _CODE_SIZES[codes]
    offsets = np.cumsum(sizes) - sizes

    if is_float:
        inv_scale = float(2.0 ** (-scale_exp))
        deltas = np.zeros(n, dtype=np.float64)

        m1 = codes == 1
        if np.any(m1):
            v1 = payload[offsets[m1]].astype(np.int64) - 0x7F
            deltas[m1] = v1 * inv_scale

        m2 = codes == 2
        if np.any(m2):
            o2 = offsets[m2]
            b2 = payload[o2[:, None] + _ARANGE_2]
            v2 = np.ascontiguousarray(b2).view("<u2").ravel().astype(np.int64) - 0x7FFF
            deltas[m2] = v2 * inv_scale

        m3 = codes == 3
        if np.any(m3):
            o3 = offsets[m3]
            b4 = payload[o3[:, None] + _ARANGE_4]
            deltas[m3] = np.ascontiguousarray(b4).view("<f4").ravel().astype(np.float64)

        return np.cumsum(deltas.reshape(count, stride), axis=0).astype(np.float32)

    # Integer / triangle index deltas
    deltas_i = np.zeros(n, dtype=np.int64)

    m1 = codes == 1
    if np.any(m1):
        deltas_i[m1] = payload[offsets[m1]].astype(np.int64) - 0x7F

    m2 = codes == 2
    if np.any(m2):
        o2 = offsets[m2]
        b2 = payload[o2[:, None] + _ARANGE_2]
        deltas_i[m2] = np.ascontiguousarray(b2).view("<u2").ravel().astype(np.int64) - 0x7FFF

    m3 = codes == 3
    if np.any(m3):
        o3 = offsets[m3]
        b4 = payload[o3[:, None] + _ARANGE_4]
        deltas_i[m3] = np.ascontiguousarray(b4).view("<i4").ravel().astype(np.int64)

    # The packer stores every integer delta minus one (so runs of +1 triangle indices pack as code 0).
    # This holds for all integer streams, not only triangles: every delta-coded colour, bone-weight
    # and bone-index block checked (56 of them) drifts by -1 per element without it.
    deltas_i += 1

    return np.cumsum(deltas_i.reshape(count, stride), axis=0).astype(np.int32)


def _extract_block(md: memoryview, block_idx: int) -> Tuple[int, bytes]:
    psz, usz, ptr = struct.unpack_from(">IiI", md, 0x20 + block_idx * 12)
    if psz == 0 and usz == 0 and ptr == 0:
        return 0, b""
    if psz > 0:
        raw = zlib.decompress(md[ptr : ptr + psz])
    else:
        raw = bytes(md[ptr : ptr + abs(usz)])
    return usz, raw


def _parse_lod(data: memoryview, lod_idx: int, lod_off: int, lod_sz: int, convert_coords: bool) -> MsetLod:
    md = data[lod_off : lod_off + lod_sz]
    if len(md) < 0xDC:
        raise ValueError(f"ModelData chunk too small ({len(md)} bytes)")

    data_size, vert_count, tri_count, sub_count = struct.unpack_from(">IIII", md, 0)

    # Parse subobjects starting at +0xDC (8 bytes each: mat_idx u16, pad u16, sub_tri_count u32)
    subobjects: List[SubObject] = []
    tri_cursor = 0
    sub_pos = 0xDC
    for _ in range(sub_count):
        if sub_pos + 8 > len(md):
            break
        mat_idx, _pad, sub_tris = struct.unpack_from(">HHI", md, sub_pos)
        sub_pos += 8
        subobjects.append(SubObject(material_index=mat_idx, tri_count=sub_tris, tri_start=tri_cursor))
        tri_cursor += sub_tris

    # Parse material table starting at +data_size
    materials: List[str] = []
    if data_size + 2 <= len(md):
        (mat_cnt,) = struct.unpack_from(">H", md, data_size)
        mpos = data_size + 2
        for _ in range(mat_cnt):
            if mpos + 2 > len(md):
                break
            (mlen,) = struct.unpack_from(">H", md, mpos)
            mpos += 2
            materials.append(bytes(md[mpos : mpos + mlen]).decode("utf-8", errors="ignore"))
            mpos += mlen

    # Required blocks: TRIS (0), VERTS (1)
    usz_t, raw_t = _extract_block(md, BLK_TRIS)
    tris = unpack_packdata_block(raw_t, usz_t, tri_count, 3, is_float=False, is_tris=True, raw_dtype="<i4")

    usz_v, raw_v = _extract_block(md, BLK_VERTS)
    verts = unpack_packdata_block(raw_v, usz_v, vert_count, 3, is_float=True, raw_dtype="<f4")

    norms: Optional[np.ndarray] = None
    usz_n, raw_n = _extract_block(md, BLK_NORMS)
    if raw_n:
        norms = unpack_packdata_block(raw_n, usz_n, vert_count, 3, is_float=True, raw_dtype="<f4")

    uv0: Optional[np.ndarray] = None
    usz_u0, raw_u0 = _extract_block(md, BLK_STS)
    if raw_u0:
        uv0 = unpack_packdata_block(raw_u0, usz_u0, vert_count, 2, is_float=True, raw_dtype="<f4")

    uv1: Optional[np.ndarray] = None
    usz_u1, raw_u1 = _extract_block(md, BLK_STS3)
    if raw_u1:
        uv1 = unpack_packdata_block(raw_u1, usz_u1, vert_count, 2, is_float=True, raw_dtype="<f4")

    colors: Optional[np.ndarray] = None
    usz_c, raw_c = _extract_block(md, BLK_COLORS)
    if raw_c:
        c_u8 = unpack_packdata_block(raw_c, usz_c, vert_count, 4, is_float=False, raw_dtype="u1")
        colors = (c_u8.astype(np.float32) / 255.0)

    weights: Optional[np.ndarray] = None
    usz_w, raw_w = _extract_block(md, BLK_WEIGHTS)
    if raw_w:
        w_u8 = unpack_packdata_block(raw_w, usz_w, vert_count, 4, is_float=False, raw_dtype="u1")
        weights = (w_u8.astype(np.float32) / 255.0)

    mat_indices: Optional[np.ndarray] = None
    usz_m, raw_m = _extract_block(md, BLK_MATIDXS)
    if raw_m:
        m_u8 = unpack_packdata_block(raw_m, usz_m, vert_count, 4, is_float=False, raw_dtype="u1")
        mat_indices = m_u8.astype(np.uint8)

    if convert_coords:
        verts = cryptic_to_blender_vec3(verts)
        if norms is not None:
            norms = cryptic_to_blender_vec3(norms)
        if uv0 is not None:
            uv0 = uv0.copy()
            uv0[:, 1] = 1.0 - uv0[:, 1]
        if uv1 is not None:
            uv1 = uv1.copy()
            uv1[:, 1] = 1.0 - uv1[:, 1]

    lod = MsetLod(
        lod_index=lod_idx,
        vert_count=vert_count,
        tri_count=tri_count,
        tris=tris,
        verts=verts,
        norms=norms,
        uv0=uv0,
        uv1=uv1,
        colors=colors,
        weights=weights,
        mat_indices=mat_indices,
        subobjects=subobjects,
        materials=materials,
    )
    if convert_coords:
        _split_back_faces(lod)
    return lod


def _split_back_faces(lod: MsetLod) -> None:
    """Give a triangle that is the back side of another one (same corners, opposite winding) its own vertices.

    A Blender mesh cannot hold two faces with the same corners: ``Mesh.validate`` drops the second one.
    """
    n = lod.vert_count
    t = lod.tris.astype(np.int64)
    if n == 0 or len(t) == 0:
        return
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    s = np.sort(t, axis=1)
    corners = (s[:, 0] * n + s[:, 1]) * n + s[:, 2]
    unique, first, group = np.unique(corners, return_index=True, return_inverse=True)
    if len(unique) == len(corners):
        return
    winding = (a > b) ^ (b > c) ^ (a > c)
    _, faces = np.unique(corners * 2 + winding, return_index=True)  # one of each corner set and side
    back = faces[first[group][faces] != faces]
    if not len(back):
        return
    src = lod.tris[back].ravel()
    lod.tris = lod.tris.copy()
    lod.tris[back] = np.arange(n, n + len(src), dtype=lod.tris.dtype).reshape(-1, 3)
    lod.vert_count = n + len(src)
    for name in ("verts", "norms", "uv0", "uv1", "colors", "weights", "mat_indices"):
        arr = getattr(lod, name)
        if arr is not None and len(arr) == n:
            setattr(lod, name, np.concatenate([arr, arr[src]]))


def parse_mset_bytes(data: bytes, *, convert_coords: bool = True, max_lod: Optional[int] = None) -> MsetFile:
    """Parse an STO .mset binary buffer into models, LODs, meshes, and materials."""
    if len(data) < 14:
        raise ValueError("MSET buffer too small")

    mv = memoryview(data)
    (header_size,) = struct.unpack_from("<I", mv, 0)
    version, crc, model_count = struct.unpack_from(">IIH", mv, 4)

    models: List[MsetModel] = []
    truncated = 0
    pos = 14
    for _ in range(model_count):
        if pos + 2 > header_size:
            break
        (nlen,) = struct.unpack_from(">H", mv, pos)
        pos += 2
        mname = bytes(mv[pos : pos + nlen]).decode("utf-8", errors="ignore")
        pos += nlen

        (lod_count,) = struct.unpack_from(">H", mv, pos)
        pos += 2
        lod_specs: List[Tuple[int, int]] = []
        for _l in range(lod_count):
            lod_off, lod_sz = struct.unpack_from(">II", mv, pos)
            pos += 8
            lod_specs.append((lod_off, lod_sz))

        # Trailing 12-byte collision/extra info
        pos += 12

        model = MsetModel(name=mname)
        for li, (lod_off, lod_sz) in enumerate(lod_specs):
            if max_lod is not None and li > max_lod:
                break
            if lod_off == 0 or lod_sz == 0:
                continue
            if lod_off + lod_sz > len(data):
                truncated += 1
                continue
            lod = _parse_lod(mv, li, lod_off, lod_sz, convert_coords=convert_coords)
            model.lods.append(lod)
        models.append(model)

    # Parse dependency file list if present after header_size (Files1 block)
    deps: List[str] = []
    files_tag = data.find(b"Files1", header_size, min(len(data), header_size + 64))
    if files_tag != -1 and files_tag + 14 <= len(data):
        fpos = files_tag + 6
        _sec_sz, fcnt = struct.unpack_from("<II", mv, fpos)
        fpos += 8
        for _ in range(min(fcnt, 64)):
            dep, end = read_pstr(data, fpos)
            if end == fpos:
                break
            deps.append(dep)
            fpos = end + 4  # u32 timestamp (0 if the file does not exist)

    return MsetFile(version=version, crc=crc, models=models, dependencies=deps, truncated_lods=truncated)


def read_mset_model_names(data: bytes) -> List[str]:
    """Return the names of an .mset's models, read from its header without decoding any geometry."""
    return [m.name for m in parse_mset_bytes(data, convert_coords=False, max_lod=-1).models]


def parse_mset_file(filepath: str | Path, **kwargs: object) -> MsetFile:
    with open(filepath, "rb") as f:
        return parse_mset_bytes(f.read(), **kwargs)  # type: ignore[arg-type]
