"""Pure-Python + NumPy Crunch (.crn) -> DDS transcoder for STO .wtex/.htex textures.

Supports STO's 198-byte CRN header (cCRNMaxLevels=16 offsets & sizes, relative to hsz)
as well as standard crnlib v104 headers, plus optional external crunch.exe acceleration.
"""

from __future__ import annotations

import os
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

CRN_SIG = 0x4878  # 'Hx'

# Crunch texture format enums
CRN_FMT_DXT1 = 0
CRN_FMT_DXT3 = 1
CRN_FMT_DXT5 = 2
CRN_FMT_DXT5_CCXY = 3
CRN_FMT_DXT5_XGXR = 4
CRN_FMT_DXT5_XGBR = 5
CRN_FMT_DXT5_AGBR = 6
CRN_FMT_DXN_XY = 7
CRN_FMT_DXN_YX = 8
CRN_FMT_DXT5A = 9

_FMT_TO_FOURCC: Dict[int, bytes] = {
    CRN_FMT_DXT1: b"DXT1",
    CRN_FMT_DXT3: b"DXT3",
    CRN_FMT_DXT5: b"DXT5",
    CRN_FMT_DXT5_CCXY: b"DXT5",
    CRN_FMT_DXT5_XGXR: b"DXT5",
    CRN_FMT_DXT5_XGBR: b"DXT5",
    CRN_FMT_DXT5_AGBR: b"DXT5",
    CRN_FMT_DXN_XY: b"ATI2",
    CRN_FMT_DXN_YX: b"ATI2",
    CRN_FMT_DXT5A: b"ATI1",
}

_CL_ORDER = (17, 18, 19, 20, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15, 16)

# 8 macroblock tile encodings: (num_tiles, (tile_idx for (0,0), (1,0), (0,1), (1,1)))
_CHUNK_TILES: Tuple[Tuple[int, Tuple[int, int, int, int]], ...] = (
    (1, (0, 0, 0, 0)),  # 8x8
    (2, (0, 0, 1, 1)),  # 8x4 horizontal split
    (2, (0, 1, 0, 1)),  # 4x8 vertical split
    (3, (0, 0, 1, 2)),  # top 8x4, bottom 4x4 + 4x4
    (3, (1, 2, 0, 0)),  # top 4x4 + 4x4, bottom 8x4
    (3, (0, 1, 0, 2)),  # left 4x8, right 4x4 + 4x4
    (3, (1, 0, 2, 0)),  # left 4x4 + 4x4, right 4x8
    (4, (0, 1, 2, 3)),  # four 4x4 blocks
)

# Linear 0..3 -> DXT1 2-bit selector mapping (0=c0, 1=c1, 2=(2*c0+c1)/3, 3=(c0+2*c1)/3)
_DXT1_SEL_MAP = (0, 2, 3, 1)
# Linear 0..7 -> DXT5 3-bit selector mapping (0=a0, 1=a1, 2..7=interpolated)
_DXT5_SEL_MAP = (0, 2, 3, 4, 5, 6, 7, 1)

_FAST_BITS = 11
_FAST_MASK = (1 << _FAST_BITS) - 1


@dataclass(slots=True)
class CrnHeader:
    header_size: int
    header_crc16: int
    data_size: int
    data_crc16: int
    width: int
    height: int
    levels: int
    faces: int
    format: int
    flags: int
    ce_ofs: int
    ce_size: int
    ce_num: int
    cs_ofs: int
    cs_size: int
    cs_num: int
    ae_ofs: int
    ae_size: int
    ae_num: int
    as_ofs: int
    as_size: int
    as_num: int
    tables_size: int
    tables_ofs: int
    level_ofs: Tuple[int, ...]
    level_sizes: Tuple[int, ...]


def crc16_ccitt(data: bytes | memoryview) -> int:
    """Compute crnlib CRC-16-CCITT (poly=0x1021, init=0xFFFF, xorout=0xFFFF)."""
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else ((crc << 1) & 0xFFFF)
    return crc ^ 0xFFFF


def _u24(buf: bytes | memoryview, ofs: int) -> int:
    return (buf[ofs] << 16) | (buf[ofs + 1] << 8) | buf[ofs + 2]


def parse_crn_header(raw: bytes) -> CrnHeader:
    if len(raw) < 74:
        raise ValueError("CRN buffer too small")
    sig, hsz, hcrc, dsz, dcrc, w, h, lvls, faces, fmt, flags = struct.unpack_from(">HHHIHHHBBBH", raw, 0)
    if sig != CRN_SIG:
        raise ValueError(f"Invalid CRN signature {sig:#06x}")

    ce_ofs, ce_sz, ce_num = _u24(raw, 0x21), _u24(raw, 0x24), struct.unpack_from(">H", raw, 0x27)[0]
    cs_ofs, cs_sz, cs_num = _u24(raw, 0x29), _u24(raw, 0x2C), struct.unpack_from(">H", raw, 0x2F)[0]
    ae_ofs, ae_sz, ae_num = _u24(raw, 0x31), _u24(raw, 0x34), struct.unpack_from(">H", raw, 0x37)[0]
    as_ofs, as_sz, as_num = _u24(raw, 0x39), _u24(raw, 0x3C), struct.unpack_from(">H", raw, 0x3F)[0]
    t_sz, t_ofs = struct.unpack_from(">H", raw, 0x41)[0], _u24(raw, 0x43)

    if hsz >= 198:
        lvl_ofs = struct.unpack_from(">16I", raw, 0x46)
        lvl_sz = struct.unpack_from(">16I", raw, 0x86)
    else:
        lvl_ofs = struct.unpack_from(f">{lvls}I", raw, 0x46)
        sizes: List[int] = []
        for i in range(lvls):
            nxt = lvl_ofs[i + 1] if i + 1 < lvls else (hsz + dsz)
            sizes.append(nxt - lvl_ofs[i])
        lvl_sz = tuple(sizes)

    return CrnHeader(
        header_size=hsz,
        header_crc16=hcrc,
        data_size=dsz,
        data_crc16=dcrc,
        width=w,
        height=h,
        levels=lvls,
        faces=faces,
        format=fmt,
        flags=flags,
        ce_ofs=ce_ofs,
        ce_size=ce_sz,
        ce_num=ce_num,
        cs_ofs=cs_ofs,
        cs_size=cs_sz,
        cs_num=cs_num,
        ae_ofs=ae_ofs,
        ae_size=ae_sz,
        ae_num=ae_num,
        as_ofs=as_ofs,
        as_size=as_sz,
        as_num=as_num,
        tables_size=t_sz,
        tables_ofs=t_ofs,
        level_ofs=lvl_ofs,
        level_sizes=lvl_sz,
    )


class _BitReader:
    """Fast MSB-first bitstream reader matching crnlib::symbol_codec."""

    __slots__ = ("buf", "length", "pos", "bit_buf", "bit_cnt")

    def __init__(self, buf: bytes | memoryview) -> None:
        self.buf = buf
        self.length = len(buf)
        self.pos = 0
        self.bit_buf = 0
        self.bit_cnt = 0

    def _fill(self, n: int) -> None:
        buf = self.buf
        length = self.length
        pos = self.pos
        bb = self.bit_buf & ((1 << self.bit_cnt) - 1) if self.bit_cnt else 0
        bc = self.bit_cnt
        while bc < n:
            b = buf[pos] if pos < length else 0
            pos += 1
            bb = (bb << 8) | b
            bc += 8
        self.pos = pos
        self.bit_buf = bb
        self.bit_cnt = bc

    def get_bits(self, n: int) -> int:
        if self.bit_cnt < n:
            self._fill(n)
        self.bit_cnt -= n
        return (self.bit_buf >> self.bit_cnt) & ((1 << n) - 1)

    def decode(self, huff: "_HuffmanTable") -> int:
        need = _FAST_BITS if huff.max_len <= _FAST_BITS else huff.max_len
        if self.bit_cnt < need:
            self._fill(need)
        bc = self.bit_cnt
        bb = self.bit_buf
        if huff.max_len <= _FAST_BITS:
            idx = (bb >> (bc - _FAST_BITS)) & _FAST_MASK
            entry = huff.fast[idx]
            self.bit_cnt = bc - (entry >> 16)
            return entry & 0xFFFF

        # Check fast table first
        peek = (bb >> (bc - _FAST_BITS)) & _FAST_MASK
        entry = huff.fast[peek]
        if entry >= 0:
            self.bit_cnt = bc - (entry >> 16)
            return entry & 0xFFFF

        # Slow path for codes > _FAST_BITS
        min_c = huff.min_codes
        max_c = huff.max_codes
        val_ptr = huff.val_ptr
        syms = huff.sorted_syms
        code = peek
        for l in range(_FAST_BITS + 1, huff.max_len + 1):
            code = (code << 1) | ((bb >> (bc - l)) & 1)
            if code <= max_c[l]:
                self.bit_cnt = bc - l
                return syms[val_ptr[l] + (code - min_c[l])]
        raise ValueError("Corrupt Crunch Huffman stream")


class _HuffmanTable:
    """Canonical Huffman table with O(1) 10-bit lookup + canonical fallback."""

    __slots__ = ("max_len", "fast", "min_codes", "max_codes", "val_ptr", "sorted_syms")

    def __init__(self, code_sizes: Sequence[int]) -> None:
        max_len = max(code_sizes) if code_sizes else 0
        self.max_len = max_len
        if max_len == 0:
            self.fast = [0] * (1 << _FAST_BITS)
            self.min_codes = [0]
            self.max_codes = [-1]
            self.val_ptr = [0]
            self.sorted_syms = []
            return

        bl_count = [0] * (max_len + 1)
        for l in code_sizes:
            if l > 0:
                bl_count[l] += 1

        next_code = [0] * (max_len + 1)
        code = 0
        for bits in range(1, max_len + 1):
            code = (code + bl_count[bits - 1]) << 1
            next_code[bits] = code

        min_codes = [0] * (max_len + 1)
        max_codes = [-1] * (max_len + 1)
        val_ptr = [0] * (max_len + 1)
        sorted_syms: List[int] = []

        # Group symbols by code length
        by_len: List[List[int]] = [[] for _ in range(max_len + 1)]
        for sym, l in enumerate(code_sizes):
            if l > 0:
                by_len[l].append(sym)

        fast = [-1] * (1 << _FAST_BITS)
        for l in range(1, max_len + 1):
            if not by_len[l]:
                continue
            min_codes[l] = next_code[l]
            val_ptr[l] = len(sorted_syms)
            for sym in by_len[l]:
                c = next_code[l]
                next_code[l] += 1
                sorted_syms.append(sym)
                if l <= _FAST_BITS:
                    shift = _FAST_BITS - l
                    base = c << shift
                    packed = (l << 16) | sym
                    for k in range(1 << shift):
                        fast[base + k] = packed
            max_codes[l] = next_code[l] - 1

        self.fast = fast
        self.min_codes = min_codes
        self.max_codes = max_codes
        self.val_ptr = val_ptr
        self.sorted_syms = sorted_syms


def _decode_dm(br: _BitReader) -> _HuffmanTable:
    total_syms = br.get_bits(14)
    if total_syms == 0:
        return _HuffmanTable([])
    num_cl = br.get_bits(5)
    cl_sizes = [0] * 21
    for i in range(num_cl):
        cl_sizes[_CL_ORDER[i]] = br.get_bits(3)
    cl_huff = _HuffmanTable(cl_sizes)

    sizes = [0] * total_syms
    i = 0
    while i < total_syms:
        s = br.decode(cl_huff)
        if s <= 16:
            sizes[i] = s
            i += 1
        elif s == 17:
            i += 3 + br.get_bits(3)
        elif s == 18:
            i += 11 + br.get_bits(7)
        elif s == 19:
            n = 3 + br.get_bits(2)
            prev = sizes[i - 1]
            sizes[i : i + n] = [prev] * n
            i += n
        elif s == 20:
            n = 7 + br.get_bits(6)
            prev = sizes[i - 1]
            sizes[i : i + n] = [prev] * n
            i += n
        else:
            raise ValueError(f"Unknown RLE symbol {s}")
    return _HuffmanTable(sizes)


def _unpack_color_endpoints(buf: bytes | memoryview, num: int) -> np.ndarray:
    """Decode color endpoint palette into (num,) uint32 array of (c0 | (c1 << 16))."""
    if num == 0:
        return np.zeros(0, dtype=np.uint32)
    br = _BitReader(buf)
    dm1 = _decode_dm(br)
    dm2 = _decode_dm(br)

    out = np.empty(num, dtype=np.uint32)
    a = b = c = d = e = f = 0
    dec = br.decode
    for i in range(num):
        a = (a + dec(dm1)) & 31
        b = (b + dec(dm2)) & 63
        c = (c + dec(dm1)) & 31
        d = (d + dec(dm1)) & 31
        e = (e + dec(dm2)) & 63
        f = (f + dec(dm1)) & 31
        c0 = (a << 11) | (b << 5) | c
        c1 = (d << 11) | (e << 5) | f
        out[i] = c0 | (c1 << 16)
    return out


def _unpack_color_selectors(buf: bytes | memoryview, num: int) -> np.ndarray:
    """Decode color selector palette into (num,) uint32 array of packed 2-bit DXT1 indices."""
    if num == 0:
        return np.zeros(0, dtype=np.uint32)
    br = _BitReader(buf)
    dm = _decode_dm(br)

    out = np.empty(num, dtype=np.uint32)
    cur = [0] * 16
    dec = br.decode
    sel_map = _DXT1_SEL_MAP
    for i in range(num):
        packed = 0
        for j in range(8):
            sym = dec(dm)
            d0 = (sym % 7) - 3
            d1 = (sym // 7) - 3
            i0 = (cur[j * 2] + d0) & 3
            i1 = (cur[j * 2 + 1] + d1) & 3
            cur[j * 2] = i0
            cur[j * 2 + 1] = i1
            packed |= (sel_map[i0] << (j * 4)) | (sel_map[i1] << (j * 4 + 2))
        out[i] = packed
    return out


def _unpack_alpha_endpoints(buf: bytes | memoryview, num: int) -> np.ndarray:
    """Decode alpha endpoint palette into (num,) uint16 array of (a0 | (a1 << 8))."""
    if num == 0:
        return np.zeros(0, dtype=np.uint16)
    br = _BitReader(buf)
    dm = _decode_dm(br)

    out = np.empty(num, dtype=np.uint16)
    a = b = 0
    dec = br.decode
    for i in range(num):
        a = (a + dec(dm)) & 255
        b = (b + dec(dm)) & 255
        out[i] = a | (b << 8)
    return out


def _unpack_alpha_selectors(buf: bytes | memoryview, num: int) -> np.ndarray:
    """Decode alpha selector palette into (num, 6) uint8 array of packed 3-bit DXT5 indices."""
    if num == 0:
        return np.zeros((0, 6), dtype=np.uint8)
    br = _BitReader(buf)
    dm = _decode_dm(br)

    raw_u64 = np.empty(num, dtype=np.uint64)
    cur = [0] * 16
    dec = br.decode
    sel_map = _DXT5_SEL_MAP
    for i in range(num):
        bits = 0
        for j in range(8):
            sym = dec(dm)
            d0 = (sym % 15) - 7
            d1 = (sym // 15) - 7
            i0 = (cur[j * 2] + d0) & 7
            i1 = (cur[j * 2 + 1] + d1) & 7
            cur[j * 2] = i0
            cur[j * 2 + 1] = i1
            bits |= (sel_map[i0] << (j * 6)) | (sel_map[i1] << (j * 6 + 3))
        raw_u64[i] = bits
    return raw_u64.view(np.uint8).reshape(num, 8)[:, :6].copy()


def _make_dds_header(width: int, height: int, fourcc: bytes, linear_size: int, *, cube: bool = False) -> bytes:
    """Construct a standard 128-byte DDS header for level-0 DXTn/BCn data (optionally a cube map)."""
    # DDSD_CAPS | DDSD_HEIGHT | DDSD_WIDTH | DDSD_PIXELFORMAT | DDSD_LINEARSIZE = 0x81007
    # DDPF_FOURCC = 0x4, DDSCAPS_TEXTURE = 0x1000
    hdr = bytearray(128)
    hdr[0:4] = b"DDS "
    struct.pack_into(
        "<7I",
        hdr,
        4,
        124,        # dwSize
        0x00081007, # dwFlags
        height,
        width,
        linear_size,
        0,          # dwDepth
        1,          # dwMipMapCount
    )
    struct.pack_into("<2I", hdr, 76, 32, 0x00000004)  # DDPF size, DDPF_FOURCC
    hdr[84:88] = fourcc
    struct.pack_into("<I", hdr, 108, 0x00001000)      # DDSCAPS_TEXTURE
    if cube:
        # DDSCAPS_COMPLEX | DDSCAPS_TEXTURE; DDSCAPS2_CUBEMAP with all six faces
        struct.pack_into("<2I", hdr, 108, 0x00001008, 0x0000FE00)
    return bytes(hdr)


def transcode_crn_to_dds(
    raw: bytes,
    *,
    crunch_exe: Optional[str] = None,
    verify_crc: bool = False,
    all_faces: bool = False,
) -> Tuple[bytes, int, int, int]:
    """Transcode Crunch (.crn) bytes to standard DDS bytes (top mip level).

    With ``all_faces`` a cube map is written as a DDS cube map (6 faces, ``+X -X +Y -Y +Z -Z``);
    otherwise only face 0 is. Returns (dds_bytes, width, height, crn_format).
    """
    hdr = parse_crn_header(raw)
    if hdr.format not in _FMT_TO_FOURCC:
        raise ValueError(f"Unsupported Crunch format enum: {hdr.format}")

    # Optional external crunch.exe path if user configured it
    nf = max(1, hdr.faces) if all_faces else 1
    if crunch_exe and os.path.isfile(crunch_exe) and nf == 1:
        res = _try_external_crunch(raw, crunch_exe)
        if res is not None:
            return res, hdr.width, hdr.height, hdr.format

    if verify_crc:
        if crc16_ccitt(memoryview(raw)[6 : hdr.header_size]) != hdr.header_crc16:
            raise ValueError("CRN header CRC16 mismatch")
        if crc16_ccitt(memoryview(raw)[hdr.header_size : hdr.header_size + hdr.data_size]) != hdr.data_crc16:
            raise ValueError("CRN data CRC16 mismatch")

    # In STO 198-byte headers, all offsets are relative to data = raw[hdr.header_size:]
    base = hdr.header_size if hdr.header_size >= 198 else 0
    mv = memoryview(raw)[base:]

    color_ep = _unpack_color_endpoints(mv[hdr.ce_ofs : hdr.ce_ofs + hdr.ce_size], hdr.ce_num)
    color_sl = _unpack_color_selectors(mv[hdr.cs_ofs : hdr.cs_ofs + hdr.cs_size], hdr.cs_num)
    alpha_ep = _unpack_alpha_endpoints(mv[hdr.ae_ofs : hdr.ae_ofs + hdr.ae_size], hdr.ae_num)
    alpha_sl = _unpack_alpha_selectors(mv[hdr.as_ofs : hdr.as_ofs + hdr.as_size], hdr.as_num)

    br_tbl = _BitReader(mv[hdr.tables_ofs : hdr.tables_ofs + hdr.tables_size])
    ce_dm = _decode_dm(br_tbl)

    fmt = hdr.format
    is_dxt1 = fmt == CRN_FMT_DXT1
    is_dxt5 = fmt in (CRN_FMT_DXT5, CRN_FMT_DXT5_CCXY, CRN_FMT_DXT5_XGXR, CRN_FMT_DXT5_XGBR, CRN_FMT_DXT5_AGBR)
    is_dxn = fmt in (CRN_FMT_DXN_XY, CRN_FMT_DXN_YX)
    is_dxt5a = fmt == CRN_FMT_DXT5A

    if is_dxt1:
        cep_dm = _decode_dm(br_tbl)
        csl_dm = _decode_dm(br_tbl)
    elif is_dxt5:
        cep_dm = _decode_dm(br_tbl)
        csl_dm = _decode_dm(br_tbl)
        aep_dm = _decode_dm(br_tbl)
        asl_dm = _decode_dm(br_tbl)
    elif is_dxn or is_dxt5a:
        aep_dm = _decode_dm(br_tbl)
        asl_dm = _decode_dm(br_tbl)
    else:
        raise ValueError(f"Unsupported Crunch format {fmt}")

    lvl_ofs = hdr.level_ofs[0]
    lvl_sz = hdr.level_sizes[0]
    br = _BitReader(mv[lvl_ofs : lvl_ofs + lvl_sz])
    dec = br.decode

    w, h = hdr.width, hdr.height
    bx = (w + 3) // 4
    by = (h + 3) // 4
    cx_max = (bx + 1) // 2
    cy_max = (by + 1) // 2

    # Pad block grid to even dimensions for clean 2x2 chunk assignment, crop at end
    pbx = cx_max * 2
    pby = cy_max * 2

    ce_bits = 0
    ce_rem = 0
    cep_num = hdr.ce_num
    aep_num = hdr.ae_num
    prev_cep = 0
    prev_aep = 0
    prev_aep2 = 0
    csl_num = max(1, hdr.cs_num)
    asl_num = max(1, hdr.as_num)
    prev_csl = 0
    prev_asl = 0
    prev_asl2 = 0

    chunk_tiles = _CHUNK_TILES

    if is_dxt1:
        ep_grid = np.empty((nf, pby, pbx), dtype=np.uint32)
        sl_grid = np.empty((nf, pby, pbx), dtype=np.uint32)
        tile_eps = [0, 0, 0, 0]
        for f in range(nf):  # faces follow each other in the level stream; deltas carry over
            for cy in range(cy_max):
                y0 = cy * 2
                xs = range(cx_max) if (cy & 1) == 0 else range(cx_max - 1, -1, -1)
                for cx in xs:
                    if ce_rem == 0:
                        ce_bits = dec(ce_dm)
                        ce_rem = 3
                    enc = ce_bits & 7
                    ce_bits >>= 3
                    ce_rem -= 1
                    nt, tmap = chunk_tiles[enc]
                    for ti in range(nt):
                        prev_cep = (prev_cep + dec(cep_dm)) % cep_num
                        tile_eps[ti] = prev_cep
                    x0 = cx * 2
                    ep_grid[f, y0, x0] = tile_eps[tmap[0]]
                    ep_grid[f, y0, x0 + 1] = tile_eps[tmap[1]]
                    ep_grid[f, y0 + 1, x0] = tile_eps[tmap[2]]
                    ep_grid[f, y0 + 1, x0 + 1] = tile_eps[tmap[3]]

                    # Selector indices are delta-coded against the previous block (crnlib crnd_unpack_dxt1)
                    for sy, sx in ((0, 0), (0, 1), (1, 0), (1, 1)):
                        prev_csl = (prev_csl + dec(csl_dm)) % csl_num
                        sl_grid[f, y0 + sy, x0 + sx] = prev_csl

        ep_idx = ep_grid[:, :by, :bx].ravel()
        sl_idx = sl_grid[:, :by, :bx].ravel()
        blocks = np.empty((nf * by * bx, 2), dtype="<u4")
        blocks[:, 0] = color_ep[ep_idx]
        blocks[:, 1] = color_sl[sl_idx]
        dxt_bytes = blocks.tobytes()

    elif is_dxt5:
        aep_grid = np.empty((nf, pby, pbx), dtype=np.uint32)
        cep_grid = np.empty((nf, pby, pbx), dtype=np.uint32)
        asl_grid = np.empty((nf, pby, pbx), dtype=np.uint32)
        csl_grid = np.empty((nf, pby, pbx), dtype=np.uint32)
        a_eps = [0, 0, 0, 0]
        c_eps = [0, 0, 0, 0]
        for f in range(nf):  # faces follow each other in the level stream; deltas carry over
            for cy in range(cy_max):
                y0 = cy * 2
                xs = range(cx_max) if (cy & 1) == 0 else range(cx_max - 1, -1, -1)
                for cx in xs:
                    if ce_rem == 0:
                        ce_bits = dec(ce_dm)
                        ce_rem = 3
                    enc = ce_bits & 7
                    ce_bits >>= 3
                    ce_rem -= 1
                    nt, tmap = chunk_tiles[enc]
                    for ti in range(nt):
                        prev_aep = (prev_aep + dec(aep_dm)) % aep_num
                        a_eps[ti] = prev_aep
                    for ti in range(nt):
                        prev_cep = (prev_cep + dec(cep_dm)) % cep_num
                        c_eps[ti] = prev_cep
                    x0 = cx * 2
                    aep_grid[f, y0, x0] = a_eps[tmap[0]]
                    aep_grid[f, y0, x0 + 1] = a_eps[tmap[1]]
                    aep_grid[f, y0 + 1, x0] = a_eps[tmap[2]]
                    aep_grid[f, y0 + 1, x0 + 1] = a_eps[tmap[3]]

                    cep_grid[f, y0, x0] = c_eps[tmap[0]]
                    cep_grid[f, y0, x0 + 1] = c_eps[tmap[1]]
                    cep_grid[f, y0 + 1, x0] = c_eps[tmap[2]]
                    cep_grid[f, y0 + 1, x0 + 1] = c_eps[tmap[3]]

                    for sy, sx in ((0, 0), (0, 1), (1, 0), (1, 1)):
                        prev_asl = (prev_asl + dec(asl_dm)) % asl_num
                        asl_grid[f, y0 + sy, x0 + sx] = prev_asl
                        prev_csl = (prev_csl + dec(csl_dm)) % csl_num
                        csl_grid[f, y0 + sy, x0 + sx] = prev_csl

        nblocks = nf * by * bx
        out_u8 = np.empty((nblocks, 16), dtype=np.uint8)
        out_u8[:, 0:2] = alpha_ep[aep_grid[:, :by, :bx].ravel()].view(np.uint8).reshape(nblocks, 2)
        out_u8[:, 2:8] = alpha_sl[asl_grid[:, :by, :bx].ravel()]
        out_u8[:, 8:12] = color_ep[cep_grid[:, :by, :bx].ravel()].view(np.uint8).reshape(nblocks, 4)
        out_u8[:, 12:16] = color_sl[csl_grid[:, :by, :bx].ravel()].view(np.uint8).reshape(nblocks, 4)
        dxt_bytes = out_u8.tobytes()

    elif is_dxn:
        a0_ep = np.empty((nf, pby, pbx), dtype=np.uint32)
        a1_ep = np.empty((nf, pby, pbx), dtype=np.uint32)
        a0_sl = np.empty((nf, pby, pbx), dtype=np.uint32)
        a1_sl = np.empty((nf, pby, pbx), dtype=np.uint32)
        e0 = [0, 0, 0, 0]
        e1 = [0, 0, 0, 0]
        for f in range(nf):  # faces follow each other in the level stream; deltas carry over
            for cy in range(cy_max):
                y0 = cy * 2
                xs = range(cx_max) if (cy & 1) == 0 else range(cx_max - 1, -1, -1)
                for cx in xs:
                    if ce_rem == 0:
                        ce_bits = dec(ce_dm)
                        ce_rem = 3
                    enc = ce_bits & 7
                    ce_bits >>= 3
                    ce_rem -= 1
                    nt, tmap = chunk_tiles[enc]
                    for ti in range(nt):
                        prev_aep = (prev_aep + dec(aep_dm)) % aep_num
                        e0[ti] = prev_aep
                    for ti in range(nt):
                        prev_aep2 = (prev_aep2 + dec(aep_dm)) % aep_num
                        e1[ti] = prev_aep2
                    x0 = cx * 2
                    a0_ep[f, y0, x0], a0_ep[f, y0, x0 + 1], a0_ep[f, y0 + 1, x0], a0_ep[f, y0 + 1, x0 + 1] = (
                        e0[tmap[0]], e0[tmap[1]], e0[tmap[2]], e0[tmap[3]]
                    )
                    a1_ep[f, y0, x0], a1_ep[f, y0, x0 + 1], a1_ep[f, y0 + 1, x0], a1_ep[f, y0 + 1, x0 + 1] = (
                        e1[tmap[0]], e1[tmap[1]], e1[tmap[2]], e1[tmap[3]]
                    )
                    for sy, sx in ((0, 0), (0, 1), (1, 0), (1, 1)):
                        prev_asl = (prev_asl + dec(asl_dm)) % asl_num
                        a0_sl[f, y0 + sy, x0 + sx] = prev_asl
                        prev_asl2 = (prev_asl2 + dec(asl_dm)) % asl_num
                        a1_sl[f, y0 + sy, x0 + sx] = prev_asl2

        nblocks = nf * by * bx
        out_u8 = np.empty((nblocks, 16), dtype=np.uint8)
        out_u8[:, 0:2] = alpha_ep[a0_ep[:, :by, :bx].ravel()].view(np.uint8).reshape(nblocks, 2)
        out_u8[:, 2:8] = alpha_sl[a0_sl[:, :by, :bx].ravel()]
        out_u8[:, 8:10] = alpha_ep[a1_ep[:, :by, :bx].ravel()].view(np.uint8).reshape(nblocks, 2)
        out_u8[:, 10:16] = alpha_sl[a1_sl[:, :by, :bx].ravel()]
        dxt_bytes = out_u8.tobytes()

    else:  # is_dxt5a
        a_ep_g = np.empty((nf, pby, pbx), dtype=np.uint32)
        a_sl_g = np.empty((nf, pby, pbx), dtype=np.uint32)
        eps = [0, 0, 0, 0]
        for f in range(nf):  # faces follow each other in the level stream; deltas carry over
            for cy in range(cy_max):
                y0 = cy * 2
                xs = range(cx_max) if (cy & 1) == 0 else range(cx_max - 1, -1, -1)
                for cx in xs:
                    if ce_rem == 0:
                        ce_bits = dec(ce_dm)
                        ce_rem = 3
                    enc = ce_bits & 7
                    ce_bits >>= 3
                    ce_rem -= 1
                    nt, tmap = chunk_tiles[enc]
                    for ti in range(nt):
                        prev_aep = (prev_aep + dec(aep_dm)) % aep_num
                        eps[ti] = prev_aep
                    x0 = cx * 2
                    a_ep_g[f, y0, x0], a_ep_g[f, y0, x0 + 1], a_ep_g[f, y0 + 1, x0], a_ep_g[f, y0 + 1, x0 + 1] = (
                        eps[tmap[0]], eps[tmap[1]], eps[tmap[2]], eps[tmap[3]]
                    )
                    for sy, sx in ((0, 0), (0, 1), (1, 0), (1, 1)):
                        prev_asl = (prev_asl + dec(asl_dm)) % asl_num
                        a_sl_g[f, y0 + sy, x0 + sx] = prev_asl

        nblocks = nf * by * bx
        out_u8 = np.empty((nblocks, 8), dtype=np.uint8)
        out_u8[:, 0:2] = alpha_ep[a_ep_g[:, :by, :bx].ravel()].view(np.uint8).reshape(nblocks, 2)
        out_u8[:, 2:8] = alpha_sl[a_sl_g[:, :by, :bx].ravel()]
        dxt_bytes = out_u8.tobytes()

    fourcc = _FMT_TO_FOURCC[fmt]
    dds_hdr = _make_dds_header(w, h, fourcc, len(dxt_bytes) // nf, cube=nf == 6)
    return dds_hdr + dxt_bytes, w, h, fmt


def _try_external_crunch(raw: bytes, crunch_exe: str) -> Optional[bytes]:
    try:
        with tempfile.TemporaryDirectory() as tmp:
            in_p = os.path.join(tmp, "tex.crn")
            out_p = os.path.join(tmp, "tex.dds")
            with open(in_p, "wb") as f:
                f.write(raw)
            subprocess.run(
                [crunch_exe, "-file", in_p, "-out", out_p, "-fileformat", "dds", "-y"],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=30,
            )
            if os.path.isfile(out_p):
                with open(out_p, "rb") as f:
                    return f.read()
    except Exception:
        return None
    return None
