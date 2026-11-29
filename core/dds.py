"""Pure NumPy DDS decoder (top mip level only) for the formats STO ships.

Inside Blender, textures are handed to Blender's own DDS loader as packed bytes (see
``blender_io/texture_loader.py``), so this decoder is the fallback and the path used outside Blender
(tests, tools). It covers everything found in the game's 113k textures: DXT1 / DXT3 / DXT5 (including
Crunch output), uncompressed RGB / RGBA / luminance / alpha with bit masks, and the DX10 header for
BC1-3 and RGBA8 / BGRA8. Volume textures decode as their first slice.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Tuple

import numpy as np

DDS_MAGIC = b"DDS "
DDS_HEADER_SIZE = 128  # magic + 124-byte header
DX10_HEADER_SIZE = 20

_DDPF_ALPHAPIXELS = 0x1
_DDPF_ALPHA = 0x2
_DDPF_FOURCC = 0x4
_DDPF_RGB = 0x40
_DDPF_LUMINANCE = 0x20000

# DXGI_FORMAT values of the DX10 header that map onto a legacy layout.
_DXGI_BC = {70: "DXT1", 71: "DXT1", 72: "DXT1", 73: "DXT3", 74: "DXT3", 75: "DXT3", 76: "DXT5", 77: "DXT5", 78: "DXT5"}
_DXGI_RGBA8 = {27, 28, 29, 30}  # R8G8B8A8
_DXGI_BGRA8 = {87, 90, 91}  # B8G8R8A8
_DXGI_BGRX8 = {88, 92, 93}  # B8G8R8X8


@dataclass(slots=True)
class DdsInfo:
    width: int
    height: int
    fourcc: str  # "DXT1", "DXT3", "DXT5" or "" for uncompressed
    data_offset: int
    bit_count: int = 0
    masks: Tuple[int, int, int, int] = (0, 0, 0, 0)  # R, G, B, A
    flags: int = 0
    dxgi: int = 0


def parse_dds_header(dds: bytes) -> DdsInfo:
    if len(dds) < DDS_HEADER_SIZE or dds[:4] != DDS_MAGIC:
        raise ValueError("Not a DDS file")
    height, width = struct.unpack_from("<2I", dds, 12)
    pf_flags = struct.unpack_from("<I", dds, 80)[0]
    fourcc = dds[84:88]
    bit_count = struct.unpack_from("<I", dds, 88)[0]
    masks = struct.unpack_from("<4I", dds, 92)
    if pf_flags & _DDPF_FOURCC:
        if fourcc == b"DX10":
            dxgi = struct.unpack_from("<I", dds, DDS_HEADER_SIZE)[0]
            off = DDS_HEADER_SIZE + DX10_HEADER_SIZE
            if dxgi in _DXGI_BC:
                return DdsInfo(width, height, _DXGI_BC[dxgi], off, dxgi=dxgi)
            if dxgi in _DXGI_RGBA8:
                return DdsInfo(width, height, "", off, 32, (0xFF, 0xFF00, 0xFF0000, 0xFF000000), _DDPF_RGB | _DDPF_ALPHAPIXELS, dxgi)
            if dxgi in _DXGI_BGRA8 or dxgi in _DXGI_BGRX8:
                amask = 0xFF000000 if dxgi in _DXGI_BGRA8 else 0
                flags = _DDPF_RGB | (_DDPF_ALPHAPIXELS if amask else 0)
                return DdsInfo(width, height, "", off, 32, (0xFF0000, 0xFF00, 0xFF, amask), flags, dxgi)
            raise ValueError(f"Unsupported DX10 DXGI format {dxgi}")
        fcc = fourcc.decode("latin1")
        if fcc not in ("DXT1", "DXT2", "DXT3", "DXT4", "DXT5"):
            raise ValueError(f"Unsupported DDS FourCC {fcc!r}")
        fcc = {"DXT2": "DXT3", "DXT4": "DXT5"}.get(fcc, fcc)
        return DdsInfo(width, height, fcc, DDS_HEADER_SIZE)
    if not pf_flags & (_DDPF_RGB | _DDPF_LUMINANCE | _DDPF_ALPHA) or bit_count not in (8, 16, 24, 32):
        raise ValueError(f"Unsupported DDS pixel format (flags 0x{pf_flags:x}, {bit_count} bpp)")
    return DdsInfo(width, height, "", DDS_HEADER_SIZE, bit_count, masks, pf_flags)


def dds_size(dds: bytes) -> Tuple[int, int]:
    """(width, height) of a DDS buffer."""
    if len(dds) < 20 or dds[:4] != DDS_MAGIC:
        raise ValueError("Not a DDS file")
    height, width = struct.unpack_from("<2I", dds, 12)
    return width, height


def decode_dds(dds: bytes) -> np.ndarray:
    """Decode the top mip level of a DDS buffer to RGBA float32 in [0, 1], top-down (H, W, 4)."""
    info = parse_dds_header(dds)
    w, h = info.width, info.height
    payload = memoryview(dds)[info.data_offset :]
    if info.fourcc:
        bw, bh = max(1, (w + 3) // 4), max(1, (h + 3) // 4)
        block_bytes = 8 if info.fourcc == "DXT1" else 16
        need = bw * bh * block_bytes
        if len(payload) < need:
            raise ValueError(f"DDS payload truncated ({len(payload)} < {need})")
        blocks = bytes(payload[:need])
        if info.fourcc == "DXT1":
            rgba = decode_bc1(blocks, bw * 4, bh * 4)
        elif info.fourcc == "DXT3":
            rgba = decode_bc2(blocks, bw * 4, bh * 4)
        else:
            rgba = decode_bc3(blocks, bw * 4, bh * 4)
        return np.ascontiguousarray(rgba[:h, :w])
    return _decode_uncompressed(payload, info)


_DDSCAPS2_CUBEMAP = 0x200


def _level_bytes(info: DdsInfo, w: int, h: int) -> int:
    if info.fourcc:
        return max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * (8 if info.fourcc == "DXT1" else 16)
    return w * h * (info.bit_count // 8)


def decode_dds_cube_faces(dds: bytes) -> list:
    """Top mip level of each cube face (``+X -X +Y -Y +Z -Z``), as RGBA float32 (H, W, 4) arrays.

    A DDS that is not a cube map gives a one-element list.
    """
    info = parse_dds_header(dds)
    caps2 = struct.unpack_from("<I", dds, 112)[0]
    if not caps2 & _DDSCAPS2_CUBEMAP:
        return [decode_dds(dds)]
    mips = max(1, struct.unpack_from("<I", dds, 28)[0])
    stride = 0
    w, h = info.width, info.height
    for _ in range(mips):
        stride += _level_bytes(info, w, h)
        w, h = max(1, w // 2), max(1, h // 2)
    header = dds[: info.data_offset]
    faces = []
    for f in range(6):
        start = info.data_offset + f * stride
        faces.append(decode_dds(header + dds[start : start + stride]))
    return faces


def cube_to_equirect(faces, width: int = 512) -> np.ndarray:
    """Resample D3D cube faces (``+X -X +Y -Y +Z -Z``) to an equirect image (H = W / 2, top row first).

    Directions follow Blender's Environment Texture (``u = atan2(y, -x) / 2π + 0.5``,
    ``v = atan2(z, hypot(x, y)) / π + 0.5``) in Blender space; a Blender direction ``(x, y, z)`` is the
    game direction ``(x, z, -y)`` (the inverse of the importer's ``(x, y, z) -> (x, -z, y)``).
    Nearest-texel sampling.
    """
    height = width // 2
    u = (np.arange(width, dtype=np.float32) + 0.5) / width
    v = 1.0 - (np.arange(height, dtype=np.float32) + 0.5) / height  # top row = up
    phi = (u - 0.5) * 2.0 * np.pi
    theta = (v - 0.5) * np.pi
    ct = np.cos(theta)[:, None]
    bx = -ct * np.cos(phi)[None, :]
    by = ct * np.sin(phi)[None, :]
    bz = np.broadcast_to(np.sin(theta)[:, None], bx.shape)
    gx, gy, gz = bx, bz, -by  # game direction
    ax, ay, az = np.abs(gx), np.abs(gy), np.abs(gz)
    face = np.where((ax >= ay) & (ax >= az), np.where(gx > 0, 0, 1), np.where(ay >= az, np.where(gy > 0, 2, 3), np.where(gz > 0, 4, 5)))
    ma = np.choose(face, [ax, ax, ay, ay, az, az])
    sc = np.choose(face, [-gz, gz, gx, gx, gx, -gx])
    tc = np.choose(face, [-gy, -gy, gz, -gz, -gy, -gy])
    s = (sc / ma + 1.0) * 0.5
    t = (tc / ma + 1.0) * 0.5
    out = np.empty((height, width, 4), dtype=np.float32)
    for f in range(6):
        m = face == f
        if not m.any():
            continue
        img = faces[f]
        fh, fw = img.shape[:2]
        xi = np.clip((s[m] * fw).astype(np.int64), 0, fw - 1)
        yi = np.clip((t[m] * fh).astype(np.int64), 0, fh - 1)
        out[m] = img[yi, xi]
    return out


# ---------------------------------------------------------------------------------------------
# Block-compressed formats (vectorized; one row of 4x4 blocks per axis)
# ---------------------------------------------------------------------------------------------


def _bc1_colours(blk: np.ndarray, force_four: bool) -> Tuple[np.ndarray, np.ndarray]:
    """Colour half of BC1/2/3 blocks -> (rgb (by, bx, 16, 3) float32 0..1, punch-through alpha (by, bx, 16))."""
    c0 = blk[..., 0].astype(np.int32)
    c1 = blk[..., 1].astype(np.int32)
    idx = blk[..., 2].astype(np.uint32) | (blk[..., 3].astype(np.uint32) << 16)

    def rgb565(c):
        r = ((c >> 11) & 31) * 255 // 31
        g = ((c >> 5) & 63) * 255 // 63
        b = (c & 31) * 255 // 31
        return np.stack([r, g, b], axis=-1).astype(np.float32)

    p0, p1 = rgb565(c0), rgb565(c1)
    four = np.ones_like(c0, dtype=bool) if force_four else (c0 > c1)
    four = four[..., None]
    p2 = np.where(four, (2 * p0 + p1) / 3.0, (p0 + p1) / 2.0)
    p3 = np.where(four, (p0 + 2 * p1) / 3.0, 0.0)
    pal = np.stack([p0, p1, p2, p3], axis=2)  # (by, bx, 4, 3)
    alpha_pal = np.ones(pal.shape[:3], dtype=np.float32)
    alpha_pal[..., 3] = np.where(four[..., 0], 1.0, 0.0)

    shifts = (np.arange(16, dtype=np.uint32) * 2).reshape(1, 1, 16)
    sel = ((idx[..., None] >> shifts) & 3).astype(np.intp)  # (by, bx, 16)
    rgb = np.take_along_axis(pal, sel[..., None].repeat(3, axis=-1), axis=2) / 255.0
    a = np.take_along_axis(alpha_pal, sel, axis=2)
    return rgb.astype(np.float32), a.astype(np.float32)


def _assemble(rgb: np.ndarray, a: np.ndarray, width: int, height: int) -> np.ndarray:
    by, bx = rgb.shape[:2]
    texels = np.concatenate([rgb, a[..., None]], axis=-1).reshape(by, bx, 4, 4, 4)
    return texels.transpose(0, 2, 1, 3, 4).reshape(height, width, 4).astype(np.float32)


def decode_bc1(payload: bytes, width: int, height: int) -> np.ndarray:
    """DXT1 / BC1 to RGBA float32, top-down. ``width``/``height`` are multiples of 4."""
    bx, by = width // 4, height // 4
    blk = np.frombuffer(payload, dtype="<u2", count=bx * by * 4).reshape(by, bx, 4)
    rgb, a = _bc1_colours(blk, force_four=False)
    return _assemble(rgb, a, width, height)


def decode_bc2(payload: bytes, width: int, height: int) -> np.ndarray:
    """DXT3 / BC2 (explicit 4-bit alpha) to RGBA float32, top-down."""
    bx, by = width // 4, height // 4
    raw = np.frombuffer(payload, dtype="<u2", count=bx * by * 8).reshape(by, bx, 8)
    rgb, _a = _bc1_colours(raw[..., 4:], force_four=True)
    a64 = np.frombuffer(payload, dtype="<u8", count=bx * by * 2).reshape(by, bx, 2)[..., 0]
    shifts = (np.arange(16, dtype=np.uint64) * 4).reshape(1, 1, 16)
    a = ((a64[..., None] >> shifts) & np.uint64(15)).astype(np.float32) / 15.0
    return _assemble(rgb, a, width, height)


def decode_bc3(payload: bytes, width: int, height: int) -> np.ndarray:
    """DXT5 / BC3 (interpolated alpha) to RGBA float32, top-down."""
    bx, by = width // 4, height // 4
    raw = np.frombuffer(payload, dtype=np.uint8, count=bx * by * 16).reshape(by, bx, 16)
    rgb, _a = _bc1_colours(raw[..., 8:].copy().view("<u2"), force_four=True)
    a0 = raw[..., 0].astype(np.float32)
    a1 = raw[..., 1].astype(np.float32)
    eight = (raw[..., 0] > raw[..., 1])[..., None]
    k = np.arange(1, 7, dtype=np.float32)
    interp8 = ((7 - k) * a0[..., None] + k * a1[..., None]) / 7.0  # codes 2..7
    k5 = np.arange(1, 5, dtype=np.float32)
    interp6 = ((5 - k5) * a0[..., None] + k5 * a1[..., None]) / 5.0  # codes 2..5
    interp6 = np.concatenate([interp6, np.zeros_like(a0)[..., None], np.full_like(a0, 255.0)[..., None]], axis=-1)
    pal = np.concatenate([a0[..., None], a1[..., None], np.where(eight, interp8, interp6)], axis=-1)  # (by, bx, 8)
    bits = np.zeros(raw.shape[:2], dtype=np.uint64)
    for i in range(6):
        bits |= raw[..., 2 + i].astype(np.uint64) << np.uint64(8 * i)
    shifts = (np.arange(16, dtype=np.uint64) * 3).reshape(1, 1, 16)
    sel = ((bits[..., None] >> shifts) & np.uint64(7)).astype(np.intp)
    a = np.take_along_axis(pal, sel, axis=2) / 255.0
    return _assemble(rgb, a.astype(np.float32), width, height)


# ---------------------------------------------------------------------------------------------
# Uncompressed
# ---------------------------------------------------------------------------------------------


def _channel(px: np.ndarray, mask: int) -> np.ndarray:
    if mask == 0:
        return None
    shift = (mask & -mask).bit_length() - 1
    maxv = mask >> shift
    return ((px >> np.uint32(shift)) & np.uint32(maxv)).astype(np.float32) / float(maxv)


def _decode_uncompressed(payload: memoryview, info: DdsInfo) -> np.ndarray:
    w, h, bpp = info.width, info.height, info.bit_count // 8
    need = w * h * bpp
    if len(payload) < need:
        raise ValueError(f"DDS payload truncated ({len(payload)} < {need})")
    raw = np.frombuffer(payload[:need], dtype=np.uint8).reshape(h * w, bpp)
    px = np.zeros(h * w, dtype=np.uint32)
    for i in range(bpp):
        px |= raw[:, i].astype(np.uint32) << np.uint32(8 * i)
    rm, gm, bm, am = info.masks
    out = np.ones((h * w, 4), dtype=np.float32)
    if info.flags & _DDPF_LUMINANCE:
        lum = _channel(px, rm or (1 << info.bit_count) - 1)
        out[:, 0] = out[:, 1] = out[:, 2] = lum
    elif info.flags & _DDPF_ALPHA and not info.flags & _DDPF_RGB:
        out[:, :3] = 0.0
        out[:, 3] = _channel(px, am or (1 << info.bit_count) - 1)
    else:
        for c, m in enumerate((rm, gm, bm)):
            ch = _channel(px, m)
            out[:, c] = 0.0 if ch is None else ch
    if info.flags & (_DDPF_ALPHAPIXELS | _DDPF_ALPHA) and am and not (info.flags & _DDPF_ALPHA and not info.flags & _DDPF_RGB):
        out[:, 3] = _channel(px, am)
    return out.reshape(h, w, 4)
