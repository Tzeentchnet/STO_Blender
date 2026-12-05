"""DDS / texture decoding without Pillow: synthetic NumPy decoder tests plus live checks."""

from __future__ import annotations

import ast
import struct
from pathlib import Path

import numpy as np
import pytest

from STO_Blender.core.dds import decode_bc1, decode_dds, dds_size, parse_dds_header
from STO_Blender.core.hogg import StoVfs, autodetect_piggs_dir
from STO_Blender.core.mset import unpack_packdata_block
from STO_Blender.core.wtex import (
    DecodedTexture,
    decode_texture_bytes,
    ensure_texture_pixels,
    set_texture_pixels,
    wtex_header_dxt5nm,
)

PIGGS_DIR = autodetect_piggs_dir()
ADDON_ROOT = Path(__file__).resolve().parents[1]


def _dds(width, height, payload, *, fourcc=b"", bit_count=0, masks=(0, 0, 0, 0), flags=None, dxgi=None):
    """Build a minimal DDS file around ``payload``."""
    hdr = bytearray(128)
    hdr[:4] = b"DDS "
    struct.pack_into("<2I", hdr, 4, 124, 0x1007)
    struct.pack_into("<2I", hdr, 12, height, width)
    struct.pack_into("<I", hdr, 76, 32)
    if fourcc:
        struct.pack_into("<I", hdr, 80, 0x4 if flags is None else flags)
        hdr[84:88] = fourcc
    else:
        struct.pack_into("<I", hdr, 80, flags)
        struct.pack_into("<5I", hdr, 88, bit_count, *masks)
    extra = b""
    if dxgi is not None:
        extra = struct.pack("<5I", dxgi, 3, 0, 1, 0)
    return bytes(hdr) + extra + payload


def _bc1_block():
    # color0 = red, color1 = blue (4-colour mode); rows use codes 0, 1, 2, 3.
    idx = 0
    for row, code in enumerate((0, 1, 2, 3)):
        for col in range(4):
            idx |= code << (2 * (row * 4 + col))
    return struct.pack("<HHI", 0xF800, 0x001F, idx)


def test_core_texture_code_does_not_import_pillow():
    for py in (ADDON_ROOT / "core").glob("*.py"):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            assert not any(n == "PIL" or n.startswith("PIL.") for n in names), f"{py.name} imports Pillow"


def test_bc1_dds_and_header():
    dds = _dds(4, 4, _bc1_block(), fourcc=b"DXT1")
    assert dds_size(dds) == (4, 4)
    info = parse_dds_header(dds)
    assert info.fourcc == "DXT1" and info.data_offset == 128
    rgba = decode_dds(dds)
    assert rgba.shape == (4, 4, 4) and rgba.dtype == np.float32
    assert np.allclose(rgba[0, 0], (1, 0, 0, 1))
    assert np.allclose(rgba[1, 2], (0, 0, 1, 1))
    assert np.allclose(rgba[2, 1], (2 / 3, 0, 1 / 3, 1), atol=1e-3)
    assert np.allclose(decode_bc1(_bc1_block(), 4, 4), rgba)


def test_bc1_punch_through_alpha_and_dx10_header():
    # color0 <= color1 selects 3-colour mode: code 3 is transparent black.
    blk = struct.pack("<HHI", 0x001F, 0xF800, 0xFFFFFFFF)
    rgba = decode_dds(_dds(4, 4, blk, fourcc=b"DX10", dxgi=71))
    assert np.allclose(rgba[..., 3], 0.0) and np.allclose(rgba[..., :3], 0.0)


def test_bc3_interpolated_alpha():
    # alpha0 = 255, alpha1 = 0 (8-alpha mode); every texel uses code 1 (= alpha1 = 0) except texel 0 (code 0).
    bits = 0
    for t in range(16):
        bits |= (0 if t == 0 else 1) << (3 * t)
    block = bytes([255, 0]) + bits.to_bytes(6, "little") + _bc1_block()
    rgba = decode_dds(_dds(4, 4, block, fourcc=b"DXT5"))
    assert rgba[0, 0, 3] == pytest.approx(1.0)
    assert np.allclose(rgba.reshape(-1, 4)[1:, 3], 0.0)
    assert np.allclose(rgba[0, 0, :3], (1, 0, 0))
    # 6-alpha mode (alpha0 <= alpha1): code 6 = 0, code 7 = 255.
    bits = sum((6 if t % 2 else 7) << (3 * t) for t in range(16))
    block = bytes([10, 200]) + bits.to_bytes(6, "little") + _bc1_block()
    a = decode_dds(_dds(4, 4, block, fourcc=b"DXT5"))[..., 3].ravel()
    assert np.allclose(a[0::2], 1.0) and np.allclose(a[1::2], 0.0)


def test_bc2_explicit_alpha():
    alpha = sum((t % 16) << (4 * t) for t in range(16)).to_bytes(8, "little")
    rgba = decode_dds(_dds(4, 4, alpha + _bc1_block(), fourcc=b"DXT3"))
    assert np.allclose(rgba.reshape(-1, 4)[:, 3], np.arange(16) / 15.0)


def test_uncompressed_bgr_bgra_luminance_and_alpha():
    bgr = bytes([10, 20, 30] * 4)  # B, G, R
    rgba = decode_dds(_dds(2, 2, bgr, bit_count=24, masks=(0xFF0000, 0xFF00, 0xFF, 0), flags=0x40))
    assert np.allclose(rgba[0, 0], (30 / 255, 20 / 255, 10 / 255, 1.0))
    bgra = bytes([10, 20, 30, 128] * 4)
    rgba = decode_dds(_dds(2, 2, bgra, bit_count=32, masks=(0xFF0000, 0xFF00, 0xFF, 0xFF000000), flags=0x41))
    assert np.allclose(rgba[1, 1], (30 / 255, 20 / 255, 10 / 255, 128 / 255))
    lum = decode_dds(_dds(2, 1, bytes([0, 255]), bit_count=8, masks=(0xFF, 0, 0, 0), flags=0x20000))
    assert np.allclose(lum[0, 1], (1, 1, 1, 1)) and np.allclose(lum[0, 0], (0, 0, 0, 1))
    # STO font atlases: 8-bit alpha-only (flags 0x2), which Pillow cannot open.
    alpha = decode_dds(_dds(2, 1, bytes([0, 51]), bit_count=8, masks=(0, 0, 0, 0xFF), flags=0x2))
    assert np.allclose(alpha[0, 1], (0, 0, 0, 0.2))


def test_unsupported_dds_is_rejected():
    with pytest.raises(ValueError):
        decode_dds(_dds(4, 4, b"\0" * 16, fourcc=b"ATI2"))
    with pytest.raises(ValueError):
        decode_dds(b"not a dds")


def test_wtex_pixels_are_optional():
    dds = _dds(4, 4, _bc1_block(), fourcc=b"DXT1")
    wtex = struct.pack("<I", 16) + b"\0" * 12 + dds
    tex = decode_texture_bytes(wtex, name="Rock_D", decode_pixels=False)
    assert tex.rgba is None and (tex.width, tex.height) == (4, 4) and tex.format_name == "DDS:DXT1"
    assert ensure_texture_pixels(tex).shape == (4, 4, 4)
    full = decode_texture_bytes(wtex, name="Rock_D")
    assert np.allclose(full.rgba, tex.rgba)


def test_wtex_header_dxt5nm_mark():
    dds = _dds(4, 4, _bc1_block(), fourcc=b"DXT1")

    def wtex(word4):
        return struct.pack("<5I", 20, 0, 4, 4, word4) + dds

    assert wtex_header_dxt5nm(wtex(0x73800800)) is True  # format field (bits 24-26) = 3
    assert wtex_header_dxt5nm(wtex(0x33800800)) is True
    assert wtex_header_dxt5nm(wtex(0x01000800)) is False  # RGB normal map (Common_FlatNormal_N)
    assert wtex_header_dxt5nm(wtex(0x02008800)) is False
    assert wtex_header_dxt5nm(dds) is None  # bare DDS / .htex: no header
    assert decode_texture_bytes(wtex(0x73800800), decode_pixels=False).dxt5nm is True
    assert decode_texture_bytes(dds, decode_pixels=False).dxt5nm is None


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_live_wtex_dxt5nm_mark_matches_texels():
    vfs = StoVfs(PIGGS_DIR)
    try:
        for stem, want in (
            ("common_flatnormal_n", False),  # RGB (0.5, 0.5, 1), alpha 1: read as DXT5nm, X would be +1
            ("common_flatnormal_alpha_low_n", False),
            ("ship_aet_aetd1_type1_nx", True),
            ("c_head_aetherian_01_nx", True),
        ):
            path = vfs.resolve_texture_path(stem, prefer_htex=False)
            tex = decode_texture_bytes(vfs.read_bytes(path), source_path=path, reconstruct_normals=False)
            assert tex.dxt5nm is want, stem
            mean = tex.rgba.reshape(-1, 4).mean(0)
            if want:  # DXT5nm: X in alpha, Y in green, red and blue unused
                assert mean[0] < 0.05 and mean[2] < 0.05
            else:
                assert mean[2] > 0.9
    finally:
        vfs.close()


def test_set_texture_pixels_reports_rebuilt_normal_z():
    rg = np.zeros((4, 4, 4), dtype=np.float32)
    rg[..., 0] = np.linspace(0.3, 0.7, 4)[None, :]
    rg[..., 1] = 0.5
    rg[..., 3] = 1.0
    nrm = DecodedTexture(name="x_n", width=4, height=4, rgba=None, dds_bytes=b"", format_name="", is_normal_map=True)
    assert set_texture_pixels(nrm, rg) is True
    assert np.allclose(np.linalg.norm(nrm.rgba[..., :3] * 2 - 1, axis=2), 1.0, atol=1e-5)
    full = rg.copy()
    full[..., 2] = np.linspace(0.6, 1.0, 4)[:, None]  # Blue carries Z: nothing to rebuild
    nrm2 = DecodedTexture(name="y_n", width=4, height=4, rgba=None, dds_bytes=b"", format_name="", is_normal_map=True)
    assert set_texture_pixels(nrm2, full) is False
    assert nrm2.rgba is not None and np.array_equal(nrm2.rgba, full)


def test_integer_delta_streams_store_delta_minus_one():
    # Two vertices of RGBA colour: (10, 20, 30, 40) then (10, 21, 30, 39).
    # The packer writes (delta - 1) + 0x7F for 1-byte codes, for every integer stream.
    deltas = [10, 20, 30, 40, 0, 1, 0, -1]
    codes = 0
    for i in range(8):
        codes |= 1 << (2 * i)
    raw = codes.to_bytes(2, "little") + b"\0" + bytes(d - 1 + 0x7F for d in deltas)
    out = unpack_packdata_block(raw, len(raw), 2, 4, is_float=False, raw_dtype="u1")
    assert out.tolist() == [[10, 20, 30, 40], [10, 21, 30, 39]]


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_live_numpy_decoder_on_every_container_kind():
    vfs = StoVfs(PIGGS_DIR)
    try:
        samples = [
            ("Texture_Library/Weapons/Wep_Pvp_Rep_Pistol_01/Wep_Pvp_Rep_Pistol_01_L.Htex", "CRN:DXT1"),
            ("texture_library/costumes/Ships/Fed/Winpods/26th_Century/Ship_Fed_Nacelle_Glass_26C_D.wtex", "CRN:DXT5"),
            ("Texture_Library/Ui/Shipshots/Shipshot_Cruiser_Lt_Dsc_T6.Wtex", "DDS:DXT5"),
            ("texture_library/costumes/Ships/Fed/Winpods/26th_Century/Ship_Fed_Nacelle_Glass_26C_N.wtex", "DDS:RGBA"),
            ("texture_library/system/fonts/freesansbd.wtex", "DDS:RGBA"),
        ]
        for path, fmt in samples:
            tex = decode_texture_bytes(vfs.read_bytes(path), source_path=path, reconstruct_normals=False)
            assert tex.format_name == fmt
            assert tex.rgba.shape == (tex.height, tex.width, 4)
            assert 0.0 <= float(tex.rgba.min()) and float(tex.rgba.max()) <= 1.0
            assert float(tex.rgba.std()) > 0.01
    finally:
        vfs.close()


def test_cube_to_equirect_axes():
    from STO_Blender.core.dds import cube_to_equirect

    # One flat colour per D3D face (+X -X +Y -Y +Z -Z), encoded in red.
    faces = [np.full((4, 4, 4), (i / 10.0, 0.0, 0.0, 1.0), dtype=np.float32) for i in range(6)]
    eq = cube_to_equirect(faces, 64)
    assert eq.shape == (32, 64, 4)

    def face_at(u, v):  # Blender Environment Texture coordinates, v = 1 at the top row
        return round(float(eq[min(31, int((1.0 - v) * 32)), min(63, int(u * 64)), 0]) * 10)

    # Blender (x, y, z) is the game direction (x, z, -y): up (+Z) is the game's +Y face.
    assert face_at(0.3, 0.99) == 2 and face_at(0.3, 0.01) == 3
    assert face_at(0.999, 0.5) == 0  # Blender +X (u = 1) -> game +X
    assert face_at(0.5, 0.5) == 1  # Blender -X -> game -X
    assert face_at(0.75, 0.5) == 5  # Blender +Y -> game -Z
    assert face_at(0.25, 0.5) == 4  # Blender -Y -> game +Z


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_crunch_cube_map_all_faces():
    from STO_Blender.core.dds import decode_dds_cube_faces

    vfs = StoVfs(PIGGS_DIR)
    raw = vfs.read_bytes(vfs.resolve_texture_path("chrome_cube"))
    one = decode_texture_bytes(raw, "chrome_cube", decode_pixels=False)
    six = decode_texture_bytes(raw, "chrome_cube", decode_pixels=False, all_faces=True)
    faces = decode_dds_cube_faces(six.dds_bytes)
    assert len(faces) == 6 and len(decode_dds_cube_faces(one.dds_bytes)) == 1
    assert np.array_equal(faces[0], decode_dds(one.dds_bytes))
    assert all(f.shape == faces[0].shape for f in faces)
    assert len({round(float(f[..., :3].mean()), 3) for f in faces}) > 1  # distinct faces, not six copies
