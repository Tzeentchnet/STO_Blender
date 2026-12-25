"""Live tests for STO .wtex, .htex, and pure-Python/NumPy Crunch (.crn) decoding."""

from __future__ import annotations

import time

import numpy as np
import pytest

from STO_Blender.core.crn import crc16_ccitt, parse_crn_header, transcode_crn_to_dds
from STO_Blender.core.hogg import StoVfs, autodetect_piggs_dir
from STO_Blender.core.wtex import decode_texture_bytes

PIGGS_DIR = autodetect_piggs_dir()


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_wtex_and_crn_decoding():
    vfs = StoVfs(PIGGS_DIR)
    try:
        samples = [
            # CRN DXT1 1024x1024
            ("Texture_Library/Weapons/Wep_Pvp_Rep_Pistol_01/Wep_Pvp_Rep_Pistol_01_L.Htex", 1024, 1024, "CRN:DXT1"),
            # CRN DXT5 1024x256
            ("Texture_Library/Weapons/Wep_Undine_Pistol_01/Wep_Undine_Pistol_Tubes_01_E.Htex", 1024, 256, "CRN:DXT5"),
            # CRN DXT5 2048x2048 (performance check!)
            ("Texture_Library/Weapons/Wep_Fed_Tr116_01/Wep_Fed_Tr116_S.Htex", 2048, 2048, "CRN:DXT5"),
            # DDS WTEX
            ("Texture_Library/Ui/Shipshots/Shipshot_Cruiser_Lt_Dsc_T6.Wtex", 132, 132, "DDS:DXT5"),
            # Ship CRN WTEX + DDS Normal WTEX + raw DDS .htex
            ("texture_library/costumes/Ships/Fed/Winpods/26th_Century/Ship_Fed_Nacelle_Glass_26C_D.wtex", 256, 256, "CRN:DXT5"),
            ("texture_library/costumes/Ships/Fed/Winpods/26th_Century/Ship_Fed_Nacelle_Glass_26C_N.wtex", 128, 128, "DDS:RGBA"),
            ("texture_library/costumes/Ships/Fed/Sovereign/Ship_Mat_Fed_Sovereign_2019_Type1_D.htex", 2048, 2048, "DDS:DXT5"),
        ]

        for path, exp_w, exp_h, exp_fmt in samples:
            raw = vfs.read_bytes(path)
            if raw[:2] == b"Hx":
                hdr = parse_crn_header(raw)
                assert crc16_ccitt(memoryview(raw)[6 : hdr.header_size]) == hdr.header_crc16
                assert crc16_ccitt(memoryview(raw)[hdr.header_size : hdr.header_size + hdr.data_size]) == hdr.data_crc16
                dds, cw, ch, _fmt = transcode_crn_to_dds(raw, verify_crc=True)
                assert dds[:4] == b"DDS "
                assert (cw, ch) == (exp_w, exp_h)

            t0 = time.perf_counter()
            tex = decode_texture_bytes(raw, source_path=path)
            dt = time.perf_counter() - t0
            assert (tex.width, tex.height) == (exp_w, exp_h)
            assert tex.format_name == exp_fmt
            assert tex.rgba.shape == (exp_h, exp_w, 4)
            assert tex.rgba.dtype == np.float32
            assert 0.0 <= float(tex.rgba.min()) and float(tex.rgba.max()) <= 1.0
            assert float(tex.rgba[:, :, :3].std()) > 0.01
            # Ensure 2K texture decodes quickly after bit_buf masking fix
            assert dt < 4.0, f"{path} took too long: {dt:.2f}s"

        # A plain RGB normal map (no DXT5nm mark in the header) keeps its stored vectors
        norm_tex = decode_texture_bytes(
            vfs.read_bytes("texture_library/costumes/Ships/Fed/Winpods/26th_Century/Ship_Fed_Nacelle_Glass_26C_N.wtex"),
            source_path="Ship_Fed_Nacelle_Glass_26C_N.wtex",
        )
        assert norm_tex.is_normal_map
        xyz = norm_tex.rgba[:, :, :3] * 2.0 - 1.0
        n_lens = np.linalg.norm(xyz, axis=2)
        assert norm_tex.dxt5nm is False
        assert np.allclose(n_lens, 1.0, atol=0.1)
    finally:
        vfs.close()


# SHA-256 of DXT block payloads produced by the reference crnlib decoder (texture2ddecoder.unpack_crunch on the
# same STO CRN data rewrapped in a standard crnlib header). Guards the delta-coded selector index decoding.
_CRNLIB_REFERENCE_SHA256 = {
    "texture_library/costumes/Avatars/Animals/Q_Body_TholianEV_01_D.htex": (
        "2b42bb0cc190e8346ba82a7e7543b54f522c1314e1bb8e552a53746cee4823a4"
    ),
    "texture_library/costumes/Avatars/Animals/Q_Body_TholianEV_01_S.htex": (
        "2f9af2a9da42b8a703655617ac5afa893fb4bca1d68ef50cb747ae481b20a2b4"
    ),
}


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_crn_transcode_matches_crnlib_reference():
    import hashlib

    vfs = StoVfs(PIGGS_DIR)
    try:
        for path, expected in _CRNLIB_REFERENCE_SHA256.items():
            dds, _w, _h, _fmt = transcode_crn_to_dds(vfs.read_bytes(path))
            assert hashlib.sha256(dds[128:]).hexdigest() == expected, path
    finally:
        vfs.close()


def test_normal_map_mark_decides_how_z_is_rebuilt():
    from STO_Blender.core.wtex import _reconstruct_normal_z

    # A nearly flat RGB normal map: its blue hardly varies, which must not be taken for "no Z stored".
    flat = np.ones((4, 4, 4), np.float32) * np.array([0.5, 0.5, 1.0, 1.0], np.float32)
    flat[0, 0, :2] = (0.6, 0.45)
    assert _reconstruct_normal_z(flat, False) is flat
    # DXT5nm: X is in alpha, red and blue are empty.
    packed = np.zeros((4, 4, 4), np.float32)
    packed[..., 1], packed[..., 3] = 0.5, 0.8
    out = _reconstruct_normal_z(packed, True)
    assert np.allclose(out[0, 0], (0.8, 0.5, 0.9, 1.0), atol=1e-6)
    # Marked plain but with an empty blue: two channels.
    rg = np.zeros((4, 4, 4), np.float32)
    rg[..., 0], rg[..., 1] = 0.8, 0.5
    assert np.allclose(_reconstruct_normal_z(rg, False)[0, 0], (0.8, 0.5, 0.9, 1.0), atol=1e-6)
