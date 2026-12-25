"""STO .wtex and .htex texture decoder producing DDS bytes and (optionally) RGBA float32 arrays.

Every STO texture ends up as a standard DDS buffer (Crunch streams are transcoded to DDS first).
Inside Blender the DDS bytes go straight to Blender's own loader (``decode_pixels=False``; see
``blender_io/texture_loader.py``). Outside Blender, ``core/dds.py`` decodes them with NumPy. No
Pillow is needed.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from .crn import CRN_FMT_DXT5_AGBR, CRN_FMT_DXT5_XGBR, CRN_FMT_DXT5_XGXR, transcode_crn_to_dds
from .dds import decode_dds, dds_size


@dataclass(slots=True)
class DecodedTexture:
    name: str
    width: int
    height: int
    rgba: Optional[np.ndarray]  # (H, W, 4) float32 in [0.0, 1.0], top-down; None until decoded
    dds_bytes: bytes
    format_name: str
    is_normal_map: bool = False
    source_path: str = ""
    reconstruct_normals: bool = True
    # The .wtex header's DXT5nm mark (X in alpha, Y in green); None for .htex and bare DDS.
    dxt5nm: Optional[bool] = None


# Header word 4, bits 24-26: the texture's storage format; 3 is DXT5nm. Over all 6,517 game normal
# maps this matches the texels exactly (R = B = 0 with X in alpha, or else RGB with Z in blue).
_WTEX_FORMAT_SHIFT = 24
_WTEX_FORMAT_MASK = 0x7
_WTEX_FORMAT_DXT5NM = 3


def wtex_header_dxt5nm(raw: bytes) -> Optional[bool]:
    """Whether a ``.wtex`` buffer is marked DXT5nm; None if it has no ``.wtex`` header.

    The engine sets a ``TextureNormalDXT5nm`` op's ``IsDXT5nm`` input from this mark: every material
    stores 1 there, also for the RGB normal maps (e.g. ``Common_FlatNormal_N``) it is used with.
    """
    if len(raw) < 20 or raw[:2] == b"Hx" or raw[:4] == b"DDS ":
        return None
    (hdr_sz,) = struct.unpack_from("<I", raw, 0)
    if hdr_sz < 20 or hdr_sz >= len(raw):
        return None
    (word4,) = struct.unpack_from("<I", raw, 16)
    return ((word4 >> _WTEX_FORMAT_SHIFT) & _WTEX_FORMAT_MASK) == _WTEX_FORMAT_DXT5NM


def _reconstruct_normal_z(rgba: np.ndarray, dxt5nm: Optional[bool] = None) -> np.ndarray:
    """Reconstruct tangent-space Z for STO DXT5nm / RG normal maps when B is unused.

    ``dxt5nm`` is the ``.wtex`` mark: True has X in alpha, False is a plain map whose stored vectors are
    used as they are (unless its blue is empty). Without a mark (None) the channels decide, which a
    nearly flat map can fool. Returns ``rgba`` itself (not a copy) when the map already carries a
    usable Z in Blue.
    """
    blue = rgba[:, :, 2]
    if dxt5nm is None:
        # Blue near-constant (0 or 1) means Alpha carries X (DXT5nm) or Red/Green carry XY.
        if float(blue.std()) >= 0.02:
            return rgba
        dxt5nm = float(rgba[:, :, 3].std()) > 0.02
    elif not dxt5nm and float(blue.mean()) > 0.1:
        return rgba
    out = rgba.copy()
    if dxt5nm:
        # DXT5nm: X in Alpha, Y in Green
        x = out[:, :, 3] * 2.0 - 1.0
    else:
        # RG normal map: X in Red, Y in Green
        x = out[:, :, 0] * 2.0 - 1.0
    y = out[:, :, 1] * 2.0 - 1.0
    z = np.sqrt(np.clip(1.0 - x * x - y * y, 0.0, 1.0))
    out[:, :, 0] = x * 0.5 + 0.5
    out[:, :, 1] = y * 0.5 + 0.5
    out[:, :, 2] = z * 0.5 + 0.5
    out[:, :, 3] = 1.0
    return out


def set_texture_pixels(tex: DecodedTexture, rgba: np.ndarray) -> bool:
    """Attach decoded top-down RGBA pixels to ``tex``, rebuilding normal-map Z where needed.

    Returns True when the pixels differ from the DDS content (a two-channel normal map got its Z
    rebuilt), so the image can no longer be loaded from the DDS bytes as-is.
    """
    rgba = np.asarray(rgba, dtype=np.float32)
    changed = False
    if tex.reconstruct_normals and tex.is_normal_map:
        fixed = _reconstruct_normal_z(rgba, tex.dxt5nm)
        changed = fixed is not rgba
        rgba = fixed
    tex.rgba = rgba
    tex.height, tex.width = rgba.shape[:2]
    return changed


def ensure_texture_pixels(tex: DecodedTexture) -> np.ndarray:
    """Decode ``tex.dds_bytes`` with NumPy if no pixels are attached yet."""
    if tex.rgba is None:
        set_texture_pixels(tex, decode_dds(tex.dds_bytes))
    return tex.rgba


def decode_texture_bytes(
    raw: bytes,
    name: str = "texture",
    *,
    source_path: str = "",
    crunch_exe: Optional[str] = None,
    reconstruct_normals: bool = True,
    decode_pixels: bool = True,
    all_faces: bool = False,
) -> DecodedTexture:
    """Decode an STO .wtex or .htex buffer in memory (no temp files) to DDS bytes.

    With ``decode_pixels`` the RGBA pixels are decoded too (NumPy, ``core/dds.py``); without it
    ``rgba`` stays None and the caller hands ``dds_bytes`` to Blender's DDS loader instead. With
    ``all_faces`` a Crunch cube map keeps all six faces in ``dds_bytes`` (``rgba`` is face 0).
    """
    if len(raw) < 16:
        raise ValueError(f"Texture buffer too small ({len(raw)} bytes)")

    crn_fmt = -1
    if raw[:2] == b"Hx" or raw[:4] == b"DDS ":
        # Direct .htex Crunch stream or raw DDS .htex texture
        payload = raw
    else:
        # .wtex container header: u32 hdr_size at offset 0
        (hdr_sz,) = struct.unpack_from("<I", raw, 0)
        if hdr_sz < 16 or hdr_sz >= len(raw):
            raise ValueError(f"Invalid WTEX header size {hdr_sz} (total={len(raw)})")
        payload = raw[hdr_sz:]

    if payload[:4] == b"DDS ":
        dds_bytes = payload
        fourcc = payload[84:88].decode("latin1", errors="ignore").strip("\x00")
        fmt_name = f"DDS:{fourcc or 'RGBA'}"
    elif payload[:2] == b"Hx":
        dds_bytes, _w, _h, crn_fmt = transcode_crn_to_dds(payload, crunch_exe=crunch_exe, all_faces=all_faces)
        fourcc = dds_bytes[84:88].decode("latin1", errors="ignore")
        fmt_name = f"CRN:{fourcc}"
    else:
        raise ValueError(f"Unknown texture payload signature: {payload[:4].hex()}")

    w, h = dds_size(dds_bytes)

    low_name = (source_path or name).lower()
    stem = low_name.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    is_norm = (
        stem.endswith(("_n", "_nx", "_norm", "_normal", "_nrm"))
        or crn_fmt in (CRN_FMT_DXT5_XGXR, CRN_FMT_DXT5_XGBR, CRN_FMT_DXT5_AGBR)
    )
    tex = DecodedTexture(
        name=name,
        width=w,
        height=h,
        rgba=None,
        dds_bytes=dds_bytes,
        format_name=fmt_name,
        is_normal_map=is_norm,
        source_path=source_path,
        reconstruct_normals=reconstruct_normals,
        dxt5nm=wtex_header_dxt5nm(raw),
    )
    if decode_pixels:
        ensure_texture_pixels(tex)
    return tex


def decode_texture_file(filepath: str | Path, **kwargs: object) -> DecodedTexture:
    p = Path(filepath)
    with open(p, "rb") as f:
        return decode_texture_bytes(f.read(), name=p.stem, source_path=str(p), **kwargs)  # type: ignore[arg-type]
