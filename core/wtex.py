"""STO .wtex and .htex texture decoder producing in-memory RGBA float32 arrays and DDS bytes."""

from __future__ import annotations

import io
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from .crn import CRN_FMT_DXT5_AGBR, CRN_FMT_DXT5_XGBR, CRN_FMT_DXT5_XGXR, transcode_crn_to_dds


@dataclass(slots=True)
class DecodedTexture:
    name: str
    width: int
    height: int
    rgba: np.ndarray        # (H, W, 4) float32 in [0.0, 1.0], top-down row order
    dds_bytes: bytes
    format_name: str
    is_normal_map: bool = False
    source_path: str = ""


def _reconstruct_normal_z(rgba: np.ndarray) -> np.ndarray:
    """Reconstruct tangent-space Z for STO DXT5nm / RG normal maps when B is unused."""
    # Check if Blue channel is near-constant (0 or 1) while Alpha carries X or Red/Green carry XY
    b_std = float(rgba[:, :, 2].std())
    a_std = float(rgba[:, :, 3].std())
    out = rgba.copy()
    if b_std < 0.02:
        if a_std > 0.02:
            # DXT5nm: X in Alpha, Y in Green
            x = out[:, :, 3] * 2.0 - 1.0
            y = out[:, :, 1] * 2.0 - 1.0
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


def _decode_dds_to_rgba(dds_bytes: bytes) -> np.ndarray:
    im = Image.open(io.BytesIO(dds_bytes))
    rgba_u8 = np.asarray(im.convert("RGBA"), dtype=np.uint8)
    return (rgba_u8.astype(np.float32) * (1.0 / 255.0))


def decode_texture_bytes(
    raw: bytes,
    name: str = "texture",
    *,
    source_path: str = "",
    crunch_exe: Optional[str] = None,
    reconstruct_normals: bool = True,
) -> DecodedTexture:
    """Decode an STO .wtex or .htex buffer directly in memory (zero disk temp files)."""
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
        dds_bytes, _w, _h, crn_fmt = transcode_crn_to_dds(payload, crunch_exe=crunch_exe)
        fourcc = dds_bytes[84:88].decode("latin1", errors="ignore")
        fmt_name = f"CRN:{fourcc}"
    else:
        raise ValueError(f"Unknown texture payload signature: {payload[:4].hex()}")

    rgba = _decode_dds_to_rgba(dds_bytes)
    h, w, _ = rgba.shape

    low_name = (source_path or name).lower()
    stem = low_name.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    is_norm = (
        stem.endswith(("_n", "_nx", "_norm", "_normal", "_nrm"))
        or crn_fmt in (CRN_FMT_DXT5_XGXR, CRN_FMT_DXT5_XGBR, CRN_FMT_DXT5_AGBR)
    )
    if reconstruct_normals and is_norm:
        rgba = _reconstruct_normal_z(rgba)

    return DecodedTexture(
        name=name,
        width=w,
        height=h,
        rgba=rgba,
        dds_bytes=dds_bytes,
        format_name=fmt_name,
        is_normal_map=is_norm,
        source_path=source_path,
    )


def decode_texture_file(filepath: str | Path, **kwargs: object) -> DecodedTexture:
    p = Path(filepath)
    with open(p, "rb") as f:
        return decode_texture_bytes(f.read(), name=p.stem, source_path=str(p), **kwargs)  # type: ignore[arg-type]
