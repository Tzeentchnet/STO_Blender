"""Direct in-memory Blender 5.2 Image texture loader (foreach_set + CHANNEL_PACKED + PNG pack)."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from ..core.hogg import StoVfs
from ..core.wtex import DecodedTexture, decode_texture_bytes


_STO_IMAGE_VERSION = 3


def create_blender_image(
    tex: DecodedTexture,
    *,
    colorspace: str = "sRGB",
    use_alpha: bool = False,
    pack_into_blend: bool = True,
    reuse_existing: bool = True,
):
    """Create (or reuse) a Blender Image directly in memory using foreach_set."""
    import bpy

    cache_key = tex.source_path or tex.name
    if reuse_existing and cache_key:
        for existing in bpy.data.images:
            if (
                existing.get("sto_source_path") == cache_key
                and existing.get("sto_image_version") == _STO_IMAGE_VERSION
                and existing.get("sto_colorspace", colorspace) == colorspace
                and existing.get("sto_use_alpha", use_alpha) == use_alpha
                and existing.get("sto_has_gloss_alpha") is not None
                and existing.get("sto_has_lumi_g") is not None
                and existing.get("sto_has_alpha_b") is not None
            ):
                return existing

    w, h = int(tex.width), int(tex.height)
    img = bpy.data.images.new(name=tex.name, width=w, height=h, alpha=True, float_buffer=False)
    img["sto_source_path"] = cache_key
    img["sto_image_version"] = _STO_IMAGE_VERSION
    img["sto_format"] = tex.format_name
    img["sto_colorspace"] = colorspace
    img["sto_use_alpha"] = use_alpha
    # Detect authored gloss/reflection alpha (DXT5) vs constant opaque alpha (DXT1),
    # plus character _E packed channels (G = luminescence/glow, B = cutout alpha).
    g_chan = tex.rgba[:, :, 1]
    b_chan = tex.rgba[:, :, 2]
    a_chan = tex.rgba[:, :, 3]
    img["sto_has_gloss_alpha"] = bool(float(a_chan.std()) > 0.01 or float(a_chan.mean()) < 0.99)
    img["sto_has_lumi_g"] = bool(float(g_chan.max()) > 0.02)
    img["sto_has_alpha_b"] = bool(
        float(b_chan.max()) > 0.05 and (float(b_chan.std()) > 0.01 or float(b_chan.mean()) < 0.99)
    )

    # colorspace_settings.name and alpha_mode MUST be set before pixels.foreach_set:
    # changing colorspace on an unpacked generated image in Blender 5.2 resets the pixel
    # buffer to (0, 0, 0, 1) and clears is_dirty, causing img.pack() to be a no-op.
    # STO DXT5 _D/_L textures often carry gloss/0.0 in Alpha; prevent EEVEE premultiply blackening.
    try:
        img.alpha_mode = "STRAIGHT" if use_alpha else "CHANNEL_PACKED"
    except AttributeError:
        pass

    try:
        img.colorspace_settings.name = colorspace
    except Exception:
        pass

    if pack_into_blend:
        try:
            img.file_format = "PNG"
        except AttributeError:
            pass

    # Flip vertically for Blender's bottom-up image origin
    rgba_bottom_up = np.ascontiguousarray(tex.rgba[::-1], dtype=np.float32)
    img.pixels.foreach_set(rgba_bottom_up.ravel())
    img.update()

    if pack_into_blend:
        img.pack()

    return img


def load_vfs_texture(
    vfs: StoVfs,
    vfs_path: str,
    *,
    colorspace: str = "sRGB",
    use_alpha: bool = False,
    pack_into_blend: bool = True,
    crunch_exe: Optional[str] = None,
    session_cache: Optional[Dict[Tuple[str, str, bool], object]] = None,
):
    """Read, decode, and load a .wtex/.htex texture directly from StoVfs into Blender."""
    key = (vfs_path.lower(), colorspace, use_alpha)
    if session_cache is not None and key in session_cache:
        return session_cache[key]

    raw = vfs.read_bytes(vfs_path)
    stem = vfs_path.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0]
    tex = decode_texture_bytes(raw, name=stem, source_path=vfs_path, crunch_exe=crunch_exe)
    img = create_blender_image(
        tex,
        colorspace=colorspace,
        use_alpha=use_alpha,
        pack_into_blend=pack_into_blend,
    )
    if session_cache is not None:
        session_cache[key] = img
    return img
