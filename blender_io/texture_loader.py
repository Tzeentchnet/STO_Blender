"""Blender 5.2 image loader for decoded STO textures, entirely in memory (no temp files).

Two paths:

* **Native DDS** (the normal case): the texture's DDS bytes are packed into a new Image and Blender's
  own DDS reader decodes them. Nothing is decoded or re-encoded in Python, and the .blend keeps the
  compact DDS (DXT1/DXT5) instead of a PNG. The pixels are read back once for the channel checks
  below. Covers every format STO uses (DXT1/3/5, uncompressed RGB/RGBA/L8/A8, DX10 BC1/RGBA8).
* **Generated** (fallback): when the pixels must change (two-channel normal maps get their Z rebuilt),
  Blender cannot read the DDS, or the caller passes pixels without DDS bytes, the RGBA array is
  written with ``foreach_set`` and packed as PNG.
"""

from __future__ import annotations

import re
from typing import Dict, Optional

import numpy as np

from ..core.dds import cube_to_equirect, decode_dds_cube_faces
from ..core.hogg import StoVfs
from ..core.wtex import (
    DecodedTexture,
    decode_texture_bytes,
    ensure_texture_pixels,
    set_texture_pixels,
    wtex_header_dxt5nm,
)


_STO_IMAGE_VERSION = 5
_UNSAFE_FILE_CHARS = re.compile(r"[^A-Za-z0-9_.-]+")


def _find_cached(bpy, cache_key: str, colorspace: str, use_alpha: bool, raw: bool = False):
    for existing in bpy.data.images:
        if (
            existing.get("sto_source_path") == cache_key
            and existing.get("sto_image_version") == _STO_IMAGE_VERSION
            and existing.get("sto_colorspace", colorspace) == colorspace
            and existing.get("sto_use_alpha", use_alpha) == use_alpha
            and bool(existing.get("sto_raw", False)) == raw
            and existing.get("sto_has_gloss_alpha") is not None
            and existing.get("sto_has_lumi_g") is not None
            and existing.get("sto_has_alpha_b") is not None
            and existing.get("sto_has_alpha") is not None
        ):
            return existing
    return None


def _set_alpha_and_colorspace(img, colorspace: str, use_alpha: bool) -> None:
    # STO DXT5 _D/_L textures often carry gloss/0.0 in Alpha; CHANNEL_PACKED prevents EEVEE
    # premultiply blackening.
    try:
        img.alpha_mode = "STRAIGHT" if use_alpha else "CHANNEL_PACKED"
    except AttributeError:
        pass
    try:
        img.colorspace_settings.name = colorspace
    except Exception:  # noqa: BLE001 - unknown colour space name in a custom OCIO config
        pass


def _native_dds_image(bpy, tex: DecodedTexture, colorspace: str, use_alpha: bool):
    """Pack the DDS bytes into a new Image and let Blender decode them.

    Returns ``(image, rgba)`` with ``rgba`` top-down float32, or ``(None, None)`` if Blender cannot
    read the DDS (for example volume textures).
    """
    img = bpy.data.images.new(name=tex.name, width=1, height=1, alpha=True)
    try:
        img.pack(data=tex.dds_bytes, data_len=len(tex.dds_bytes))
        img.source = "FILE"
        # Only used if the user unpacks the image: it then lands next to the .blend.
        img.filepath_raw = f"//textures/{_UNSAFE_FILE_CHARS.sub('_', tex.name) or 'texture'}.dds"
        _set_alpha_and_colorspace(img, colorspace, use_alpha)
        w, h = (int(v) for v in img.size)
        if w <= 0 or h <= 0:
            raise ValueError("Blender could not decode the DDS")
        px = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(px)
    except Exception:  # noqa: BLE001 - fall back to the NumPy decoder
        bpy.data.images.remove(img)
        return None, None
    return img, px.reshape(h, w, 4)[::-1]


def _generated_image(bpy, tex: DecodedTexture, colorspace: str, use_alpha: bool, pack_into_blend: bool):
    """Write ``tex.rgba`` into a new generated Image (and pack it as PNG)."""
    w, h = int(tex.width), int(tex.height)
    img = bpy.data.images.new(name=tex.name, width=w, height=h, alpha=True, float_buffer=False)
    # colorspace_settings.name and alpha_mode MUST be set before pixels.foreach_set:
    # changing colorspace on an unpacked generated image in Blender 5.2 resets the pixel
    # buffer to (0, 0, 0, 1) and clears is_dirty, causing img.pack() to be a no-op.
    _set_alpha_and_colorspace(img, colorspace, use_alpha)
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


def _tag_image(img, tex: DecodedTexture, cache_key: str, colorspace: str, use_alpha: bool) -> None:
    img["sto_source_path"] = cache_key
    img["sto_raw"] = not tex.reconstruct_normals
    img["sto_image_version"] = _STO_IMAGE_VERSION
    img["sto_format"] = tex.format_name
    img["sto_colorspace"] = colorspace
    img["sto_use_alpha"] = use_alpha
    # Detect authored gloss/reflection alpha (DXT5) vs constant opaque alpha (DXT1),
    # plus character _E packed channels (G = luminescence/glow, B = cutout alpha).
    g_chan = tex.rgba[:, :, 1]
    b_chan = tex.rgba[:, :, 2]
    a_chan = tex.rgba[:, :, 3]
    a_mean = float(a_chan.mean())
    img["sto_alpha_mean"] = a_mean
    # False: alpha is 1 everywhere (no alpha stored), so a material reading it is solid.
    img["sto_has_alpha"] = bool(float(a_chan.min()) < 0.98)
    img["sto_has_gloss_alpha"] = bool(float(a_chan.std()) > 0.01 or a_mean < 0.99)
    img["sto_has_lumi_g"] = bool(float(g_chan.max()) > 0.02)
    img["sto_has_alpha_b"] = bool(
        float(b_chan.max()) > 0.05 and (float(b_chan.std()) > 0.01 or float(b_chan.mean()) < 0.99)
    )


def create_blender_image(
    tex: DecodedTexture,
    *,
    colorspace: str = "sRGB",
    use_alpha: bool = False,
    pack_into_blend: bool = True,
    reuse_existing: bool = True,
):
    """Create (or reuse) a Blender Image for a decoded texture, without temp files.

    If ``tex`` has DDS bytes and no pixels yet (``decode_texture_bytes(..., decode_pixels=False)``),
    Blender decodes the DDS itself and the image stays packed as DDS whatever ``pack_into_blend``
    says (it has no file on disk to point at). Otherwise the pixels are written into a generated
    image, packed as PNG when ``pack_into_blend`` is set.
    """
    import bpy

    cache_key = tex.source_path or tex.name
    if reuse_existing and cache_key:
        existing = _find_cached(bpy, cache_key, colorspace, use_alpha, not tex.reconstruct_normals)
        if existing is not None:
            return existing

    img = None
    if tex.rgba is None and tex.dds_bytes:
        img, rgba = _native_dds_image(bpy, tex, colorspace, use_alpha)
        # A rebuilt normal-map Z means the DDS no longer holds the pixels we want.
        if img is not None and set_texture_pixels(tex, rgba):
            bpy.data.images.remove(img)
            img = None
    if img is None:
        ensure_texture_pixels(tex)
        img = _generated_image(bpy, tex, colorspace, use_alpha, pack_into_blend)

    _tag_image(img, tex, cache_key, colorspace, use_alpha)
    return img


def _sibling_wtex_dxt5nm(vfs: StoVfs, stem: str) -> Optional[bool]:
    """The DXT5nm mark of the ``.wtex`` an ``.htex`` upgrades (an ``.htex`` has no header)."""
    wtex_path = vfs.resolve_texture_path(stem, prefer_htex=False)
    if not wtex_path or not wtex_path.lower().endswith(".wtex"):
        return None
    try:
        return wtex_header_dxt5nm(vfs.read_bytes(wtex_path))
    except Exception:  # noqa: BLE001 - unreadable sibling: the material's own value is used
        return None


def load_vfs_texture(
    vfs: StoVfs,
    vfs_path: str,
    *,
    colorspace: str = "sRGB",
    use_alpha: bool = False,
    pack_into_blend: bool = True,
    crunch_exe: Optional[str] = None,
    session_cache: Optional[Dict[tuple, object]] = None,
    raw: bool = False,
):
    """Read, decode, and load a .wtex/.htex texture directly from StoVfs into Blender.

    ``raw`` keeps the texels exactly as stored: two-channel normal maps keep X in alpha (DXT5nm)
    instead of getting Z rebuilt. Shader-graph materials decode normals in nodes, as the game does.
    """
    key = (vfs_path.lower(), colorspace, use_alpha) + (("raw",) if raw else ())
    if session_cache is not None and key in session_cache:
        return session_cache[key]

    import bpy

    existing = _find_cached(bpy, vfs_path, colorspace, use_alpha, raw)  # before the slow decoding
    if existing is not None:
        if session_cache is not None:
            session_cache[key] = existing
        return existing

    data = vfs.read_bytes(vfs_path)
    stem = vfs_path.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0]
    tex = decode_texture_bytes(
        data,
        name=stem,
        source_path=vfs_path,
        crunch_exe=crunch_exe,
        decode_pixels=False,
        reconstruct_normals=not raw,
    )
    if tex.dxt5nm is None and vfs_path.lower().endswith(".htex"):
        tex.dxt5nm = _sibling_wtex_dxt5nm(vfs, stem)  # known before the pixels are looked at
    img = create_blender_image(
        tex,
        colorspace=colorspace,
        use_alpha=use_alpha,
        pack_into_blend=pack_into_blend,
    )
    if tex.dxt5nm is not None:
        img["sto_dxt5nm"] = tex.dxt5nm
    if session_cache is not None:
        session_cache[key] = img
    return img


def load_vfs_environment(
    vfs: StoVfs,
    vfs_path: str,
    *,
    pack_into_blend: bool = True,
    crunch_exe: Optional[str] = None,
    session_cache: Optional[Dict[tuple, object]] = None,
):
    """Load a reflection map: ``(image, "cube")`` for a cube map, ``(image, "sphere")`` otherwise.

    A cube map is resampled to an equirect image in Blender's world axes (``core/dds.py``,
    ``cube_to_equirect``) for an Environment Texture node. A sphere map is the plain 2D texture.
    Both load raw (Non-Color), like every shader-graph texture.
    """
    key = (vfs_path.lower(), "environment")
    if session_cache is not None and key in session_cache:
        return session_cache[key]

    data = vfs.read_bytes(vfs_path)
    stem = vfs_path.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0]
    tex = decode_texture_bytes(
        data, name=stem, source_path=vfs_path, crunch_exe=crunch_exe,
        decode_pixels=False, reconstruct_normals=False, all_faces=True,
    )
    faces = decode_dds_cube_faces(tex.dds_bytes)
    if len(faces) == 6:
        width = max(256, min(2048, 4 * faces[0].shape[1]))
        rgba = cube_to_equirect(faces, width)
        env = DecodedTexture(
            name=f"{stem}_equirect", width=width, height=width // 2, rgba=rgba, dds_bytes=b"",
            format_name="EQUIRECT", source_path=f"{vfs_path}#equirect", reconstruct_normals=False,
        )
        result = (create_blender_image(env, colorspace="Non-Color", pack_into_blend=pack_into_blend), "cube")
    else:
        flat = decode_texture_bytes(data, name=stem, source_path=vfs_path, crunch_exe=crunch_exe,
                                    decode_pixels=False, reconstruct_normals=False)
        result = (create_blender_image(flat, colorspace="Non-Color", pack_into_blend=pack_into_blend), "sphere")
    if session_cache is not None:
        session_cache[key] = result
    return result
