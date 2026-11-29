# WTEX / HTEX Textures (`.wtex`, `.htex`)

**Parser:** [`core/wtex.py`](../../core/wtex.py) (`decode_texture_bytes`)
**Blender loader:** [`blender_io/texture_loader.py`](../../blender_io/texture_loader.py)
**Depends on:** [Crunch transcoder](crn.md), Pillow (DDS → RGBA)

STO textures come in two flavors:

* **`.wtex`**: the standard texture. It has a small Cryptic container header followed by the image payload.
* **`.htex`**: an optional **high-resolution** variant of the same texture stem. Its payload has no container header.

Both carry one of two payload types: a **DDS** file (`"DDS "` magic) or a **Crunch** stream (`"Hx"` magic). When an `.htex` exists, the importer uses it instead of the `.wtex` with the same stem. This is controlled by the *Prefer High-Res (.htex)* preference and `StoVfs.resolve_texture_path`.

## Container detection

```
if raw[0:2] == "Hx" or raw[0:4] == "DDS ":
    payload = raw                    # .htex: bare payload
else:
    hdr_size = u32 LE at offset 0    # .wtex container
    require 16 <= hdr_size < len(raw)
    payload = raw[hdr_size:]
```

The rest of the `.wtex` header (bytes `4 … hdr_size`) is **not interpreted**. Dimensions, format and flags are taken from the payload instead.

## Payload types

| Magic | Type | Handling |
|---|---|---|
| `DDS ` | Standard DirectDraw Surface | Passed directly to Pillow. Format name is `DDS:<FourCC>` (or `DDS:RGBA` for uncompressed). |
| `Hx` | Crunch (`.crn`) | Transcoded to an in-memory DXTn/BCn DDS by [`crn.py`](crn.md), then decoded by Pillow. Format name is `CRN:<FourCC>`. |

Any other signature raises `ValueError`.

Decoding produces `DecodedTexture.rgba`, a `(H, W, 4)` `float32` array in `[0, 1]` with rows top-down. The intermediate DDS bytes are kept in `dds_bytes`.

## Normal maps

A texture is treated as a normal map when **either** condition holds:

* its stem ends in `_n`, `_nx`, `_norm`, `_normal` or `_nrm`, or
* its Crunch format is a swizzled DXT5 normal layout (`DXT5_XGXR`, `DXT5_XGBR`, `DXT5_AGBR`).

STO normal maps usually store only X and Y. If the blue channel is nearly constant (std < 0.02), `_reconstruct_normal_z` rebuilds Z:

| Case | Detection | X source | Y source |
|---|---|---|---|
| DXT5nm | alpha varies (std > 0.02) | Alpha | Green |
| RG normal | alpha constant | Red | Green |

Then `z = sqrt(clamp(1 - x² - y², 0, 1))`. The output is written back as a standard `RGB = (x, y, z) × 0.5 + 0.5` tangent-space map with alpha 1.

## Loading into Blender

`create_blender_image` builds the image without writing temporary files:

1. Creates an 8-bit RGBA image with alpha.
2. Sets the alpha mode first. `STRAIGHT` when the material needs real opacity, otherwise `CHANNEL_PACKED`, because STO DXT5 alpha often holds gloss, not opacity. Then sets the colorspace (`sRGB` for diffuse/glow, `Non-Color` for data maps). **Both must be set before writing pixels.** Changing the colorspace afterwards resets the buffer in Blender 5.2.
3. Flips the rows to bottom-up and writes them with `pixels.foreach_set`.
4. Optionally packs the image into the `.blend` as PNG.

It also records channel statistics as custom properties. The material builder uses them to decide how to wire channels:

| Property | Meaning |
|---|---|
| `sto_has_gloss_alpha` | Alpha is authored (varies or isn't fully opaque), e.g. a DXT5 gloss map |
| `sto_has_lumi_g` | Green channel has data (luminance in packed `_E` maps) |
| `sto_has_alpha_b` | Blue channel varies (cut-out alpha in packed `_E` maps) |

Images are reused across imports by `sto_source_path` plus a version stamp (`_STO_IMAGE_VERSION`), and within one import by a session cache.

## Not implemented

The `.wtex` header fields, mip levels beyond 0, cubemaps and array textures are not implemented. Pillow is also not declared in the manifest. See the [Roadmap](../ROADMAP.md#textures-wtex--htex--crn).
