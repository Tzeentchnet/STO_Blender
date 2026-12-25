# WTEX / HTEX Textures (`.wtex`, `.htex`)

**Parser:** [`core/wtex.py`](../../core/wtex.py) (`decode_texture_bytes`), [`core/dds.py`](../../core/dds.py) (NumPy DDS decoder)
**Blender loader:** [`blender_io/texture_loader.py`](../../blender_io/texture_loader.py)
**Depends on:** [Crunch transcoder](crn.md). No Pillow: Blender decodes the DDS, with NumPy as the fallback.

STO textures come in two flavors:

* **`.wtex`**: the standard texture. It has a small Cryptic container header followed by the image payload.
* **`.htex`**: an optional **high-resolution** variant of the same texture stem. Its payload has no container header.

Both carry one of two payload types: a **DDS** file (`"DDS "` magic) or a **Crunch** stream (`"Hx"` magic). When an `.htex` exists, the importer uses it instead of the `.wtex` with the same stem. This is controlled by the *Prefer High-Res (.htex)* option (it starts at the add-on preference of that name) and `StoVfs.resolve_texture_path`.

## Container detection

```
if raw[0:2] == "Hx" or raw[0:4] == "DDS ":
    payload = raw                    # .htex: bare payload
else:
    hdr_size = u32 LE at offset 0    # .wtex container
    require 16 <= hdr_size < len(raw)
    payload = raw[hdr_size:]
```

Of the rest of the `.wtex` header (bytes `4 … hdr_size`) only one field is read: bits 24–26 of the u32 at offset 16 hold the texture's storage format, and **3 means DXT5nm** (X in alpha, Y in green, red and blue unused). Over all 6,517 game normal maps this matches the texels exactly; the shader-graph builder uses it for `TextureNormalDXT5nm`'s `IsDXT5nm` (`wtex_header_dxt5nm`). Dimensions and pixel format are taken from the payload.

## Payload types

| Magic | Type | Handling |
|---|---|---|
| `DDS ` | Standard DirectDraw Surface | Kept as-is. Format name is `DDS:<FourCC>` (or `DDS:RGBA` for uncompressed). |
| `Hx` | Crunch (`.crn`) | Transcoded to an in-memory DXTn DDS by [`crn.py`](crn.md). Format name is `CRN:<FourCC>`. |

Any other signature raises `ValueError` (two files in the game wrap a JPEG instead).

Every texture therefore ends up as DDS bytes in `DecodedTexture.dds_bytes`. The current patch has 113,558 textures. The formats were counted on an earlier one with 113,419:

| Format | Count | Notes |
|---|---|---|
| Uncompressed 24-bit / 32-bit RGB(A) | 33,576 / 11,247 | Mostly `_N` normal maps |
| Crunch → DXT5 / DXT1 | 27,383 / 23,179 | No other Crunch formats occur |
| DXT5 / DXT1 | 11,462 / 6,519 | |
| 8-bit alpha-only | 40 | Font atlases. Pillow cannot read these. |
| DX10 header (RGBA8, BC1, BC4) | 11 | Volume LUTs (`*_voltex`) and one banner. The 6 BC4 files are test height maps (`*_Pom_H`, `Test_Floor_H`); the NumPy decoder does not read them, Blender does |

`decode_pixels=True` (the default) also fills `DecodedTexture.rgba`, a `(H, W, 4)` `float32` array in `[0, 1]` with rows top-down, using the NumPy decoder in `core/dds.py`. It covers DXT1/3/5, masked uncompressed RGB/RGBA/luminance/alpha and the DX10 BC1–3 / RGBA8 / BGRA8 formats, top mip only, and the first slice of a volume texture. It matches Pillow to within 1/255 (BC rounding) on 500 random game textures. The Blender loader passes `decode_pixels=False`, which leaves `rgba` as `None` until Blender has decoded the image.

## Normal maps

A texture is treated as a normal map when **either** condition holds:

* its stem ends in `_n`, `_nx`, `_norm`, `_normal` or `_nrm`, or
* its Crunch format is a swizzled DXT5 normal layout (`DXT5_XGXR`, `DXT5_XGBR`, `DXT5_AGBR`).

STO normal maps usually store only X and Y, and `_reconstruct_normal_z` rebuilds Z. The [`.wtex` mark](#container-detection) decides where X is; an `.htex` takes the mark of its `.wtex`:

| Mark | X source | Y source |
|---|---|---|
| DXT5nm | Alpha | Green |
| anything else | the stored vector is used as it is, or Red and Green if Blue is empty | |
| no mark (a lone `.htex` or `.dds`) | decided by the channels: a Blue that varies (std ≥ 0.02) means a complete map; else Alpha if it varies, else Red | Green |

The channels alone are not enough, because a nearly flat map can look like either kind.

Then `z = sqrt(clamp(1 - x² - y², 0, 1))`. The output is written back as a standard `RGB = (x, y, z) × 0.5 + 0.5` tangent-space map with alpha 1. `set_texture_pixels` attaches pixels to a texture, applies this step, and reports whether the pixels changed.

## Loading into Blender

`create_blender_image` builds the image without writing temporary files. It uses one of two paths:

**Native DDS** (when the texture has DDS bytes and no pixels yet, the normal case):

1. Creates a 1×1 image, packs the DDS bytes into it (`img.pack(data=…)`), switches it to `source = 'FILE'` and gives it the path `//textures/<name>.dds`. That path is only used if the user unpacks the image. Blender's own DDS reader then decodes the packed bytes.
2. Sets the alpha mode and colorspace (see below).
3. Reads the pixels back once (`pixels.foreach_get`) for the channel statistics and the normal-map check. If Z has to be rebuilt, or Blender cannot read the file (volume textures), the image is removed and the generated path is used instead.

The `.blend` then stores the compact DDS (a DXT1 texture is 1/8 the size of its RGBA pixels), and no PNG is encoded. Uncompressed DDS is packed as-is, which is about twice the size of a PNG. For a 512 px `_Ns` normal map, native loading plus read-back takes 2 ms, against about 300 ms for the old path (Pillow decode, float conversion, PNG pack).

**Generated** (fallback, or when the caller passes `rgba` without DDS bytes):

1. Creates an 8-bit RGBA image with alpha.
2. Sets the alpha mode first. `STRAIGHT` when the material needs real opacity, otherwise `CHANNEL_PACKED`, because STO DXT5 alpha often holds gloss, not opacity. Then sets the colorspace (`sRGB` for diffuse/glow, `Non-Color` for data maps). **Both must be set before writing pixels.** Changing the colorspace afterwards resets the buffer of a generated image in Blender 5.2.
3. Flips the rows to bottom-up and writes them with `pixels.foreach_set`.
4. Optionally packs the image into the `.blend` as PNG.

Both paths record channel statistics as custom properties. The material builders use them to decide how to wire channels:

| Property | Meaning |
|---|---|
| `sto_has_gloss_alpha` | Alpha is authored (varies or isn't fully opaque), e.g. a DXT5 gloss map |
| `sto_has_lumi_g` | Green channel has data (luminance in packed `_E` maps) |
| `sto_has_alpha_b` | Blue channel varies (cut-out alpha in packed `_E` maps) |
| `sto_has_alpha` | Any alpha below 1. A material whose alpha comes from a texture without any is solid |
| `sto_dxt5nm` | The `.wtex` mark, when the texture has one |
| `sto_alpha_mean` | Mean alpha. The terrain shader uses it to pick its blend form (see [Terrain](terrain.md#shading-in-the-game)). |

Images are reused across imports by `sto_source_path` plus a version stamp (`_STO_IMAGE_VERSION`, now 5), and within one import by a session cache. The check comes before decoding, so importing the same textures again costs almost nothing.

## Cube maps

A Crunch cube map (header `faces = 6`) stores its faces one after another in each level's stream, with the delta-coding state carried across faces (as in crnlib). `transcode_crn_to_dds(..., all_faces=True)` (and `decode_texture_bytes(..., all_faces=True)`) writes all six as a DDS cube map (`DDSCAPS2_CUBEMAP`, faces `+X −X +Y −Y +Z −Z`). `decode_dds_cube_faces` reads them back. By default only face 0 is written, which is what every non-reflection use loads. Cube maps are 32 to 1,024 px per face.

## Not implemented

The other `.wtex` header fields, mip levels beyond 0 and array textures are not implemented. See the [Roadmap](../ROADMAP.md#textures-wtex--htex--crn).
