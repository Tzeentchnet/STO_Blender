# Materials & Textures

**Resolver:** [`core/materials.py`](../../core/materials.py) (`StoMaterialResolver`)
**Blender builder:** [`blender_io/material_builder.py`](../../blender_io/material_builder.py)

STO has no single material file format. A material is assembled from the **material name** in the `.mset`, the **costume records** in the `.Bin` databases, and **texture naming conventions**. This page describes how the resolver combines them into a `MaterialTextureSet`, and how that becomes a Blender Principled BSDF node tree.

## Texture channel suffixes

`classify_texture_channel` looks at a texture stem's suffix. Groups are checked in this order, and the first match wins:

| Channel | Suffixes | Blender use |
|---|---|---|
| normal | `_nx`, `_ns`, `_n`, `_norm`, `_normal`, `_nrm` | Normal Map (tangent space) → Normal |
| diffuse | `_d`, `_diff`, `_diffuse`, `_albedo`, `_color` | Base Color (sRGB) |
| tint | `_c` | Character color-tint mask (R/G/B select costume colors 1–3) |
| specular | `_s`, `_spec`, `_specular`, `_r`, `_rough`, `_gloss` | Specular Tint + roughness |
| glow | `_l`, `_g`, `_e`, `_emissive`, `_emit`, `_glow`, `_i`, `_illum` | Emission Color |
| mask | `_m`, `_mm`, `_mask` | Kept as an extra texture (not wired) |
| alpha | `_a`, `_alpha`, `_op`, `_opacity` | Alpha |
| extra | anything else | Kept as an extra texture (not wired) |

**Packed `_E` maps (character master shader).** On `character_master` materials, an `_E` texture is a **SpecEx/Lumi/Alpha** pack, not a glow map: **R** = gloss, **G** = luminance (emission strength), **B** = cut-out alpha.

### Ignored textures

Engine placeholders and helper maps are never resolved. These include `white`, `black`, `64x64white`, the `default_*` family (`default_n`, `default_diffuse_d`, `default_flatnormal_nx`, …), `trimlink_c`, `chrome_spheremap`, and any stem starting `trim_` or ending `_spheremap` / `_cubemap`. Textures under `/system/templates/` or `/avatars/defaults/` are also rejected.

### Placeholder material names

These `.mset` material names carry no information and trigger a [Costumegeometry](bin-databases.md#costumegeometrybin-cgeo) lookup: `""`, `default`, `white`, `black`, `gray`, `grey`, `material`, `none`, `unassigned`, `checker_grey_512`, `default_material`.

## Slot labels

In [`Materials.Bin`](bin-databases.md#materialsbin) string lists, a shader-parameter name comes before the texture assigned to it. The resolver maps these labels (case-insensitive) to channels:

| Label(s) | Channel |
|---|---|
| `DiffuseMap`, `Diffuse Map`, `Diffuse`, `Diffuse_Texture`, `Diffuse_And_Alpha` | diffuse |
| `NormalMap`, `Normal Map`, `NormallMap`, `TextureNormalDXT5nm`, `Normal_Reflection_Texture`, `BaseNormal` | normal |
| `SpecularMap`, `Specular Map`, `ColorSpecMap`, `Specular_Color_Texture` | specular |
| `Specex_Lumi_Alpha_Texture`, `Spec_Lumi_Alpha_Texture`, `ScrollMask_Lumi_Alpha_Texture` | specex_lumi_alpha |
| `Lumi`, `LumiMap`, `LumiMap_1/2`, `Lumi_1/2`, `Luminance Reflection`, `Luminosity_Texture`, `EmissiveMap`, `GlowMap` | glow |
| `AlphaMap`, `OpacityMap` | alpha |
| `TintColorMap`, `Tint Map`, `ColorTint_Texture` | tint |
| `ReflectionTexture`, `ColorSpec_Reflection_Map`, `Tesselation_Heightmap`, `Detainl_TextureNormal`, `Detail`, `OverallDetailNormal`, `RovingNormal`, `Anisotropic/Reflection Map` | ignored |

If a texture's own suffix gives a specific channel, the suffix wins. The slot label is only used when the suffix classifies the texture as `extra`.

## Resolution order

`resolve_material(mat_name, model_stem, model_name, material_override, preferred_ctexs)`:

1. **Pick the target material.**
   1. `material_override`, if it is not a placeholder. This comes from Playercostume / Objlib swaps / Dyncostume.
   2. Otherwise the `.mset` material name, if it is not a placeholder.
   3. Otherwise find the part's **CGEO** and use its default CMAT (see [CGEO](bin-databases.md#costumegeometrybin-cgeo)).
2. **Costumematerial chain** (`_populate_from_cmat`): Materials.Bin entries first (to set the shader kind and transparency), then the **preferred CTEXs** from the costume (probing sibling `_d` / `_nx` / `_n` stems), then the CMAT's own CTEXs ranked by name similarity, then any direct texture stems.
3. **Materials.Bin** (`_populate_from_materials_bin`) for the target name itself.
4. **Stem probing fallback:** for the target material, the raw name, the model stem and the model name (each with [name variants](bin-databases.md#costumegeometrybin-cgeo)), try `stem + {_d, _nx, _n, _ns, _s, _l, _g, _e, _c}` in the texture index.
5. If there is still no diffuse, use the tint (`_c`) texture as the diffuse.

Each channel is filled by the **first** texture found for it. Later candidates go to `extra_textures`. Texture stems resolve through `StoVfs.resolve_texture_path`, preferring `.htex` when enabled.

The resolved set is named after the target material, or `<model>_Mat` / `STO_Default` when there is none.

## Shader kinds

Set from the Materials.Bin template string (`[2]`) or the material name:

| Shader kind | Trigger | Blender treatment |
|---|---|---|
| `character_skin` | `character_skin` | Diffuse luminance × 2.6 → map-range → multiplied with the costume **skin color**. Defaults to roughness 0.52 when there is no spec. |
| `character_hair` | `hair_` in template, or `avatar_hair` in name | Diffuse lifted ×2.2 (clamped to 1.5) × costume color 0. Treated as transparent. |
| `character_master` | `character_master`, or a `Specex_Lumi_Alpha_Texture` slot | `_C` R/G/B mixes costume colors 0→1→2→3 into a tint. Diffuse lifted ×3.0 × tint. `_C` alpha (if authored) blends untinted diffuse back in. `_E` channels as above. |
| `translucent` | `translucent` (e.g. `Standard_Translucent_Veryhigh`) | Fresnel (Layer Weight *Facing*) → alpha 0.25 … 0.9, roughness 0.15. Small constant `*_Alpha` helper maps are moved out of the spec/alpha slots. |
| `multi_scroll` | `multi_scroll` | Base color also feeds emission at strength 0.6. The scrolling itself is not animated. |
| *(none)* | — | Standard PBR wiring |

**Transparency** is enabled when the shader kind is hair or translucent, or when the template or name contains any of `glass`, `holo`, `decal`, `transparent`, `cutout`, `additive`, `winpod`, `window`, `emblem`, `alpha`, `idname`, `idnumber` or `fleetlogo`. A `nocutout` / `noalphacutout` template disables it.

## Principled BSDF wiring

`build_blender_material` builds one node tree per resolved material. Materials that receive costume colors, skin colors or preferred CTEXs get a 6-character hash suffix so that variants don't collide. Materials are reused by name plus a version stamp (`_STO_MATERIAL_VERSION`).

| Input | Source |
|---|---|
| Base Color | Diffuse (tinted or skin-shaded for character shaders). Falls back to specular, then to neutral grey `(0.55, 0.55, 0.58)`. |
| Alpha | Explicit alpha texture, else `_E`.B when authored, else diffuse alpha (only when the material is transparent) |
| Specular Tint | Specular color, with Specular IOR Level 0.65 |
| Roughness | `1 − gloss`, mapped to 0.22 … 0.85/0.88. Gloss comes from specular alpha (if authored), else `_E`.R, else specular luminance. |
| Normal | Normal texture → Normal Map node (tangent space). Z is already reconstructed at decode time ([WTEX](wtex-htex.md#normal-maps)). |
| Emission Color / Strength | Glow texture at strength 2.0, or base color × `_E`.G × 2 when the `_E` green channel is authored |
| Glass | Names containing `glass` (but not `winpod` / `hull`): Thin Wall, Transmission 0.25 |

Costume colors are 8-bit sRGB and are converted to linear before use.

## Not implemented

Shader fidelity (scrolling, reflection cubemaps, detail normals, the Cryptic specular model), the many heuristic name lists and other material work are covered in the [Roadmap](../ROADMAP.md#materials).
