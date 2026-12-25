# Materials & Textures

**Shader graphs (default):** [`core/material_db.py`](../../core/material_db.py) (`MaterialDatabase`), schema [`core/material_schema.py`](../../core/material_schema.py), Blender side [`blender_io/shader_graph_builder.py`](../../blender_io/shader_graph_builder.py)
**Channel fallback:** [`core/materials.py`](../../core/materials.py) (`StoMaterialResolver`), [`blender_io/material_builder.py`](../../blender_io/material_builder.py)

STO materials are instances of **shader templates**: graphs of shader operations that the game compiles to HLSL. `Materials.Bin` stores both the templates and every material's values, and the client ships the source of every operation. The importer rebuilds each material from that data (**Game Shader Graphs**, on by default in the import options). Only when a material has no decodable graph, or the option is off, does it fall back to the approach in [Channel fallback](#channel-fallback): texture channels guessed from names, wired into a Principled BSDF.

## Shader templates and material values

`Materials.Bin` (see [`.Bin` databases](bin-databases.md#materialsbin)) holds:

* **671 shader templates**: the leading inline list of plain-binary `ShaderTemplate` structs. A template's `ShaderGraph` lists its operations (`Name`, `OperationType`, input edges `InputName ← SourceName.SourceOutputName` with a swizzle, `FixedInput` values), plus `Flags` and `Reflection`.
* **22,643 materials**: bit-packed `MaterialData` structs with `Template`, `OperationValue` (per op name: `InputName` → `FValue[]` floats or `SValue[]` texture names), `GfxFlags`, and `Fallback` templates for low settings (not used). 22,641 decode to their exact bit length. 22,640 resolve to a template; one names a template that is not shipped. (Counts on this page: Live patch `ST.374.20261101a.34`, December 2026.)

Both layouts come from the client's ParseTables, extracted with [`tools/gen_world_schema.py`](../../tools/gen_world_schema.py) (`materials` set). An unwritten element of a sparse float array is 0.

**Operations** are defined in `shaders/operations/<type>.op` and implemented in `shaders/d3d/ops/<type>.phl`, both plain text in the archives. A definition lists inputs (`Float n`, `Type`, `Default { Type …, Floats …, Strings … }`) and outputs. Materials use 132 op types, and all of them have a definition. An op input's value comes from, in order: an edge from another op, the **material's value**, the template's **fixed input**, the **`.op` default**. The engine supplies the `TexCoord0` / `TexCoord1` (UV maps), `Time` (seconds) and `Color0` defaults.

**Costume textures** swap names inside a graph. `Costumetexture.Bin` (`PCTextureDef`, 5,708 records) gives `OrigTexture → NewTexture` plus `ExtraTexture` pairs, for example `Default_Basediffuse_01_D → M_Head_Basic_Asian_02_D`. A **costume material** (`Costumematerial.Bin`, `PCMaterialDef`, 7,500 records) names the Materials.Bin material it draws (`Material`) and its default CTEXs (`DefaultPattern`, `DefaultDetail`, `DefaultSpecular`, `DefaultDiffuse`, `DefaultMovable`). When a CMAT and a Materials.Bin record share a name, the CMAT wins: CMAT `Ship_Fed_Gc_Type1a` draws material `Ship_Fed_Gc_Type1a_Nx`. CTEXs chosen by the costume are applied before the CMAT defaults. Props, prefabs and maps always mean the Materials.Bin record, so for them the CMAT is left out (`as_costume=False`). Otherwise the prop costume of a character in a uniform would show a Vedek robe: that is what CMAT `Character_Master_Fresnel_01` puts on by default.

### What a costume, prefab or map changes

`MaterialOverrides` holds the changes one user of a material makes to it. `graph()` applies them to a copy of the material's graph, and each different set becomes its own Blender material:

* **Texture swaps**, `(old, new)` pairs: Dyncostume parts, prefabs (swaps chain from the inner group outwards) and maps. A swap also catches an input the material leaves at the op's default texture. A map does not store pairs. It lists the textures a swapped subobject is drawn with, in the order the compiled shader binds them: the reflection texture first, then the texture inputs of every op the output uses, in template order (`MaterialGraph.shader_textures`). That order matches all 288 swapped draws on the 177 installed maps.
* **Named constants**: a value for the op of that name, from a costume part's sliders and colours or a prefab's `MaterialProperty` (`set_op_constant`).
* **Movable placement**: where a costume's scar or tattoo sits (`<op>_RovingTranslate` and `<op>_RovingRotateScale`).

See [`.Bin` databases](bin-databases.md#parts-schema-decoded) for where they are stored.

### Flags

The flag names are StaticDefine names read from the client:

| `ShaderGraph.Flags` | Value | | `MaterialData.GfxFlags` | Value |
|---|---|---|---|---|
| `HANDLES_COLOR_TINT` | 0x1 | | `DoubleSided` | 0x1 |
| `NoAlphaCutout` | 0x2 | | `NoTint` | 0x20 |
| `SpecularIgnoresAlpha` | 0x4 | | `Decal` | 0x200 |
| `HAS_TANGENT_BASIS` | 0x40 | | `Transparent` | 0x4000 |
| `AllowAlphaRef` | 0x100 | | `Additive` | 0x8000 |
| `AllowRefMIPBias` | 0x400 | | `Subtractive` | 0xC000 |
| `AlphaToCoverage` | 0x800 | | `BlendAdd` | 0x10000 |
| `Hair` | 0x1000 | | `Unlit` | 0x8000000 |

`ShaderGraph.Reflection`: 0 none, 1 simple, 2 cubemap, 3 cubemap array.

### The Output op and the lighting model

From `output.phl`, `output_inc.hlsl` and `lightingmodels/standard.lightingmodel`:

```
albedo           = LitColor
alpha            = step(AlphaRef, Alpha.w)    unless NoAlphaCutout, or OPAQUE (Alpha unconnected)
                 = saturate(Alpha.w)          with NoAlphaCutout
spec_color       = SpecularValue * SpecularColor
spec_power       = clamp(SpecularExponent * 128, 0.25, 128)                 Blinn-Phong
refl_weight      = saturate(ReflectionWeight * (1 - saturate(ReflectionAddPercent)))
refl_add_weight  = saturate(ReflectionWeight * saturate(ReflectionAddPercent))
albedo           = lerp(albedo, albedo * env, refl_weight)      (applied to ambient with USE_OLD_REFLECTION)
out = albedo * diffuse_light + spec_color * spec_light + refl_add_weight * env + ambient + UnlitColor
```

Normal maps: `TextureNormal` is `rangeExpand(rgb)`. `TextureNormalDXT5nm` with `IsDXT5nm = 1` is `dxt5nmExpand`: `xy = rangeExpand(texel.wy)`, `z = sqrt(saturate(1 − x² − y²))`, with alpha `AlphaIfDXT5nm`. `IsDXT5nm` is a hidden input the engine fills from the texture: every material stores 1 there, also for RGB normal maps such as `Common_FlatNormal_N`. The `.wtex` header marks DXT5nm maps (see [wtex-htex.md](wtex-htex.md)); an `.htex` takes the mark of its `.wtex`. Normals are applied in tangent space (`fromTangentSpace(tangent, binormal, normal, n)`).

Green is flipped for Blender. The binormals stored in the meshes run along +V of the game UVs, which is down the image (98.8% of 800k triangles in 150 retail `.mset` files). The normal maps match: a curl-free test on 285 retail maps found 222 DirectX style (green = slope down the image) and 16 OpenGL style. Blender's Normal Map node takes green along its bitangent, which is up the image. The importer flips image rows and V, but that leaves the channel values alone, so both material builders flip green (`NORMAL_FLIP_GREEN`). A height field integrated from a map and rendered as real geometry matches the flipped normal map, not the unflipped one.

`Color0` is the object colour times the vertex colour (`getColor0` in `vs_inc.hlsl`: `cbPerObject.color0 × vertex_color`). The object colour is "tint colour 0" (`color0.op`), which a costume, a prefab's tint or a map placement sets. Templates use `Color0` for vertex lighting, reflection masks and texture blends. Ship hulls carry mostly black vertex colours with baked glow near the nacelles.

### In Blender

`build_graph_material` walks the graph back from the `Output` op and turns each op into the nodes its `.phl` describes. Values are float4, held as a vector part and a scalar `w` part. They are built lazily and constant-folded, so a typical material has 40 to 110 nodes. The graph maths runs on raw texels, so every texture loads as **Non-Color** and **raw**: DXT5nm maps keep X in alpha, and Z is rebuilt in nodes. UV maths runs in game space, which is `(u, 1 − v)` of Blender's UV, and flips back at each texture sample.

| Output | Principled BSDF |
|---|---|
| `LitColor` | Base Color, through Gamma 2.2 |
| `UnlitColor` | Emission Color (Gamma 2.2), strength 1 |
| `Alpha` | Alpha. `step(AlphaRef)` cut-out (dithered). Soft (blended) for `Transparent` / `Additive` / `Decal` materials and for `NoAlphaCutout` templates, 3,084 of which have none of those flags. Unconnected, a constant ≥ `AlphaRef`, or alpha read from a texture that has none (`sto_has_alpha`): opaque |
| `SpecularValue × SpecularColor` | Specular IOR Level = value × brightest channel (1 = F0 0.08). Specular Tint = colour / brightest channel |
| `SpecularExponent` | Roughness = `(2 / (power + 2))^¼`, at least 0.3 |
| `refl_weight`, sky reflection | Metallic (reflection tinted by the albedo) |
| `refl_add_weight`, sky reflection | Coat at weight 1. Coat IOR = `(1 + √w) / (1 − √w)`, so its F0 equals the weight. Coat Roughness = `ReflectionMIPBias × 0.08` |
| `refl_weight` / `refl_add_weight`, the material's own map | `LitColor × lerp(1, env, refl_weight)` and `UnlitColor + env × refl_add_weight`, with `env = map × ReflectionColorMask` (below) |
| `Normal` | Normal Map (tangent space, `UVMap`), green flipped (see below) |
| `Additive` / `Unlit` materials | Emission only (additive adds a Transparent BSDF) |

> **Note: soft-alpha decals render Blended, not Dithered.** Ship window pods carry the `Decal` GfxFlag and a soft alpha gradient, as in the bridge glow of `Geo_Ship_Fed_Fc4_SaucerWinPods_Type2_2019` (material `Ship_Fed_Winpods_Typesovereign_2019`, template `Ship_Windows_Master_Template`). EEVEE's Dithered method draws partial alpha as a random per-pixel on/off pattern, so these glows looked grainy. The grain was worst in Material Preview and the viewport, which start at one sample. Blended draws the gradient smoothly, and it needs no sorting against the hull, because EEVEE draws Blended surfaces after the opaque ones and depth-tests them against those. EEVEE does sort Blended surfaces per object, not per face, so a decal overlapping another transparent object (glass, a shield bubble) could draw in the wrong order from some angles. Ships imported before this change keep Dithered: re-import them, or set *Material → Settings → Render Method* to **Blended**. Hard `AlphaRef` cut-outs still use Dithered, which is exact for 0/1 alpha.

Engine inputs:

* `Time` is a Value node driven by the frame and the scene's own frame rate (`frame * base / fps`), so `TexScrollScale`, `Scroll` and `TexCellScroll` materials animate, and keep their speed when the frame rate changes later.
* Reflection maps (`GetSkyReflectionSample` in `ps_inc.hlsl`). About 980 materials name a map of their own, which is used directly (`load_vfs_environment`):
  * **Cube maps** (`*_cube`, 76 maps): the Crunch transcoder keeps all six faces, and `cube_to_equirect` (`core/dds.py`) resamples them to an equirect image in Blender's axes. A Blender direction `(x, y, z)` is the game direction `(x, z, −y)`. An Environment Texture node samples it with the world-space Reflection vector.
  * **Sphere maps** (`*_spheremap`, 22 maps): the game samples `R_view.xy × (0.5, −0.5) + (0.5, −0.5)` with the view-space reflection vector. In Blender that is the camera-space Reflection vector at UV `0.5 + 0.5 × R.xy` (V flipped), like a matcap.
* `Oscillator`, `TexRotate` and `TimeGradient` inputs (`OscillatorValue`, `RotationMatrix`, `FadeValue`) are computed by the client on the CPU each frame (`setupDynamicConstants` in `gfxmaterialsopt.cpp`). The importer rebuilds them from the op's own inputs:
  * `Oscillator` = `Amplitude × sin(Time × Frequency + Phase)`. Many lights store `Amplitude 0`, which makes them steady.
  * `TexRotate`: angle = `RotationRate × Time` when the rate is not 0, else `Rotation × 2π`. `RotationMatrix = (cos·sx, −sin·sx, sin·sy, cos·sy)` with `Scale = (sx, sy)`.
  * `TimeGradient` follows the time of day `t` in hours. It rises over `Start → StartFade` and falls over `End → EndFade`; a fade end before its start wraps past midnight. Outside the fades it is 1 inside the span and 0 outside, and the result is `Minimum + (Maximum − Minimum) × g`. In Blender `t` is the scene custom property **`sto_time_of_day`** (0–24, default 0 = midnight, so night-time glows are on). A simple-expression driver reads it, so it works without Python auto-run. Change it under *Scene Properties → Custom Properties*.
* `Color0` is a `Color` attribute node times the object's colour (an Object Info node: *Object Properties → Viewport Display → Color*, white by default) times costume colour 0 when the costume supplies colours. Maps and prefabs put the game's object tint in the object colour, so one material serves every tint, and it can be changed there. `NoTint` materials take plain white instead. Using colour 0 alone, without the vertex colour, lit ship hulls at full strength through their `Vertex_Color × 2` vertex-lighting term. Meshes without a colour stream are imported with a white `Color` attribute, because the engine's `Color0` is white then: ship window pods (`Federation_Ship_01`, `LitColor = Diffuse × Color0`) would otherwise render black.
* Costume colours 1–3 replace the `ColorValue` ops named `Color1` … `Color3`. They are 8-bit and used unconverted, because the graph runs in gamma space.
* Skin templates get the skin colour as costume colour 0 and keep their own `Color1` – `Color3`.
* **Engine tint.** Templates without `HANDLES_COLOR_TINT` (most world, prop and glass templates) are tinted by the engine: `applyVertexColorTint` (`output_inc.hlsl`) multiplies `LitColor` and `UnlitColor` by `Color0`. The importer does the same, except for `NoTint` materials. A helmet visor (`Transparent_Fresnel_Reflect`) takes its part's colour 0 this way, and world meshes their vertex colours.
* Ships and characters pass each costume part's colours and CTEX choices. Both come from the decoded `PlayerCostume` parts (see [`.Bin` databases](bin-databases.md#parts-schema-decoded)). A ship's trim is the part's `PatternTexture` CTEX (e.g. `Trim_3_C`), which swaps the template's `TrimLink_C` tint map. The tint map's R/G/B pick `Color1` – `Color3`, and its alpha is the tint mask.

Each material keeps `sto_template`, `sto_graph_flags`, `sto_gfx_flags` and, when ops were approximated, `sto_approximated_ops` as custom properties.

**Approximations.** Screen-space and scene-dependent ops have no node equivalent:

* Depth fades take the scene behind as far away: `DepthFadeWeight` and `AlphaPlaneFade` give 1, `DepthFade` and `DepthFadeLog` give their `BackgroundColor` (`lerp(Foreground, Background, 1)`), `WaterDepthFade` gives `lerp(Foreground, Background, Scale)`. `CameraDist` gives 0.
* `FresnelTerm_Advanced` uses the geometry normal; `Sphericalcoordsvs` uses the camera-space normal.
* `ScreenTexCoord` (`getVPosNormalized`, 0..1 with the origin at the top left) is Blender's Window coordinate with V flipped, so textures sampled with it stay fixed to the screen or camera frame. `TextureProjection` adds `calcUVProjection(tangent, binormal, view) × Depth` (`(−T·V, −B·V)`, V towards the camera) to its texcoord, using the `UVMap` tangent. The game binormal runs along +V of the game UVs (measured on retail `.mset` binormals), which is `−cross(N, T)` in Blender. Blender exposes no bitangent sign, so on mirrored UV islands the vertical offset comes out reversed.
* **Colour behind the surface.** `Refract`, `RefractAndFade`, `ScreenColor`, `ScreenColor_TexCoord` and `ScreenColorBlurred` sample the screen. 920 materials use them (water, liquids, glass, refraction effects), mostly as unlit colour on an opaque surface. The importer builds the outputs twice, with the screen colour at 0 and at 1. In practice they are linear in it (`A + B × screen`), so the material is built from `A`, and a Transparent BSDF of colour `B` is added to its surface. Such materials render Blended, because the game draws them after the opaque scene, and carry `sto_screen_transparency`. The refraction offset (`WaterRefract`, the normal-based skew) is not reproduced by default: what is behind shows undistorted. With the **Refraction** import option, `B` goes to a Refraction BSDF (IOR 1.08, roughness 0.03) instead, so what is behind (such as interior hull pieces under a glass shell) shifts with the facets, close to the game's screen offset. Those materials render Dithered with ray-traced transmission and Slab thickness, and carry `sto_screen_refraction`. The import turns on the scene's EEVEE ray tracing, because without it the Refraction BSDF looks worse than blended transparency.
* `AtmosphericScatter_Space` (367 materials, planet atmospheres) gives its `UnlitColor`, or black: the scattering itself needs the game's sun and a 3D lookup texture. The atmosphere shell then shows only the soft edge its alpha gives it, and the planet under it stays visible.
* Deferred decals stay on their own mesh with the mesh's UVs. Parallax mapping uses the surface UVs. Shader functions (`functioncall`) pass each `x_In` on to `x_Out`.
* Any other op without a translation gives **0**, unless one of its inputs is clearly the same kind of value: `x_in` for `x_out`, a texcoord for a two-component output, or a connected colour-like input of the output's width (`GraphTranslator._unsupported`). 12 op types used by about 130 materials are left, mostly camera and sun directions.
* `TexCellScroll` shows frames without the cross-fade.
* The HSL and HSV adjustments of `ColorTint4HSL_*` / `ColorTint4HSV_*` (`tintHSLtoHSV` in `utils_inc.hlsl`) are built when their amounts are constants. Of the 502 materials with `ColorTint4HSL_Replace`, all but one feed zeros, which leaves the colour as it is and adds no nodes. The exception is `Avatar_Brg_Wristgun_Costumefx_01`.
* Reflections of the sky (`ReflectionTexture = 0_from_sky_file`, 7,760 materials) use Blender's world. Material maps ignore `ReflectionMIPBias` (no blur), and `HDRRangeDecompress` (a sky exposure factor) is taken as 1.

All 671 templates build headless in Blender 5.2 without errors (one material per template).

## Channel fallback

Used when a material has no decodable shader graph, or when **Game Shader Graphs** is off. The sections below describe it.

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

In the channel fallback, engine placeholders and helper maps are never resolved. (The shader graphs load them like any other texture.) These include `white`, `black`, `64x64white`, the `default_*` family (`default_n`, `default_diffuse_d`, `default_flatnormal_nx`, …), `trimlink_c`, `chrome_spheremap`, and any stem starting `trim_` or ending `_spheremap` / `_cubemap`. Textures under `/system/templates/` or `/avatars/defaults/` are also rejected.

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
| Normal | Normal texture → green flip → Normal Map node (tangent space). Z is already reconstructed at decode time ([WTEX](wtex-htex.md#normal-maps)). |
| Emission Color / Strength | Glow texture at strength 2.0, or base color × `_E`.G × 2 when the `_E` green channel is authored |
| Glass | Names containing `glass` (but not `winpod` / `hull`): Thin Wall, Transmission 0.25 |

Costume colors are 8-bit sRGB and are converted to linear before use.

## Not implemented

The channel fallback does not animate scrolling or use detail normals, and its constants were tuned by eye. The shader-graph path above covers those. Remaining material work is in the [Roadmap](../ROADMAP.md#materials).
