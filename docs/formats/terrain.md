# Terrain (binned heightfield tiles)

**Parser:** [`core/terrain.py`](../../core/terrain.py)
**Builder:** [`blender_io/terrain_builder.py`](../../blender_io/terrain_builder.py), called from [`zone_assembler.py`](../../blender_io/zone_assembler.py)

257 terrain blocks exist across 256 zones (about 43,500 tiles in all LODs). The terrain is not a separate format. It is a set of ordinary `.mset` tiles whose vertex streams **mean something different** from a normal model, plus two small per-tile atlas files.

## Archives in the zone folder

A zone can hold several terrain **blocks**. The block name is always the name of one of the zone's layers (`default` in 244 zones; others such as `mycelium`, `academy` or `orb_exp` belong to their layer).

| Archive | Content |
|---|---|
| `terrain_<block>_models_<lod>.hogg` | One `X<i>_Z<j>.Mset` per tile, LOD 0–3 |
| `terrain_<block>_atlases_<lod>.hogg` | Per tile: `X<i>_Z<j>.Atl` (materials) and `X<i>_Z<j>.Color` (tint colour map) |
| `terrain_<block>_atlases.bin`, `terrain_<block>_deps.bin` | ParseN index of the atlas tiles (tile x/z, LOD, min/max height) and source-file dependencies (`.Hmp`, `.Alm`, `.Mat`, `.Tom`, `.Tiff`). Not read. |
| `terrain_<block>_collision.hogg` | PhysX-cooked copies of the LOD 0 tiles (see [Collision](#collision-tiles)). Not imported. |
| `terrain_<block>_light_models_<lod>.hogg` | In 17 zones only. Not decoded. |

### Tile grid

Tile indices are in **LOD-0 units of 256 ft**. A tile at LOD *L* spans `256 × 2^L` ft and its indices step by `2^L`. For example, LOD 1 tiles are `X0_Z-2`, `X-2_Z-2`, …; LOD 3 tiles are `X0_Z-8`, `X-8_Z-8`, …. Tile `X<i>_Z<j>` covers world x `[i·256, i·256 + span]` and z `[j·256, j·256 + span]`. No further offset is needed: placed zone models sit on the decoded surface (median gap −0.06 m across 552 trees and rocks in the Starfleet Academy map).

## Tile `.mset`

LOD 0 files hold a **"Terrain Tile"** model and a coarse **"Terrain Tile Occlusion"** hull (real XYZ positions, including a 20 ft skirt). LOD 1–3 files hold one **"Terrain Atlas"** model. All use the normal [ModelData](mset.md#modeldata-chunk-one-lod-big-endian) layout, with one subobject per material set and an empty material table. The triangles are a triangle soup: most vertices are not shared, because each subobject carries its own blend weights.

| Block | Normal meaning | Meaning in a terrain tile |
|---|---|---|
| `BLK_VERTS` | Position | **x = height** (world y, feet). y = the **LOD morph height**: the game's `terrain_inc.hlsl` computes `lerp(x, y, lod_interp)` as a tile fades to its next LOD (0 for many vertices). z = always 0. Stored raw (`unpack_size < 0`) at LOD 0. |
| `BLK_STS` (UV 0) | UV | **Position in the tile**, `0..1` over the tile's span: `world x = i·256 + u·span`, `world z = j·256 + v·span`. Also the UV of the tile's colour map. |
| `BLK_STS3` (UV 1) | Second UV | **Detail-texture UV**: a per-triangle planar projection in tile-local 256 ft units. Flat ground uses `(-x, z) / 256`; steeper faces swap one axis for `height / 256` (cliff projection). Detail textures are sampled at `UV1 × Scale`. |
| `BLK_NORMS`, `BLK_BINORMS`, `BLK_TANGENTS` | as named | as named. The tangent runs along +s and the binormal along +t of UV 1 (100 % of 57,671 triangles in 72 tiles from 12 zones), as in ordinary models. `terrain_heightmap.vhl` passes them to the pixel shader through `calc_tangent_basis`. |
| `BLK_COLORS` | Vertex colour | **Material blend weights** R, G, B, A. They sum to 1. |

UV 0 is delta-coded and quantized. Grid points (multiples of 8 ft at LOD 0) are exact, so tile edges meet without cracks. Off-grid detail vertices are off by up to 0.08 ft (1 inch).

**Verified** against the collision copies: for every vertex of the cooked collision mesh, `(u·256, BLK_VERTS.x, v·256)` reproduces `(x, y, z)` (height fit slope 1.00000, residual 3e-14).

## `.Atl` atlas

Little-endian:

```
u32 magic = 0x0001FE3D
u8  material_count
material_count × NUL-terminated material name     (Materials.Bin names, e.g. "Sto_Mech_Cliff_01")
u8  set_count                                      (= subobject count of the tile model)
set_count × { u8 material[3]; u8 channel[3] }      (0xFF = unused slot)
n × 40-byte model record { u32 40; u32 sub_count; u32 tri_count; u32 vert_count; f32[6] }
```

Subobject *k* of the tile uses material set *k*. Set entry *s* blends `materials[material[s]]` weighted by vertex colour channel `channel[s]` (0 = R … 3 = A). For example `(3, 4, 5 | 3, 0, 1)` weights material 3 by A, 4 by R and 5 by G, and the B weight of those vertices is always 0. The 40-byte records repeat each model's counts: the render tile, the occlusion hull and the collision mesh. Their six floats look like bounds but are not decoded.

### Terrain materials

The material names resolve through Materials.Bin (`resolve_terrain_material`). 180 materials are used across all terrains, almost all with the `Terrainmaterial` template and the `TerrainMaterial_Preview` op. Its inputs are `DetailTexture`, `DetailNormalTexture`, `Scale` (`Float 2`, default 16), `SpecularValue` (default 1) and `SpecularExponent` (×128 = Blinn-Phong power, default 0.0625). Each texture input is followed by the texture's name in the record's string list. When the detail texture has the material's own name, the name is de-duplicated away. The float values are read from the record's bit stream (see [Op-input values](bin-databases.md#op-input-values)).

| | Materials |
|---|---|
| Detail and normal texture and `Scale` decoded | 176 |
| Textures found, `Scale` left at 16 (`Dsc_Mycelial_Ground_Dirt_Rocks_01…03_Ter`, whose record starts with a different op) | 3 |
| Not in Materials.Bin (`Dsc_Prior_5d_Frosty_Rock_01_Ter`) | 1 |

`Scale` values range from 1 to 64; 16, 10, 15, 5 and 8 are the most common. Detail textures are `*_Ter` or `*_D`, normal maps (RGB normal, specular in alpha) `*_Ns` or `*_N`.

## `.Color` colour map

A 56-byte header, then a square **DXT1** image:

| Offset | Type | Field |
|---|---|---|
| 0x00 | u32 | Hash / CRC (varies) |
| 0x04 | u32 | `10001` |
| 0x08 | 16 bytes | Hash (varies) |
| 0x18 | u32 | Width in texels |
| 0x1C | u32 | `1` |
| 0x20 | u32 | DXT1 payload size |
| 0x24 | 5 × u32 | `1, 4, 1, 1, 2` |
| 0x38 | … | DXT1 blocks |

The image is the tile's **tint map**, not its finished look: the terrain shader combines it with the detail textures (see [Shading](#shading-in-the-game)). It carries the low-frequency colour, roads and logos. Its neutral value is 0.5. Sizes seen: 8–256 texels per tile (64 is most common; 256 gives 1 ft per texel at LOD 0). Row 0 is tile z = 0, matching UV 0.

## Shading in the game

The client ships its terrain shader sources (`shaders/d3d/terrain_heightmap.vhl`, `terrain_inc.hlsl`, `ops/terrain_<n>detail.phl`, `ops/terrainnx_<n>detail.phl`). Per pixel, for a tile subobject with *n* ≤ 3 materials:

```
w_s    = dot(vertex_colour, DetailSwitchSelect_s)    one-hot: the .Atl channel of slot s
w_0   += 1 - saturate(w_0 + w_1 + w_2)
detail = Σ w_s · sample(DetailTexture_s, UV1 · Scale_s)
normal = Σ w_s · sample(DetailNormalTexture_s, UV1 · Scale_s)
tint   = sample(ColorTexture, UV0)                     the .Color map

Terrain_<n>Detail:    colour = detail.rgb + 2 · detail.a · tint
TerrainNX_<n>Detail:  colour = 2 · tint · detail.rgb     ("mid-grey 0.5 means no tinting")
specular = Σ w_s · SpecularValue_s · normal.a
```

Which variant a tile uses is not stored. Of the 179 detail textures in use, 130 have a small colour offset in RGB (median 0.05) and their brightness in alpha, which fits the first variant. 45 hold full albedo in RGB with alpha 0. The first variant then shows the albedo unchanged, while the NX variant would turn New Romulus (tint average 0.07) black. 4 have constant alpha 1, where only the NX variant gives sane values.

## Collision tiles

`terrain_<block>_collision.hogg` holds one `X<i>_Z<j>.Mset` per LOD 0 tile with a single model, "Terrain Tile Collision", that has **no LODs**. The model header's 12-byte trailer is `(u32 offset, u32 packed_size, u32 unknown)` (big-endian). It locates a zlib blob, as in ordinary models (see [MSET](mset.md#model-header-big-endian)). That blob is a PhysX cooked triangle mesh (`NXS\x01MESH`, little-endian, version 15): `u32 vert_count` at offset 20, `u32 tri_count` at 24 and `vert_count × 3 f32` tile-local positions from offset 28. It is a welded copy of the render tile with the same triangle count.

## In Blender

With **Terrain** checked in the Maps options, `import_zone` builds one object per terrain block of each imported layer, in the `<zone>:<layer>/Terrain` collection:

* All tiles of the chosen **Terrain LOD** are concatenated, and their soup vertices are welded on a 1/32 ft grid into one connected heightfield. The tile normals become custom split normals.
* The colour maps are pasted into one mosaic image (capped at 8,192 px; per-tile resolution is halved until it fits) on a `ColorMap` UV layer.
* **Terrain Shading = Layered Materials** (default): one material per block blends all of the block's terrain materials (at most 10 in any block, median 4), following [the game's shader](#shading-in-the-game):
  * Each material *i* gets a `TerrainLayer_<i>` float corner attribute holding its weight (`compute_layer_weights`). The weights are summed over the set slots that use it, with the slot-0 remainder, and add up to 1 on every corner.
  * UV 1 becomes the `TerrainDetail` UV layer, with *t* negated (`(s, −t)`) for Blender's bottom-up images. Each layer samples its detail and normal textures through a Mapping node scaled by its `Scale`.
  * A shared **STO Terrain Layer** node group applies `detail.rgb + 2·a·tint`, or `2·tint·detail.rgb` for textures with constant alpha 1, and weights the colour, normal, specular and roughness. The mosaic and the detail textures load as **Non-Color**, because the game does this maths on raw texture values, and a Gamma 2.2 node converts the sum to linear before Base Color. Linearizing first would make the classic form about 40 % too bright and the NX form about 2.3× too dark.
  * Each layer's normal texture has its green flipped, as for other STO normal maps (see [Materials](materials.md#the-output-op-and-the-lighting-model)): the tile binormals run along +t, which is −V of the `TerrainDetail` layer. 25 of the 31 terrain normal maps in the installed zones are DirectX style. The flip comes before the weighting, so it is exact for any sum of weights. The blended normal goes through one Normal Map node on `TerrainDetail`. Roughness is `(2 / (n + 2))^¼` for Blinn-Phong power *n*. Specular IOR Level is half the game's specular.
  * The object's `sto_terrain_layers` property lists `[attribute, material, scale]`.
* **Colour Map Only**: a Principled BSDF shows the mosaic (sRGB) alone.
* The raw blend weights are also kept as the `TerrainWeights` corner colour attribute. Each face's material set is stored in the `terrain_set` face attribute, as an index into the object's `sto_terrain_sets` custom property (a JSON list of `[materials, channels]`).

Timings (LOD 0, layered / colour map only): Starfleet Academy (41 tiles, 18k triangles, 7 layers) 2.4 s / 1.4 s; New Romulus (321 tiles, 249k triangles, 6 layers) 11 s / 10 s; Nopada Desert, the largest (2,688 tiles, 1.2 M triangles, 4 layers) 11 s.

## Not imported (yet)

`light_models`, the collision meshes, the `atlases.bin` / `deps.bin` indices, the LOD morph height (only the full-detail height is used), and the PBR terrain inputs (`DetailPBRTexture` of the `TerrainMaterial_PBR_Preview` op; no Materials.Bin record uses a PBR terrain op). See the [Roadmap](../ROADMAP.md#props-prefabs--maps).
