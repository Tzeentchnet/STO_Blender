# MSET Model Sets (`.mset`)

**Parser:** [`core/mset.py`](../../core/mset.py) (`parse_mset_bytes`)
**Blender builder:** [`blender_io/mesh_builder.py`](../../blender_io/mesh_builder.py)
**Versions seen:** 13 and 14 (the parser does not branch on version)
**Byte order:** mixed. See below.

An `.mset` holds one or more named **models**. Each model has one or more **LODs**. Each LOD is a self-contained **ModelData** chunk: triangles, vertices, optional normals, UVs, vertex colors and skin weights (stored as compressed *PackData* blocks), a subobject list for per-triangle materials, and a material name table.

## File layout

```
+-----------------------------------------+ 0
| u32 header_size           (LITTLE-endian)
| u32 version               (big-endian)
| u32 crc                   (big-endian, not verified)
| u16 model_count           (big-endian)
| model_count × Model header
+-----------------------------------------+ header_size
| optional "Files1" dependency block      |
| ModelData chunks (addressed by offset)  |
+-----------------------------------------+
```

### Model header (big-endian)

| Type | Field |
|---|---|
| u16 | name_len |
| u8[name_len] | name (no padding, no NUL) |
| u16 | lod_count |
| lod_count × (u32 offset, u32 size) | Absolute file offset and byte size of each LOD's ModelData chunk |
| 12 bytes | **Collision mesh**: `u32 offset, u32 packed_size, u32 unknown`, all big-endian. Skipped by the importer. When non-zero (about half of all models in a 400-file sample), `offset`/`packed_size` locate a zlib blob holding a PhysX cooked triangle mesh (`NXSMESH`). The third field is not the unpacked size. See [Terrain](terrain.md#collision-tiles) for the cooked-mesh layout. |

A LOD whose offset or size is `0` is skipped. So is one whose chunk runs past the end of the file; those are counted in `MsetFile.truncated_lods`, and the file import warns about them, or fails if nothing is left.

#### Model naming conventions

The assemblers in [`ship_assembler.py`](../../blender_io/ship_assembler.py) (`_filter_mset_models`) rely on these name suffixes:

| Suffix | Meaning | Handling |
|---|---|---|
| `_hidden`, `_hidden_<n>`, `_coll` | Hidden copies and collision meshes | Skipped by default (`skip_hidden`), unless the file holds nothing else |
| `_L1` … `_L4` (also `_L01`, `_L1_`) | Separate lower-LOD *models* (in addition to per-model LOD chunks) | Skipped at LOD 0. At LOD *n* each piece is imported once, as its most reduced version that is not beyond *n* (`_models_at_lod`) |

### Dependency block (`Files1`)

The parser searches for the ASCII tag `Files1` within the 64 bytes after `header_size`. If it finds it:

```
"Files1"
u32 section_size   (LE)
u32 count          (LE)
count × { pstr path; u32 timestamp }     timestamp is 0 if the source file did not exist
```

At most 64 entries are read. The paths are exposed as `MsetFile.dependencies` and are currently informational only.

## ModelData chunk (one LOD, big-endian)

Offsets are relative to the start of the chunk. The chunk must be at least `0xDC` bytes.

| Offset | Type | Field |
|---|---|---|
| 0x00 | u32 | data_size: offset of the material table within the chunk |
| 0x04 | u32 | vert_count |
| 0x08 | u32 | tri_count |
| 0x0C | u32 | sub_count: number of subobjects |
| 0x10 | 16 bytes | *unknown* |
| 0x20 | 12 × 12 bytes | PackData block descriptors (see below) |
| 0xB0 | 44 bytes | *unknown* |
| 0xDC | sub_count × 8 bytes | Subobjects |
| data_size | … | Material table |

### PackData block descriptors

Each descriptor is 12 bytes, big-endian:

| Type | Field | Meaning |
|---|---|---|
| u32 | packed_size | `> 0`: the block is **zlib-compressed**, `packed_size` bytes at `ptr` |
| i32 | unpack_size | Sign selects the encoding (see below). The magnitude is the decompressed size. |
| u32 | ptr | Offset of the block data within the chunk |

An all-zero descriptor means the block is absent. If `packed_size == 0`, the raw bytes are `|unpack_size|` bytes at `ptr`.

| Slot | Constant | Contents | Stride × type | Parsed? |
|---|---|---|---|---|
| 0 | `BLK_TRIS` | Triangle indices | 3 × int | ✅ required |
| 1 | `BLK_VERTS` | Positions | 3 × float | ✅ required |
| 2 | `BLK_NORMS` | Normals | 3 × float | ✅ |
| 3 | `BLK_BINORMS` | Binormals | — | ❌ ignored |
| 4 | `BLK_TANGENTS` | Tangents | — | ❌ ignored |
| 5 | `BLK_STS` | UV set 0 | 2 × float | ✅ |
| 6 | `BLK_STS3` | UV set 1 | 2 × float | ✅ |
| 7 | `BLK_COLORS` | Vertex colors RGBA | 4 × u8 | ✅ |
| 8 | `BLK_WEIGHTS` | Skin weights | 4 × u8 | ✅ |
| 9 | `BLK_MATIDXS` | Skin bone (matrix-palette) indices | 4 × u8 | ✅ |
| 10 | `BLK_VERTS2` | Second position stream (likely morph/blend target) | — | ❌ ignored |
| 11 | `BLK_NORMS2` | Second normal stream | — | ❌ ignored |

### PackData encoding

**`unpack_size < 0` (raw array):** the block is a plain little-endian array of `count × stride` elements. Element types are `f32` for floats, `i32` for triangles and `u8` for colors, weights and indices.

**`unpack_size ≥ 0` (delta-coded):** the block is a stream of per-component **deltas**, integrated with a running sum down each column:

```
n         = count × stride
code_len  = ceil(n × 2 / 8)
u8   codes[code_len]     2-bit codes, 4 per byte, LSB-first (bits 0-1 = first code)
u8   scale_exp
u8   payload[...]        variable-length deltas, consumed in code order
```

| Code | Payload bytes | Delta value |
|---|---|---|
| 0 | 0 | `0` |
| 1 | 1 | `u8 - 0x7F` |
| 2 | 2 | `u16(LE) - 0x7FFF` |
| 3 | 4 | Literal `f32` (float blocks) or `i32` (integer blocks), little-endian |

* **Float blocks:** codes 1 and 2 are scaled by `2^-scale_exp`. Code 3 literals are **not** scaled.
* **Integer blocks** (triangles, colours, bone weights and indices): each delta has `+1` added before integration, so a run of sequential triangle indices compresses to all-zero codes. This applies to **every** integer block, not just triangles. Without it, each delta-coded colour or skin block drifts by −1 per element. That was checked on all 56 such blocks found: blend weights and bone weights then sum to exactly 255 again. Most colour and skin blocks are stored raw, so only about 0.5 % of models are affected.
* **Integration:** the deltas are reshaped to `(count, stride)` and summed cumulatively along `axis=0`. Each component (x, y, z, …) is its own running sum.

The decoder is fully vectorized with NumPy (`unpack_packdata_block`).

### Subobjects (8 bytes each, big-endian)

| Type | Field |
|---|---|
| u16 | material_index: index into the material table |
| u16 | padding |
| u32 | tri_count |

Subobjects are consecutive runs of triangles. The first starts at triangle 0, and each `tri_start` is the running total of earlier `tri_count`s. In Blender they become `polygon.material_index`.

### Material table (at `data_size`, big-endian)

```
u16 count
count × { u16 len; u8 name[len] }
```

Names are often placeholders (`Default`, `white`, …). These are resolved through the `.Bin` databases. See [Materials](materials.md#resolution-order).

## Skin weights

`BLK_WEIGHTS` and `BLK_MATIDXS` give up to 4 influences per vertex. Weights are `u8 / 255`. Indices are **not** skeleton bone indices. They index a per-model **bone name list** stored in `Bin/Modelheaders.Bin` (see [`.Bin` databases](bin-databases.md#modelheadersbin)). The mesh builder:

1. Maps each used index to a name through the Modelheaders list. If there is no list, it falls back to `Bone_NNN`.
2. Resolves the name against the target skeleton, case-insensitively, using fallback tables (`teethu→head`, `hair_*→head`, `cloth*→hips`, `tailN→tail/hips`, …).
3. Sums weights when several source bones resolve to the same Blender bone.
4. Assigns any vertex left without weight to a fallback bone: the part's bone, then `head` (for head-related parts), then `base`, then the first bone.

Meshes with no weights are **rigidly bound** to their attachment bone (`bind_rigid_mesh_to_bone`).

## Coordinate conversion

With `convert_coords=True` (the default), positions and normals are rotated Y-up→Z-up and the V coordinate of both UV sets is flipped. Scale is applied later by the mesh builder. See [Conventions](conventions.md#coordinate-system).

## Blender output

`build_blender_mesh` writes everything through `foreach_set`:

* All faces are triangles and are smooth-shaded. A triangle that is the back side of another one (same corners, opposite winding) gets its own copies of the vertices, because a Blender mesh cannot hold both otherwise.
* `UVMap` (from STS) and `UVMap_2` (from STS3).
* `Color` as a `BYTE_COLOR` attribute on the face-corner domain. A mesh without a colour stream gets a white one on the point domain.
* Custom split normals via `normals_split_custom_set_from_vertices`. Zero-length normals are replaced with `+Z`.

## Not implemented

Binormals, tangents, the second position/normal streams, the 12-byte per-model trailer, the unknown ModelData header ranges and CRC checking are not implemented. See the [Roadmap](../ROADMAP.md#models-mset).
