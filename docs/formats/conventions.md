# Conventions

These conventions are shared across the Cryptic Engine formats the addon reads. Format pages refer back here.

## Endianness

Endianness differs **between formats, and sometimes within one file**:

| Format | Byte order |
|---|---|
| `.hogg` | Little-endian |
| `.mset` | **Mixed.** The first `u32` (header size) is little-endian. The rest of the header and all ModelData chunks are big-endian. Values inside PackData payloads are little-endian. |
| `.wtex` container header | Little-endian |
| Crunch (`.crn`) header and bitstreams | Big-endian header; bitstreams are read MSB-first |
| `.skel`, `.atrk` | Little-endian |
| `.Bin` (ParseN) | Little-endian. PackedStructStream bit fields are read LSB-first. |

## Type notation

`u8/u16/u32/u64` are unsigned integers, `i32` is signed and `f32` is an IEEE-754 single. `u24` is a 3-byte big-endian integer (Crunch only).

## String encodings

Each format stores strings differently:

| Name | Layout | Used by |
|---|---|---|
| **pstr** (padded string) | `u16 len`, `len` bytes, then zero padding so that `2 + len` is a multiple of 4. Trailing NULs inside `len` are stripped. | All `.Bin` databases (`read_pstr` in [`cryptic_bin.py`](../../core/cryptic_bin.py)); `.mset` Files1 entries |
| **u16 string** | `u16 len`, `len` bytes, no padding | `.mset` model names and material names; `.Bin` section tags |
| **u32 + NUL string** | `u32 len`, `len` bytes, then one `0x00` byte that is **not** counted in `len` | `.skel` and `.atrk` names |
| **DataList entry** | `u32 len`, `len` bytes (may include a trailing NUL) | `.hogg` DataList |

Text is decoded as UTF-8 with `errors="ignore"`.

## Coordinate system

Cryptic is **Y-up**. Blender is **Z-up**. Every importer applies the same rotation (determinant +1, so no handedness flip):

```
Blender (x, y, z) = Cryptic (x, -z, y)
```

| Data | Conversion | Where |
|---|---|---|
| Positions, normals | `(x, y, z) → (x, -z, y)` | `cryptic_to_blender_vec3` in [`mset.py`](../../core/mset.py), `_cryptic_vec3_to_blender` in [`armature_builder.py`](../../blender_io/armature_builder.py) |
| Quaternions | Cryptic stores the **conjugate** `(x, y, z, w)`. The Blender quaternion is `(w, -x, z, -y)`, normalized. | `_cryptic_quat_to_blender`, `_convert_quat_array` |
| Scale vectors (animation) | `(sx, sy, sz) → (sx, sz, sy)` | `_convert_scale_array` |
| Objlib transforms | Pitch/Yaw/Roll in radians, `R = Ry(yaw) · Rx(pitch) · Rz(roll)`, then basis-changed with `B = [[1,0,0],[0,0,-1],[0,1,0]]`: `R_blender = B · R · Bᵀ`. Scale components map `(sx, sz, sy)`. | `cryptic_trs_to_blender_matrix_4x4` in [`prop_assembler.py`](../../blender_io/prop_assembler.py) |
| Mountpoints (`Modelheaders.Bin`) | Pitch/Yaw/Roll in radians, `R = Ry(yaw) · Rx(−pitch) · Rz(−roll)`, turned into a skeleton-style quaternion and converted like one | `mountpoint_quat` in [`skel.py`](../../core/skel.py); see [SKEL](skel.md#mountpoint-overrides-ships) |
| FX keyframe transforms (`Dynfx.Bin`) | Position as positions; `Orientation` as quaternions (conjugate, normalized, `w ≥ 0`); `Scale` `(sx, sz, sy)`. Each FX is `T · R · S`, and a chain composes outermost first. | `fx_placement_matrix` in [`ship_assembler.py`](../../blender_io/ship_assembler.py); see [Dynfx.Bin](bin-databases.md#fx-placement-position-rotation-scale) |
| UVs | `v → 1 - v` (Cryptic UV origin is top-left) | `_parse_lod` in [`mset.py`](../../core/mset.py) |
| Image rows | Decoded top-down, flipped to bottom-up for Blender | `create_blender_image` |

## Units

Cryptic world units are **feet**. The default import scale is `0.3048` (1 ft → 1 m). The `import_scale` preference sets where it starts: the sidebar's **Scale** follows the preference until a scene sets its own value, and each File → Import dialog starts at it. *Prefer High-Res (.htex)* and *Pack Textures* work the same way. Every position (vertices, bones, mountpoints, animation translation, Objlib child offsets) is multiplied by it. Rotations and scale keys are not.

## Animation timing

Animations are assumed to run at **30 fps**, and imports that key anything set the scene to it (see [ATRK](atrk.md#frame-rate)). Frame numbers in `.atrk` are 0-based. In Blender they become `frame + 1`.

## Virtual paths

Paths inside `.hogg` archives keep their original case for display. For lookup they are **normalized**: backslashes become forward slashes and the path is lowercased. All VFS lookups (`exists`, `read_bytes`, `get_entry`) normalize their input the same way. Many resolvers also index assets by **stem**, the lowercased basename with no extension.
