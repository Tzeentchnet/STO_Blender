# SKEL Skeletons (`.skel`)

**Parser:** [`core/skel.py`](../../core/skel.py) (`parse_skel_bytes`, `apply_mountpoint_overrides`)
**Blender builder:** [`blender_io/armature_builder.py`](../../blender_io/armature_builder.py)
**Byte order:** little-endian

A `.skel` file holds a bone hierarchy with each bone's **rest pose relative to its parent**. Skeletons live mostly under `animation_library/skeletons/…` (characters, creatures) and `…/space/ships/…` (ships).

## File layout

There are two header variants, told apart by the first `i32`:

| First i32 | Variant | Header |
|---|---|---|
| `-1` | Newer | 16 bytes: `i32 -1, u32 version, u32 unk1, u32 unk2`. None are interpreted beyond the marker. |
| anything else | Legacy | No header. The file starts directly with the name. |

Then:

```
u32  name_len
u8   name[name_len]
u8   0x00                       (NUL, not counted in name_len)
Bone (root)                     recursive, see below
```

### Bone record

```
u32  name_len
u8   name[name_len]
u8   0x00
f32  pos_x, pos_y, pos_z        local translation (Cryptic Y-up, feet)
f32  quat_x, quat_y, quat_z, quat_w   local rotation (conjugate convention)
u8   flags
     bit 0 (0x01): a RIGHT SIBLING record follows
     bit 1 (0x02): a LEFT CHILD record follows
```

### Tree serialization

The hierarchy is a **left-child / right-sibling** binary tree, written depth-first. After a bone's fixed fields:

1. if `flags & 1`, the next record is the bone's **sibling** (same parent), read recursively;
2. then, if `flags & 2`, the next record is the bone's **first child**.

The sibling subtree is written **before** the child subtree. Bone indices are assigned in read order, and every bone records its `parent_index` (`-1` for the root).

## Rotation convention

Cryptic stores the **conjugate** of the rotation, `(x, y, z, w)`. To apply it as an active rotation, negate the vector part. Combined with the Y-up→Z-up change, the Blender quaternion is:

```
Blender Quaternion(w, x, y, z) = (qw, -qx, qz, -qy)   then normalized
```

The local translation converts as `(x, -z, y) × scale`. See [Conventions](conventions.md#coordinate-system).

## Building the armature

`build_blender_armature`:

1. Builds each bone's local matrix as `Translation(pos) @ Rotation(quat)` and multiplies down the hierarchy to get world rest matrices.
2. Creates edit bones with a fixed small length along local +Y (`0.15 × max(scale, 0.1)`) and assigns the world matrix.
3. Sets every pose bone to `QUATERNION` rotation mode.
4. Stores `sto_import_scale` and `sto_skel_path` on the armature object. `sto_skel_path` also marks the armature for the [action frame-range sync handler](../../blender_io/anim_sync.py).

`compute_skel_world_matrices` computes the same world matrices without `bpy` edit mode. Assemblers use it to place rigid parts on their bones.

## Mountpoint overrides (ships)

Modular ship parts (saucer, nacelles, pylons, …) can move attachment points. `Bin/Modelheaders.Bin` stores per-model **`Mountpoint_<bone>`** entries with a position and a rotation (see [`.Bin` databases](bin-databases.md#modelheadersbin)). Before building the armature, `apply_mountpoint_overrides` returns a modified copy of the skeleton:

* **Pass 1, direct children:** for each part bone with mountpoints, every direct child bone named in that part's mountpoint table gets the mountpoint's position **and rotation** in place of its own. Bones that carry skin weights are excluded.
* **Pass 2, wrapped descendants:** if a mountpoint names a bone behind up to 3 wrappers (up to 4 levels below the part bone), and every wrapper is a non-part bone whose name contains `base` or `crank`, the topmost wrapper is moved by the difference between the mountpoint and the bone's current position relative to the part bone. Only the **position** is used: with the rotation too, the Borg `Ship_Brg_Bd3` cubes would face inside out and the folded arms of the Ba'ul `Ship_Bau_Baud1_Type1b` would stick through its hull. A bone already moved in pass 1 is left alone.

**Mountpoints and clips.** A mountpoint only places what a clip leaves alone. A clip that has a bone places it from the skeleton's *own* rest pose, mountpoint included: `Ship_Fc3r_Combine` moves the saucer from the skeleton's position, 259 ft away, to exactly the mountpoint, and about 9,700 keys on 54 ship skeletons equal the mountpoint's rotation. A moved bone therefore remembers the skeleton's position and rotation (`BoneNode.skel_pos`, `skel_quat`). The armature stores the way back to them on the bone as `sto_clip_rest`, with `sto_mounted_bone` for the part it carries, and the [clip builder](atrk.md#bones-placed-by-a-mountpoint) starts from there. Without this, positions and turns were applied twice and parts drifted apart while a clip played.

Part bones are processed in skeleton order, so overrides higher in the hierarchy are applied first.

**Swapped sides.** Some hulls label a side mountpoint with the wrong side: every Re3v (Daeinos) hull puts `naceller` at x = −9.64, where the skeleton has `Basenacellel`. When a mountpoint would move a part bone across the centerline, the assemblers pass `part_x_extent`, which reads that part's LOD0 mesh x range in its bone space. If the mesh lies on one side of its bone (the Re3v right nacelle spans x 0.17 to 3.11) and the move would put all of it on the other side of the ship, the mountpoint's x is mirrored. Other moves across the centerline stand: Fc34 and Ris_Sc1 pylons cross it but their meshes stay on their side, and a symmetric mesh does not show which side it belongs to. When this was measured (2,508 retail ships), only the five Re3v costumes changed.

## Not implemented

The header `version`, `unk1` and `unk2` fields, and the per-bone flag bits other than 0 and 1, are not used. See the [Roadmap](../ROADMAP.md#skeletons--animation-skel--atrk).
