# ATRK Animation Tracks (`.atrk`)

**Parser:** [`core/atrk.py`](../../core/atrk.py) (`parse_atrk_bytes`, `find_animations_for_skeleton`)
**Blender builder:** [`blender_io/anim_builder.py`](../../blender_io/anim_builder.py)
**Byte order:** little-endian

An `.atrk` file is one animation clip: per-bone keyframe tracks for translation, rotation and scale. Clips usually live under `animation_library/<skeleton folder>/…`.

## File layout

```
i32  marker                         -1 → versioned header; otherwise legacy (version = 0, no marker)
u32  version                        only present when marker == -1

u32  name_len
u8   name[name_len]
u8   0x00

if version >= 200:
    u32 compression_flag            0 = uncompressed keys; 1 = wavelet-compressed (see below); other = unknown
    u32 bone_count
    u32 data_size                   only when compression_flag == 0 (not used)
else:
    u32 bone_count
    u32 data_size                   (not used; missing in the oldest layout, see below)

bone_count × BoneTrack              (or CompressedBone when compression_flag == 1)

u32  total_frames                   optional for raw clips; if missing, max key frame + 1 is used
```

Sanity limits: `name_len ≤ 1024`, and bone `name_len ≤ 512`.

**Oldest layout.** One clip, `core_pistol_idol.atrk`, has no marker, no `data_size` and no scale keys: the first bone's name follows `bone_count` directly, and each BoneTrack has only `pos_count` and `rot_count`. The parser recognizes it by checking whether a printable, NUL-terminated name starts where `data_size` would be.

### BoneTrack

```
u32  name_len
u8   name[name_len]
u8   0x00
u32  pos_count
u32  rot_count
u32  scale_count
pos_count   × { u32 frame; f32 x, y, z }        16 bytes each
rot_count   × { u32 frame; f32 x, y, z, w }     20 bytes each
scale_count × { u32 frame; f32 x, y, z }        16 bytes each
```

Each key block is read in one call with a NumPy structured dtype. Frame numbers are 0-based integers at **30 fps**.

### Compressed clips (`compression_flag == 1`)

About 28% of clips (4,238 of 15,302 when counted; the current patch has 16,899) use a lossy wavelet codec. Each bone stores up to nine scalar **channels**. Each channel is either a constant or a wavelet-coded curve:

| Channel | Meaning | Default when absent |
|---|---|---|
| 0, 1, 2 | Euler angles in radians (ch 2 is the middle angle, clamped to ±π/2) | 0 |
| 3, 4, 5 | Translation x, y, z (same space as raw position keys) | 0 |
| 6, 7, 8 | Scale x, y, z | 1 |

```
CompressedBone:
u32  name_len
u8   name[name_len]
u8   0x00
u32  flags                          bit ch      → channel ch is constant
                                    bit ch + 16 → channel ch is animated
for each constant channel, ascending ch:   f32 value
for each animated channel, ascending ch:
    f32  offset
    f32  step
    u32  zlib_len
    u8   zlib_data[zlib_len]        inflates to N × u16, N = 2 × next_pow2(total_frames)
```

All constants come before all animated channels. `total_frames` follows the last bone.

**Decoding an animated channel:**

1. Inflate the zlib stream and read `N` little-endian `u16` words.
2. Dequantize each word: `w == 0` → coefficient `0` (dropped); otherwise `offset + w × step`.
3. The coefficients are one level of a **CDF 9/7** wavelet (JPEG 2000's irreversible lifting filter, with K-scaling) over the curve zero-padded to length `N`, in Mallat order: the low band in the first `N/2` entries, the high band in the rest. Run the inverse lifting with whole-sample symmetric extension at both ends.
4. Keep the first `total_frames` samples. One sample per frame.

**Rotation:** the three angles convert to a quaternion in the same `(x, y, z, w)` convention as raw keys with **q = Ry(−ch1) · Rz(ch2) · Rx(ch0)**. 28 of 30 clips that ship in both forms confirm this, to a typical error of 0.0–0.4° (the codec is lossy).

**Output:** `parse_atrk_bytes` turns compressed clips into the same `BoneAnimTrack` structure as raw clips. A channel group (rotation, position or scale) with any animated channel gets one key per frame. A group with only constants gets one key at frame 0. Rotation is always keyed (identity if absent); position and scale only when the file has those channels.

`AtrkCompressedError` (a subclass of `NotImplementedError`) is now raised only for unknown `compression_flag` values. `is_uncompressed_atrk_bytes` still reports raw clips only. `is_importable_atrk_bytes` accepts flags 0 and 1, and the catalogs use it for their per-asset "importable animation" counts.

## Value conventions

| Channel | Stored as | Converted to Blender as |
|---|---|---|
| Translation | Offset from the bone's rest position in the `.skel`, in the parent's space, Cryptic axes, feet | `(x, -z, y) × scale`, then rotated by the **inverse of the bone's rest rotation** into bone-local space (`pose_bone.location`) |
| Rotation | Turn from the bone's rest rotation in the `.skel`, as a conjugate quaternion `(x, y, z, w)` | `(w, -x, z, -y)`, normalized, with sign flips so consecutive keys stay in the same hemisphere |
| Scale | `(x, y, z)` | `(x, z, y)`, not multiplied by the import scale |

## Building Blender actions

`build_blender_action` builds one Blender 5.2 **slotted Action** per clip:

* One action slot per armature, using `anim_utils.action_ensure_channelbag_for_slot` when it is available, otherwise layer → strip → channelbag.
* F-curves `location[0..2]`, `rotation_quaternion[0..3]` and `scale[0..2]`, grouped by bone, with **linear** interpolation. Keys are written with `foreach_set`.
* Key frame `f` is placed at Blender frame `f + 1`. The action's manual frame range is `1 … total_frames`.
* Actions get a fake user so unassigned clips are kept.
* Tracks for bones missing from the armature are skipped.

### Bones placed by a mountpoint

The rest pose a clip refers to is that of the `.skel` file. A ship's armature can hold another one, because the parts' [mountpoints](skel.md#mountpoint-overrides-ships) move some of its bones. For those bones the builder puts the way back (`sto_clip_rest`) in front of each key. A moved bone that the clip has without position or rotation keys, or whose carried part the clip has, gets one constant key instead, which puts it back at the skeleton's rest. Bones the clip does not mention stay at their mountpoint.

### Frame rate

Everything the importer animates is keyed for the game's 30 fps, and every import that adds such keys (rigged clips, a single `.atrk` file, prefabs and maps with looping parts) sets the scene to 30 fps and says so in its message if that changed it. Scrolling and pulsing materials follow the scene's own frame rate, so they keep their speed.

`import_animations_for_armature` imports every matching clip, optionally limited to `max_animations`. When it limits the count, it prefers names with `idle`, `combat`, `walk`, `attack`, … and puts `scale_bulk`/`scale_physique` body-morph clips last. It assigns one clip as active (preferring `siegemode`/`combatmode`/`separate`, then any non-idle clip), sets the scene to 30 fps ([above](#frame-rate)) and matches the scene frame range to that clip. A depsgraph handler ([`anim_sync.py`](../../blender_io/anim_sync.py)) keeps the scene range in step whenever the user switches the active action later.

## Matching clips to a skeleton

Nothing in the files links a clip to its skeleton, so `find_animations_for_skeleton` uses path conventions. It tries these in order and stops at the first that finds clips:

1. **Canonical humanoids.** Hard-coded shared folders:
   * `…/startrekmale02/skel_startrekmale02.skel` → `animation_library/ground/male/`, `animation_library/sto_face/{combat,emotes,unarmed}/`
   * `…/startrekfemale02/skel_startrekfemale02.skel` → `animation_library/sto_female/`, `animation_library/startrekfemale02/`, `animation_library/ground/male/`
2. **Mirror folder.** For `animation_library/skeletons/<path>/<file>.skel`, use clips under `animation_library/<path>/`. Variant skeletons with a `_<letter>` suffix (e.g. `Core_Alien_H6_B`) also inherit the base folder (`Core_Alien_H6`).
3. **Stem token.** Strip `skel_`, `_skel` and `_skeleton` from the skeleton stem and use any clip whose path contains `/<stem>/`.

`count_importable_animations_for_skeletons` runs the same logic in bulk with precomputed directory and token indices, and caches the importability check per clip.

## Not implemented

The use of `data_size`, per-clip frame rates and non-linear interpolation are not implemented. Compressed clips are keyed on every frame, so they are larger in Blender than the raw clips are. See the [Roadmap](../ROADMAP.md#skeletons--animation-skel--atrk).
