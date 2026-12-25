# Neverwinter Support: Findings & Plan

Neverwinter (Cryptic Studios) runs on the same engine as Star Trek Online and ships the same archive and asset formats. This page records what a probe of a Neverwinter install found (2026-11-29), and the work needed to add Neverwinter as a second **import profile** next to STO.

No code has been changed for Neverwinter yet. All results below come from running the current `core/` modules against the Neverwinter install from scratch scripts.

**Install probed:** `G:\SteamLibrary\steamapps\common\Cryptic Studios\Neverwinter\Live\piggs`, client `..\Live\x64\GameClient.exe`. The files on disk date from December 2021, so they may be an old build. Regenerate the schemas (below) whenever the install is updated.

---

## Summary

Most of the importer already works on Neverwinter's files. To support it:

1. Generate Neverwinter's own struct layouts (schemas) from its `GameClient.exe`. The existing generator does this unchanged.
2. Fix three small decoder differences: skeleton bone index, animation compression flag 2, legacy zone lights.
3. Add a profile layer: install detection, schemas, enabled tabs and per-game settings.
4. Polish: shader op coverage and character-browser categories.

---

## Install layout

The `piggs/` folder has the same layout as STO's:

| File | Size | Entries |
|---|---|---|
| `bins.hogg` | 7.1 GB | 26,911 |
| `data.hogg` | 3.2 GB | 11,860 |
| `texture.hogg` | 8.2 GB | 85,894 |
| `sound.hogg` | 9.6 GB | 5,010 |
| `exes.hogg` | 95 MB | 89 |
| `bins2`, `character`, `dynamic`, `object`, `texture2` `.hogg` | 64 KB each | 0 (stubs) |

Unlike STO there is no `texture3.hogg`. Every Neverwinter texture is in `texture.hogg`.

Content, counted from the archive index:

| Kind | Count |
|---|---|
| Files in total | 129,760 |
| `.mset` | 16,658 |
| `.wtex` / `.htex` | 69,327 / 16,898 |
| `.atrk` | 10,486 |
| `.skel` | 261 |
| `bin/*.bin` | 460 at the top level |
| Nested `.hogg` (zone and terrain archives) | 6,365 |
| Zones found by `StoZoneCatalog` | 721 |

Every `.Bin` database the importer reads exists in Neverwinter, including the `C2*` costume bins that STO also has. The databases checked are: Materials, Modelheaders, Objlib, Dyncostume, Playercostume, Species, Costumeskeleton, Skelinfos, Costumegeometry, Costumematerial, Costumetexture, Costumebone and Clientmessagesenglish. The importer has since started to read Dynfx and Dynanimchart too (for ships only); those were not checked.

Neverwinter's humanoid characters reuse STO's skeleton and animation folders: `animation_library/STO_male/Skel_StarTrekMale02.skel` and its 6,460 clips, and `STO_Female`. Creature skeletons live under `animation_library/skeletons/NW_*` and `Core_*`.

---

## Probe results by area

### Works unchanged

| Area | Result |
|---|---|
| `StoVfs` (all `.hogg` files) | All 10 archives open; index built in 0.7 s |
| `mset.parse_mset_bytes` | 400 of 400 random samples |
| `wtex.decode_texture_bytes` | 300 of 300 random samples |
| `MaterialDatabase` | 288 shader templates, 11,354 materials; 400 of 400 sampled records decode and build a graph |
| `StoPropCatalog` | 71,745 entries: 802 prefabs, 805 with animated parts; 150 of 150 Objlib trees expand |
| `StoCharacterCatalog` | 25,593 entries. For 150 sampled characters, all meshes and skeletons resolve, 649 of 651 parts get a material graph, and 89% of texture references resolve |
| Terrain (`core/terrain.py`) | Tiles load (6 to 132 per zone); terrain materials use the same `Terrainmaterial` template, and 12 of 12 resolve in `Az_Dale_Dwarven_Valley` |
| `find_animations_for_skeleton` | Finds clips, for example `NW_Wolf` 69, `NW_Dragon` 139, `Core_ApeBot` 106 |

The 11% of character texture references that do not resolve are almost all placeholders the resolver skips on purpose: `0_From_Sky_File`, `Default`, `64x64black`, and anything under `/avatars/defaults/` (see `_resolve_tex_vpath` in [`core/materials.py`](../core/materials.py)). Neverwinter does ship real files under `texture_library/costumes/avatars/defaults/`, for example `Default_Garb_Diffuse_Spec_01_D`. Check whether any Neverwinter material uses one of these as a real texture rather than as a slot that costume textures replace.

### Needs per-game schemas

[`tools/gen_world_schema.py`](../tools/gen_world_schema.py) ran unchanged on Neverwinter's `x64/GameClient.exe` and produced all three sets that existed then:

```
python tools/gen_world_schema.py "<NW>/Live/x64/GameClient.exe" core/nw_world_schema.py world
python tools/gen_world_schema.py "<NW>/Live/x64/GameClient.exe" core/nw_material_schema.py materials
python tools/gen_world_schema.py "<NW>/Live/x64/GameClient.exe" core/nw_costume_schema.py costumes
```

Since then the generator has a fourth set, `objects` (`core/object_schema.py`: Objlib, Costumegeometry, Dyncostume, Costumeskeleton, Skelinfos). It has not been generated for Neverwinter, and the Objlib and character results in the table above were made before the importer used it. Generate it and repeat those two checks:

```
python tools/gen_world_schema.py "<NW>/Live/x64/GameClient.exe" core/nw_object_schema.py objects
```

Neverwinter's schemas have the same struct names as STO's and differ in only 9 structs. Neverwinter's build lacks some fields STO added later:

| Set | Struct | Difference (Neverwinter vs STO) |
|---|---|---|
| world | `LightData` | no `is_high_detail` |
| world | `WorldBaseInteractionProperties` | no `AlwaysHasLos` |
| world | `WorldCollisionEntryParsed` | no `NoBeacons`; `TwoSidedCollision` changed |
| world | `WorldDrawableEntryParsed` | `future_flag3..5` in place of `shadowmap_only`, `future_flag1..2` |
| materials | `PCMaterialDef` | column flags differ |
| materials | `PCMaterialDefConstant` | no `constantType` |
| costumes | `PCArtistCostumeData` | size 104 → 88; no `CollisionInfo`, `hCollisionInfo`, `UnlockAllCMatOnly`, `bUnlockAllCMatOnly` |
| costumes | `PCMaterialConstant` | no `constantType` |
| costumes | `PlayerCostume` | size 184 → 176; no `eSafeCostume`, `ScalingIsLocked` |

What the Neverwinter schemas change:

- **Zones:** with STO's schema, cells fail with `read past struct end` and 3 of the 5 sampled zones placed 0 models. With Neverwinter's schema, 15 zones load with 0 warnings and every placement resolves to an `.mset`. For example, `Az_Dale_Dwarven_Valley` has 63,953 placements, and `Sh_Pve` has 384,707 (17 s).
- **Costumes:** with STO's schema, `decode_costume` handles 1,124 of 1,500 sampled records. The rest fall back to the string scan, and fewer parts get colours (513 of 632). With Neverwinter's schema, all 1,500 decode and every part gets colours.
- **Materials:** no visible difference in the samples, but use Neverwinter's schema for safety.

The schemas are imported in these places, which must take them from the active profile instead:

- [`core/material_db.py:33`](../core/material_db.py#L33): `MATERIAL_SCHEMA`
- [`core/zones.py:32`](../core/zones.py#L32): `WORLD_SCHEMA`
- [`core/player_costume.py:170`](../core/player_costume.py#L170): `COSTUME_SCHEMA` (inside `decode_costume`)
- [`core/props.py:25`](../core/props.py#L25), [`core/materials.py:15`](../core/materials.py#L15) and [`core/skeletons.py:25`](../core/skeletons.py#L25) (inside `_pairs`): `OBJECT_SCHEMA`

### Decoder fixes

These three changes also apply to STO and cannot break it.

#### 1. SKEL: bone index after the flags byte

67 of 261 Neverwinter skeletons fail in `parse_skel_bytes` with `unpack_from requires a buffer of at least …`.

The `-1` header is `(-1, version, unk1, unk2)`. Every failing file has `unk1 == 1`; the files that parse have `unk1` of 0 or 2. When `unk1 == 1`, each bone record has a **u16 bone index** after its flags byte:

```
u32 name_len, name, \0, 7 × f32 (pos, quat), u8 flags, u16 bone_index   ← extra when unk1 == 1
```

With the extra u16 read, all 68 skeletons with `unk1 == 1` parse to exactly the end of the buffer. In 60 of them the indices form a contiguous sequence. Example: `skel_NW_Wolf.skel`, where `Base` is followed by `01 00` and `Wolf_Hips` by `02 00`.

Fix in [`core/skel.py`](../core/skel.py), and document it in [`formats/skel.md`](formats/skel.md). The meaning of `unk1 == 2` (5 files) is still unknown.

#### 2. ATRK: compression flag 2 uses the uncompressed layout

85% of Neverwinter clips (8,868 of 10,486) have `version 200, compression_flag 2` and raise `AtrkCompressedError`. The other 1,618 are flag 0. None are flag 1.

The bone table of a flag-2 clip is laid out like flag 0: `u32 pos_cnt, rot_cnt, scale_cnt`, then 16-byte `(u32 frame, 3 × f32)` position keys, and so on. When flag 2 goes through the flag-0 path, all 10,486 clips parse, and 99% of rotation keys are unit quaternions to within 1.2e-7.

Still to check:

- A few tracks hold zero quaternions (norm error 1.0). Find out whether flag-0 STO clips have them too, or whether they mean something specific to flag 2.
- Confirm that each parse ends exactly at the trailing `total_frames`.
- Find out what flag 2 actually means. Data size is the most likely difference: the flag-0 header has a `data_size` field (see `parse_atrk_bytes`).
- Import a few clips in Blender and compare them with the game, for example `Idle_Talk_Angry_Hand_03` and a `NW_Wolf` clip.

Fix: add `2` to `_SUPPORTED_COMPRESSION_FLAGS` in [`core/atrk.py`](../core/atrk.py), so that flag 2 goes through the uncompressed path. Also update `is_importable_atrk_bytes`.

#### 3. Zones: legacy `light_entries`

Neverwinter zones import 0 lights. Their cells store lights in `light_entries` (`WorldLightEntryParsed`), not `light2_entries`. For example, `Az_Dale_Dwarven_Valley` has 51 light entries and `M9_Vizeran_Tower` has 186. `WorldLight2EntryParsed.base_light_data` is the same `WorldLightEntryParsed` struct, so the existing light code in [`core/zones.py`](../core/zones.py) (around line 575) can read both lists. The `intensity` from `light2_data` defaults to 1.0.

The probe also found Neverwinter cell lists that the importer does not read: `vertex_paint_color_sets` and `altpivot_entries`.

---

## Quality gaps

### Shader op coverage

The probe sampled 2,000 materials per game and counted those whose every op has a handler in [`blender_io/shader_graph_builder.py`](../blender_io/shader_graph_builder.py), not counting the root `output` op:

| Game | Every op handled |
|---|---|
| STO | 1,781 of 1,999 (89%) |
| Neverwinter | 1,369 of 2,000 (68%) |

The counts below are from the probe. Since then `worldspacenormal`, `jiggle`, `cartesiantopolar` and `uniqueoffset` have been translated, and `refract`, `refractandfade`, `functioncall`, `deferreddecal*`, `waterrefract`, `screencolor*` and `outlinetexture` are approximated.

Ops that were unhandled in Neverwinter, by the number of sampled materials that use them:

| Op | Materials | Notes |
|---|---|---|
| `worldspacenormal` | 263 | Also in STO (16), but far more common here |
| `functioncall` | 107 | |
| `terrainnxmaterial_preview` | 73 | Neverwinter terrain shader family (STO uses `terrainmaterial_preview`) |
| `sphericalcoordsws` | 68 | Not seen in STO |
| `refract` / `refractandfade` | 38 / 27 | |
| `deferreddecal` / `deferreddecal_unlit` | 26 / 20 | |
| `jiggle` | 25 | Vertex animation; can be ignored |
| `cartesiantopolar`, `waterrefract`, `screencolor*`, `outlinetexture` | 6–13 each | `screentexcoord` and `textureprojection` are now handled |
| `terrainnx_{1,2,3}detail`, `nw_mapsnap_*`, `hsv_to_rgb`, `colorvaluergb`, `gradientinterval`, `uniqueoffset` | 1–2 each | |

The op definitions ship in `shaders/operations/*.op` (341 files in Neverwinter), so add handlers in order of the table above. For terrain, [`core/terrain.py`](../core/terrain.py) already notes that `TerrainNX_<n>Detail` combines its tint as `2 * tint * detail.rgb`, not as `detail.rgb + 2 * detail.a * tint`. Check which form Neverwinter zones use.

### Character browser categories

`_classify_costume_category` in [`core/characters.py`](../core/characters.py) uses STO naming. On Neverwinter, 25,206 of 25,593 entries end up as `NPC`, 360 as `SPECIES` and 27 as `CREATURES`.

Many of the entries are single gear or item costumes, not whole characters, for example `Feet_Iron_Purple_T06_M_06`, `Arms_Greatweapon_Purple_S06_F_01` and `Primary_Trickster_Dagger_Purple_T06a_01`. They need Neverwinter-specific rules. Possible categories: Player classes, Mounts (`Mount_*`), Companions, Gear pieces (`Arms_`, `Feet_`, `Body_`, `Primary_`, `Secondary_`), Critters and Test (`Test*`, which should be hidden). The costume file path in `Playercostume.Bin` is probably the best signal.

### Zone categories

Zone categories come from the folder names under `bin/geobin/maps/`. These already read well, for example `adventure zone` (293), `ugc` (195), `fq` (44), `neverwinter_city` (43) and `epic_dungeons` (23). The 195 `ugc` (Foundry) maps should be filtered or folded into one group.

---

## Profile design

Add a `GameProfile` (for example in `core/game_profile.py`) that the VFS, catalogs and UI take from preferences:

```python
@dataclass(frozen=True)
class GameProfile:
    id: str                    # "sto" | "nw"
    display_name: str          # "Star Trek Online" | "Neverwinter"
    steam_app_id: str          # "9900" | "109600"
    install_names: tuple       # folder / registry / uninstall display names to look for
    candidate_piggs_dirs: tuple
    world_schema: dict
    material_schema: dict
    costume_schema: dict
    object_schema: dict
    features: frozenset        # {"ships", "characters", "props", "prefabs", "zones", ...}
    character_classifier: Callable[[str, str], str]
```

### Install detection

Parameterize [`core/sto_install.py`](../core/sto_install.py) by profile. It is currently STO-only: `STO_STEAM_APP_ID`, `_STO_NAME`, `_DRIVE_RELATIVE_ROOTS` and `CANDIDATE_PIGGS_DIRS`. Neverwinter values:

- Steam app ID `109600`, Steam folder `steamapps/common/Cryptic Studios/Neverwinter`
- Arc folder `Arc Games/Neverwinter`, Cryptic folder `Cryptic Studios/Neverwinter`, display name `neverwinter`
- Same `<root>/<Shard>/piggs` layout. Use the same shard order (`Live`, `Playtest`).

### Schemas

Keep STO's four generated modules as they are, and add `core/nw_world_schema.py`, `core/nw_material_schema.py`, `core/nw_costume_schema.py` and `core/nw_object_schema.py`. Add a `--game` option to `tools/gen_world_schema.py`, or just document the commands above. Its docstring subjects say "the STO …"; make them neutral.

### Catalogs and caches

- **VFS and caches:** `StoVfs` and `IndexCache` are already keyed by `piggs_dir`, so the caches stay separate per game. Consider renaming `StoVfs` to `CrypticVfs`, keeping the old name as an alias.
- **Catalogs:** `StoMaterialResolver`, `StoZoneCatalog`, `StoCharacterCatalog` and `StoPropCatalog` need the profile, or at least its schemas.
- **Ships:** `StoShipCatalog` is STO-only. Do not build it for Neverwinter.
- **Module caches:** [`ui/preferences.py`](../ui/preferences.py) keeps the VFS and catalogs in module globals (`_CACHED_*`). Switching profiles must clear them. The same reset path already handles a change of piggs folder.

### UI

- **Preferences:** a game selector, with a separate piggs folder and auto-detect for each game.
- **Panel:** the label and tab come from the profile. Hide the Ships tab when the `ships` feature is off.
- **Extension name:** keep the ID `sto_importer` so existing installs keep working. The display name could become something like "Cryptic Engine Importer (STO / Neverwinter)", but that's optional. Update `blender_manifest.toml`, the README and the File → Import labels to match.

### Tests

Add Neverwinter tests that skip when the install is missing, like the existing STO ones in [`tests/conftest.py`](../tests/conftest.py):

- every skeleton parses
- every animation parses
- a known zone loads with 0 warnings and more than 0 lights
- sampled costumes decode in structured form

---

## Phased plan

| Phase | Work | Size | Risk |
|---|---|---|---|
| 1 | Decoder fixes: SKEL u16 bone index, ATRK flag 2, zone `light_entries`. Update the format docs. | Small | Low; STO only gains |
| 2 | Profile layer: `GameProfile`, install detection per profile, Neverwinter schema modules, schema injection into `material_db` / `zones` / `player_costume`, preferences and panel changes, Ships tab hidden. | Medium | Medium; touches the UI caching and catalog construction |
| 3 | Neverwinter tests that skip without the install, and an end-to-end import check in Blender 5.2 (character, prefab, zone with terrain and lights). Save renders under `E:/tests/neverwinter/`. | Small | Low |
| 4 | Fidelity: shader ops (`sphericalcoordsws`, `terrainnx*`, …), Neverwinter character categories, `ugc` zone filter, check the `avatars/defaults` placeholder rule. | Medium, open-ended | Low |

---

## Reproducing the probe

Load the package from outside the repo with `sys.path.insert(0, "f:/GitHub")`, then:

```python
from STO_Blender.core import hogg, mset, wtex, skel, atrk
vfs = hogg.StoVfs(r"G:\SteamLibrary\steamapps\common\Cryptic Studios\Neverwinter\Live\piggs")
skel.parse_skel_bytes(vfs.read_bytes("animation_library/skeletons/NW_Wolf/skel_NW_Wolf.skel"))  # fails today
```

To try Neverwinter schemas before the profile layer exists, swap the dictionaries in place before building any catalog:

```python
import runpy
from STO_Blender.core import world_schema
world_schema.WORLD_SCHEMA.clear()
world_schema.WORLD_SCHEMA.update(runpy.run_path("nw_world.py")["WORLD_SCHEMA"])
```

Do the same for `material_schema.MATERIAL_SCHEMA`, `costume_schema.COSTUME_SCHEMA` and `object_schema.OBJECT_SCHEMA`.
