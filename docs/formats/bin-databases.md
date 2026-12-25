# `.Bin` Databases

This page lists each `Bin/*.Bin` file the addon reads, its record layout as far as the addon decodes it, and what the importer uses it for. For the container formats (ParseN, inline records, PackedStructStream, pstr), see [Cryptic `.Bin` containers](bin-containers.md).

Counts were taken on the Live patch `ST.374.20261101a.34` (December 2026) unless noted. They grow with nearly every patch.

**Legend.** **pstr** is a padded string (see [Conventions](conventions.md#string-encodings)). *String scan* means the field is not read from a fixed position: the record is scanned for printable ASCII runs (`[\x20-\x7e]{3,160}`) and matched by content. These fields are heuristic. *Schema* means the record is read with the client's own ParseTable by `FieldReader` ([`core/cryptic_struct.py`](../../core/cryptic_struct.py)), which decodes only the fields it is asked for and skips the rest by their stored size.

| Database | Body | Reader | Used for |
|---|---|---|---|
| [`Materials.Bin`](#materialsbin) | PSS | `StoMaterialResolver` | Material → shader template + texture stems |
| [`Costumematerial.Bin`](#costumematerialbin-cmat) | PSS | `StoMaterialResolver` | Costume material → CTEX / Materials.Bin / textures |
| [`Costumetexture.Bin`](#costumetexturebin-ctex) | PSS | `StoMaterialResolver` | Costume texture set → texture stems per slot |
| [`Costumegeometry.Bin`](#costumegeometrybin-cgeo) | Inline, schema | `StoMaterialResolver` | Costume part → bone, `.mset`, model, default materials |
| [`Modelheaders.Bin`](#modelheadersbin) | Inline | `StoModelHeaders` | Model → source `.mset`, skin bone list, mountpoints |
| [`Costumebone.Bin`](#costumebonebin) | Inline | `StoModelHeaders` | Costume bone → skeleton bone name |
| [`Species.Bin`](#speciesbin) | Inline | `StoShipCatalog`, `StoCharacterCatalog` | Species → skeleton, named costume presets |
| [`Playercostume.Bin`](#playercostumebin) | PSS | ship/character/prop catalogs | Costume → ordered parts, materials, textures, colors |
| [`Skelinfos.Bin`](#skelinfosbin) | Inline, schema | `load_skel_info_map` | Skeleton-info name → `.skel` path |
| [`Costumeskeleton.Bin`](#costumeskeletonbin) | Inline, schema | `load_costume_skeleton_map` | Costume skeleton name → `.skel` path |
| [`Objlib.Bin`](#objlibbin) | Inline, schema | `StoPropCatalog` | Object library group tree, transforms, material and texture swaps, tints |
| [`Dyncostume.Bin`](#dyncostumebin) | Inline, schema | `parse_dyncostume_bin` | Animated/dynamic props: skeleton + parts |
| [`Dynfx.Bin`](#dynfxbin-fx-spawned-costumes) | PSS | `StoFxCostumeIndex` | Costumes a ship's FX spawn on its bones |
| [`Dynfx.Bin`](#dynfxbin-vanity-shield-material-swaps) | PSS | `StoVanityShieldIndex` | Vanity shields: hull material swaps and the bones they cover |
| [`Dynanimchart.Bin`](#dynanimchartbin) | Inline | `StoFxCostumeIndex` | Anim chart: which clip a costume's anim bits play |
| [`Clientmessagesenglish.Bin`](bin-containers.md#localized-messages-clientmessagesenglishbin) | Inline | `load_english_messages` | English display names |

All databases are loaded lazily the first time a catalog needs them. A database that is missing or fails to parse is treated as empty.

The schemas are generated from the client by [`tools/gen_world_schema.py`](../../tools/gen_world_schema.py). Costumegeometry, Skelinfos, Costumeskeleton, Objlib and Dyncostume share [`core/object_schema.py`](../../core/object_schema.py) (set `objects`).

---

## Materials.Bin

**Body:** PSS, with an extra leading inline list that is skipped. The index entry layout is `pstr name; u32 bit_offset; pstr file` (see [PSS](bin-containers.md#record-index-entries)).

The decoded string list for a material is read by **position and content**:

| Position / content | Meaning |
|---|---|
| `[0]`, `[1]` | Source `.Material` path, material name |
| `[2]` | **Shader template** name, e.g. `Character_Master_…`, `Standard_Translucent_Veryhigh`, `Multi_Scroll_Template_01`. Picks the [shader kind](materials.md#shader-kinds) and transparency. Template names containing `nocutout` / `noalphacutout` suppress alpha cut-out. |
| A known **slot label** (`DiffuseMap`, `NormalMap`, `SpecularMap`, `Specex_Lumi_Alpha_Texture`, `LumiMap`, `ColorTint_Texture`, …) | Sets the slot for the **next** texture stem |
| A string that is a known texture stem | A texture reference. Assigned to the pending slot, or classified by suffix. |
| Strings containing `/`, `\`, `.` or a space | Skipped (paths, message keys) |

The full slot-label table is in [Materials & textures](materials.md#slot-labels).

The string list is **de-duplicated**: a string already in the list is not repeated. For example, a terrain material whose detail texture has the material's own name lists `DetailTexture` followed directly by the next input name.

### Op-input values

The string list is only the end of a record. Its numbers and its structure (which input of which op has which value) are in the bit stream before it. `MaterialDatabase` ([`core/material_db.py`](../../core/material_db.py)) decodes both, texture inputs included, as described next. Terrain materials use the same decoder. The op's input names, types and defaults are in the game's `shaders/operations/*.op` files.

### Whole records (schema-decoded)

Each record is a whole bit-packed struct, decoded with the client's ParseTables (`core/material_schema.py`) by `PackedStructBin.decode_record`. The record starts with its length `L` in **16 bits** (stream version 0, Materials.Bin), 24 bits (version 1) or **28 bits** (version 2: Costumetexture.Bin, Costumematerial.Bin, Playercostume.Bin). The struct follows, then at `L` the string list described above. Struct encoding is as in [Maps / zones](zones.md#bit-packed-encoding-packedstructstream). In addition, a reference field (`TOK_REFERENCE`, e.g. `PhysicalProperties`) is stored as a pooled string, a non-pooled string (e.g. `PCTexWords.Text`) is stored inline as 8-bit characters up to a NUL, and `MaterialData.MaxReflectResolution` is 8 bits wide. The plain-binary templates in the leading list store `FN` (CurrentFile) as a u32 index into `Files1`.

| Database | Struct | Records | Decode exactly |
|---|---|---|---|
| `Materials.Bin` leading list | `ShaderTemplate` (plain binary) | 671 | 671 |
| `Materials.Bin` | `MaterialData` | 22,643 | 22,641 |
| `Costumetexture.Bin` | `PCTextureDef` | 5,708 | 5,708 |
| `Costumematerial.Bin` | `PCMaterialDef` | 7,500 | 7,500 |
| `Playercostume.Bin` | `PlayerCostume` ([`core/costume_schema.py`](../../core/costume_schema.py)) | 23,546 | 23,546 |

What the fields mean, and how the importer uses them, is on [Materials & textures](materials.md#shader-templates-and-material-values).

## Costumematerial.Bin (CMAT)

**Body:** PSS (`PCMaterialDef`: `Material` = the Materials.Bin material it draws, default CTEXs, allowed `Texture` list; see above). A costume material ("CMAT") is named in `Playercostume` / `Costumegeometry` records. A costume material can share its name with a `Materials.Bin` record (558 do, and 23 of those draw something else). Only costumes mean the costume material; props, prefabs and maps name the `Materials.Bin` record (`resolve_graph(..., as_costume=False)`). The channel fallback reads only its string list. Its string list after `[0]` (name, scope, `.Cmat` path, `M.*` message key, `Trim_*`) mixes:

* **CTEX names** (found in `Costumetexture.Bin`),
* **Materials.Bin names** (the underlying shader material), and
* bare **texture stems**.

`_populate_from_cmat` sorts these into three lists and resolves them in this order: Materials.Bin first (to set the shader kind and transparency), then CTEX sets (costume-chosen CTEXs first, then CTEXs whose names share the most `_` tokens with the CMAT), then direct texture stems.

## Costumetexture.Bin (CTEX)

**Body:** PSS (`PCTextureDef`: `OrigTexture` → `NewTexture` plus `ExtraTexture` pairs, the swaps the shader-graph path applies). A CTEX names the textures for one costume texture set. It can also drive one constant of the material by a slider (`ValueOptions`) and limit where a movable texture such as a scar may sit (`MovableOptions`); see [Parts](#parts-schema-decoded). The channel fallback reads it by string order: its string list contains `Default_*` **template placeholders**, each followed by the real texture for that slot:

| Placeholder prefix | Next texture goes to |
|---|---|
| `default_specex_lumi_alpha` | packed `_E` (SpecEx/Lumi/Alpha) |
| `default_colortint` | tint mask (`_C`) |
| `default_basediffuse`, `default_diffuse`, `default_alpha_d` | diffuse |
| `default_basenormal`, `default_normal` | normal |
| `default_specular` | specular |
| `default_overall`, `default_roving`, `default_forehead` | ignored (detail / overlay maps) |

## Costumegeometry.Bin (CGEO)

**Body:** inline records (`PCGeometryDef`). A CGEO is a costume part: one piece of geometry attached to one bone. The fields up to the material list:

```
pstr  Name              CGEO name (lookup key, case-insensitive)
pstr  Scope             e.g. "ship_fe5/…" (ships are grouped by the first path segment)
u32   FileName          index into Files1
u32   size; displayNameMsg   DisplayMessage; begins with a pstr message key
pstr  Bone              costume bone the part attaches to
pstr  Geometry          .mset stem
pstr  Model             model inside the .mset
pstr  MirrorGeometry    CGEO of the opposite side ("" = none); set in 2,244 records
pstr  DefaultMaterial
u32   material_count
material_count × pstr   allowed / alternate materials
```

`materials` is the de-duplicated list `[default_material, *alternates]`. When an `.mset` names a placeholder material, `_find_cgeo` locates the part's CGEO by name, model or `.mset` stem. It tries name variants: a stripped `geo_` prefix, normalized trailing digits, and a `_01` fallback. `_pick_default_cmat` then picks a material, skipping `mirror` / `destroyed` / `terran` / `remastered_old` variants and preferring one that shares ≥ 2 name tokens with the model.

To map a CGEO to a file, the catalogs try `mset_name`, then `name`, then `model_name` against the VFS `.mset` stem index.

## Modelheaders.Bin

**Body:** inline records. Uses the ParseN [`Files1`](bin-containers.md#files1-section) table.

```
pstr  full_name               "stem.Model" or "Model"
u32   files1_index            index + 2 into Files1 (0 and 1 are reserved sentinels)
u32   altpivot_count          (≤ 1024)
altpivot_count × {
    u32  sub_size
    sub:
        pstr  name            "Mountpoint_<bone>" for mountpoints; other names ignored
        f32   rot[3]          pitch, yaw, roll (radians)
        f32   pos[3]          position (Cryptic space, feet)
        f32   scale[3]        1 except on a few hundred parts; not applied
}
u32   bone_count              (1 … 512)
bone_count × pstr             skin bone names (the matrix palette for MSET BLK_MATIDXS)
```

The addon uses it to build:

* **model → `.mset`**: `Files1[files1_index - 2]` gives the source file. Its stem is matched to a VFS `.mset`. Used to resolve Objlib model names.
* **skin bone list**: maps MSET per-vertex matrix indices to bone names. See [MSET skin weights](mset.md#skin-weights).
* **mountpoints**: `{bone: (x, y, z, pitch, yaw, roll)}`, used by [`apply_mountpoint_overrides`](skel.md#mountpoint-overrides-ships). About 110,000 mountpoints on 5,762 models, most of them turned.

**Mountpoint rotation.** The bone turns by `R_y(yaw) · R_x(−pitch) · R_z(−roll)` (column vectors, Cryptic axes): the matrix of a map placement with pitch and roll reversed. This was found by trying every axis order and sign. Only this one gives the five nacelles set evenly around the Ba'ul hull (`Ship_Bau_Baud1`) one shared orientation, and it matches the Elachi `Ship_Ela_Eb1x` nacelles, whose skeleton already holds the same turn, to 0.7°. The windows around the Aetherian spinners face along it within 2–3°.

Each table is keyed by both the full lowercase name and the part after the last `.`.

## Costumebone.Bin

**Body:** inline records.

```
pstr  costume_bone_name
u32   size; u8 display_name_message[size]
u32   file_index
7 × { u32 size; u8 data[size] }     skipped sub-structures
pstr  region
pstr  skeleton_bone                 the actual skeleton bone name
```

`resolve_skeleton_bone` uses it, together with case-insensitive matching, a stripped `prefix_`, and stripped `winpods` / `windows` suffixes, to find which skeleton bone a costume part attaches to.

## Species.Bin

**Body:** inline records. Only the first field is read at a fixed position. The rest is a *string scan*.

| Item | How it is found |
|---|---|
| species id | `pstr` at offset 0. Ship species start with `Ship_`. |
| skeleton | First scanned string ending in `_skeleton` |
| faction (ships) | Tokens in the first 8 strings: `_fed_` → Federation, `_klg_` → Klingon, `_rmn_` / `_rom_` → Romulan, `_dom_` / `_jem_` → Dominion |
| costume presets | String triples `PresetName`, `Species.<sp>.Costume.<Preset>` (message key), `<CostumeId>`. The costume id must exist in `Playercostume.Bin`. |
| display names | `Species.<sp>.Name` and the preset message keys, looked up in `Clientmessagesenglish.Bin` |

Ship species also define the **ship kits**. A kit collects every CGEO whose scope starts with `ship_<code>`, plus every `.mset` whose filename matches `^(geo_)?(ship_<faction>_<code>)_…`. VFS `.mset` prefixes that no species covers become extra kits.

A kit's or retail ship's **skins** (`StoShipCatalog.resolve_kit_skins`, `resolve_retail_skins`) are what the ship tailor lets you put on it. A retail ship starts with its own costume; a kit with its species' first preset. The species' other presets follow, then the hull materials. Only hull parts whose CGEO lists two or more materials count as a choice (a one-item list such as the Constitution's `Mat_Ship_Fed_Tos_Nacelle_Outer` caps is a fixed piece). A material is offered if at least half as many of those parts list it as list the most-listed one, which keeps per-part extras out (Fc1 offers its 27 tailor materials, each listed by up to 89 of its 126 hull parts, but not `Ship_Prt_Brg_Overlay`, listed by 25). A material skin puts that material, with its own colours, on every hull part that lists it, and on hull parts that list nothing but wear an offered material (a few parts, such as damaged versions; 14 of the Constitution's 126 list nothing); window pods and decals keep the first skin's style. Kit parts are keyed by `.mset` path, retail parts by CGEO name: the Fs5a shows one mission-pod window mesh under two CGEOs in two materials. The menu name is the material's English tailor name: the fourth string of its `Costumematerial.Bin` record is an `M.*` message key (`Ship_Rmn_Type0` → `M.Zhflcf1` → "Aged Romulan").

A kit's preset skin is also a **configuration** (`resolve_kit_preset_parts`): the kit `.mset`s its costume's CGEOs resolve to. A kit imports showing only its default preset's parts, and switching to another preset shows that preset's parts and hides the rest; hull-material skins leave the parts shown as they are. A kit's slots can hold several ships' parts. The Aetherian Dreadnought's Missionpod slot holds the Nirvana's (`Aetb1`) and the station's (`Aetsb1`) pods next to its own, and the Nirvana's sorts first, so the first-part-per-slot rule showed the wrong pod. The preset's parts are sorted first, so bone mountpoints come from the parts it wears. A preset counts as a configuration only if at least half of its hull parts (not window pods or decals) are the kit's. A kit keyed by a shared species code can carry another faction's presets: the Kazon `ship_kd1` kit holds the Klingon `Kd1a` window pods and decals but none of its hull. A kit whose default preset is no configuration keeps the first-part-per-slot rule. 447 of 810 kits have a configuration; in 108 the default preset wears a different part than the first one in some slot, and in 151 the presets differ in parts. Bones are fitted to the default preset's parts at import and are not refitted when the preset changes.

## Playercostume.Bin

**Body:** PSS. Every costume (player species presets, bridge officers, NPCs, creatures, ships, animated objects) is a record. The source file path classifies it:

| Source path contains | Catalog / category |
|---|---|
| `/ships/` (not `/mt/`) | Ships (NPC/hero ships, if not already a species preset) |
| `/objects/`, `/turret/`, `/drones/` | Animated props |
| `/test/`, `test_…` | Characters, TEST |
| `/items/`, `/overlay/` | Characters, OUTFITS |
| `/bridgeofficers/`, `/boff/`, `boff_…` | Characters, BOFF |
| `/species/player/`, `/tailor_presets/` | Characters, SPECIES |
| `/beasts/`, `/spider/`, `/scorpion/`, … | Characters, CREATURES |
| otherwise | Characters, NPC (excluding `/costume_fx/`) |

Names ending in `_unlock` are skipped.

### Parts (schema-decoded)

The whole record decodes as `PlayerCostume` (see [Whole records](#whole-records-schema-decoded)); [`core/player_costume.py`](../../core/player_costume.py) reads it. The fields the importer uses:

| Field | Meaning |
|---|---|
| `Skeleton` | Costume skeleton name |
| `ColorSkin` | Skin colour, RGBA U8 |
| `Part[]` | One entry per costume bone (`PCPart`) |
| `Part.Bone`, `Part.Geometry` | Costume bone and its **CGEO** |
| `Part.Material` | The part's **CMAT** (or a Materials.Bin name) |
| `Part.PatternTexture`, `DetailTexture`, `SpecularTexture`, `DiffuseTexture`, `Movable.MovableTexture`, `ArtistData.ExtraTexture[]` | **CTEX** chosen for the CMAT's slots, e.g. the ship trim `Trim_3_C` (swaps `TrimLink_C`). Unset: the CMAT's default (`TrimLink_C` is itself a texture). `None` means no choice |
| `Part.Color_0` … `Color_3` | The part's tint colours, RGBA U8. Fixed arrays are sparse, so an omitted channel is 0. `CustomColors.glowScale` multiplies each one (0 or 1 = no glow), so a glowing colour can pass 255 |
| `Part.TextureValues`, `Movable` | Sliders (−100 … 100, 0 = the texture's default) for the constant that a chosen CTEX drives, e.g. scar strength, and the place, size and turn of the movable texture |
| `Part.CustomColors` | `Reflection` and `specularity` weights per tint region, percentages: the constants `ReflectionWeight` and `SpecularWeight` |
| `Part.ArtistData.ExtraColor[]`, `ExtraValue[]` | Constants of the material by name (`pcName`). Colours are 0–255. Values are percentages, except tilings (`constantType` 2) and the scale half of a rotate-and-scale (5) |

`ColorLink` / `MaterialLink` are the tailor's "same colours / material on every part" switches. The record already holds each part's resolved values, so the importer ignores them.

The last three rows become a part's `MaterialOverrides` (`_part_overrides`), which change the named ops of its material graph (see [Materials](materials.md#what-a-costume-prefab-or-map-changes)). 10,968 of 18,925 characters and 326 of 2,612 ships use them.

**Retail ships** use these parts: each part's CGEO, CMAT, CTEX choices and colours go straight to the material builder. Parts whose geometry has no `.mset` are skipped. A part's material falls back to its CGEO default when `Material` is not a known CMAT or Materials.Bin name. 2,564 of 2,612 retail ships carry costume colours and 1,638 carry CTEX choices; 39 (vanity shields) have no parts. **Characters** use the decoded parts the same way: 18,924 of 18,925 catalogued characters decode with parts, and every part carries its colours. The record's `ColorSkin` is the skin colour. **Costume props** (`/objects/`, `/turret/`, `/drones/`) are read the same way too.

### String list interpretation

The string-order fallback, used for character and ship costumes that do not decode:

| Position / content | Meaning |
|---|---|
| `[0]` | Costume name |
| `[3]` (or the first match in `[2:8]`) | **Costume skeleton** name, if it resolves through `Skelinfos`/`Costumeskeleton` or a `.skel` stem |
| any string ending in `_skeleton` | Ship skeleton name |
| a **CGEO** name | Starts a new part |
| a **CMAT** / Materials.Bin name right after a CGEO | That part's material |
| **CTEX** names after the CMAT | That part's preferred texture sets |
| anything else | Ends the current part's CTEX list |

The ship and character resolvers then apply extra rules:

* **Ships** keep an active material per *bucket* (`hull`, `winpod`, `idname`, `idnumber`, `fleetlogo`, `decal`). A material string applies to the latest part's bucket and back-fills earlier parts in that bucket that have no material.
* **Characters** copy explicit materials across mirrored L/R bones (`ArmL` ↔ `ArmR`, `…_L` ↔ `…_R`). Parts still without a material use their CGEO default. Costume colors come from the bit stream ([Packed fields](bin-containers.md#packed-fields-playercostume-colors)).

## Skelinfos.Bin

**Body:** inline records (`SkelInfo`). `Name`, then `Skeleton`: the `.skel` path relative to `animation_library/skeletons/`, with or without its extension.

## Costumeskeleton.Bin

**Body:** inline records (`PCSkeletonDef`). `Name` is the skeleton a costume or species names, and `Skeleton` is the `Skelinfos.Bin` entry it plays on. So a costume finds its `.skel` in two steps, costume skeleton → SkelInfo → file ([`core/skeletons.py`](../../core/skeletons.py)). File names are no substitute: several ships' `…_Skeleton` share one file, and following the names instead gave 16 ships the wrong skeleton and 65 none.

The record also lists the FX the skeleton's wearer always runs (`Cfx_Ship_Aetherian_Costume_Spinners`, `Fxshipdamage_*`, …): a *string scan* match against `Dynfx.Bin` names. See [Dynfx.Bin](#dynfxbin-fx-spawned-costumes).

Only a name missing from both tables (a kit found by its files has none) is matched against the `.skel` file names. When a stem matches several files, the stem index prefers `/ground/` and penalizes `/old/`, `_test`, `/face/`, `/coredefault/` and `/space/ships/` (characters). For ships, `/space/ships/` is preferred.

## Objlib.Bin

**Body:** inline records, read from the ParseN payload start. Each record is a **GroupDef**: a node in the object library that can hold a model and/or child group references. It is decoded with the client's ParseTable; `GroupDef` reaches 169 structs, and `FieldReader` skips the ones the importer has no use for. All 157,259 records decode. The fields used:

| Field | Meaning |
|---|---|
| `nameuid`, `Name`, `Scope` | Group id, name, and folder, e.g. `Weapons/…`, `Encounters/UGC/…` |
| `Group[]` (`GroupChild`) | Children: `nameuid`, `Name` or `DebugName` (one of the two is set), `Pos[3]` (Cryptic space, feet), `Rot[3]` (pitch, yaw, roll in radians), `VScale[3]` |
| `Model` | The group's own model, a [Modelheaders](#modelheadersbin) name |
| `ModelScale[3]` | Scales that model only, not the children. Set in 5,675 groups, e.g. 0.5 on `Sector_Edgesignage_01` |
| `TexSwap[]` (`TexSwapLoad`) | Swaps `origswapname` → `repswapname`; `ismaterial` tells material swaps from texture swaps. 8,901 groups swap materials and 511 textures |
| `MaterialProperty[]` (`MaterialNamedConstant`) | Constants of the material by op name (74 groups) |
| `TintColorHSV0` (with `HasTint0`), `TintColorOffsetHSV0` (with `HasTintOffset0`) | Object tint: hue in degrees, saturation, value. The value may pass 1 |
| `Animation` (`WorldAnimationProperties`) | Looping motion, below |
| `Physical` (`WorldPhysicalProperties`) | Flags. `Visible = 0`, `EditorVisibleOnly`, `OnlyAVolume`, `OcclusionOnly` or `ShadowMapOnly`: the game does not draw the group's own model (17,368 groups). `RandomSelect`: shows one of its children (1,493 groups) |

**Passing down.** Swaps, constants and tints apply to everything below a group:

* Swaps chain from the inside out: a child's swap is applied first, then its parent's swap to the result (`compose_swaps`).
* For constants and `TintColorHSV0` the innermost group wins. Tint offsets add up. The result is converted to RGB (`hsv_to_tint`) and stored as the object's colour, which the materials read as `Color0`.

**Random alternatives.** The importer picks one child of a `RandomSelect` group. The pick depends on the place in the tree, so the same prefab always imports the same way, but the game's own pick can differ.

**Animation** ([`core/world_anim.py`](../../core/world_anim.py)):

```
f32 TimeOffset              -1 in 2,796 of 3,088 groups (presumably a random phase)
f32 SwayAngle[3], SwayTime[3], RotationTime[3], ScaleAmount[3], ScaleTime[3], TranslationAmount[3], TranslationTime[3]
u8  TranslationLoop, LocalSpace
```

3,088 groups are animated: 1,801 rotate, 966 translate, 802 sway and 423 scale. 110 more have an `Animation` that moves nothing and are dropped. Examples are every bridge kit, the ship messhalls and `Tzenkethi_Space_Asteroid_Accelerator_01`, whose `Animated_Rings#N` groups spin their rings about local Z with `RotationTime.z` of 10 / −20 / 50, 7 / −12 / 30 and 2 / −5 / 17. Maps that place such a prefab carry the same values in their `animation_entries`.

A catalog entry's `animated_parts` counts the animated groups in its expanded tree (with repeats). The **Prefabs** browser lists every non-weapon Objlib entry that is a multi-part prefab or has animated parts (`PropEntry.is_prefab`: 27,808, 5,380 of them animated). The **Props** browser lists every entry that is not in category PREFABS, 76,892 in all. The 2,594 single objects with animated parts are in both. On import, an animated node gets an empty for its static transform, and below it one empty per kind of motion (`_Move`, `_Sway`, `_Spin`, `_Pulse`), each keyed over one period with a Cycles modifier ([`blender_io/world_anim_builder.py`](../../blender_io/world_anim_builder.py)). Spins use `REPEAT_OFFSET`, so the angle keeps growing. Axes map as in [Conventions](conventions.md#coordinate-system): Cryptic X, Y, Z become Blender X, Z, −Y.

**Filtering and categories:**

* A group's own model is left out when its flags hide it (above). That removes editor markers such as the seated mannequins, `Node_1ft` and `Anim_Node_Generic`, and volumes, triggers and occluders. Its children are still imported: `Room_Volume` groups hold real rooms.
* Groups and children are also judged by name, because the flags leave about 6,000 collision proxies visible, of which the installed maps place 4. Skipped are names with `_coll` (but not `_collect…`, `_collar…`, `_collaps…`, which are real models, nor `No_Coll`, `No_Collision` and `Collision_Removal`, which mark drawn geometry), names ending in `_col`, and names with `_occluder`, `diffuse_probe`, `light_probe`, `specular_probe`, `sound_emitter` or `invisible`. The editor's light markers (`omni_light`, `spot_light`, …) are matched by model name.
* `Encounters/UGC/…` scopes are excluded.
* Category: **WEAPONS** if the scope is `Weapons/…` or the name starts with `wep_`. **PREFABS** if the group has children and ≥ 2 meshes. **ENVIRONMENT** otherwise.

**Not supported:** groups whose look is made at run time from `Planet`, `Building`, `DebrisField` or `Curve` structs import without that part.

`resolve_objlib_tree` expands a group into an instance tree. It is cycle-safe and bounded by a depth limit (default 64) and a mesh-instance limit (default 25,000, the **Max Prefab Instances** setting; 0 = unlimited). In the live data the largest prefab expands to about 10,900 instances and the deepest chain is 17 levels. An `ObjlibTreeStats` passed as `stats` reports how many instances were imported and how many were cut by either limit; the prop operator turns that into a warning, and the prefab's collection records it as `sto_tree_truncated` / `sto_tree_summary`. Child transforms are converted as described in [Conventions](conventions.md#coordinate-system). Meshes that share the same `.mset`, model, LOD and swaps are instanced.

## Dyncostume.Bin

**Body:** inline records (`DynCostumeInfo`). Dynamic or animated costume objects (drones, FX objects, NPCs in cutscenes, …): 397 with parts. `Name`, `SkelInfo` (a [Skelinfos](#skelinfosbin) name) and `CostumePart[]`:

| Field (`DynCostumePart`) | Meaning |
|---|---|
| `BoneName`, `ClickedBoneName` | Bone; the second is used if the first is empty, then `Base` |
| `Geometry`, `Model` | `.mset` stem and the model in it. No model: the one named like the file |
| `Material` | A `Materials.Bin` name, never a costume material. `white`, `none` and `default` mean the model's own |
| `TextureSwap[]` | `OldTexture` → `NewTexture`. The old name is the texture the `Materials.Bin` record lists, often a `Default_*` one |
| `UseColor[]` | `Color0` … `Color3`: RGBA, times `glow` |

Parts whose model is neither in Modelheaders nor in the VFS are dropped.

**Skin colour.** A dynamic costume stores none, and the `Color0` of its skin parts is their clothing colour. Most humanoids share their name with a player costume (156 of the 216 with skin), so the importer takes the skin colour from there. The rest stay untinted.

## Dynfx.Bin (FX-spawned costumes)

**Body:** PSS, one record per FX, read only as its string list (`get_strings`): the record name and its `.Dfx` path lead, then the names the FX refers to. Among them `StoFxCostumeIndex` picks out three kinds by which name set they belong to:

- another FX (a `Dynfx.Bin` name): a child FX,
- a costume (a `Playercostume.Bin` name): spawned at the FX's bone,
- a bone of the ship's skeleton: where this FX and its children attach. An FX that names none (`ParentFX`) attaches at its parent's bone.

Starting from the costume skeleton's FX list ([Costumeskeleton.Bin](#costumeskeletonbin)), the walk yields `(costume, bone)` pairs. Only the Aetherian ships use this in the live data:

| Ship skeleton | Costume FX | Costume → bone |
|---|---|---|
| `Ship_Aetd1_Skeleton` | `Cfx_Ship_Aetherian_Costume_Spinners` | `Ship_Aet_Aetd1_Triangles_Corner` → `Fxspinnercornertl` / `tr` / `tf`, `Fxspinnerbottom`; `..._Triangles_Top` → `Fxspinnertop` |
| `Ship_Aetb1_Skeleton` | `Cfx_Ship_Aetb1_Costume_Squares` | `Ship_Aet_Aetb1_Squares` → `Missionpod` |
| `Ship_Aetsb1_Skeleton` | `Cfx_Ship_Aetsb1_Costume_Diamonds` | `Ship_Aet_Aetsb1_Diamonds` → `Missionpod` |

The spawned costumes are object costumes (`CostumeType` 5) on the `Core_Uberobject` skeleton. Their parts sit on sub-skeleton bones (`Core_Uberobject.Head`), and their meshes are skinned to its `Hips` / `Waist` / `Chest` / `Head`. The importer builds that skeleton, bone-parents it to the ship bone so the ship's own bone animation (scale included) carries it, and plays the costume's clip in a loop. Kits leave out the static copies of those models (the `.mset`s of the Dreadnought's triangles, the Nirvana's mission pod): the ships' own costumes do not wear them.

### FX placement (position, rotation, scale)

An FX can also move what it spawns. Its first keyframe can set `Position`, `Scale` and `Orientation`, and the spawned costume (or child FX) is placed by them. `StoFxCostumeIndex.fx_transform(fx)` returns them as an `FxTransform` (`position` (x, y, z), `scale` (x, y, z), `orientation` quaternion (x, y, z, w)), all in Cryptic axes. An FX that sets none returns identity.

**Keyframe layout.** The keyframe struct's columns come from the client's ParseTable (`_KEYFRAME_COLS` in [`fx_costumes.py`](../../core/fx_costumes.py)): `Position` (3), `DrawOffset` (3), `Velocity` (3), `Scale` (3), `HSVShift`, `TexOffset`, `TexScale`, `Color`, `Alpha`, `Drag`, `TightenUp`, `Gravity`, `Orientation` (4), …, `SplatProjectionOrientation` (4). All are `f32`. A fixed array is written sparse: for each element present, a `1` bit, a `packed(1)` index step and the `f32`; a `0` bit ends the array. A single float is a bare `f32`. Each field is followed by a "more" bit and, if set, a `packed(2)` column step to the next field.

**Finding the keyframe.** The FX record's root struct is assembled at run time, not from a static table, so the keyframe is not at a known offset. `decode_fx_keyframe` reads the record's packed bits (`get_record_bits`) from every bit offset and column. A read counts only if all of these hold:

- every field holds a non-default value (two `0` bits are not a keyframe),
- every value is finite, at most 1e5 in size, and either zero or at least 1e-12 (denormal-size values are bit noise),
- no `Scale` component is zero,
- every quaternion column is unit length (within 2e-3),
- at least one quaternion column is present, and the struct ends there.

The quaternion test is what makes this reliable. Every keyframe the client writes has one: `Orientation` if set, and `SplatProjectionOrientation` (0, 0, 0, -1) always. Random bits almost never decode to a unit quaternion. Without that test, a stray float early in the record read as `Position` (0, 0, -272). The earliest read wins: later reads end at the same bit but see only a tail of the fields, and if they start inside the first array, they shift its indices.

**Rotation convention.** `Orientation` is stored like skeleton rotations: the **conjugate** quaternion, in Y-up axes. The decoder normalizes it and flips its sign if needed so that `w ≥ 0` (q and -q are the same rotation, and identity then compares equal). The importer converts it with `_cryptic_quat_to_blender`, giving Blender `(w, -x, z, -y)`, as for bones ([Conventions](conventions.md#coordinate-system)). Authored values keep float noise: the bottom spinner's `w` is stored as -8e-08.

**Composition.** Each FX's transform is translate, then rotate, then scale, in its parent's space. Along a chain they compose from the outermost FX inward:

```
M = M(outer FX) · … · M(inner FX)
M(FX) = T(position) · R(orientation) · S(scale)
```

The chain starts at the FX that names the attach bone. An FX that names a bone resets the chain, so the transforms of the FX above it do not carry over. Its own transform then comes first. An FX that names no bone (`ParentFX`) adds its transform to its parent's chain. `ShipFxCostume.transforms` holds the chain for each spawned costume.

The importer turns the chain into one matrix (`fx_placement_matrix` in [`ship_assembler.py`](../../blender_io/ship_assembler.py)). There, position converts as `(x, -z, y)` times the import scale, the quaternion as above, and scale as `(sx, sz, sy)`. That matrix becomes the spawned costume's sub-skeleton `matrix_basis`. The sub-skeleton is bone-parented to the attach bone, so the offset is in the bone's space and follows its animation, scale included. The Dreadnought's FX bones have identity rest rotation, so the keyframe is the whole orientation.

**Decoded values.** The Dreadnought's spinners have these values, as stored (conjugate, Cryptic axes). The rows are the FX under `Cfx_Ship_Aetherian_Costume_Spinners`, shortened to `C_…` / `P_…`. That root FX sets no transform. `C_` FX name the bone. `P_` FX name `Spawnfx` and the costume (`Ship_Aet_Aetd1_Triangles_Corner` or `_Top`).

| Bone | FX chain | Position | Scale | Orientation (x, y, z, w) | Result |
|---|---|---|---|---|---|
| `Fxspinnercornertl` | `C_…_Corner_Tl` | | | identity | |
| | `P_…_Corner_Tl` | (0, 0, -1) | (0.9, 1, 1) | (0, 0, -0.7071, 0.7071) | 90° about Z: on its side |
| `Fxspinnercornertr` | `C_…_Corner_Tr` | | | (0, 0, 0.7071, 0.7071) | 90° about Z |
| | `P_…_Corner_Tr` | (-1, 0, -0.6) | | (0, -0.5, 0, 0.866) | then 60° about Y |
| `Fxspinnercornertf` | `C_…_Corner_Tf` | | | (-0.7071, 0, 0, 0.7071) | 90° about X |
| | `P_…_Corner_Tf` | (0.75, 0, -0.65) | | (0, 0.2588, 0, 0.9659) | then 30° about Y |
| `Fxspinnertop` | `P_…_Top` | | | (0, 0.2588, 0, 0.9659) | 30° about Y: fits the triangular opening |
| `Fxspinnerbottom` | `P_…_Bottom` | (-0.7, 0, -0.75) | | (-0.2588, 0, -0.9659, 0) | 180° about an axis 15° off Z: upside down |

Blank cells are defaults: position 0, scale 1. Every corner spinner then points outward from the hull. The other two Aetherian ships have no rotations. The Nirvana's squares attach with identity transforms. The station's diamonds are scaled (0.9, 0.7, 0.9) by `Animfx_Sto_Aetsb1_Diamonds`, so they are flattened on the up axis. Without these transforms the spinners would stand upright and cut through the hull. Decoding takes about 0.05 s per FX, and the result is cached.

## Dynfx.Bin (vanity shield material swaps)

A vanity shield, and a reputation or lockbox shield set that changes the hull's look, runs an FX that swaps the hull material while it is equipped. `StoVanityShieldIndex` ([`core/vanity_shields.py`](../../core/vanity_shields.py)) reads the swaps as string lists. The FX is usually a pair: `Cfx_<item>_Materialswap` starts the swap and stops it on cloak, and its child `C1_<item>_Materialswap` holds the swap itself:

```
C1_Lbfx_Cb32_Borg_Vanity_Shield_Materialswap, <.Dfx>, Start, Ship_Brg_Typeh3, Shipwidefx,
  Nacellel, Naceller, Nacellelb, …, Missionpod, Saucer, Hull, …, Stanchionrgun, Killshieldswap, Kill
```

- **Material**: a `Materials.Bin` record. Ship hull textures share one atlas layout per faction, so one material fits every hull; the nacelle grilles and deflector glows change with it. The nine Baseball materials all use `Ship_Mat_Ris_Type2_D` under different team colours.
- **Bones**: costume bones without the ship prefix. `Saucer` covers `Fc4_Saucer` and `Aetd1_Saucer`. Records list 47 bones, or 35 in newer ones that drop the `*gun` / `*joint` bones. Window pods (`*winpods`), decals (`*decal`, `*idname`, …) and glass and accent parts (`*aa`, `*lights`) are never listed, so they keep their own materials. The Omega record adds `Nacellelaa`.

**Detection.** A record is a vanity shield swap when all of these hold:

- its name contains `shield` and not `test`,
- it lists the bones `Hull`, `Saucer`, `Nacellel` and `Naceller`,
- it names a `Ship_*` / `Mat_Ship_*` material the resolver knows.

The same mechanism drives combat effects (`Fx_*` / `Mfx_*` overlay materials, `Hull_Plasmafire`, `Feedback_Shield`), damage decals and cloaks; the material test leaves them out. A few sets have only the `Cfx_` record, holding the material itself (`Cfx_Ship_Bre_Loot_Shieldfx_Materialswap`). Records that swap in the same material are one look and are merged (the Undine reputation set and its loot shield). The live data has 78 looks.

**Names.** The client has no link from an item (`Itemdef`, server data) to its FX, and item name messages are keyed by hash. `_KNOWN_LABELS` holds the in-game names, matched by hand. The game's vanity shield list runs in release order, so lockbox shields were placed by the lockbox number in their FX name (`Cb34` Zhat Vash … `Cb42` Platinum), and reputation shields by reputation and tier (tier set, then T6 vanity). Each match was then checked against the look. A few shields are missing from that list (Cryptic 20th, NVIDIA, Voth, the 2026 Iconian shields); they are named from their item costume in `Playercostume.Bin` (`Defs/Costumes/Ships/Prt/`). Swaps that no item costume uses are marked "(no item)". A shield added by a later patch is labelled from its FX name, with faction codes spelled out (`Cfx_Ship_Bre_Loot_…` → "Breen Shield", `Cb26` → "(Lockbox 26)").

**Applying.** The importer stores each part's costume bone on its object (`sto_costume_bone`) and the active shield on the ship's collection (`sto_vanity_shield`). Every skin applied while a shield is set gives the shield's material to the parts on its bones, with no Ctex choices or colours. Taking the shield off rebuilds the active skin.

## Dynanimchart.Bin

**Body:** inline records, read by *string scan*. After the chart name and its file come the bits the chart uses (some as comma-joined combinations), then entries of the form `Default, <move>, <bit>…`:

```
Core_Uberobject, Core/Core_Uberobject, Base, Freeze, …, Atherianmode, Aetb1, Aetsb1, Atherianmode, Stun, …,
Default, Default, Core_Uberobject_Idle,
Default, Sto_Uberobject_Atherian_Ship_Idle, Atherianmode,
Default, Sto_Uberobject_Aetb1_Ship_Idle, Aetb1,
Default, Sto_Uberobject_Atherian_Ship_Disabled, Atherianmode, Stun, …
```

A costume's `ArtistData.ConstantBits` ([Playercostume.Bin](#playercostumebin)) pick the entry whose bits it holds the most of. The chart has the costume skeleton's name, and the move names the `.atrk` stem played.
