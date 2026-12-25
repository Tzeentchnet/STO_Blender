# Roadmap: Future & Deferred Work

This list collects known gaps, shortcuts and possible features found in the current code. Items are candidates, not commitments.

**Priority:** 🔴 high (blocks visible content or correctness) · 🟡 medium (fidelity / robustness) · 🟢 low (nice to have)

Each item links to the code it concerns. The format pages under [`formats/`](formats/) describe the current behavior.

---

## Skeletons & Animation (SKEL / ATRK)

| | Item | Notes |
|---|---|---|
| ✅ | ~~Decode wavelet-compressed `.atrk` clips~~ | Done: `compression_flag == 1` clips (zlib'd u16 CDF 9/7 coefficients per Euler/position/scale channel) now decode. See [ATRK format](formats/atrk.md#compressed-clips-compression_flag--1). |
| 🟢 | Thin out per-frame keys from compressed clips | Decoded clips are keyed on every frame. Removing keys that linear interpolation already predicts (within a tolerance) would cut Action size. |
| 🟡 | Replace path-based clip↔skeleton matching | `find_animations_for_skeleton` uses hard-coded folders for the two canonical humanoids, a mirror-folder rule and a stem-token fallback. Better data sources would be skeleton→animation-set links in `Skelinfos.Bin`, `Costumeskeleton.Bin` or the animation-graph `.Bin` files. |
| 🟡 | Interpret `data_size` and the header `version` / `unk*` fields | These are parsed and discarded in `.atrk` / `.skel`. Validating against them would catch truncated or misparsed files. Bone `flags` have no bits other than sibling and child in any shipped skeleton. |
| 🟡 | Confirm the frame rate per clip | 30 fps is assumed everywhere. Check whether any header field stores the rate or clip duration. |
| 🟢 | Interpolation fidelity | Keys are imported with **linear** interpolation. Check how the engine blends quaternions (slerp vs. nlerp) and whether curves should be resampled. |
| 🟢 | NLA / clip library UX | Import clips as NLA strips or an asset-library pose set, with a picker for the active clip instead of the Action Editor. |
| 🟢 | Facial animation and body morphs | `scale_bulk` / `scale_physique` clips are deprioritized rather than understood. Costume body sliders (bone scaling from `Playercostume`) are not applied to the armature. |

## Models (MSET)

| | Item | Notes |
|---|---|---|
| 🟡 | Import `BLK_TANGENTS` / `BLK_BINORMS` | Currently ignored. Blender recomputes tangents. Importing them would only matter for exact normal-map matching or round-tripping. |
| ✅ | ~~Delta-coded colour / skin streams drifted~~ | Fixed: the packer stores every integer delta minus one, not just the triangle deltas. Delta-coded vertex colours, bone weights and bone indices (about 0.5 % of models, and some terrain tiles) used to drift by −1 per element. See [MSET](formats/mset.md#packdata-encoding). |
| 🟡 | Identify `BLK_VERTS2` / `BLK_NORMS2` | Probably morph or blend-shape targets. If so, they map onto Blender shape keys. |
| 🟡 | Decode unknown ModelData ranges | Bytes `0x10–0x1F` and `0xB0–0xDB` of each LOD chunk. Possible contents: bounds, LOD distances. The 12-byte per-model trailer is now known to point at a zlib'd PhysX cooked collision mesh (see [MSET](formats/mset.md#model-header-big-endian)); only its third field is still unknown. |
| 🟡 | Version-aware parsing (v13 vs v14) | The parser ignores `version`. Document the differences, and reject or warn on unknown versions. |
| 🟢 | Verify the header CRC | `crc` is read but not checked. |
| 🟢 | Multi-LOD import | Import every LOD (including `_L1…_L4` sibling models) as a LOD collection, or with a viewport LOD switcher, instead of one `lod_index`. |
| 🟡 | Mountpoint scale | A few hundred mountpoints have a scale other than 1. What it applies to is not known, so it is ignored. See [`.Bin` databases](formats/bin-databases.md#modelheadersbin). |
| 🟢 | Use the `Files1` dependency list | `MsetFile.dependencies` is parsed but unused. It could drive pre-fetching or show which source files a model came from. |

## Textures (WTEX / HTEX / CRN)

| | Item | Notes |
|---|---|---|
| ✅ | ~~Declare or vendor Pillow~~ | Done: Pillow is no longer used. Blender 5.2 does bundle Pillow 12.3, but the add-on now hands the DDS bytes to Blender's own loader as a packed image, which reads every format STO ships, keeps the compact DDS in the `.blend` and skips the PNG re-encode. A NumPy decoder ([`core/dds.py`](../core/dds.py)) is the fallback and the path outside Blender; it also reads the 8-bit font atlases Pillow could not. Six BC4 height maps exist, which only Blender's loader reads; there are no BC5 textures. See [WTEX / HTEX](formats/wtex-htex.md#loading-into-blender). |
| 🟢 | Crunch `DXT3` support | The header is recognized, but the transcoder raises "Unsupported Crunch format". Not needed so far: every Crunch file in the game is DXT1 or DXT5. |
| 🟢 | Crunch `DXT5_CCXY` (YCoCg) colour conversion | Emitted as plain DXT5. No STO texture uses it. |
| 🟢 | Crunch `DXN_YX` channel swap | Both DXN variants are written as `ATI2` with no X/Y swap. No STO texture uses either. |
| 🟡 | Crunch performance | The Huffman decode loop is pure Python, so 2K and 4K textures are slow; it is about two thirds of the time of a map import. Options: vectorize per-chunk decoding, cache the transcoded DDS on disk keyed by archive path + timestamp, or add a compiled fast path. External `crunch.exe` is the current workaround. |
| 🟡 | Parse the rest of the `.wtex` header | `hdr_size` and the storage format (bits 24–26 at offset 16, the DXT5nm mark) are read. The archive keeps a copy of each header as the entry's `header_data`, so all textures could be described without inflating them. The remaining fields probably hold dimensions, format, flags and mip count. They could validate payloads and carry sampler hints (wrap/clamp, sRGB). |
| 🟢 | Mip levels and array textures | Only level 0 is decoded. Crunch cube maps decode all six faces on request (used for reflection maps; see [WTEX / HTEX](formats/wtex-htex.md)). Array textures are unsupported. |
| 🟢 | Enable CRC checks in debug mode | `verify_crc` exists but is never turned on. |
| ✅ | ~~Make normal-map detection explicit~~ | Done for shader-graph materials: the op type and its `IsDXT5nm` input say how a map is decoded (`dxt5nmExpand`), textures load raw and Z is rebuilt in nodes. The channel fallback, texture imports and terrain use the `.wtex` header's DXT5nm mark, and look at the channels only when there is none. See [Materials](formats/materials.md#the-output-op-and-the-lighting-model). |
| ✅ | ~~Check the normal-map green channel~~ | Done: green must be flipped. The mesh binormals run down the image (+V of the game UVs), and so does the green of 222 of 285 sampled normal maps (DirectX style), while Blender's bitangent runs up the image. Both material builders now flip green (`NORMAL_FLIP_GREEN`). See [Materials](formats/materials.md#the-output-op-and-the-lighting-model). Terrain tiles carry the same basis (binormal along +t of UV 1), so the terrain layers flip green too. See [Terrain](formats/terrain.md#in-blender). |

## Materials

| | Item | Notes |
|---|---|---|
| ✅ | ~~Material shader graphs~~ | Done: Materials.Bin's 671 shader templates and 22,643 material records decode with the client's ParseTables. Each material is rebuilt from its template graph, following the shipped `.op` / `.phl` sources and `standard.lightingmodel`. Costume texture swaps (`PCTextureDef`) and costume materials (`PCMaterialDef`) are applied, and the material's `GfxFlags` / graph `Flags` decide alpha. All 671 templates build. See [Materials](formats/materials.md#shader-templates-and-material-values). |
| ✅ | ~~Animated `Multi_Scroll` materials~~ | Done (shader graphs): `TexScrollScale`, `Scroll` and `TexCellScroll` read their rates from the material and are driven by a `frame / fps` Time node. |
| ✅ | ~~Reflection and environment maps~~ | Done: sky reflections (`0_from_sky_file`) become Metallic plus an IOR-matched Coat on Blender's world. The maps that materials name themselves (about 980 materials) are sampled as the game does: cube maps as an equirect Environment Texture, sphere maps with the camera-space reflection vector. See [Materials](formats/materials.md#in-blender). `ReflectionMIPBias` blur is not applied to material maps. |
| ✅ | ~~Detail normals~~ | Done (shader graphs): detail, overall and roving normals combine through the templates' `NormalCombine_*` ops. `NormalAdd` is approximated by a whiteout blend. |
| ✅ | ~~Read material constants~~ | Done: `MaterialData.OperationValue` gives every op input's floats and texture names (`core/material_db.py`). |
| ✅ | ~~Ship paint schemes and colours~~ | Done: retail ships read each part's colours and CTEX choices (the trim `PatternTexture`, e.g. `Trim_3_C` for `TrimLink_C`) from the schema-decoded `PlayerCostume` record. `Color0` is now the costume colour times the vertex colour, as in `getColor0`. See [Materials](formats/materials.md#in-blender). Ship kits take their materials and colours from their species' first preset costume: one material per bucket (hull, windows), as in game, where each part's own Costumegeometry default could mix skins (Re5 came out half `Ship_Rmn_Type2`, half `Ship_Rmn_Typev`). After import a kit or retail ship can be re-skinned (**Ship Skin** panel) with any other preset of its species or any hull material its parts list: see [Bin databases](formats/bin-databases.md#speciesbin). |
| 🟢 | Tune or replace the hand-picked constants | Replaced on the shader-graph path, where the values come from the material. They remain in the channel fallback: roughness ranges (0.22 … 0.88), diffuse lift factors (×2.2 / ×2.6 / ×3.0), emission strengths and translucency ranges. |
| ✅ | ~~Tessellation height maps~~ | Not needed: no material connects the `Output` op's `Tesselation_Heightmap` input. |
| 🟢 | Screen-space and scene ops | Partly done: the colour behind the surface (`Refract`, `ScreenColor*`, 920 materials) becomes a Transparent BSDF tinted by how much of it the material shows, so water and glass are see-through instead of dark. The **Refraction** import option swaps in a Refraction BSDF (IOR 1.08, dithered, needs EEVEE ray tracing) that reproduces the offset approximately. Still approximated: depth fade, camera distance, deferred decals, atmospheric scattering and parallax (listed per material in `sto_approximated_ops`). |
| ✅ | ~~CPU-side op values~~ | Done: `Oscillator` (blinking lights), `TexRotate` with a `RotationRate` and `TimeGradient` use the client's own formulas (`setupDynamicConstants` in `gfxmaterialsopt.cpp`). `TimeGradient` follows the scene property `sto_time_of_day`. See [Materials](formats/materials.md#in-blender). |
| ✅ | ~~`ColorTint4HSL_*` HSL adjustment~~ | Done: constant hue / saturation / luminance shifts are built. Of the 502 materials that use the op, one has shifts other than zero. |
| 🟡 | Planet atmospheres | `AtmosphericScatter_Space` (367 materials) shows only its `UnlitColor` and the soft edge of its alpha. The scattering needs the game's sun direction and a 3D lookup texture. |
| ✅ | ~~Costume constants, custom colours and movable textures~~ | Done: a part's sliders, extra constants, custom reflection and specular weights, colour glow, and the place of scars and tattoos change the material. See [Materials](formats/materials.md#what-a-costume-prefab-or-map-changes). |
| 🟢 | Fewer heuristic name lists | Shader-graph materials take transparency, cut-out, decal and unlit behaviour from `GfxFlags` / graph `Flags`, and need no ignored-texture list. Model→material resolution (placeholder names, CGEO defaults) and the channel fallback still use the hard-coded lists. |

## `.Bin` Databases

| | Item | Notes |
|---|---|---|
| 🟡 | **Schema-driven ParseN decoding** | Mostly done: the parse tables can be extracted from `GameClient.exe` ([`tools/gen_world_schema.py`](../tools/gen_world_schema.py)), and [`core/cryptic_struct.py`](../core/cryptic_struct.py) reads both the plain-binary and the bit-packed encoding generically (see [Maps / zones](formats/zones.md)). Objlib, Costumegeometry, Dyncostume, Costumeskeleton and Skelinfos now use it too. Still hand-written: Species and Dynanimchart (**string scanning**), Dynfx (string lists and a searched keyframe), and Modelheaders and Costumebone (fixed layouts). A schema has to be regenerated when a patch changes its structs. |
| 🟡 | Full PackedStructStream field decoding | The full bit-packing rules are now known (see [Maps / zones](formats/zones.md#bit-packed-encoding-packedstructstream)). Materials.Bin, Costumetexture.Bin, Costumematerial.Bin and Playercostume.Bin now decode whole records (`PackedStructBin.decode_record`; version-2 streams have a 28-bit length). `Dynfx.Bin` is still read as string-reference lists only. A heuristic bit scanner ([`extract_costume_colors`](../core/characters.py)) remains for costumes that do not decode. |
| ✅ | ~~Robust Playercostume part parsing~~ | Done: all 23,546 records decode as `PlayerCostume` ([`core/player_costume.py`](../core/player_costume.py)), and retail ships, characters and costume props use the decoded parts (CGEO, CMAT, CTEX choices, colours). The string-order inference and the heuristic colour scanner remain only as the fallback for records that do not decode. |
| 🟢 | Localization | Only `Clientmessagesenglish.Bin` is read. Other languages' message bins could provide localized display names. |
| 🟢 | Unused sections | `Depen1` / `Extra1` sections and the CrypticS file header are skipped without being interpreted. |

## Props, Prefabs & Maps

| | Item | Notes |
|---|---|---|
| 🟡 | Objlib non-mesh content | Lights, FX emitters, sound emitters, volumes, spawn points and probes are dropped. Their properties are in the decoded `GroupDef` (`LightProperties`, `FXProperties`, `SoundSphere`, …), so lights in particular could become Blender lights. |
| 🟡 | Procedural groups | `Planet`, `Building`, `DebrisField` and `Curve` structs in Objlib describe geometry the game builds at run time. Prefabs with them import without it. |
| 🟡 | Optional collision import | Collision proxies are always filtered by name. Offer to import them into a hidden collection, which is useful for level-design references. Many models (and every terrain tile) also carry a PhysX cooked collision mesh behind the model header's 12-byte trailer. Its vertex list is easy to read (see [Terrain](formats/terrain.md#collision-tiles)); the triangle encoding is not decoded yet. |
| ✅ | ~~Animated prefab parts~~ | Done: Objlib groups with `WorldAnimationProperties` import as looping keyframes on a chain of empties (move / sway / spin / pulse), in the new **Prefabs** tab, which badges and filters prefabs with animated parts. See [`.Bin` databases](formats/bin-databases.md#objlibbin). |
| 🟡 | Animation waveforms | Rotation is linear, sway is `A·sin`, and scale and non-looping translation ease 0 → amount → 0. This is read from the field names and checked only against the data (ring spin axes and rates), not the game's code. `LocalSpace` is taken to choose local or parent axes for translation only. A `TimeOffset` of −1 (random phase) becomes a stable per-node pseudo-random phase. Compare against the game, e.g. a recording of the Goncra accelerators. |
| ✅ | ~~Objlib remaining fields~~ | Done: groups decode with the client's schema. Model scale, material and texture swaps, material constants, tints, visibility flags and `RandomSelect` are applied. See [`.Bin` databases](formats/bin-databases.md#objlibbin). |
| ✅ | ~~Lift instance limits~~ | Done: 37 live prefabs were cut at 3,000 instances (largest: ~12,200). Limits are now 64 levels / 25,000 instances, the instance cap is the **Max Prefab Instances** setting (0 = unlimited), and a truncated import warns with how much was left out. See [`.Bin` databases](formats/bin-databases.md). |
| ✅ | ~~Map / zone import~~ | Done (static models + lights): the **Maps** browser mode imports binned zones from `bin/geobin/maps/`. See [Maps / zones](formats/zones.md). |
| ✅ | ~~Terrain~~ | Done: all 257 terrain blocks decode (43,500 tiles, LOD 0–3). A tile's `BLK_VERTS.x` is the height and UV 0 is the position in the tile, which was checked against the PhysX collision copies. Each layer's terrain imports as one welded mesh with the baked `.Color` mosaic. See [Terrain](formats/terrain.md). |
| ✅ | ~~Layered terrain materials~~ | Done: each block gets one material that blends its terrain materials' detail and normal textures, tinted by the `.Color` map, as the game's `Terrain_<n>Detail` shaders do (their sources ship with the client). The detail UV is UV 1. The per-material `Scale` and specular values are decoded for 179 of the 180 materials in use; the last one is not in Materials.Bin. The old colour-map look stays available as *Terrain Shading → Colour Map Only*. See [Terrain](formats/terrain.md#shading-in-the-game). |
| 🟢 | Terrain extras | Not decoded or not used: the LOD morph height (`BLK_VERTS.y`, confirmed by `terrain_inc.hlsl`), `terrain_*_light_models_*.hogg` (17 zones), the 40-byte model records in `.Atl`, `terrain_*_atlases.bin` / `deps.bin`, and the collision meshes (offering them would fit with *Optional collision import*). |
| 🟢 | Terrain shading details | Which of the two shader forms (`Terrain_` / `TerrainNX_`) a tile uses is inferred from the detail texture's alpha. |
| ✅ | ~~Zone FX, sounds, volumes, interactables~~ | Done: volumes become box / sphere empties sorted by type, interactables become empties with the entries they own parented to them, and FX / sound emitters become markers. Each kind has its own collection. See [Maps / zones](formats/zones.md#collection-layout-in-blender). |
| ✅ | ~~Zone animated entries~~ | Done: each `animation_entries` item becomes a keyframed pivot in an *Animation* collection. Models, lights and FX linked by `animation_entry_id` are parented into it, and nested entries (`parent_animation_entry_id`) ride on their parent. See [Maps / zones](formats/zones.md#animated-entries-animation_entries). |
| 🟢 | Interaction details | The `InteractionClass` bits are not understood, `DisplayNameMsg` keys are not looked up in `Clientmessagesenglish.Bin`, and `interaction_costumes_parsed` parts are not imported (in Earth Spacedock they repeat owned models). |
| 🟢 | Volume visuals | Volumes import as empties. Wire meshes coloured by type, or water materials on `Water` boxes, would be easier to read. Camera, sound, indoor and footstep volume properties are stored but not used. |
| 🟡 | Spline models and vertex lighting | `spline_entries` are placed undeformed (`SplineParamsParsed` not applied). Baked `lod_vertex_light_colors` and vertex paint colours are ignored. |
| 🟢 | Light calibration | Light energy is heuristic, and the "shine along local −Y" direction is inferred, not proven. 2,000+ lights on big maps make Cycles slow, so an option to keep only key lights would help. |
| 🟢 | Zone display names | Zones are listed by folder name. `Zonemaps_Client.Bin` probably maps them to display names. |
| 🟢 | Zone schema drift | `core/world_schema.py` is generated from the client. Compare `WorldStreamingInfo.wc_core_crc` with the value seen when generating, and warn when the game was patched. |
| 🟢 | UGC (Foundry) content | `Encounters/UGC/…` scopes are excluded on purpose. They could be offered behind a filter. |

## Ships

| | Item | Notes |
|---|---|---|
| 🟡 | Registry text, ship names and fleet logos | Decal parts (`idname`, `idnumber`, `fleetlogo`) are off by default and import as bare geometry. The engine fills them at runtime, so generating the text would be new work. |
| 🟡 | Hardpoints and FX locators | Weapon, warp, impulse and shield FX attach points (mountpoints or bones) could be imported as empties for rendering work. |
| 🟢 | Kit slot inference | `_infer_kit_slot` and `_SLOT_TOKEN_RE` sort kit parts into slot sub-collections by filename tokens. Ships with unusual names land in generic slots. |

## Characters

| | Item | Notes |
|---|---|---|
| 🟡 | Costume body morphs and bone scaling | Body slider values are not decoded or applied, so characters import at the default build. |
| 🟡 | Costume FX | `/costume_fx/` costumes are skipped, and particle or glow FX on costumes are not represented. |
| ✅ | ~~Validate colour quad alignment~~ | Done: characters take each part's colours from the decoded `PlayerCostume` parts. The scanned quads are used only by the string-order fallback. |

## Archives (HOGG)

| | Item | Notes |
|---|---|---|
| ✅ | ~~Smarter install discovery~~ | Done: `find_sto_installs` reads Steam's registry path, `libraryfolders.vdf` and the app manifest, searches the Arc / Cryptic / PWE registry keys and uninstall entries, tries common folders on every drive, and finds every shard (`Live`, `Playtest`). The preferences have a **Shard** setting. See [HOGG](formats/hogg.md#auto-detection). |
| ✅ | ~~Persist the VFS index~~ | Done for the part that is slow: the ship, character and prop catalogs are pickled after they are built, keyed by archive name, size and mtime plus a hash of the `core/` sources. A cold start is about 20 s, a warm one about 2.5 s. The archive index itself is not cached because it rebuilds in about 0.6 s. See [HOGG](formats/hogg.md#catalog-cache). |
| ✅ | ~~Operation journal and header data~~ | Done: the checksum is the first 4 bytes of the MD5 of the uncompressed data, read little-endian. It can be checked on every read or across the whole install from the preferences. `header_data` is the `.wtex` header. A non-empty operation journal is flagged as a probable interrupted write; it is never non-empty in a current install, so its format is still unknown. See [HOGG](formats/hogg.md#checksums). |
| 🟢 | Support HOGG versions below 10 | They are rejected, now with the reason shown in the preferences. Every archive in a current install is v10, including the 11k nested ones, so there is no sample to work from. Only needed for old or archived installs. |

## Export / Round-trip (deferred, out of scope for now)

| | Item | Notes |
|---|---|---|
| 🟢 | Export to `.mset` / `.wtex` / `.skel` / `.atrk` | The addon is import-only. Writing formats (and repacking `.hogg`) is deferred. It would need the unknown fields above, and has terms-of-service implications for modifying a live online game. |
| 🟢 | Export helpers for other tools | Example: one-click glTF/FBX export presets that keep STO material channels. |

## Tooling, Testing & Packaging

| | Item | Notes |
|---|---|---|
| 🟡 | Synthetic test fixtures | Most tests are skipped unless a local STO install is detected (`autodetect_piggs_dir`). Small hand-built `.hogg`, `.mset`, `.skel`, `.atrk` and `.crn` fixtures, holding no game data, would let CI exercise the parsers. |
| 🟡 | CI | The project is on GitHub. Still to do: CI running `pytest`, and an automated extension build into `dist/`. |
| 🟢 | Error reporting | Many loaders swallow exceptions and fall back to empty data (`except Exception: pass`). Surface a summary in the UI or the log so users can tell why a ship or character is incomplete. |
| 🟢 | Empty kits | A few kits hold only pieces that a ship's effects spawn (e.g. `ship_brg_antenna`). They import nothing, and the message does not say why. |
| 🟢 | Format test vectors | Add small golden files (bytes → expected decoded values) to the format docs, to back the descriptions on the format pages. |
