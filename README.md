# Star Trek Online Importer for Blender 5.2+

![Top features: 900+ retail and 1,600+ NPC ships, 78 vanity shields, 18,900+ rigged characters and creatures, 16,800+ animation clips, 27,800 prefabs, whole maps, 671 game shaders rebuilt as Blender nodes, high-res textures, no extraction needed](docs/images/top-features.webp)

A native **Blender 5.2 LTS** Extension/Add-on for directly browsing and importing *Star Trek Online* (`.hogg`, `.mset`, `.wtex`, `.htex`, `.skel`) assets directly from your game installation (`piggs/`), built around [PlumberTaskForce/Datamining-Guide](https://github.com/PlumberTaskForce/Datamining-Guide) format knowledge with zero required external tools.

*This is an unofficial fan project. It is not affiliated with or endorsed by the developer or publisher of Star Trek Online, or the owners of Star Trek.*

## Examples

| | |
|---|---|
| ![Sovereign-class retail ship with hull, window lights and game shader materials](docs/images/sov_graph_0.png) | ![Starfleet Academy zone with layered terrain, placed buildings, trees and the bridge](docs/images/sfa_LAYERED_overview.png) |
| **Retail ship**: a Sovereign-class preset assembled from `Species.Bin` + `Playercostume.Bin`, with materials rebuilt from the game's shader graphs (hull tint, lit windows, emission). | **Whole zone**: Starfleet Academy with heightfield terrain in layered terrain materials, plus every placed building, tree and prop. |

![Aetherian admiral Thaseen Fei with costume colours, glowing eyes and patterned uniform](docs/images/Aetherian_Admiral_Thaseen_Fei_F_Reveal_01_view2.png)

**Character**: the Aetherian admiral Thaseen Fei, imported from `Playercostume.Bin` with the costume's own colours, emissive eyes and halo, and detail-patterned uniform.

![Romulan Thrai Warbird kit in four skins: the Thrai preset, Aged Romulan, D'Deridex and T'Varo](docs/images/rb3_skins_grid.png)

**Ship skins**: the Thrai Warbird kit re-skinned after import from the **Ship Skin** panel: the Thrai preset, Aged Romulan, D'Deridex and T'Varo hull materials.

![Aetherian Harmony kit in all 78 vanity shields, one labelled tile each](docs/images/aetd1_vanity_shields.jpg)

**Vanity shields**: the Aetherian Harmony kit in every vanity shield, rendered by **Export Vanity Shield Preview**. Each shield's hull material comes from the game's material-swap FX and goes over the active skin; windows, decals and glass keep their own materials.

![Aetherian Dreadnought in its two costumes: Aetherian Harmony and the Chimeran NPC costume](docs/images/aetd1_costumes_grid.png)

**Ship configurations**: the Aetherian Dreadnought in its two costumes. Aetherian Harmony (left) is the kit's default preset, which shows only the parts the costume wears. The Chimeran NPC costume (right) uses the same hull with its overlay growths.

![Aetherian Dreadnought kit playing its Ship_Aetd1_Agromode animation in a loop, its sections spreading apart and closing](docs/images/aetd1_agromode.gif)

**Ship animation**: the Aetherian Harmony kit playing `Ship_Aetd1_Agromode`, imported from its `.atrk` clip onto the ship skeleton. The spinning corner and top pieces are costumes the ship's FX spawn, each on its own `Core_Uberobject` skeleton with its own looping clip. In this GIF that clip is sped up from 240 to 180 frames, so both clips loop together.

## Key Blender 5.2 Features
- **Direct `.hogg` Virtual File System**: Reads `bins.hogg`, `data.hogg`, and `texture*.hogg` (including DataList Journals) directly on disk without extracting 100+ GB of unpacked files.
- **NumPy-Vectorized `.mset` Geometry Decoding**: Vectorized Cryptic 2-bit delta decompression and `mesh.*.foreach_set()` population for vertices, triangles, custom split normals, dual UV maps, vertex colors, subobject materials, and bone weights.
- **Built-in Pure-Python + NumPy Crunch (`.crn`) & Direct In-Memory Texture Import**: Transcodes `.wtex` and high-res `.htex` (Crunch and raw DDS) textures to DDS in memory and hands the bytes to Blender 5.2's own DDS loader as packed images, so the `.blend` keeps the compact DXT data and nothing is re-encoded. No Pillow or other dependency; a NumPy DDS decoder is the fallback (DXT5nm normal maps get their Z rebuilt and are packed as PNG). `CHANNEL_PACKED` alpha handling throughout.
- **Game Shader Graphs**: Rebuilds each material from the game's own shader template (671 templates in `Materials.Bin`) and the material's own values, following the shipped `.op` / `.phl` shader sources: tint masks with costume colours, detail and DXT5nm normals, scrolling layers animated over time, specular, reflection, emission, and alpha cut-out, blending and decals from the material's flags. Costume texture swaps (`Costumetexture.Bin`) and costume materials (`Costumematerial.Bin`) are applied. A simplified Principled BSDF wired from the texture channels (`_D`, `_N`/`_Nx`/`_Ns`, `_S`, `_L`/`_E`/`_G`, `_A`) remains as the fallback and as an import option.
- **Assembled Retail Ships & Selectable Ship Kits**: Browse and import 900+ named retail ship presets (and 1,600+ NPC/hero ship assemblies) from `Species.Bin` + `Playercostume.Bin` with exact parts, materials, and skeletons, or browse and assemble selectable Ship Kits organized by slot sub-collections. Assembled ships and kits can be re-skinned after import from the **Ship Skin** panel: the species' preset costumes and every hull material the ship tailor offers, by their in-game names (Rb3: Thrai preset, "Aged Romulan" … "T'Varo"). A **Vanity Shield** (78 hull looks from vanity, lockbox and reputation shields, read from the game's material-swap FX) can be put on over any skin, as in game: hull parts take its material, windows, decals and glass keep theirs. **Export Vanity Shield Preview** renders the ship in every vanity shield and saves one labelled contact sheet.
- **Preassembled Characters & Creatures**: Browse and import 18,900+ playable species, bridge officers, NPCs, and creatures from `Playercostume.Bin` + `Species.Bin` + `Costumeskeleton.Bin` with exact per-part materials, `Costumebone.Bin` rig attachment, and `.atrk` animations.
- **Prefabs with Looping Animation**: The **Prefabs** tab lists ~27,800 assembled Object Library prefabs (rooms, bridges, stations, kits) from `Objlib.Bin` + `Modelheaders.Bin` (`Files1`) with full transforms, material and texture swaps, object tints, and instanced mesh sharing. About 5,400 have animated parts (spinning rings, swaying, pulsing or moving parts). These are badged in the list and filterable, and import as keyframes that loop forever, e.g. the rings of `Tzenkethi_Space_Asteroid_Accelerator_01`.
- **Props & Weapons**: Browse and import single props, weapons, and rigged/dynamic props from `Objlib.Bin`, `Dyncostume.Bin` and `Playercostume.Bin`.
- **Whole Maps / Zones**: Browse the binned zones from `bin/geobin/maps/` by category (~1,460 in a full install; a "required files only" install has far fewer) and import their heightfield terrain (with layered terrain materials: per-material tiling detail and normal textures, tinted by the colour map, as in the game's terrain shader), placed static models (with per-subobject material and texture swaps and object tints), lights, volumes, interactables, and FX/sound markers into typed sub-collections. Decoded with the engine's own parse tables recovered from `GameClient.exe` (`tools/gen_world_schema.py`).

## Documentation
- [docs/](docs/README.md): file format reference for `.hogg`, `.mset`, `.wtex`/`.htex`, Crunch, `.skel`, `.atrk`, the `Bin/*.Bin` databases, binned map zones and terrain, plus material resolution.
- [docs/ROADMAP.md](docs/ROADMAP.md): known gaps and deferred / future work.

## Installation in Blender 5.2
1. Download `sto_importer-<version>.zip` from the latest [release](https://github.com/Tzeentchnet/STO_Blender/releases/latest), or build it with `blender --command extension build --source-dir <this folder> --output-dir dist` (the `dist` folder must exist).
2. In Blender 5.2: **Edit -> Preferences -> Get Extensions -> Install from Disk** (or symlink/copy into `%APPDATA%\Blender Foundation\Blender\5.2\extensions\user_default\sto_importer`).
3. Enable **Star Trek Online Importer** and verify the **STO Piggs Directory** (`G:\SteamLibrary\steamapps\common\Star Trek Online\Star Trek Online\Live\piggs` or click **Auto-Detect**).
4. Open the **3D Viewport -> N-Panel -> STO Importer** tab (or **File -> Import** for standalone `.mset`, `.wtex`/`.htex`, `.skel` files).

## License
The add-on's code is free software under the [GNU General Public License](LICENSE), version 3 or later. This does not cover Star Trek Online's artwork and other game assets, including those shown in the images here: they belong to their owners.
