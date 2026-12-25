# STO_Blender Documentation

Reference documentation for the file formats that the Star Trek Online Importer reads, and for how it turns them into Blender data.

Everything here is written from the parser source in [`core/`](../core/) and the Blender builders in [`blender_io/`](../blender_io/). These are reverse-engineered formats, so each page says which fields are **parsed**, which are **skipped/unknown**, and which are found by **heuristics** rather than a known layout.

## Contents

| Document | Covers | Parser |
|---|---|---|
| [Conventions](formats/conventions.md) | Endianness, string encodings, coordinate system, units, path normalization | — |
| [HOGG archives](formats/hogg.md) | `.hogg` container, DataList + journal, checksums, the multi-archive virtual file system, install discovery, the catalog cache | [`core/hogg.py`](../core/hogg.py), [`core/sto_install.py`](../core/sto_install.py), [`core/index_cache.py`](../core/index_cache.py) |
| [MSET models](formats/mset.md) | `.mset` model sets: models, LODs, PackData blocks, delta compression, materials, skin weights | [`core/mset.py`](../core/mset.py) |
| [WTEX / HTEX textures](formats/wtex-htex.md) | `.wtex` / `.htex` containers, DDS payloads, normal-map handling | [`core/wtex.py`](../core/wtex.py) |
| [Crunch (CRN)](formats/crn.md) | STO's 198-byte Crunch header and the pure-Python CRN→DDS transcoder | [`core/crn.py`](../core/crn.py) |
| [SKEL skeletons](formats/skel.md) | `.skel` bone hierarchy, quaternion convention, mountpoint overrides and how clips treat them | [`core/skel.py`](../core/skel.py) |
| [ATRK animations](formats/atrk.md) | `.atrk` keyframe tracks and how clips are matched to skeletons | [`core/atrk.py`](../core/atrk.py) |
| [Cryptic `.Bin` containers](formats/bin-containers.md) | ParseN header, inline record lists, PackedStructStream bit-packed string lists | [`core/cryptic_bin.py`](../core/cryptic_bin.py) |
| [`.Bin` databases](formats/bin-databases.md) | Per-database record layouts: Materials, Costume*, Species, Playercostume, Objlib, Dyncostume, Modelheaders, Skelinfos, Clientmessages, Dynfx (FX-spawned costumes and their placement, vanity shield material swaps) | [`core/materials.py`](../core/materials.py), [`core/fx_costumes.py`](../core/fx_costumes.py), [`core/vanity_shields.py`](../core/vanity_shields.py), [`core/modelheaders.py`](../core/modelheaders.py), [`core/skeletons.py`](../core/skeletons.py), [`core/ships.py`](../core/ships.py), [`core/characters.py`](../core/characters.py), [`core/props.py`](../core/props.py) |
| [Maps / zones](formats/zones.md) | Binned world cells: zone folders, model/light entries, parse tables recovered from the client, plain-binary and bit-packed struct encodings | [`core/zones.py`](../core/zones.py), [`core/cryptic_struct.py`](../core/cryptic_struct.py), [`blender_io/zone_assembler.py`](../blender_io/zone_assembler.py) |
| [Terrain](formats/terrain.md) | Zone heightfield tiles: what the `.mset` streams mean in a terrain tile, `.Atl` material sets, `.Color` tint maps, the game's terrain shader, PhysX collision copies | [`core/terrain.py`](../core/terrain.py), [`blender_io/terrain_builder.py`](../blender_io/terrain_builder.py) |
| [Materials & textures](formats/materials.md) | Texture channel suffixes, shader graphs, what costumes and prefabs change in them, material resolution order, shader kinds, how Principled BSDF nodes are wired | [`core/materials.py`](../core/materials.py), [`blender_io/material_builder.py`](../blender_io/material_builder.py) |
| [Roadmap](ROADMAP.md) | Known gaps, deferred work and possible future features | — |
| [Neverwinter plan](neverwinter_plan.md) | Probe of a Neverwinter install: what already works, schema and decoder differences, and the plan for a Neverwinter import profile | — |

## How the pieces fit together

```
piggs/*.hogg ──► StoVfs (hogg.py) ──┬─► .mset ──► mset.py ──► mesh_builder.py ──► Mesh objects
                                    ├─► .wtex/.htex ──► wtex.py (+ crn.py) ──► texture_loader.py ──► Images
                                    ├─► .skel ──► skel.py ──► armature_builder.py ──► Armature
                                    ├─► .atrk ──► atrk.py ──► anim_builder.py ──► Actions
                                    ├─► bin/geobin/maps/**.zone/ ──► zones.py (cryptic_struct.py + world_schema.py) ──► zone_assembler.py ──► placed objects + lights
                                    │                             └─► terrain.py ──► terrain_builder.py ──► terrain mesh + colour mosaic
                                    └─► Bin/*.Bin ──► cryptic_bin.py
                                            ├─► materials.py   (Materials / Costumematerial / Costumetexture / Costumegeometry)
                                            ├─► modelheaders.py (Modelheaders / Costumebone)
                                            ├─► ships.py       (Species / Playercostume)
                                            ├─► characters.py  (Species / Playercostume / Skelinfos / Costumeskeleton)
                                            └─► props.py       (Objlib / Dyncostume / Playercostume)
```

The asset formats (`.mset`, `.wtex`, `.htex`, `.skel`, `.atrk`) each describe one asset. The `.Bin` databases are the game's compiled definition files. They say which parts make up a ship or character, which material each part uses, and which textures each material uses. Assembled ships, characters and props come from cross-referencing the two.

## Credits

The format knowledge builds on [PlumberTaskForce/Datamining-Guide](https://github.com/PlumberTaskForce/Datamining-Guide) and on [crnlib](https://github.com/BinomialLLC/crunch) (for Crunch).
