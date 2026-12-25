# HOGG Archives (`.hogg`)

**Parser:** [`core/hogg.py`](../../core/hogg.py) (`HoggArchive`, `StoVfs`)
**Install discovery:** [`core/sto_install.py`](../../core/sto_install.py)
**Catalog cache:** [`core/index_cache.py`](../../core/index_cache.py)
**Byte order:** little-endian

A `.hogg` file is a Cryptic Engine archive. STO keeps nearly all its game data in a few of them inside the `Live/piggs/` directory (`bins.hogg`, `data.hogg`, `texture.hogg`, `texture2.hogg`, `texture3.hogg`, …). The addon reads them in place and builds an in-memory index. Nothing is extracted to disk.

## File layout

```
+--------------------------+  0
| Header (24 bytes)        |
+--------------------------+  24
| Operation journal        |  op_journal_size bytes   (checked for being empty)
+--------------------------+
| DataList journal         |  datalist_journal_size bytes
+--------------------------+
| File list                |  filelist_size bytes = N × 32
+--------------------------+
| EA (extended attr) list  |  ea_size bytes = M × 16
+--------------------------+
| ... file data ...        |  addressed by absolute offsets
+--------------------------+
```

### Header (24 bytes)

| Offset | Type | Field | Notes |
|---|---|---|---|
| 0x00 | u32 | magic | Must be `0xDEADF00D` |
| 0x04 | u16 | version | Must be ≥ 10. Every archive in a current install is v10, including the 11,047 nested `world_*_entries.hogg` files. |
| 0x06 | u16 | op_journal_size | Size of the operation journal: 1024 in the top-level archives, 0 or 1024 in nested ones. |
| 0x08 | u32 | filelist_size | Byte size of the file list |
| 0x0C | u32 | ea_size | Byte size of the EA list |
| 0x10 | u32 | *unknown* | Not used |
| 0x14 | u32 | datalist_journal_size | Byte size of the DataList journal |

### File list entry (32 bytes)

| Offset | Type | Field | Notes |
|---|---|---|---|
| 0x00 | u64 | offset | Absolute file offset of the stored data |
| 0x08 | u32 | size | Stored (possibly compressed) size. `0xFFFFFFFF` marks a **free slot** (7 archives of the install have some). Those and entries of size `0` are skipped. |
| 0x0C | u32 | timestamp | Unix time (seconds) the file was written. Kept as `HoggEntry.timestamp`. |
| 0x10 | u32 | checksum | First 4 bytes of the MD5 of the **uncompressed** data, read as a little-endian u32. See [Checksums](#checksums). |
| 0x14 | u32 | *unknown* | |
| 0x18 | u32 | *unknown* | |
| 0x1C | u32 | ea_id | Index into the EA list. `0xFFFFFFFF` means none, and the entry is skipped. |

### EA list entry (16 bytes)

| Offset | Type | Field | Notes |
|---|---|---|---|
| 0x00 | u32 | path_id | Index into the DataList for the entry's path |
| 0x04 | u32 | header_id | Index into the DataList for an optional per-file header blob (`0xFFFFFFFF` = none). Stored as `HoggEntry.header_data`. See [Per-file header blobs](#per-file-header-blobs). |
| 0x08 | u32 | unpacked_size | `> 0` means the data is **zlib-compressed** and inflates to this size. `0` means it is stored raw. |
| 0x0C | u32 | flags | Kept, not interpreted. Always 0 in a current install. |

## The DataList

**File list entry 0** is not a real file. It holds the archive's **DataList**, a string table of every path (and header blob) in the archive. It is read through the same EA mechanism (it may be zlib-compressed):

```
u32 magic           (not checked)
u32 count
count × { u32 len; u8 bytes[len] }
```

### Operation journal

The `op_journal_size` bytes after the header are the operation journal. In every archive of a current install, top-level and nested, it is all zeros. The game presumably records an in-progress write there and clears it afterwards, so a journal with any non-zero byte suggests an interrupted write. Its format is unknown because no non-empty sample exists. The reader does not replay it. It only sets `HoggArchive.op_journal_pending`, `StoVfs.archives_with_pending_journal` lists those archives, and the preferences show a warning for each.

### DataList journal

Recent changes to the DataList are recorded in the **DataList journal** in the header region instead of rewriting entry 0. The journal is replayed on top of the base DataList:

```
u32 journal_version   (ignored)
u32 size1
u32 size2             (must equal size1, otherwise the journal is ignored)
size1 bytes of operations:
    u8 op
    op == 1 (add/replace): u32 index; u32 len; u8 bytes[len]   → datalist[index] = bytes (grows the list)
    op == 2 (remove):      u32 index                           → datalist[index] = b""
    any other op: stop
```

## Building the index

For each file list entry `i ≥ 1` that is not a free slot (`size` is neither `0` nor `0xFFFFFFFF`) and has a valid `ea_id`:

1. Read the EA entry and look up `datalist[path_id]` (NUL-stripped, UTF-8).
2. Skip the entry if the path is empty or out of range.
3. Store a `HoggEntry` keyed by the **normalized** path (forward slashes, lowercase). See [Conventions](conventions.md#virtual-paths).

Reading an entry seeks to `offset`, reads `size` bytes and zlib-inflates them if `unpacked_size > 0`. Reads are guarded by a per-archive lock so the file handle can be shared.

## Checksums

The file-list checksum of an entry is `int.from_bytes(md5(data)[:4], "little")`, where `data` is the entry **after** zlib inflation (`hogg_checksum()` in the parser). This was confirmed on random samples of every non-empty archive: about 1,000 entries, compressed and stored, all matching.

Verification is off by default:

* `HoggArchive.read_entry(entry, verify=True)` (or `verify_checksums = True` on the archive or the `StoVfs`) raises `HoggChecksumError` on a mismatch.
* `verify_entry()` returns a bool, and `find_corrupt_entries()` reads a whole archive in offset order and lists the bad paths.
* In Blender, **Verify Archive Checksums** in the preferences checks every read. **Check All Archives** scans the whole install in the background (Esc stops it) and prints the corrupt paths to the system console.

## Per-file header blobs

Only `.wtex` entries have a header blob (66,888 of the 69,931 entries in `texture.hogg`). The blob is a copy of the texture's own header: its first `hdr_size` bytes, e.g. 104 or 160. The texture can therefore be described without reading or inflating its data. Nothing uses this yet (see *Parse the `.wtex` header* in the roadmap).

## The multi-archive VFS (`StoVfs`)

`StoVfs` opens **every** `*.hogg` in the piggs directory and merges them into one path→entry map. When the same path appears in several archives, the archive loaded **later wins**. Load order is set by `_archive_priority`:

| Priority | Archive |
|---|---|
| 5 | anything else |
| 10 | `texture.hogg` |
| 20 | `texture2.hogg` |
| 30 | `texture3.hogg` |
| 40 | `bins.hogg` |
| 50 | `data.hogg` |

Archives that fail to open (bad magic, version < 10, a cut-off file whose DataList is missing, I/O error) are skipped. The reason is kept in `StoVfs.failed_archives` and shown in the preferences.

After loading, the VFS builds lookup tables:

* `mset_paths`, `skel_paths`, `atrk_paths`, `texture_paths`: sorted lists by extension.
* `texture_stems`: `stem → {ext: path}` for `.wtex`/`.htex`, used to resolve a texture name to a file.

`resolve_texture_path(name, prefer_htex=True)` accepts a full path or a bare stem. When an `.htex` exists for the same stem, it upgrades `.wtex` to the high-resolution `.htex`.

### Auto-detection

`find_sto_installs()` returns every shard `piggs` folder (one that contains a `bins.hogg`) it can find, with Live first. Each is a `StoInstall(piggs_dir, shard, source)`. It searches, in order:

1. the fixed `CANDIDATE_PIGGS_DIRS`;
2. Steam: the install path from the registry (`HKCU\Software\Valve\Steam\SteamPath`, `HKLM\…\Valve\Steam\InstallPath`) or the usual Linux/macOS folders, every library in `steamapps/libraryfolders.vdf` (current and old format), and in each library the `installdir` from `appmanifest_9900.acf`, else `steamapps/common/Star Trek Online`;
3. registry values that mention "Star Trek Online" under the Perfect World Entertainment, Arc Games and Cryptic keys, and the `InstallLocation` (or icon or uninstaller path) of any uninstall entry whose display name contains "Star Trek Online";
4. common Steam, Arc and Cryptic folders on every drive letter.

A folder set by hand must exist and hold at least one `.hogg`; otherwise the preferences and the importers say so. Changing it empties the asset list and the map categories of the old folder.

Below each root it looks up to three folders deep for `<Shard>/piggs`. The shard is the name of the parent folder: `Live`, or `Playtest` for Tribble. `autodetect_piggs_dir(shard=None)` tries the fixed paths first and otherwise returns the requested shard, then Live, then any shard. The preferences have a **Shard** setting for Auto-Detect.

## Catalog cache

The ship, character and prop catalogs are built from several `Bin/*.Bin` databases. On a cold start that takes about 20 s, most of it in the prop catalog (`Objlib.Bin`). After building, each catalog's state is pickled to `<cache>/<install id>/{ships,characters,props}.pickle` and reused while the key still matches. The key combines a format number, a hash of all `core/*.py` sources, the piggs folder, and the name, size and mtime of every `*.hogg`. A game patch or an add-on update therefore rebuilds the cache, and a damaged file is treated as a miss. With a warm cache the three catalogs load in about 2.5 s. The cache takes about 100 MB, most of it the `Objlib.Bin` group tree that prop import needs.

In Blender the cache lives in the extension's user folder (`bpy.utils.extension_path_user`), or under `%LOCALAPPDATA%\STO_Blender\cache` when the add-on is not installed as an extension. The preferences can turn it off or clear it. The archive index itself is not cached: it is rebuilt in about 0.6 s, and a pickled copy would be larger than 70 MB and save less than 0.3 s.

## Not implemented

* The operation journal is not replayed. Its format is unknown, and only a non-empty journal is detected.
* `flags` is not interpreted (always 0), and `header_data` is exposed but not used.
* Versions below 10 are rejected. No such archive is available to study.
* Read-only: there is no writing or repacking.

See the [Roadmap](../ROADMAP.md#archives-hogg).
