# HOGG Archives (`.hogg`)

**Parser:** [`core/hogg.py`](../../core/hogg.py) (`HoggArchive`, `StoVfs`)
**Byte order:** little-endian

A `.hogg` file is a Cryptic Engine archive. STO keeps nearly all its game data in a few of them inside the `Live/piggs/` directory (`bins.hogg`, `data.hogg`, `texture.hogg`, `texture2.hogg`, `texture3.hogg`, …). The addon reads them in place and builds an in-memory index. Nothing is extracted to disk.

## File layout

```
+--------------------------+  0
| Header (24 bytes)        |
+--------------------------+  24
| Operation journal        |  op_journal_size bytes   (skipped)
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
| 0x04 | u16 | version | Must be ≥ 10. v10 and v11 are known to work. |
| 0x06 | u16 | op_journal_size | Size of the operation journal. Skipped. |
| 0x08 | u32 | filelist_size | Byte size of the file list |
| 0x0C | u32 | ea_size | Byte size of the EA list |
| 0x10 | u32 | *unknown* | Not used |
| 0x14 | u32 | datalist_journal_size | Byte size of the DataList journal |

### File list entry (32 bytes)

| Offset | Type | Field | Notes |
|---|---|---|---|
| 0x00 | u64 | offset | Absolute file offset of the stored data |
| 0x08 | u32 | size | Stored (possibly compressed) size. `0` means an empty or deleted slot, which is skipped. |
| 0x0C | u32 | timestamp | Kept as `HoggEntry.timestamp` |
| 0x10 | u32 | checksum | Kept, not verified |
| 0x14 | u32 | *unknown* | |
| 0x18 | u32 | *unknown* | |
| 0x1C | u32 | ea_id | Index into the EA list. `0xFFFFFFFF` means none, and the entry is skipped. |

### EA list entry (16 bytes)

| Offset | Type | Field | Notes |
|---|---|---|---|
| 0x00 | u32 | path_id | Index into the DataList for the entry's path |
| 0x04 | u32 | header_id | Index into the DataList for an optional per-file header blob (`0xFFFFFFFF` = none). Stored as `HoggEntry.header_data` but currently unused. |
| 0x08 | u32 | unpacked_size | `> 0` means the data is **zlib-compressed** and inflates to this size. `0` means it is stored raw. |
| 0x0C | u32 | flags | Kept, not interpreted |

## The DataList

**File list entry 0** is not a real file. It holds the archive's **DataList**, a string table of every path (and header blob) in the archive. It is read through the same EA mechanism (it may be zlib-compressed):

```
u32 magic           (not checked)
u32 count
count × { u32 len; u8 bytes[len] }
```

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

For each file list entry `i ≥ 1` with `size != 0` and a valid `ea_id`:

1. Read the EA entry and look up `datalist[path_id]` (NUL-stripped, UTF-8).
2. Skip the entry if the path is empty or out of range.
3. Store a `HoggEntry` keyed by the **normalized** path (forward slashes, lowercase). See [Conventions](conventions.md#virtual-paths).

Reading an entry seeks to `offset`, reads `size` bytes and zlib-inflates them if `unpacked_size > 0`. Reads are guarded by a per-archive lock so the file handle can be shared.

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

Archives that fail to open (bad magic, version < 10, I/O error) are silently skipped.

After loading, the VFS builds lookup tables:

* `mset_paths`, `skel_paths`, `atrk_paths`, `texture_paths`: sorted lists by extension.
* `texture_stems`: `stem → {ext: path}` for `.wtex`/`.htex`, used to resolve a texture name to a file.

`resolve_texture_path(name, prefer_htex=True)` accepts a full path or a bare stem. When an `.htex` exists for the same stem, it upgrades `.wtex` to the high-resolution `.htex`.

### Auto-detection

`autodetect_piggs_dir()` checks a fixed list of common Steam and standalone install paths (`CANDIDATE_PIGGS_DIRS`). It returns the first one that contains a `bins.hogg`.

## Not implemented

* The operation journal is skipped entirely.
* Per-file `header_data`, `flags` and `checksum` are not used or verified.
* Versions below 10 are rejected.
* Read-only: there is no writing or repacking.

See the [Roadmap](../ROADMAP.md#archives-hogg).
