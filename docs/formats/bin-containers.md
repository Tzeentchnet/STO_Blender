# Cryptic `.Bin` Containers (ParseN / PackedStructStream)

**Parser:** [`core/cryptic_bin.py`](../../core/cryptic_bin.py)
**Byte order:** little-endian; PackedStructStream bit fields are read LSB-first

STO's game definitions (materials, costumes, species, object library, …) are compiled into `Bin/*.Bin` files inside `bins.hogg`. They all share a **ParseN** container. Inside it, the payload uses one of two body styles:

* **Inline records**: a counted list of size-prefixed binary records. Field layouts differ per database; see [`.Bin` databases](bin-databases.md).
* **PackedStructStream (PSS)**: a shared string table plus a bit-packed stream. The addon decodes whole records with a schema (Materials, Costumematerial, Costumetexture, Playercostume), and only the **ordered list of string references** of the others.

The files do not carry the field tables that describe their structs. The client does, and [`tools/gen_world_schema.py`](../../tools/gen_world_schema.py) extracts them (see [Maps / zones](zones.md#parse-tables)). The larger databases are read with those schemas. For the rest, record layouts were worked out by hand, and some fields are found by scanning for strings. This page and the databases page note where that happens.

## ParseN header

```
16 bytes             file header (begins with the "CrypticS" signature; not interpreted)
repeated tagged sections, while the tag length is 1..32:
    u16  tag_len
    u8   tag[tag_len]                         (no padding)
    if tag == "ParseN":                       no body
    if tag in {"Files1", "Depen1", "Extra1"}:
        u32  section_size
        u8   body[section_size]
    any other tag: end of sections
u32  total_payload_size                        (skipped)
payload ...
```

`get_parsen_payload_start` returns the offset of the payload.

### `Files1` section

The source-file table: the original text definition files the `.Bin` was compiled from.

```
u32  count
count × { pstr filename; u32 timestamp }
```

`read_parsen_files1` returns the filenames. `Modelheaders.Bin` records index into this table to find the `.mset` each model came from.

`Depen1` (dependencies) and `Extra1` are skipped.

## Inline record list

Most databases (`Costumegeometry`, `Species`, `Objlib`, `Modelheaders`, …) have this payload:

```
u32  count
count × { u32 rec_size; u8 rec[rec_size] }
```

`iter_inline_records` yields each `rec` as bytes. Fields inside a record are mostly [pstr](conventions.md#string-encodings) strings (`u16` length, padded to 4 bytes), `u32` values and nested size-prefixed sub-records.

## PackedStructStream (PSS)

Used by `Materials.Bin`, `Costumematerial.Bin`, `Costumetexture.Bin` and `Playercostume.Bin` (`PackedStructBin`).

```
[Materials.Bin only] u32 count; count × { u32 size; u8 data[size] }   ← extra inline list: the shader templates

u32  0                                  (must be 0)
u32  1                                  (must be 1)
u32  sec1_size                          section 1 length, measured from the next byte

-- Section 1 ------------------------------------------------------------
u32  string_count
string_count × pstr                     the shared string table
PSS stream header (6 × u32):
    u32 pss_version                     0, 1 or 2; sets the record header width (below)
    u32 sub        (unused)
    u32 flag       (unused)
    u32 byte_count
    u32 words      (unused)
    u32 crc        (unused)
u8   pss_data[...]                      from header+24 to min(section end, header+16+byte_count)

-- Section 2 (at sec1_start + sec1_size) ------------------------------
u32  record_count
record_count × { u32 size; u8 rec[size] }  record index
```

### Record index entries

| Database | Entry layout |
|---|---|
| `Materials.Bin` | `pstr name; u32 bit_offset; pstr source_file` |
| all others | `pstr name; pstr source_file; …; u32 bit_offset` (the **last** 4 bytes of the record) |

`bit_offset` points into `pss_data`. A record's bits run up to the next record's offset, or to the end of `pss_data` for the last record. Names are indexed case-insensitively, and the first occurrence wins.

### Decoding a record's string list

The record slice is `pss_data[bit_offset // 8 : ceil(next_offset / 8)]`. Bits are read **LSB-first** from that slice taken as one little-endian integer.

```
header:  L = 16 bits (pss_version 0), 24 bits (1) or 28 bits (2)
         The struct's own fields follow (see "Whole records" below); the string-reference list
         starts at bit L of the slice.

at bit L:
  count: packed. Fields of 1, 2, 4, 8 and 16 bits are added up until one is not all ones:
         "0" = 0, "1 00" = 1, "1 01" = 2, "1 10" = 3, "1 11 0000" = 4, …

  first index:
    v = 15 bits; if v == 32767: v += 30 bits
    out = [strings[v]]

  remaining (count − 1) indices, each:
    1 bit: 1 → index = previous + 1
           0 → 1 bit sign, 2 bits width code w; width = (4, 9, 14, 32)[w]
               magnitude = width bits
               index = previous − magnitude   if sign
                       previous + magnitude   otherwise
```

Decoding stops early on running out of bits or on an out-of-range index. Results are cached per record.

The output is the record's **ordered list of referenced strings**. It includes its name, scope, file paths, message keys, linked records (CGEO/CMAT/CTEX names), texture stems and slot labels. The higher-level resolvers read meaning from this order. See [`.Bin` databases](bin-databases.md).

### Whole records

Numeric fields and the structure sit between the header and the string list. `PackedStructBin.decode_record(name, schema, struct)` decodes them with a ParseTable and checks that the struct ends exactly at bit `L`. The encoding is that of [zones](zones.md#bit-packed-encoding-packedstructstream).

### Packed fields (Playercostume colors)

One heuristic scanner is left, `extract_costume_colors` in [`characters.py`](../../core/characters.py). It recovers costume **RGBA colors** for the few character records that do not decode as `PlayerCostume` (the decoded record gives each part's colours exactly):

* A packed `u8` is: 1 presence bit (0 = present), then the value, packed like the string count above (fields of 1, 2, 4 and 8 bits).
* An RGBA color is 4 such values separated by 1-bit separators (`1,1,1,0`). Leading-zero variants compress the color, with prefixes `0x3FD` (10 bits) or a single `1` bit.
* Color **quads** (4 colors per costume part) are separated by the 4-bit marker `0x9`.
* The **skin color** is the first fully opaque, non-black color before the first quad.

Quads are mapped to costume parts one-to-one when their count matches the number of costume-geometry slots (or the number of resolved parts).

## Localized messages (`Clientmessagesenglish.Bin`)

`load_english_messages` reads display names from this inline-record database:

```
pstr  key            e.g. "Species.Ship_Fe5.Name"
u32   scope/hash     (skipped)
pstr  text           English display string
```

Keys are lowercased. Callers filter by prefix (`species.ship_`, `g.`, `species.`).
