# Crunch Textures (`.crn` payloads)

**Parser:** [`core/crn.py`](../../core/crn.py) (`parse_crn_header`, `transcode_crn_to_dds`)
**Byte order:** big-endian header; bitstreams are read MSB-first

Many STO `.wtex`/`.htex` textures store their pixels as a **Crunch** stream (Binomial *crnlib*), recognized by the `"Hx"` signature. Crunch is a compressed form of DXT data. It stores Huffman-coded *palettes* of DXT endpoints and selectors, plus per-block indices into those palettes.

The addon includes a **pure-Python + NumPy** transcoder that rebuilds level-0 DXTn/BCn blocks and wraps them in a 128-byte DDS header. It needs no external tools. If the user sets an external `crunch.exe` path in the preferences, that tool is tried first (`-file in.crn -out out.dds -fileformat dds`, 30 s timeout), and the built-in decoder is used if it fails.

## Header

The fixed part is identical to crnlib's `crn_header`. STO differs in the **level table** (see below).

| Offset | Type | Field |
|---|---|---|
| 0x00 | u16 | signature: `0x4878` (`"Hx"`) |
| 0x02 | u16 | header_size |
| 0x04 | u16 | header_crc16, covering bytes `6 … header_size` |
| 0x06 | u32 | data_size |
| 0x0A | u16 | data_crc16, covering bytes `header_size … header_size + data_size` |
| 0x0C | u16 | width |
| 0x0E | u16 | height |
| 0x10 | u8 | levels (mip count) |
| 0x11 | u8 | faces |
| 0x12 | u8 | format (see table) |
| 0x13 | u16 | flags |
| 0x15 | 12 bytes | reserved / userdata (not used) |
| 0x21 | u24, u24, u16 | **color endpoints** palette: offset, size, count |
| 0x29 | u24, u24, u16 | **color selectors** palette: offset, size, count |
| 0x31 | u24, u24, u16 | **alpha endpoints** palette: offset, size, count |
| 0x39 | u24, u24, u16 | **alpha selectors** palette: offset, size, count |
| 0x41 | u16 | tables_size |
| 0x43 | u24 | tables_offset |
| 0x46 | … | level table |

### Level table: STO vs. standard

| Variant | Detected by | Layout | Offsets relative to |
|---|---|---|---|
| **STO** | `header_size ≥ 198` | 16 × u32 level offsets at `0x46`, then 16 × u32 level sizes at `0x86` (cCRNMaxLevels = 16; `0x86 + 64 = 198`) | **The end of the header** (`raw[header_size:]`) |
| Standard crnlib v104 | `header_size < 198` | `levels` × u32 offsets at `0x46`. Each size is the gap to the next offset; the last ends at `header_size + data_size`. | Start of the file |

All palette and table offsets use the same base as the level offsets.

### Formats

| Enum | Name | Output FourCC | Notes |
|---|---|---|---|
| 0 | DXT1 | `DXT1` | |
| 1 | DXT3 | `DXT3` | Header recognized but **not decodable**: the transcoder raises an error |
| 2 | DXT5 | `DXT5` | |
| 3 | DXT5_CCXY | `DXT5` | Emitted as plain DXT5 (no YCoCg conversion) |
| 4 | DXT5_XGXR | `DXT5` | Swizzled normal map |
| 5 | DXT5_XGBR | `DXT5` | Swizzled normal map |
| 6 | DXT5_AGBR | `DXT5` | Swizzled normal map |
| 7 | DXN_XY | `ATI2` (BC5) | |
| 8 | DXN_YX | `ATI2` (BC5) | Channel order is **not swapped** |
| 9 | DXT5A | `ATI1` (BC4) | |

## Decoding pipeline

### 1. Huffman tables ("data models")

Each palette and the tables block begin with one or more Huffman tables in crnlib's compact format (`_decode_dm`):

```
14 bits  total_syms
 5 bits  num_code_length_codes
 num × 3 bits  code-length-code sizes, in the permuted order
               17 18 19 20 0 8 7 9 6 10 5 11 4 12 3 13 2 14 1 15 16
then, with that code-length Huffman table, code lengths for every symbol:
  0..16  literal length
  17     zero run of 3 + 3 bits
  18     zero run of 11 + 7 bits
  19     repeat previous of 3 + 2 bits
  20     repeat previous of 7 + 6 bits
```

The tables are canonical Huffman codes. `_HuffmanTable` decodes codes of up to 11 bits from a lookup table and uses a canonical min/max-code search for longer codes.

### 2. Palettes

| Palette | Decoded as | Delta scheme |
|---|---|---|
| Color endpoints | `u32 = c0 \| c1 << 16` (two RGB565 colors) | 2 tables: 5-bit channels use table 1, 6-bit green uses table 2. Each of the 6 channels is a running sum mod 32/64. |
| Color selectors | `u32` of 16 × 2-bit DXT1 indices | Each symbol encodes two deltas `(s % 7 - 3, s // 7 - 3)` applied to the previous palette entry's selectors (mod 4), then remapped linear→DXT order `(0, 2, 3, 1)` |
| Alpha endpoints | `u16 = a0 \| a1 << 8` | Running sums mod 256 |
| Alpha selectors | 6 bytes of 16 × 3-bit DXT5 indices | Symbol → `(s % 15 - 7, s // 15 - 7)` deltas mod 8, remapped `(0, 2, 3, 4, 5, 6, 7, 1)` |

### 3. Tables block

These Huffman tables are read in order from `tables_offset`:

| Format group | Tables |
|---|---|
| all | chunk-encoding |
| DXT1 | + color-endpoint-delta, color-selector-delta |
| DXT5 family | + color-endpoint-delta, color-selector-delta, alpha-endpoint-delta, alpha-selector-delta |
| DXN / DXT5A | + alpha-endpoint-delta, alpha-selector-delta |

### 4. Level 0 block stream

The image is divided into 4×4-pixel **blocks**, grouped into 2×2-block **chunks**. Chunks are visited in **serpentine** order: even chunk rows go left→right, odd rows right→left.

For each chunk:

1. **Chunk encoding** (3 bits, 3 encodings per chunk-encoding symbol) picks one of 8 tilings. Each tiling shares endpoints among 1 to 4 tiles: 8×8, two 8×4, two 4×8, three mixed L-shapes, or four 4×4.
2. **Endpoints**: one endpoint-index delta per tile, accumulated mod palette size. DXT5 decodes alpha tiles first, then color. DXN decodes two alpha channels.
3. **Selectors**: one selector-index delta per block (4 per chunk), accumulated mod palette size.

The indices are gathered into per-block grids. The grid is padded to even dimensions and cropped afterwards. The palettes are then indexed with NumPy to build raw DXT blocks:

| Format | Block layout (bytes) |
|---|---|
| DXT1 | `[color endpoints 4][color selectors 4]` |
| DXT5 | `[alpha endpoints 2][alpha selectors 6][color endpoints 4][color selectors 4]` |
| DXN | `[alpha0 endpoints 2][alpha0 selectors 6][alpha1 endpoints 2][alpha1 selectors 6]` |
| DXT5A | `[alpha endpoints 2][alpha selectors 6]` |

### 5. DDS wrapper

`_make_dds_header` writes a minimal 128-byte DDS header: caps, height, width, pixel format and linear size; `DDPF_FOURCC`; `DDSCAPS_TEXTURE`; one mip. With `all_faces=True` a cube map keeps its six faces (see [WTEX / HTEX](wtex-htex.md#cube-maps)).

## CRC verification

`crc16_ccitt` implements crnlib's CRC-16-CCITT (polynomial `0x1021`, init `0xFFFF`, final xor `0xFFFF`). Verification is **off by default** (`verify_crc=False`).

## Not implemented

Mips beyond level 0, DXT3, YCoCg (`DXT5_CCXY`) colour conversion and the `DXN_YX` channel swap are not implemented. The game does not need the last three: its Crunch files are all format 0 (DXT1) or 2 (DXT5). The pure-Python decoder is slow on very large textures. See the [Roadmap](../ROADMAP.md#textures-wtex--htex--crn).
