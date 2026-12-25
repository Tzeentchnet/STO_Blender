"""Schema-driven readers for Cryptic textparser structs: plain ParseN binary and bit-packed streams.

Both readers walk a ParseTable schema (see ``world_schema.py``) instead of a hand-written record
layout. See ``docs/formats/zones.md`` for the encoding rules.
"""

from __future__ import annotations

import struct
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

# ParseTable column = (field_name, type_flags, param, sub_struct_name)
Column = Tuple[str, int, int, str]
Schema = Mapping[str, Tuple[int, Sequence[Column]]]

# Token types (low byte of type_flags)
TOK_IGNORE, TOK_START, TOK_END = 0, 1, 2
TOK_U8, TOK_INT16, TOK_INT, TOK_INT64, TOK_F32 = 3, 4, 5, 6, 7
TOK_STRING, TOK_CURRENTFILE, TOK_TIMESTAMP, TOK_LINENUM = 8, 9, 10, 11
TOK_BOOL, TOK_BOOLFLAG, TOK_QUATPYR, TOK_MATPYR, TOK_FILENAME = 12, 14, 15, 16, 17
TOK_REFERENCE, TOK_FUNCTIONCALL, TOK_STRUCT, TOK_POLYSTRUCT, TOK_BIT = 18, 19, 20, 21, 23

# Type flag bits
F_POOL_STRING = 0x10000
F_EARRAY = 0x40000
F_FIXED_ARRAY = 0x80000
F_INDIRECT = 0x100000
F_NO_BINARY = 0x400000  # redundant view (e.g. ``bitfield_u32``), not serialized

_INT_TYPES = (TOK_U8, TOK_INT16, TOK_INT, TOK_LINENUM)
_STRING_TYPES = (TOK_STRING, TOK_CURRENTFILE, TOK_FILENAME)

# Quantized F32 precision codes (``(type >> 8) & 0xFF``): code -> (scale, minbits)
FLOAT_PRECISION = {1: (0.01, 8), 2: (0.1, 6), 3: (1.0, 7), 4: (5.0, 5), 5: (10.0, 4)}

# Bitfield widths are filled into the ParseTables at runtime, so they are not in the schema.
# Only fields with a width other than 1 need an entry.
BIT_WIDTHS: Dict[Tuple[str, str], int] = {
    ("MaterialDrawParsed", "fallback_idx"): 6,
    # Materials.Bin: 19,869 of 19,871 records end exactly at their length with 8 bits (7 short with 1).
    ("MaterialData", "MaxReflectResolution"): 8,
}


_U16 = struct.Struct("<H")
_U32 = struct.Struct("<I")


class StructDecodeError(ValueError):
    """Raised when a struct does not match its schema."""


def _s32(v: int) -> int:
    return v - (1 << 32) if v & 0x80000000 else v


def _f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


# ---------------------------------------------------------------------------------------------
# Bit-packed streams (PackedStructStream / StructUnbitpack)
# ---------------------------------------------------------------------------------------------


class BitReader:
    """LSB-first bit reader over a byte buffer (Cryptic ``bitstream.c``)."""

    __slots__ = ("_buf", "nbits", "pos")

    def __init__(self, buf: bytes, bitpos: int = 0) -> None:
        self._buf = bytes(buf) + b"\x00" * 8  # padding so a read window never runs short
        self.nbits = len(buf) * 8
        self.pos = bitpos

    def read(self, n: int) -> int:
        if n <= 0:
            return 0
        p = self.pos
        if p + n > self.nbits:
            raise StructDecodeError(f"read of {n} bits past end of stream ({p}/{self.nbits})")
        byte = p >> 3
        window = int.from_bytes(self._buf[byte : byte + ((n + 14) >> 3)], "little")
        self.pos = p + n
        return (window >> (p & 7)) & ((1 << n) - 1)

    def read_packed(self, minbits: int) -> int:
        """``bsReadBitsPack``: read ``n`` bits; an all-ones value doubles ``n`` (max 32) and continues."""
        n = max(1, minbits)
        acc = 0
        v = self.read(n)
        while True:
            maxv = (1 << n) - 1
            if v < maxv or n == 32:
                return (v + acc) & 0xFFFFFFFF
            acc += maxv
            n = min(n * 2, 32)
            v = self.read(n)

    def read_f32(self) -> float:
        return _f32(self.read(32))


class BitpackReader:
    """Decode one struct from a bit-packed stream using a ParseTable schema.

    A struct is ``1 bit any-fields`` then ``{ column += packed(2) + 1; value; 1 bit more }``.
    Columns that are omitted hold their default value and are not returned.
    """

    def __init__(self, schema: Schema, br: BitReader, struct_strings: Sequence[str] = ()) -> None:
        self.schema = schema
        self.br = br
        self.struct_strings = list(struct_strings)
        self._eff_strings = 0

    def read_struct(self, name: str) -> Dict[str, Any]:
        try:
            _size, cols = self.schema[name]
        except KeyError:
            raise StructDecodeError(f"struct {name!r} not in schema") from None
        br = self.br
        out: Dict[str, Any] = {}
        if not br.read(1):
            return out
        col = -1
        while True:
            col += br.read_packed(2) + 1
            if col >= len(cols):
                raise StructDecodeError(f"{name}: column {col} out of range at bit {br.pos}")
            c = cols[col]
            out[c[0]] = self._read_field(name, c)
            if not br.read(1):
                return out

    def _read_field(self, owner: str, c: Column):
        _fname, typ, param, _sub = c
        tok = typ & 0xFF
        if (typ & F_EARRAY) and tok != TOK_FUNCTIONCALL:
            prec = (typ >> 8) & 0xFF
            return self._read_sparse(owner, c, self.br.read_packed(prec or 1))
        if (typ & F_FIXED_ARRAY) and tok != TOK_MATPYR:
            return self._read_sparse(owner, c, param)
        return self._read_elem(owner, c)

    def _read_sparse(self, owner: str, c: Column, count: int) -> List[Any]:
        if count > 50_000_000:
            raise StructDecodeError(f"{owner}.{c[0]}: absurd array size {count}")
        br = self.br
        arr: List[Any] = [None] * count
        idx = -1
        while br.read(1):
            idx += br.read_packed(1) + 1
            if idx >= count:
                raise StructDecodeError(f"{owner}.{c[0]}: element {idx} >= {count} at bit {br.pos}")
            arr[idx] = self._read_elem(owner, c)
        return arr

    def _read_elem(self, owner: str, c: Column):
        fname, typ, _param, sub = c
        tok = typ & 0xFF
        prec = (typ >> 8) & 0xFF
        br = self.br
        if tok in _INT_TYPES:
            return _s32(br.read_packed(prec or 1))
        if tok == TOK_INT64:
            lo = br.read_packed(prec or 1)
            hi = br.read_packed(1)
            return (hi << 32) | lo
        if tok in (TOK_F32, TOK_QUATPYR):
            if prec == 0:
                return br.read_f32()
            scale, minbits = FLOAT_PRECISION[prec]
            return _s32(br.read_packed(minbits)) * scale
        if tok == TOK_MATPYR:
            return [br.read_f32() if br.read(1) else 0.0 for _ in range(3)]
        if tok in (TOK_STRUCT, TOK_POLYSTRUCT):
            if not br.read(1):
                return None
            return self.read_struct(sub)
        if tok == TOK_BIT:
            return br.read_packed(BIT_WIDTHS.get((owner, fname), 1))
        if tok in (TOK_BOOL, TOK_BOOLFLAG):
            return True  # presence flips the default; no bits stored
        if (tok in _STRING_TYPES and (typ & F_POOL_STRING)) or tok == TOK_REFERENCE:
            # A reference (e.g. MaterialData.PhysicalProperties) is stored as the referent's name.
            return self._read_pooled_string()
        if tok in _STRING_TYPES:
            # A non-pooled string is stored inline: 8-bit characters up to a NUL (e.g. PCTexWords.Text).
            chars = bytearray()
            while True:
                ch = br.read(8)
                if not ch:
                    return chars.decode("latin-1")
                chars.append(ch)
        raise StructDecodeError(f"{owner}.{fname}: unsupported bit-packed type {tok}")

    def _read_pooled_string(self) -> Optional[str]:
        br = self.br
        n = self._eff_strings
        if n and not br.read(1):
            bits = (n - 1).bit_length()
            idx = br.read(bits) if bits else 0
        else:
            idx = n
            self._eff_strings = n + 1
        return self.struct_strings[idx] if idx < len(self.struct_strings) else None


def read_string_ref_list(br: BitReader, count: int) -> List[int]:
    """Read ``count`` string-table indices (first ``packed(15)``, then deltas)."""
    out: List[int] = []
    cur = 0
    for i in range(count):
        if i == 0:
            cur = br.read_packed(15)
        elif br.read(1):
            cur += 1
        else:
            sign = -1 if br.read(1) else 1
            width = (4, 9, 14, 32)[br.read(2)]
            cur += sign * br.read(width)
        out.append(cur)
    return out


def unpack_bitpacked_struct(
    schema: Schema,
    struct_name: str,
    data: bytes,
    *,
    header_bits: int,
    has_crc: bool,
    string_table: Sequence[str] = (),
) -> Dict[str, Any]:
    """Decode a whole bit-packed struct block.

    Layout: ``[u32 crc]? [header_bits: L] struct... [@start+L: packed(1) n; n string refs]``.
    """
    br = BitReader(data)
    if has_crc:
        br.read(32)
    start = br.pos
    length = br.read(header_bits)
    body = br.pos
    br.pos = start + length
    n_refs = br.read_packed(1)
    refs = read_string_ref_list(br, n_refs)
    struct_strings = [string_table[i] if 0 <= i < len(string_table) else "" for i in refs]
    br.pos = body
    out = BitpackReader(schema, br, struct_strings).read_struct(struct_name)
    if br.pos != start + length:
        raise StructDecodeError(f"{struct_name}: struct ended at bit {br.pos}, expected {start + length}")
    return out


# ---------------------------------------------------------------------------------------------
# Plain ParseN binary (ParserReadBinary)
# ---------------------------------------------------------------------------------------------


def _read_pstr(b: bytes, o: int) -> Tuple[str, int]:
    (n,) = struct.unpack_from("<H", b, o)
    s = b[o + 2 : o + 2 + n].rstrip(b"\x00").decode("utf-8", errors="replace")
    return s, o + ((2 + n + 3) & ~3)


class BinaryReader:
    """Read structs written field-by-field in table order (no packing, no omitted fields).

    Embedded structs are ``u32 size`` + body; optional pointers add a ``u32 present`` before that;
    earrays are ``u32 count`` + elements; U8 and BOOLFLAG are 1 byte, INT16 2 bytes, other scalars
    4 bytes (INT64 8), MATPYR 3 floats, strings and references are pstr. A CURRENTFILE field
    (``FN``) is a u32 index into the file's ``Files1`` list. A struct field without a layout in the
    schema is skipped by its size and reads as ``{}`` (present) or None.
    """

    def __init__(self, schema: Schema, data: bytes) -> None:
        self.schema = schema
        self.b = data

    def read_body(self, name: str, o: int, end: int) -> Tuple[Dict[str, Any], int]:
        try:
            _size, cols = self.schema[name]
        except KeyError:
            raise StructDecodeError(f"struct {name!r} not in schema") from None
        out: Dict[str, Any] = {}
        for c in cols[1:]:
            typ = c[1]
            tok = typ & 0xFF
            if tok == TOK_END:
                break
            if tok in (TOK_IGNORE, TOK_START) or (typ & F_NO_BINARY):
                continue
            out[c[0]], o = self._read_field(name, c, o)
            if o > end:
                raise StructDecodeError(f"{name}.{c[0]}: read past struct end ({o:#x} > {end:#x})")
        return out, o

    def read_sized(self, name: str, o: int) -> Tuple[Dict[str, Any], int]:
        (size,) = struct.unpack_from("<I", self.b, o)
        start = o + 4
        end = start + size
        if end > len(self.b):
            raise StructDecodeError(f"{name} at {o:#x}: size {size} runs past end of data")
        out, q = self.read_body(name, start, end)
        if q != end:
            raise StructDecodeError(f"{name} at {o:#x}: read {q - start} of {size} bytes")
        return out, end

    def _read_field(self, owner: str, c: Column, o: int):
        fname, typ, param, sub = c
        tok = typ & 0xFF
        b = self.b
        if typ & F_EARRAY:
            (n,) = struct.unpack_from("<I", b, o)
            o += 4
            if n > 50_000_000:
                raise StructDecodeError(f"{owner}.{fname}: absurd count {n}")
            if tok == TOK_INT and not sub:
                # Fast path (e.g. TextParserBinaryBlock.Ints holding a whole bit stream)
                if o + 4 * n > len(b):
                    raise StructDecodeError(f"{owner}.{fname}: {n} ints run past end of data")
                return b[o : o + 4 * n], o + 4 * n
            arr = []
            for _ in range(n):
                v, o = self._read_elem(owner, c, o)
                arr.append(v)
            return arr, o
        if (typ & F_FIXED_ARRAY) and tok != TOK_MATPYR:
            arr = []
            for _ in range(param):
                v, o = self._read_elem(owner, c, o)
                arr.append(v)
            return arr, o
        if tok in (TOK_STRUCT, TOK_POLYSTRUCT) and (typ & F_INDIRECT):
            (present,) = struct.unpack_from("<I", b, o)
            o += 4
            if not present:
                return None, o
        return self._read_elem(owner, c, o)

    def _read_elem(self, owner: str, c: Column, o: int):
        fname, typ, _param, sub = c
        tok = typ & 0xFF
        b = self.b
        if tok in (TOK_U8, TOK_BOOLFLAG):
            return b[o], o + 1
        if tok == TOK_INT16:
            return struct.unpack_from("<h", b, o)[0], o + 2
        if tok in (TOK_INT, TOK_LINENUM, TOK_BIT, TOK_BOOL, TOK_TIMESTAMP):
            return struct.unpack_from("<i", b, o)[0], o + 4
        if tok == TOK_INT64:
            return struct.unpack_from("<q", b, o)[0], o + 8
        if tok in (TOK_F32, TOK_QUATPYR):
            return struct.unpack_from("<f", b, o)[0], o + 4
        if tok == TOK_MATPYR:
            return list(struct.unpack_from("<3f", b, o)), o + 12
        if tok == TOK_CURRENTFILE:
            return struct.unpack_from("<I", b, o)[0], o + 4
        if tok in _STRING_TYPES or tok == TOK_REFERENCE:
            return _read_pstr(b, o)
        if tok in (TOK_STRUCT, TOK_POLYSTRUCT):
            if not sub:
                end = o + 4 + struct.unpack_from("<I", b, o)[0]
                if end > len(b):
                    raise StructDecodeError(f"{owner}.{fname}: size runs past end of data")
                return {}, end
            return self.read_sized(sub, o)
        raise StructDecodeError(f"{owner}.{fname}: unsupported binary type {tok}")


# Fixed sizes of the plain-binary scalar tokens, with their ``struct`` codes
_FIXED_SCALARS = {
    TOK_U8: "B",
    TOK_BOOLFLAG: "B",
    TOK_INT16: "h",
    TOK_INT: "i",
    TOK_LINENUM: "i",
    TOK_BIT: "i",
    TOK_BOOL: "i",
    TOK_TIMESTAMP: "i",
    TOK_CURRENTFILE: "I",
    TOK_INT64: "q",
    TOK_F32: "f",
    TOK_QUATPYR: "f",
}


class FieldReader:
    """Read a few fields of a plain-binary struct and step over the rest (same rules as ``BinaryReader``).

    Made for wide records that are read by the hundred thousand: an Objlib ``GroupDef`` has 95
    fields, most of them absent sub-structs. The layout is compiled once into steps; a run of
    unwanted strings, earrays and optional structs is skipped with one comparison when all of
    them are empty (each is then four zero bytes).

    ``fields`` maps a wanted field to None (a scalar, vector, string or string list) or to the
    ``FieldReader`` of its sub-struct. ``read`` returns a dict of the wanted fields; unwanted fields
    after the last wanted one are not looked at.
    """

    _FIXED, _RUN, _STRING, _STRUCT, _LIST = range(5)

    def __init__(self, schema: Schema, struct_name: str, fields: Mapping[str, Optional["FieldReader"]]) -> None:
        self.name = struct_name
        try:
            cols = schema[struct_name][1]
        except KeyError:
            raise StructDecodeError(f"struct {struct_name!r} not in schema") from None
        missing = set(fields) - {c[0] for c in cols}
        if missing:
            raise StructDecodeError(f"{struct_name} has no field {sorted(missing)}")
        steps: List[Tuple[int, Any, Any]] = []
        left = set(fields)
        for fname, typ, param, _sub in cols[1:]:
            tok = typ & 0xFF
            if tok == TOK_END or not left:
                break
            if tok in (TOK_IGNORE, TOK_START) or (typ & F_NO_BINARY):
                continue
            wanted = fname in left
            left.discard(fname)
            is_list = bool(typ & F_EARRAY)
            if not is_list and (tok in _FIXED_SCALARS or tok == TOK_MATPYR):
                n = 3 if tok == TOK_MATPYR else (param if typ & F_FIXED_ARRAY else 1)
                code = "f" if tok == TOK_MATPYR else _FIXED_SCALARS[tok]
                if not (steps and steps[-1][0] == self._FIXED):
                    steps.append((self._FIXED, [], []))
                steps[-1][1].append(f"{n}{code}" if wanted else f"{n * struct.calcsize('<' + code)}x")
                if wanted:
                    steps[-1][2].append((fname, n))
                continue
            kind = "list" if is_list else "struct" if tok in (TOK_STRUCT, TOK_POLYSTRUCT) else "string"
            optional = bool(typ & F_INDIRECT)
            elem = tok if tok in _FIXED_SCALARS else (TOK_STRUCT if tok in (TOK_STRUCT, TOK_POLYSTRUCT) else TOK_STRING)
            if not wanted:
                if not (steps and steps[-1][0] == self._RUN):
                    steps.append((self._RUN, [], None))
                steps[-1][1].append((kind, optional, elem))
            elif kind == "string":
                steps.append((self._STRING, fname, None))
            elif kind == "struct":
                steps.append((self._STRUCT, fname, (optional, fields[fname])))
            else:
                steps.append((self._LIST, fname, (elem, fields[fname])))
        self._steps = [
            (k, struct.Struct("<" + "".join(a)), tuple(b)) if k == self._FIXED
            else (k, tuple(a), b"\x00" * (4 * len(a))) if k == self._RUN
            else (k, a, b)
            for k, a, b in steps
        ]

    def read(self, b: bytes, o: int = 0) -> Dict[str, Any]:
        """The wanted fields of the struct body at ``o``. Raises ``StructDecodeError`` on bad data."""
        out: Dict[str, Any] = {}
        try:
            for kind, a, x in self._steps:
                if kind == self._RUN:
                    if b.startswith(x, o):
                        o += len(x)
                        continue
                    for what, optional, elem in a:
                        o = self._skip(b, o, what, optional, elem)
                elif kind == self._FIXED:
                    vals = a.unpack_from(b, o)
                    o += a.size
                    i = 0
                    for fname, n in x:
                        out[fname] = vals[i] if n == 1 else vals[i : i + n]
                        i += n
                elif kind == self._STRING:
                    out[a], o = _read_pstr(b, o)
                elif kind == self._STRUCT:
                    optional, reader = x
                    out[a] = None
                    if optional:
                        (present,) = _U32.unpack_from(b, o)
                        o += 4
                        if not present:
                            continue
                    end = o + 4 + _U32.unpack_from(b, o)[0]
                    if end > len(b):
                        raise StructDecodeError(f"{self.name}.{a}: size runs past end of data")
                    out[a] = reader.read(b, o + 4) if reader is not None else {}
                    o = end
                else:
                    elem, reader = x
                    (n,) = _U32.unpack_from(b, o)
                    o += 4
                    if n * 2 > len(b):
                        raise StructDecodeError(f"{self.name}.{a}: absurd count {n}")
                    items: List[Any] = []
                    for _ in range(n):
                        if elem == TOK_STRING:
                            v, o = _read_pstr(b, o)
                        elif elem == TOK_STRUCT:
                            end = o + 4 + _U32.unpack_from(b, o)[0]
                            v = reader.read(b, o + 4) if reader is not None else {}
                            o = end
                        else:
                            (v,) = struct.unpack_from("<" + _FIXED_SCALARS[elem], b, o)
                            o += struct.calcsize("<" + _FIXED_SCALARS[elem])
                        items.append(v)
                    out[a] = items
                if o > len(b):
                    raise StructDecodeError(f"{self.name}: read past end of data")
        except struct.error as exc:
            raise StructDecodeError(f"{self.name}: {exc}") from exc
        return out

    def _skip(self, b: bytes, o: int, what: str, optional: bool, elem: int) -> int:
        if what == "string":
            return o + ((2 + _U16.unpack_from(b, o)[0] + 3) & ~3)
        if what == "struct":
            if optional:
                (present,) = _U32.unpack_from(b, o)
                o += 4
                if not present:
                    return o
            o += 4 + _U32.unpack_from(b, o)[0]
        else:
            (n,) = _U32.unpack_from(b, o)
            o += 4
            if elem in _FIXED_SCALARS:
                o += n * struct.calcsize("<" + _FIXED_SCALARS[elem])
            else:
                if n * 2 > len(b):
                    raise StructDecodeError(f"{self.name}: absurd count {n}")
                for _ in range(n):
                    if elem == TOK_STRUCT:
                        o += 4 + _U32.unpack_from(b, o)[0]
                    else:
                        o += (2 + _U16.unpack_from(b, o)[0] + 3) & ~3
        if o > len(b):
            raise StructDecodeError(f"{self.name}: read past end of data")
        return o


def read_binary_file_struct(schema: Schema, struct_name: str, blob: bytes) -> Dict[str, Any]:
    """Decode a ParseN-wrapped binary file whose payload is one ``struct_name`` body."""
    from .cryptic_bin import get_parsen_payload_start

    pos = get_parsen_payload_start(blob)
    out, q = BinaryReader(schema, blob).read_body(struct_name, pos, len(blob))
    if q != len(blob):
        raise StructDecodeError(f"{struct_name}: {len(blob) - q} trailing bytes")
    return out
