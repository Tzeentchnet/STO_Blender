"""Cryptic Engine ParseN (.Bin) and PackedStructStream binary database readers."""

from __future__ import annotations

import struct
from typing import Dict, Iterator, List, Optional, Tuple

from .hogg import StoVfs

_WTAB = (4, 9, 14, 32)
_C3_MAP = {5: 4, 3: 3, 1: 2}


def get_parsen_payload_start(blob: bytes) -> int:
    """Skip CrypticS header, ParseN, Files1/Depen1/Extra1 sections, and total payload size."""
    if len(blob) < 20:
        raise ValueError("Cryptic .Bin buffer too small")
    pos = 16
    n = len(blob)
    while pos + 2 <= n:
        (slen,) = struct.unpack_from("<H", blob, pos)
        if slen == 0 or slen > 32 or pos + 2 + slen > n:
            break
        tag = blob[pos + 2 : pos + 2 + slen]
        if tag == b"ParseN":
            pos += 2 + slen
        elif tag in (b"Files1", b"Depen1", b"Extra1"):
            pos += 2 + slen
            if pos + 4 > n:
                break
            (sz,) = struct.unpack_from("<I", blob, pos)
            pos += 4 + sz
        else:
            break
    if pos + 4 > n:
        return pos
    # Skip u32 total_payload_size
    return pos + 4


def read_pstr(buf: bytes, off: int) -> Tuple[str, int]:
    """Read a u16-length-prefixed string padded on (2 + slen) to a 4-byte boundary."""
    n = len(buf)
    if off + 2 > n:
        return "", off
    (slen,) = struct.unpack_from("<H", buf, off)
    if off + 2 + slen > n:
        return "", off
    s = buf[off + 2 : off + 2 + slen].rstrip(b"\x00").decode("utf-8", errors="ignore")
    nxt = off + ((2 + slen + 3) & ~3)
    return s, nxt


def read_parsen_files1(blob: bytes) -> List[str]:
    """Read the `Files1` source-filename table from a Cryptic ParseN `.Bin` header."""
    if len(blob) < 20:
        return []
    pos = 16
    n = len(blob)
    while pos + 2 <= n:
        (slen,) = struct.unpack_from("<H", blob, pos)
        if slen == 0 or slen > 32 or pos + 2 + slen > n:
            break
        tag = blob[pos + 2 : pos + 2 + slen]
        pos += 2 + slen
        if tag == b"ParseN":
            continue
        if tag in (b"Files1", b"Depen1", b"Extra1"):
            if pos + 4 > n:
                break
            (sz,) = struct.unpack_from("<I", blob, pos)
            sec_start = pos + 4
            sec_end = min(n, sec_start + sz)
            if tag == b"Files1" and sec_start + 4 <= sec_end:
                (cnt,) = struct.unpack_from("<I", blob, sec_start)
                q = sec_start + 4
                files: List[str] = []
                for _ in range(cnt):
                    if q + 2 > sec_end:
                        break
                    fn, q = read_pstr(blob, q)
                    if q + 4 > sec_end:
                        break
                    q += 4  # u32 timestamp
                    files.append(fn)
                return files
            pos = sec_end
        else:
            break
    return []


def iter_inline_records(blob: bytes, start_pos: Optional[int] = None) -> Iterator[bytes]:
    """Iterate over <I count followed by <I rec_size inline records in a ParseN .Bin."""
    pos = get_parsen_payload_start(blob) if start_pos is None else start_pos
    if pos + 4 > len(blob):
        return
    (count,) = struct.unpack_from("<I", blob, pos)
    pos += 4
    n = len(blob)
    for _ in range(count):
        if pos + 4 > n:
            break
        (rsz,) = struct.unpack_from("<I", blob, pos)
        pos += 4
        end = min(n, pos + rsz)
        yield blob[pos:end]
        pos = end


class PackedStructBin:
    """Lazy reader for Cryptic PackedStructStream .Bin databases."""

    def __init__(self, blob: bytes, *, is_materials_bin: bool = False) -> None:
        self._strs: List[str] = []
        self._pss_ver: int = 0
        self._pss_data: bytes = b""
        # (name, filepath, bit_offset)
        self.entries: List[Tuple[str, str, int]] = []
        self._by_name: Dict[str, int] = {}
        self._cache: Dict[int, List[str]] = {}
        # Materials.Bin only: the leading inline list (plain-binary ShaderTemplate records) as
        # (offset of the record body in ``leading_blob``, body size).
        self.leading_blob: bytes = b""
        self.leading_records: List[Tuple[int, int]] = []
        self._parse(blob, is_materials_bin=is_materials_bin)

    def _parse(self, blob: bytes, *, is_materials_bin: bool) -> None:
        pos = get_parsen_payload_start(blob)
        n = len(blob)

        if is_materials_bin:
            if pos + 4 > n:
                return
            (cnt0,) = struct.unpack_from("<I", blob, pos)
            pos += 4
            self.leading_blob = blob
            for _ in range(cnt0):
                if pos + 4 > n:
                    return
                (rsz,) = struct.unpack_from("<I", blob, pos)
                self.leading_records.append((pos + 4, rsz))
                pos += 4 + rsz

        if pos + 12 > n:
            return
        u0, u1, sec1_sz = struct.unpack_from("<3I", blob, pos)
        if u0 != 0 or u1 != 1:
            raise ValueError(f"Unexpected PackedStructStream header ({u0}, {u1}) at {pos}")

        sec1_start = pos + 12
        if sec1_start + 4 > n:
            return
        (str_cnt,) = struct.unpack_from("<I", blob, sec1_start)
        q = sec1_start + 4
        strs: List[str] = []
        for _ in range(str_cnt):
            s, q = read_pstr(blob, q)
            strs.append(s)
        self._strs = strs

        sec2_start = sec1_start + sec1_sz
        if q + 24 > sec2_start:
            return
        pss_ver, _pss_sub, _pss_flag, pss_bytes, _pss_words, _pss_crc = struct.unpack_from("<6I", blob, q)
        self._pss_ver = pss_ver
        pss_end = min(sec2_start, q + 16 + pss_bytes)
        self._pss_data = blob[q + 24 : pss_end]

        if sec2_start + 4 > n:
            return
        (cnt2,) = struct.unpack_from("<I", blob, sec2_start)
        r = sec2_start + 4
        entries: List[Tuple[str, str, int]] = []
        by_name: Dict[str, int] = {}

        for _ in range(cnt2):
            if r + 4 > n:
                break
            (rsz,) = struct.unpack_from("<I", blob, r)
            rec = blob[r + 4 : min(n, r + 4 + rsz)]
            r += 4 + rsz
            if len(rec) < 6:
                continue

            name, after_name = read_pstr(rec, 0)
            if is_materials_bin:
                if after_name + 4 > len(rec):
                    continue
                (ofs,) = struct.unpack_from("<I", rec, after_name)
                filepath, _ = read_pstr(rec, after_name + 4)
            else:
                filepath, _ = read_pstr(rec, after_name)
                (ofs,) = struct.unpack_from("<I", rec, len(rec) - 4)

            idx = len(entries)
            entries.append((name, filepath, ofs))
            low = name.lower()
            if low and low not in by_name:
                by_name[low] = idx

        self.entries = entries
        self._by_name = by_name

    def has(self, name: str) -> bool:
        return name.strip().lower() in self._by_name

    def all_names(self) -> List[str]:
        return [e[0] for e in self.entries]

    def get_filepath(self, name: str) -> str:
        idx = self._by_name.get(name.strip().lower())
        if idx is None:
            return ""
        return self.entries[idx][1]

    def get_strings(self, name: str) -> List[str]:
        """Decode the ordered string-index list for record `name`."""
        idx = self._by_name.get(name.strip().lower())
        if idx is None:
            return []
        return self.get_strings_by_index(idx)

    def get_strings_by_index(self, idx: int) -> List[str]:
        cached = self._cache.get(idx)
        if cached is not None:
            return cached

        if idx < 0 or idx >= len(self.entries):
            return []

        ofs = self.entries[idx][2]
        nxt_ofs = self.entries[idx + 1][2] if idx + 1 < len(self.entries) else len(self._pss_data) * 8
        out = self._decode_slice(ofs, nxt_ofs)
        self._cache[idx] = out
        return out

    def get_record_bits(self, name: str) -> Optional[Tuple[int, int]]:
        """Raw bit stream of record ``name`` as ``(value, bit_count)``, bit 0 = first bit of the record.

        The string-index list decoded by :meth:`get_strings` is only the start of a record. The rest
        holds the struct's other fields, for example material op-input values (see
        ``core/terrain.py: decode_leading_float_inputs``).
        """
        idx = self._by_name.get(name.strip().lower())
        if idx is None:
            return None
        ofs = self.entries[idx][2]
        nxt_ofs = self.entries[idx + 1][2] if idx + 1 < len(self.entries) else len(self._pss_data) * 8
        if nxt_ofs <= ofs:
            return None
        raw = self._pss_data[ofs // 8 : (nxt_ofs + 7) // 8]
        return int.from_bytes(raw, "little") >> (ofs % 8), nxt_ofs - ofs

    @property
    def header_bits(self) -> int:
        """Width of a record's length field: 16 bits (stream version 0), 24 (1) or 28 (2)."""
        return {0: 16, 1: 24}.get(self._pss_ver, 28)

    def decode_record(self, name_or_index, schema, struct_name: str) -> Optional[dict]:
        """Decode a whole record as the bit-packed struct ``struct_name`` of ``schema``.

        Layout: ``[L: header_bits] struct... ; at L: packed(1) n, n string refs`` (the same as a
        zone's PackedStructStream block, see ``docs/formats/zones.md``). Returns None for an unknown
        name. Raises ``StructDecodeError`` when the record does not decode to exactly ``L`` bits.
        """
        from .cryptic_struct import BitReader, BitpackReader, StructDecodeError, read_string_ref_list

        idx = name_or_index if isinstance(name_or_index, int) else self._by_name.get(name_or_index.strip().lower())
        if idx is None or not 0 <= idx < len(self.entries):
            return None
        ofs = self.entries[idx][2]
        nxt_ofs = self.entries[idx + 1][2] if idx + 1 < len(self.entries) else len(self._pss_data) * 8
        br = BitReader(self._pss_data[ofs // 8 : (nxt_ofs + 7) // 8], ofs % 8)
        start = br.pos
        length = br.read(self.header_bits)
        body = br.pos
        br.pos = start + length
        refs = read_string_ref_list(br, br.read_packed(1))
        strs = self._strs
        struct_strings = [strs[r] if 0 <= r < len(strs) else "" for r in refs]
        br.pos = body
        out = BitpackReader(schema, br, struct_strings).read_struct(struct_name)
        if br.pos != start + length:
            raise StructDecodeError(f"{struct_name} {self.entries[idx][0]!r}: ended at bit {br.pos - start}, expected {length}")
        return out

    def _decode_slice(self, ofs: int, nxt_ofs: int) -> List[str]:
        pss_data = self._pss_data
        b0 = ofs // 8
        b1 = (nxt_ofs + 7) // 8
        if b1 <= b0 or b0 + 4 > len(pss_data):
            return []

        raw = pss_data[b0:b1]
        if self._pss_ver == 0:
            p = raw[0] | (raw[1] << 8)
        else:
            p = raw[0] | (raw[1] << 8) | (raw[2] << 16)

        total_bits = len(raw) * 8
        if p + 3 > total_bits:
            return []

        val = int.from_bytes(raw, "little")
        strs = self._strs
        n_strs = len(strs)

        def ru(nb: int) -> int:
            nonlocal p
            v = (val >> p) & ((1 << nb) - 1)
            p += nb
            return v

        c3 = ru(3)
        if c3 == 7:
            c4 = ru(4)
            if c4 < 15:
                cnt = 4 + c4
            else:
                c8 = ru(8)
                cnt = (19 + c8) if c8 < 255 else (19 + 255 + ru(16))
        else:
            cnt = _C3_MAP.get(c3, c3)

        if cnt <= 0 or p + 15 > total_bits:
            return []

        v0 = ru(15)
        if v0 == 32767:
            if p + 30 > total_bits:
                return []
            v0 += ru(30)
        if v0 < 0 or v0 >= n_strs:
            return []

        cur = v0
        out = [strs[cur]]
        for _ in range(cnt - 1):
            if p >= total_bits:
                break
            if (val >> p) & 1:
                p += 1
                cur += 1
            else:
                if p + 4 > total_bits:
                    break
                sign = (val >> (p + 1)) & 1
                wcode = (val >> (p + 2)) & 3
                p += 4
                nb = _WTAB[wcode]
                if p + nb > total_bits:
                    break
                mag = (val >> p) & ((1 << nb) - 1)
                p += nb
                cur = cur - mag if sign else cur + mag
            if cur < 0 or cur >= n_strs:
                break
            out.append(strs[cur])
        return out


def load_english_messages(
    vfs: StoVfs,
    prefixes: Tuple[str, ...] = ("species.ship_", "g."),
) -> Dict[str, str]:
    """Load localized English strings from Bin/Clientmessagesenglish.Bin matching `prefixes`."""
    bin_path = "Bin/Clientmessagesenglish.Bin"
    if not vfs.exists(bin_path):
        return {}

    blob = vfs.read_bytes(bin_path)
    low_prefixes = tuple(px.lower() for px in prefixes)
    out: Dict[str, str] = {}
    for rec in iter_inline_records(blob):
        key, q = read_pstr(rec, 0)
        if not key:
            continue
        low_key = key.lower()
        if low_prefixes and not any(low_key.startswith(px) for px in low_prefixes):
            continue
        # Skip u32 scope/hash before default message text
        text, _ = read_pstr(rec, q + 4)
        if text:
            out[low_key] = text
    return out
