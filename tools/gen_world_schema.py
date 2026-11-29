"""Regenerate ``core/world_schema.py`` or ``core/material_schema.py`` from a local ``GameClient.exe``.

The Cryptic engine compiles every struct's ParseTable into the client as a static array of
56-byte entries ``{char *name; u64 type; u64 offset; i64 param; ParseTable *sub; u64 format;
char *format_string}``. Each table starts with a header entry (``type == 0x0400000000000000``,
``offset == sizeof(struct)``), usually followed by ``{`` (TOK_START), the fields and ``}``.

This tool finds those tables in the PE image and writes a subset as plain Python data: the
closure of one set of root structs (see ``SETS``). ``world`` is what the zone importer needs
(the world-cell structs), ``materials`` what the material importer needs (``Materials.Bin``
records and shader templates, ``Costumetexture.Bin`` / ``Costumematerial.Bin`` records), ``costumes``
the ``Playercostume.Bin`` records.
Run it after a game patch changes those structs. The worldcell CRC check in ``core/zones.py`` reports when that is needed
for zones; for materials, ``MaterialDatabase`` reports records that no longer decode.

Requires ``pefile`` (developer tool only; the addon itself does not need it).

    python tools/gen_world_schema.py "<STO>/Live/x64/GameClient.exe" core/world_schema.py
    python tools/gen_world_schema.py "<STO>/Live/x64/GameClient.exe" core/material_schema.py materials
    python tools/gen_world_schema.py "<STO>/Live/x64/GameClient.exe" core/costume_schema.py costumes
"""

from __future__ import annotations

import re
import struct
import sys
from typing import Dict, List, Optional, Tuple

import pefile

# set name -> (root structs, generated variable name, docstring subject)
SETS = {
    "world": (
        (
            "WorldCellClientDataParsed",
            "WorldCellWeldedDataParsed",
            "WorldStreamingPooledInfo",
            "WorldStreamingPackedInfo",
            "WorldStreamingInfo",
        ),
        "WORLD_SCHEMA",
        "the STO world-cell bin structs",
    ),
    "materials": (
        ("MaterialData", "ShaderTemplate", "PCTextureDef", "PCMaterialDef"),
        "MATERIAL_SCHEMA",
        "the STO material, shader-template and costume-texture structs",
    ),
    "costumes": (
        ("PlayerCostume",),
        "COSTUME_SCHEMA",
        "the STO player-costume structs (``Playercostume.Bin`` records)",
    ),
}
HEADER_TYPE = 0x0400000000000000
ENTRY = 56


class PeImage:
    def __init__(self, path: str) -> None:
        self.pe = pefile.PE(path, fast_load=True)
        self.data = open(path, "rb").read()
        self.base = self.pe.OPTIONAL_HEADER.ImageBase
        self.secs = [
            (s.Name.rstrip(b"\0"), s.VirtualAddress, s.PointerToRawData, s.SizeOfRawData) for s in self.pe.sections
        ]

    def va2off(self, va: int) -> Optional[int]:
        rva = va - self.base
        for _n, sva, ro, rs in self.secs:
            if sva <= rva < sva + rs:
                return ro + (rva - sva)
        return None

    def off2va(self, off: int) -> Optional[int]:
        for _n, sva, ro, rs in self.secs:
            if ro <= off < ro + rs:
                return self.base + sva + (off - ro)
        return None

    def cstr(self, va: int) -> Optional[str]:
        if not va:
            return None
        o = self.va2off(va)
        if o is None:
            return None
        e = self.data.find(b"\0", o, o + 256)
        if e < 0:
            return None
        try:
            return self.data[o:e].decode("ascii")
        except UnicodeDecodeError:
            return None

    def entry(self, off: int) -> Tuple[Optional[str], int, int, int, int, int]:
        name, typ, offset, param, sub, fmt, _fstr = struct.unpack_from("<7Q", self.data, off)
        return self.cstr(name), typ, offset, param, sub, name


def find_tables(img: PeImage) -> Dict[int, Tuple[str, int, List[Tuple[str, int, int, int]]]]:
    """Return ``{table_va: (struct_name, struct_size, [(field, type, param, sub_va), ...])}``."""
    pat = struct.pack("<Q", HEADER_TYPE)
    out: Dict[int, Tuple[str, int, List[Tuple[str, int, int, int]]]] = {}
    for name, _sva, ro, rs in img.secs:
        if name not in (b".data", b".rdata"):
            continue
        blob = img.data[ro : ro + rs]
        for m in re.finditer(re.escape(pat), blob):
            off = ro + m.start() - 8
            if (off - ro) % 8:
                continue
            sname, _t, size, _p, _s, _nv = img.entry(off)
            if not sname or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", sname):
                continue
            nxt = img.entry(off + ENTRY)[0]
            if not nxt or not (nxt == "{" or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", nxt)):
                continue
            cols: List[Tuple[str, int, int, int]] = [(sname, 0, 0, 0)]
            o = off + ENTRY
            for _ in range(2000):
                fname, typ, _offset, param, sub, name_va = img.entry(o)
                if not name_va or fname is None or fname == "":
                    break
                if param >= 1 << 63:
                    param -= 1 << 64
                cols.append((fname, typ, param, sub))
                if fname == "}" and (typ & 0xFF) == 2:
                    break
                o += ENTRY
            out[img.off2va(off)] = (sname, size, cols)
    return out


def main(exe: str, out_path: str, set_name: str = "world") -> None:
    roots, var_name, subject = SETS[set_name]
    img = PeImage(exe)
    tables = find_tables(img)
    by_name: Dict[str, int] = {}
    for va, (nm, _sz, _cols) in tables.items():
        by_name.setdefault(nm, va)

    needed: Dict[str, int] = {}
    stack = [by_name[r] for r in roots]
    while stack:
        va = stack.pop()
        nm, _sz, cols = tables[va]
        if nm in needed:
            if needed[nm] != va:
                raise SystemExit(f"two different tables named {nm}")
            continue
        needed[nm] = va
        for _f, typ, _p, sub in cols[1:]:
            if sub and sub in tables and (typ & 0xFF) in (0x14, 0x15):
                stack.append(sub)

    lines = [
        f'"""ParseTable layouts of {subject} (generated, do not edit).',
        "",
        "Generated by tools/gen_world_schema.py from GameClient.exe. Each struct maps to",
        "``(sizeof, columns)``; ``columns[i] = (field_name, type_flags, param, sub_struct_name)``",
        "in table order, starting with the header column. Column indices are what the",
        'bit-packed stream encodes, so the header and "{" columns are kept.',
        '"""',
        "",
        "# fmt: off",
        f"{var_name} = {{",
    ]
    for nm in sorted(needed):
        va = needed[nm]
        _n, size, cols = tables[va]
        lines.append(f"    {nm!r}: ({size}, (")
        for f, typ, param, sub in cols:
            sub_name = tables[sub][0] if (sub and sub in tables and (typ & 0xFF) in (0x14, 0x15)) else ""
            lines.append(f"        ({f!r}, {typ:#x}, {param}, {sub_name!r}),")
        lines.append("    )),")
    lines.append("}")
    lines.append("# fmt: on")
    lines.append("")
    open(out_path, "w", encoding="utf-8", newline="\n").write("\n".join(lines))
    print(f"wrote {len(needed)} structs to {out_path}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *sys.argv[3:4])
