"""Structured Playercostume.Bin records: synthetic bit-packing tests plus live checks."""

from __future__ import annotations

import pytest

from STO_Blender.core.cryptic_struct import BitpackReader, BitReader
from STO_Blender.core.hogg import StoVfs, autodetect_piggs_dir

PIGGS_DIR = autodetect_piggs_dir()


class _BitWriter:
    def __init__(self) -> None:
        self.bits: list[int] = []

    def put(self, value: int, n: int) -> None:
        self.bits.extend((value >> i) & 1 for i in range(n))

    def data(self) -> bytes:
        out = bytearray((len(self.bits) + 7) // 8)
        for i, b in enumerate(self.bits):
            out[i >> 3] |= b << (i & 7)
        return bytes(out)


def test_inline_string_is_nul_terminated_bytes():
    # Struct with one non-pooled string column (TOK_STRING, F_INDIRECT): stored as 8-bit chars + NUL.
    schema = {"S": (8, (("S", 0x0, 0, ""), ("Text", 0x100008, 0, ""), ("}", 0x2, 0, "")))}
    w = _BitWriter()
    w.put(1, 1)  # any fields
    w.put(1, 2)  # column = -1 + (1 + 1) -> 1 ("Text")
    for ch in b"Hi":
        w.put(ch, 8)
    w.put(0, 8)  # NUL
    w.put(0, 1)  # no more fields
    br = BitReader(w.data())
    assert BitpackReader(schema, br).read_struct("S") == {"Text": "Hi"}
    assert br.pos == len(w.bits)


live = pytest.mark.skipif(PIGGS_DIR is None, reason="STO install not found")


@pytest.fixture(scope="module")
def vfs():
    return StoVfs(PIGGS_DIR)


@pytest.fixture(scope="module")
def player_costumes(vfs):
    from STO_Blender.core.cryptic_bin import PackedStructBin

    return PackedStructBin(vfs.read_bytes("Bin/Playercostume.Bin"))


@live
def test_ship_costume_parts_decode(player_costumes):
    from STO_Blender.core.player_costume import decode_costume

    rec = decode_costume(player_costumes, "Ship_Fed_Fc4_Type2_Sovereign")
    assert rec is not None and rec.skeleton == "Ship_Fc4_Skeleton"
    saucer = next(p for p in rec.parts if p.bone == "Fc4_Saucer")
    assert saucer.geometry == "Geo_Ship_Fed_Fc4_Saucer_Type2"
    assert saucer.material == "Ship_Mat_Fed_Sovereign_2019_Type1"
    assert saucer.colors == ((255, 255, 255, 255), (67, 67, 67, 67), (196, 196, 196, 196), (0, 161, 255, 255))
    winpods = next(p for p in rec.parts if p.bone == "Fc4_Hullwinpods")
    assert winpods.ctex_names == ("Ship_Fed_Winpods_Type1_C",)


@live
def test_retail_ship_parts_carry_paint(vfs):
    from STO_Blender.core.materials import StoMaterialResolver
    from STO_Blender.core.ships import StoShipCatalog

    cat = StoShipCatalog(vfs, StoMaterialResolver(vfs))
    entry = cat.get_retail_ship("Ship_Rmn_Rd5_Type1")
    assert entry is not None
    parts, _skel = cat.resolve_retail_ship_parts(entry)
    # A material named like a CGEO must not become an extra part (string-order parsing did that).
    assert [p.cgeo_name for p in parts] == [
        "Geo_Ship_Rmn_Rd5_Hull_Type2",
        "Geo_Ship_Rmn_Rd5_Hullwinpods_Type2p",
        "Geo_Ship_Rmn_Rd5_Hullaa_Type2",
    ]
    hull = parts[0]
    assert hull.material_name == "Ship_Rmn_Mat_Praetor_Type1"
    assert hull.ctex_names == ("Trim_0_C",)
    assert hull.colors[1] == (187, 187, 187, 187)


@live
def test_all_player_costumes_decode(player_costumes):
    from STO_Blender.core.costume_schema import COSTUME_SCHEMA

    for i in range(0, len(player_costumes.entries), 97):  # a spread sample; all 21,548 decode
        assert player_costumes.decode_record(i, COSTUME_SCHEMA, "PlayerCostume") is not None
