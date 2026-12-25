"""Synthetic and live tests for the zone importer: schema-driven struct readers and world cells."""

from __future__ import annotations

import math
import struct
import sys
import types

import numpy as np
import pytest
from conftest import skip_unless_installed

from STO_Blender.core.cryptic_struct import (
    BinaryReader,
    BitReader,
    BitpackReader,
    StructDecodeError,
    read_string_ref_list,
    unpack_bitpacked_struct,
)
from STO_Blender.core.hogg import StoVfs, autodetect_piggs_dir
from STO_Blender.core.sto_install import is_required_only_install
from STO_Blender.core.zones import pyr_to_mat3, trs_to_mat3x4

PIGGS_DIR = autodetect_piggs_dir()
ESD_ZONE = "bin/geobin/maps/planets/kfr_sol_esd_ground_02/kfr_sol_esd_ground_02.zone"


class BitWriter:
    """Test-only inverse of BitReader (LSB-first)."""

    def __init__(self) -> None:
        self.val = 0
        self.pos = 0

    def write(self, v: int, n: int) -> None:
        self.val |= (v & ((1 << n) - 1)) << self.pos
        self.pos += n

    def write_packed(self, v: int, minbits: int) -> None:
        n = minbits
        while True:
            maxv = (1 << n) - 1
            if v < maxv or n == 32:
                self.write(v, n)
                return
            self.write(maxv, n)
            v -= maxv
            n = min(2 * n, 32)

    def write_f32(self, f: float) -> None:
        self.write(struct.unpack("<I", struct.pack("<f", f))[0], 32)

    def bytes(self) -> bytes:
        return self.val.to_bytes((self.pos + 7) // 8 + 1, "little")


# Tiny schema in the generated world_schema format: (field, type_flags, param, sub_struct)
SCHEMA = {
    "Inner": (8, (
        ("Inner", 0x0, 0, ""),
        ("{", 0x1, 0, ""),
        ("a", 0x5, 0, ""),
        ("f", 0x307, 0, ""),  # F32 quantized, precision code 3 (scale 1.0, minbits 7)
        ("}", 0x2, 0, ""),
    )),
    "Outer": (64, (
        ("Outer", 0x0, 0, ""),
        ("{", 0x1, 0, ""),
        ("count", 0x5, 0, ""),
        ("pyr", 0x80010, 9, ""),  # MATPYR
        ("pos", 0x80007, 3, ""),  # fixed float[3]
        ("flag", 0x17, 8, ""),  # BIT
        ("items", 0x140014, 8, "Inner"),  # earray of struct pointers
        ("small", 0x3, 0, ""),  # U8
        ("name", 0x8, 0, ""),  # inline string
        ("}", 0x2, 0, ""),
    )),
}


@pytest.mark.parametrize("value,minbits", [(0, 1), (1, 1), (2, 1), (3, 1), (4, 1), (18, 1), (19, 1), (300, 2), (0xFFFFFFFF, 1), (1234567, 15)])
def test_packed_int_roundtrip(value, minbits):
    bw = BitWriter()
    bw.write_packed(value, minbits)
    bw.write(0b101, 3)
    br = BitReader(bw.bytes())
    assert br.read_packed(minbits) == value
    assert br.read(3) == 0b101


def _write_outer(bw: BitWriter) -> None:
    # struct Outer: any-fields bit, then (column delta, value, more bit)...
    bw.write(1, 1)
    bw.write_packed(2, 2)  # column 2 ("count") = -1 + 2 + 1
    bw.write_packed(7, 1)
    bw.write(1, 1)
    bw.write_packed(0, 2)  # column 3 ("pyr")
    bw.write(0, 1)  # pitch absent -> 0.0
    bw.write(1, 1)
    bw.write_f32(1.5)  # yaw
    bw.write(0, 1)  # roll absent
    bw.write(1, 1)
    bw.write_packed(0, 2)  # column 4 ("pos"), sparse fixed array of 3
    bw.write(1, 1)
    bw.write_packed(1, 1)  # element index 1
    bw.write_f32(-5.0)
    bw.write(0, 1)  # end of sparse elements
    bw.write(1, 1)
    bw.write_packed(1, 2)  # skip "flag" -> column 6 ("items")
    bw.write_packed(2, 1)  # earray count 2
    bw.write(1, 1)
    bw.write_packed(1, 1)  # element 1 only (element 0 stays default/None)
    bw.write(1, 1)  # struct present
    bw.write(1, 1)  # Inner: any fields
    bw.write_packed(3, 2)  # column 3 ("f")
    bw.write_packed(42, 7)  # 42 * 1.0
    bw.write(0, 1)  # Inner done
    bw.write(0, 1)  # no more elements
    bw.write(0, 1)  # Outer done


def test_bitpacked_struct_decoding():
    bw = BitWriter()
    _write_outer(bw)
    end = bw.pos
    out = BitpackReader(SCHEMA, BitReader(bw.bytes())).read_struct("Outer")
    assert out["count"] == 7
    assert out["pyr"] == [0.0, 1.5, 0.0]
    assert out["pos"] == [None, -5.0, None]
    assert "flag" not in out
    assert out["items"][0] is None
    assert out["items"][1] == {"f": 42.0}


def test_bitpacked_block_header_and_string_refs():
    body = BitWriter()
    _write_outer(body)
    bw = BitWriter()
    bw.write(0xDEADBEEF, 32)  # CRC
    bw.write(28 + body.pos, 28)  # bit length from header start to the string-ref list
    bw.write(body.val, body.pos)
    bw.write_packed(3, 1)  # 3 string refs
    bw.write_packed(5, 15)
    bw.write(1, 1)  # +1 -> 6
    bw.write(0, 1)
    bw.write(1, 1)  # negative
    bw.write(0, 2)  # 4-bit width
    bw.write(4, 4)  # 6 - 4 -> 2
    out = unpack_bitpacked_struct(SCHEMA, "Outer", bw.bytes(), header_bits=28, has_crc=True)
    assert out["count"] == 7

    br = BitReader(bw.bytes(), 32 + 28 + body.pos)
    n = br.read_packed(1)
    assert read_string_ref_list(br, n) == [5, 6, 2]


def test_bitpacked_rejects_bad_column():
    bw = BitWriter()
    bw.write(1, 1)
    bw.write_packed(40, 2)
    with pytest.raises(StructDecodeError):
        BitpackReader(SCHEMA, BitReader(bw.bytes())).read_struct("Outer")


def _pstr(s: str) -> bytes:
    raw = s.encode()
    blob = struct.pack("<H", len(raw)) + raw
    return blob + b"\0" * ((-len(blob)) % 4)


def test_binary_struct_decoding():
    inner = struct.pack("<if", 3, 2.5)
    body = b"".join(
        [
            struct.pack("<i", 9),  # count
            struct.pack("<3f", 0.1, 0.2, 0.3),  # MATPYR stored as PYR
            struct.pack("<3f", 1.0, 2.0, 3.0),  # pos
            struct.pack("<i", 1),  # BIT as u32
            struct.pack("<I", 1) + struct.pack("<I", len(inner)) + inner,  # earray of 1 sized struct
            b"\x05",  # U8 is one byte
            _pstr("hello"),
        ]
    )
    out, q = BinaryReader(SCHEMA, body).read_body("Outer", 0, len(body))
    assert q == len(body)
    assert out["count"] == 9
    assert out["pyr"] == pytest.approx([0.1, 0.2, 0.3])
    assert out["pos"] == [1.0, 2.0, 3.0]
    assert out["flag"] == 1
    assert out["items"] == [{"a": 3, "f": 2.5}]
    assert out["small"] == 5
    assert out["name"] == "hello"


def test_binary_struct_size_mismatch_is_reported():
    bad_inner = struct.pack("<I", 12) + struct.pack("<if", 3, 2.5) + b"\0\0\0\0"
    blob = struct.pack("<I", 1) + bad_inner
    reader = BinaryReader(SCHEMA, blob)
    with pytest.raises(StructDecodeError):
        reader._read_field("Outer", SCHEMA["Outer"][1][6], 0)


def test_pyr_matches_objlib_convention():
    pyr = (0.3, -1.1, 0.7)
    p, y, r = pyr
    rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    assert np.allclose(np.array(pyr_to_mat3(pyr)), ry @ rx @ rz)


def test_zone_matrix_matches_prop_assembler(monkeypatch):
    monkeypatch.setitem(sys.modules, "mathutils", types.ModuleType("mathutils"))
    from STO_Blender.blender_io.prop_assembler import cryptic_trs_to_blender_matrix_4x4
    from STO_Blender.blender_io.zone_assembler import cryptic_mat3x4_to_blender

    pos, pyr, scl = (10.0, -4.0, 250.0), (0.2, 2.5, -0.4), (1.0, 2.0, 0.5)
    a = cryptic_mat3x4_to_blender(trs_to_mat3x4(pos, pyr, scl), 0.3048)
    b = cryptic_trs_to_blender_matrix_4x4(pos, pyr, scl, scale=0.3048)
    assert np.allclose(a, b)


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_live_esd_zone_decodes():
    from STO_Blender.core.modelheaders import StoModelHeaders
    from STO_Blender.core.zones import StoZoneCatalog

    vfs = StoVfs(PIGGS_DIR)
    try:
        cat = StoZoneCatalog(vfs, StoModelHeaders(vfs))
        cat.ensure_loaded()
        # A launcher install of only the required files holds about 140 of the zones.
        assert len(cat.zones) > (100 if is_required_only_install(PIGGS_DIR) else 500)
        skip_unless_installed(vfs, ESD_ZONE + "/world_cells_shared.info")
        z = cat.get_zone(ESD_ZONE)
        assert z is not None and "default" in z.layers
        zone = cat.load_zone(z, layers=["default"])
        assert not [w for w in zone.warnings if "unresolved" not in w]
        assert len(zone.placements) > 3000
        assert all(p.mset_path for p in zone.placements)
        assert zone.lights
        # Every placement has a proper rotation (orthogonal up to scale)
        for p in zone.placements[:200]:
            r = np.array(p.matrix)[:, :3]
            s = np.linalg.norm(r, axis=0)
            assert np.allclose((r / s).T @ (r / s), np.eye(3), atol=1e-4)
    finally:
        vfs.close()


def test_main_layers_fall_back_when_default_is_empty():
    from STO_Blender.core.zones import ZoneEntry

    def zone(sizes):
        return ZoneEntry("p", "z", "c", list(sizes), sum(sizes.values()), dict(sizes))

    # default has content: only default, even with Genesis layers present
    assert zone({"default": 5000, "autogensolarsystem": 2000}).main_layers == ["default"]
    # Genesis-built zone: empty default -> the non-empty generated layers
    z = zone({"default": 94, "autogensolarsystem": 2000, "cutscene": 3000, "shoeboxr_1": 94, "shoeboxr_2": 9000})
    assert z.main_layers == ["autogensolarsystem", "shoeboxr_2"]
    assert zone({"default": 94, "genesisinterior_1": 382000}).main_layers == ["genesisinterior_1"]
    # hand-built multi-region zone: every non-empty layer except cutscenes
    z = zone({"default": 94, "bridge": 4000, "crew_deck": 8000, "cutscene_bridge": 2000, "holodeck": 94})
    assert z.main_layers == ["bridge", "crew_deck"]
    # nothing but cutscenes, or nothing at all
    assert zone({"default": 94, "cutscene": 2000}).main_layers == ["cutscene"]
    assert zone({"default": 94}).main_layers == ["default"]
    # sizes unknown: assume default holds the map
    assert ZoneEntry("p", "z", "c", ["default", "x"], 0).main_layers == ["default"]


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_live_genesis_zone_imports_from_generated_layer():
    """Bre_Zaria_Ground keeps everything in 'genesisinterior_1'; its 'default' layer is empty."""
    from STO_Blender.core.modelheaders import StoModelHeaders
    from STO_Blender.core.zones import StoZoneCatalog

    vfs = StoVfs(PIGGS_DIR)
    try:
        cat = StoZoneCatalog(vfs, StoModelHeaders(vfs))
        path = "bin/geobin/maps/indoor/bre/bre_zaria_ground/bre_zaria_ground.zone"
        skip_unless_installed(vfs, path + "/world_cells_shared.info")
        z = cat.get_zone(path)
        assert z is not None and z.main_layers == ["genesisinterior_1"]
        assert not cat.load_zone(z, layers=["default"]).placements
        zone = cat.load_zone(z, layers=z.main_layers)
        assert len(zone.placements) > 1000 and zone.lights
    finally:
        vfs.close()


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_damaged_layer_or_cell_does_not_stop_the_zone(monkeypatch):
    from STO_Blender.core.modelheaders import StoModelHeaders
    from STO_Blender.core.zones import StoZoneCatalog

    vfs = StoVfs(PIGGS_DIR)
    try:
        cat = StoZoneCatalog(vfs, StoModelHeaders(vfs))
        cat.ensure_loaded()
        # Any installed map with a mid-sized default layer.
        z = min(
            (z for z in cat.zones if z.layer_sizes.get("default", 0) > 200_000),
            key=lambda z: z.layer_sizes["default"],
            default=None,
        )
        if z is None:
            pytest.skip("no such map in this install")
        whole = cat.load_zone(z, layers=["default"])
        assert whole.placements
        read = vfs.read_bytes

        def damaged(change):
            def read_bytes(p, *a, **kw):
                data = read(p, *a, **kw)
                return change(data) if p.lower().endswith("world_default_entries.hogg") else data

            return read_bytes

        # An archive cut off in its header: nothing of the layer is left, but there is a warning.
        monkeypatch.setattr(vfs, "read_bytes", damaged(lambda d: d[:20]))
        zone = cat.load_zone(z, layers=["default"])
        assert not zone.placements and any("damaged" in w for w in zone.warnings)
        # A cut-off archive has lost its file names, which come last.
        monkeypatch.setattr(vfs, "read_bytes", damaged(lambda d: d[: len(d) * 2 // 3]))
        zone = cat.load_zone(z, layers=["default"])
        assert not zone.placements and any("cut off" in w for w in zone.warnings)
        # Unreadable data in the middle costs only the cells that are there.
        bad = bytes(64)
        monkeypatch.setattr(vfs, "read_bytes", damaged(lambda d: d[: len(d) // 2] + bad + d[len(d) // 2 + 64 :]))
        zone = cat.load_zone(z, layers=["default"])
        assert 0 < len(zone.placements) < len(whole.placements) and len(zone.warnings) > len(whole.warnings)
    finally:
        vfs.close()


# --- volumes, interactables, emitters ------------------------------------------------------


def test_volume_category_priority():
    from STO_Blender.core.zones import volume_category

    assert volume_category(["FX", "Water"]) == "Water"
    assert volume_category(["Skyfade", "FX"]) == "Skyfade"
    assert volume_category(["Occluder"]) == "Occluder"
    assert volume_category(["Playable", "FX"]) == "Playable"
    assert volume_category(["Somethingnew"]) == "Somethingnew"
    assert volume_category([]) == "Untyped"


def test_int_list_decodes_raw_int_arrays():
    from STO_Blender.core.zones import int_list, plain_value

    assert int_list(struct.pack("<3i", 177, 178, -1)) == [177, 178, -1]
    assert int_list([1, None, 3]) == [1, 0, 3]
    assert plain_value({"a": struct.pack("<i", 5), "b": None, "c": [{"d": b""}]}) == {"a": [5], "c": [{"d": []}]}


def test_decode_volume_and_interactable():
    from STO_Blender.core.zones import _decode_interactable, _decode_volume

    strings = ["", "FX", "Water", "_Door_01"]
    string_at = lambda i: strings[i] if isinstance(i, int) and 0 <= i < len(strings) else ""  # noqa: E731
    ve = {
        "base_data": {"parent_entry_uid": 0},
        "elements": [
            {"volume_shape": 0, "local_min": [-1, 0, -2], "local_max": [3, 4, 2], "pos_world_mat": [10, 0, 0], "rot_world_mat": [0, 0, 0]},
            None,
        ],
        "volume_type_string_idxs": struct.pack("<2i", 1, 2),
        "water_condition_idx": -1,
        "properties": {"SkyVolume": None, "WaterVolume": {"WaterDef": "Environment/Water/Default.H2o", "Condition": ""}},
    }
    vol = _decode_volume(ve, string_at, "default", "d1")
    assert vol.types == ["FX", "Water"] and vol.category == "Water"
    assert len(vol.elements) == 1 and vol.elements[0].matrix[0][3] == 10.0
    assert set(vol.properties) == {"WaterVolume"}
    assert _decode_volume({"elements": []}, string_at, "default", "d1") is None

    ie = {
        "base_data": {"entry_bounds": {"pos_world_matrix": [1, 2, 3], "rot_world_matrix": [0, 0, 0]}, "shared_bounds_idx": 0, "parent_entry_uid": 7, "interaction_child_idx": 1},
        "uid": 42,
        "base_interaction_properties": {"InteractionClass": 128, "DisplayNameMsg": "Maps.X.Console_02", "StartsHidden": 1},
        "scale": [1, 1, 1],
    }
    entry_matrix = lambda bd, scl=None: trs_to_mat3x4((bd.get("entry_bounds") or {}).get("pos_world_matrix") or (0, 0, 0), (0, 0, 0), scl or (1, 1, 1))  # noqa: E731
    it = _decode_interactable(ie, string_at, [{"model_idx": 3}], entry_matrix, "default", "d1")
    assert (it.uid, it.parent_uid, it.child_index, it.model_name, it.interaction_class) == (42, 7, 1, "_Door_01", 128)
    assert it.flags == {"StartsHidden": 1}
    it2 = _decode_interactable({"base_data": {}, "uid": 5, "base_interaction_properties": None}, string_at, [], entry_matrix, "default", "d1")
    assert it2.interaction_class is None and it2.model_name == ""


def test_volume_element_matrix_box_and_sphere(monkeypatch):
    monkeypatch.setitem(sys.modules, "mathutils", types.ModuleType("mathutils"))
    from STO_Blender.blender_io.zone_assembler import volume_element_matrix
    from STO_Blender.core.zones import VOLUME_BOX, VOLUME_SPHERE, ZoneVolumeElement

    # Box 4 x 4 x 4 ft (x: -1..3, y: 0..4, z: -2..2) at Cryptic (10, 0, 0), unrotated
    el = ZoneVolumeElement(VOLUME_BOX, trs_to_mat3x4((10, 0, 0), (0, 0, 0)), (-1, 0, -2), (3, 4, 2), 0.0)
    m = volume_element_matrix(el, 1.0)
    # Centre (11, 2, 0) Cryptic -> Blender (11, -0, 2); half extents (2, 2, 2)
    assert np.allclose(m[:3, 3], (11.0, 0.0, 2.0))
    assert np.allclose(np.abs(np.diag(m[:3, :3])), (2.0, 2.0, 2.0))
    # Non-cubic box: Cryptic half extents (x=1, y=2, z=3) -> Blender local (x=1, y=3, z=2)
    el = ZoneVolumeElement(VOLUME_BOX, trs_to_mat3x4((0, 0, 0), (0, 0, 0)), (-1, -2, -3), (1, 2, 3), 0.0)
    assert np.allclose(np.linalg.norm(volume_element_matrix(el, 1.0)[:3, :3], axis=0), (1.0, 3.0, 2.0))
    sph = ZoneVolumeElement(VOLUME_SPHERE, trs_to_mat3x4((0, 10, 0), (0, 0.5, 0)), (0, 0, 0), (0, 0, 0), 20.0)
    m = volume_element_matrix(sph, 0.3048)
    assert np.allclose(np.linalg.norm(m[:3, :3], axis=0), 20.0 * 0.3048)
    assert np.allclose(m[:3, 3], (0.0, 0.0, 10 * 0.3048))


def test_zone_collection_names_fit_blender(monkeypatch):
    monkeypatch.setitem(sys.modules, "mathutils", types.ModuleType("mathutils"))
    from STO_Blender.blender_io.zone_assembler import volume_collection_path, zone_collection_name
    from STO_Blender.core.zones import ZoneVolume

    assert zone_collection_name("esd", "default") == "esd:default"
    assert zone_collection_name("esd", "default", ("Volumes", "Water")) == "esd:default/Volumes/Water"
    long = zone_collection_name("Genesisexteriorvistas_Socatra_01_Puddly_00", "bridge_post", ("Gameplay", "Volumes", "Beaconizerrules"))
    assert len(long) <= 63 and long.endswith(":bridge_post/Gameplay/Volumes/Beaconizerrules")
    mk = lambda t: ZoneVolume("default", "d", t, [], {})  # noqa: E731
    assert volume_collection_path(mk(["Playable"])) == ("Gameplay", "Volumes", "Playable")
    assert volume_collection_path(mk(["FX", "Water"])) == ("Volumes", "Water")


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_live_esd_zone_non_mesh_entries():
    from STO_Blender.core.modelheaders import StoModelHeaders
    from STO_Blender.core.zones import StoZoneCatalog

    vfs = StoVfs(PIGGS_DIR)
    try:
        cat = StoZoneCatalog(vfs, StoModelHeaders(vfs))
        skip_unless_installed(vfs, ESD_ZONE + "/world_cells_shared.info")
        zone = cat.load_zone(cat.get_zone(ESD_ZONE), layers=["default"])
        assert zone.volumes and zone.interactables and zone.fx and zone.sounds
        assert {v.category for v in zone.volumes} >= {"Water", "Skyfade", "Occluder"}
        uids = {i.uid for i in zone.interactables}
        owned = [p for p in zone.placements if p.parent_uid]
        assert owned and all(p.parent_uid in uids for p in owned)
        assert any(f.name.startswith("Cfx_") for f in zone.fx)
        bare = cat.load_zone(
            cat.get_zone(ESD_ZONE), layers=["default"], include_volumes=False, include_interactables=False,
            include_fx=False, include_sounds=False,
        )
        assert not (bare.volumes or bare.interactables or bare.fx or bare.sounds)
        assert len(bare.placements) == len(zone.placements)
    finally:
        vfs.close()
