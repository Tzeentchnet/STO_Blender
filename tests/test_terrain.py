"""Terrain tiles: synthetic parser tests plus live checks against the PhysX collision copies."""

from __future__ import annotations

import struct
import zlib

import numpy as np
import pytest
from conftest import skip_unless_installed

from STO_Blender.blender_io.terrain_builder import (
    compute_layer_weights,
    merge_terrain_tiles,
    roughness_from_exponent,
    uses_multiply_blend,
)
from STO_Blender.core.dds import decode_bc1
from STO_Blender.core.hogg import HoggArchive, StoVfs, autodetect_piggs_dir
from STO_Blender.core.terrain import (
    ATL_MAGIC,
    TerrainLoadResult,
    TerrainTile,
    build_color_mosaic,
    decode_leading_float_inputs,
    decode_color_map,
    list_terrain_blocks,
    load_terrain,
    parse_atl_bytes,
    parse_tile_name,
    resolve_terrain_material,
)

PIGGS_DIR = autodetect_piggs_dir()
SFA_ZONE = "bin/geobin/maps/planets/season_15/dsc_tutorial_starfleet_academy/dsc_tutorial_starfleet_academy.zone"


# ---------------------------------------------------------------------------------------------
# Synthetic
# ---------------------------------------------------------------------------------------------


def test_parse_tile_name():
    assert parse_tile_name("X-1_Z3.Mset") == (-1, 3, "mset")
    assert parse_tile_name("terrain/x12_z-8.color") == (12, -8, "color")
    assert parse_tile_name("?Datalist") is None


def _atl(materials, sets, records=()):
    out = bytearray(struct.pack("<I", ATL_MAGIC))
    out.append(len(materials))
    for m in materials:
        out += m.encode() + b"\0"
    out.append(len(sets))
    for s in sets:
        out += bytes(s)
    for rec in records:
        out += struct.pack("<4I6f", 40, *rec)
    return bytes(out)


def test_parse_atl_material_sets_and_channels():
    data = _atl(
        ["Dirt", "Cliff", "Grass", "Sand"],
        [(0, 1, 2, 0, 1, 2), (3, 2, 0xFF, 3, 0, 0xFF)],
        [(2, 100, 80, 0.0, -5.0, 0.0, 256.0, 40.0, 256.0)],
    )
    atl = parse_atl_bytes(data)
    assert atl.materials == ["Dirt", "Cliff", "Grass", "Sand"]
    assert atl.sets[0].materials == ("Dirt", "Cliff", "Grass") and atl.sets[0].channels == (0, 1, 2)
    # 0xFF slots are dropped; channel order is kept per material
    assert atl.sets[1].materials == ("Sand", "Grass") and atl.sets[1].channels == (3, 0)
    assert atl.model_records[0][:3] == (2, 100, 80)
    with pytest.raises(ValueError):
        parse_atl_bytes(b"\0" * 16)


def test_dxt1_decode_and_color_header():
    # One 4x4 block: color0 = pure red (0xF800), color1 = pure blue (0x001F), 4-colour mode.
    # Index pattern: row 0 all 0 (red), row 1 all 1 (blue), row 2 all 2 (2/3 red), row 3 all 3.
    idx = 0
    for row, code in enumerate((0, 1, 2, 3)):
        for col in range(4):
            idx |= code << (2 * (row * 4 + col))
    block = struct.pack("<HHI", 0xF800, 0x001F, idx)
    rgba = decode_bc1(block, 4, 4)
    assert rgba.shape == (4, 4, 4)
    assert np.allclose(rgba[0, 0], (1, 0, 0, 1))
    assert np.allclose(rgba[1, 3], (0, 0, 1, 1))
    assert np.allclose(rgba[2, 1], (2 / 3, 0, 1 / 3, 1), atol=1e-3)
    assert np.allclose(rgba[3, 2], (1 / 3, 0, 2 / 3, 1), atol=1e-3)

    header = bytearray(56)
    struct.pack_into("<8I", header, 24, 4, 1, len(block), 1, 4, 1, 1, 2)
    assert np.allclose(decode_color_map(bytes(header) + block), rgba)


def _flat_tile(x, z, height, res=4, colour=(1.0, 0.0, 0.0)):
    """Two triangles covering one LOD-0 tile, with its own (unwelded) corner vertices."""
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 0], [1, 1], [0, 1]], dtype=np.float32)
    pos = np.c_[x * 256 + uv[:, 0] * 256, np.full(6, height), z * 256 + uv[:, 1] * 256].astype(np.float32)
    img = np.zeros((res, res, 4), dtype=np.float32)
    img[..., :3] = colour
    img[..., 3] = 1
    return TerrainTile(
        x=x,
        z=z,
        lod=0,
        positions=pos,
        normals=np.tile([[0.0, 1.0, 0.0]], (6, 1)).astype(np.float32),
        tris=np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32),
        tile_uv=uv,
        weights=np.tile([[1.0, 0, 0, 0]], (6, 1)).astype(np.float32),
        face_set=np.zeros(2, dtype=np.int32),
        color_rgba=img,
    )


def test_mosaic_layout_and_uvs():
    a = _flat_tile(-1, 0, 0.0, colour=(1, 0, 0))
    b = _flat_tile(0, 1, 0.0, res=8, colour=(0, 0, 1))  # higher-res tile gets resampled
    m = build_color_mosaic([a, b])
    assert m.rgba.shape == (16, 16, 4)
    assert (m.min_x, m.min_z, m.size_x, m.size_z) == (-256.0, 0.0, 512.0, 512.0)
    assert np.allclose(m.rgba[0, 0, :3], (1, 0, 0))  # row 0 = min z, column 0 = min x
    assert np.allclose(m.rgba[15, 15, :3], (0, 0, 1))
    assert np.allclose(m.rgba[0, 15, :3], (0, 0, 0))  # no tile there
    uv = m.uv_for(np.array([-256.0, 256.0]), np.array([0.0, 512.0]))
    assert np.allclose(uv, [[0.0, 1.0], [1.0, 0.0]])  # Blender v is up


def test_merge_welds_shared_tile_edges():
    a, b = _flat_tile(0, 0, 5.0), _flat_tile(1, 0, 5.0)
    merged = merge_terrain_tiles(TerrainLoadResult(block="default", lod=0, tiles=[a, b]))
    # 2 tiles x 6 soup corners -> a 3x2 grid of shared corners
    assert len(merged["positions"]) == 6
    assert merged["tris"].shape == (4, 3)
    assert len(merged["corner_src"]) == 12
    unwelded = merge_terrain_tiles(TerrainLoadResult(block="default", lod=0, tiles=[a, b]), weld=False)
    assert len(unwelded["positions"]) == 12


class _BitWriter:
    """LSB-first bit stream, as Materials.Bin records store it."""

    def __init__(self):
        self.value = 0
        self.n = 0

    def put(self, v: int, bits: int):
        self.value |= (v & ((1 << bits) - 1)) << self.n
        self.n += bits

    def put_stream(self, s: str):  # bits in stream order
        for ch in s:
            self.put(int(ch), 1)

    def op_input(self, floats, tail="000"):
        self.put_stream("1011101100" + tail)  # 13-bit header
        for f in floats:
            self.put(1, 2)
            self.put(struct.unpack("<I", struct.pack("<f", f))[0], 32)
        self.put(0, 2)


def _material_bits(entries):
    w = _BitWriter()
    w.put(0x1234567, 50)  # record preamble (string-index list etc.)
    for floats in entries:
        w.op_input(floats)
    w.put(0b1011, 30)  # whatever follows (texture inputs)
    return w.value, w.n


def test_decode_leading_float_inputs():
    bits, n = _material_bits([[0.04], [], [7.0, 7.0]])
    vals = decode_leading_float_inputs(bits, n, ["SpecularExponent", "SpecularValue", "Scale", "DetailTexture"])
    assert vals["SpecularExponent"] == pytest.approx((0.04,))
    assert vals["SpecularValue"] == ()  # stored without components: op default
    assert vals["Scale"] == (7.0, 7.0)
    # The walk stops at the first non-float input and at a bad header.
    assert decode_leading_float_inputs(bits, n, ["DetailTexture", "Scale"]) == {}
    assert decode_leading_float_inputs(bits << 1, n + 1, ["SpecularExponent"]) == {}


class _FakeTerrainResolver:
    def __init__(self, records, textures):
        self.records = records
        self.textures = {t.lower(): f"Texture_Library/Terrain/{t}.Htex" for t in textures}

    def materials_bin_record(self, name):
        return self.records.get(name)

    def resolve_texture_vpath(self, stem, prefer_htex=True):
        return self.textures.get(stem.strip().lower())


def test_resolve_terrain_material_reads_textures_and_scale():
    bits = _material_bits([[8.0, 8.0], [0.5], [0.04]])
    strings = [
        "Materials/Terrain_Materials/Rock_Ter.Material", "Rock_Ter", "Terrainmaterial", "Terrainmaterial_Preview1",
        "Scale", "SpecularValue", "SpecularExponent", "DetailTexture", "DetailNormalTexture", "Rock_Ter_Ns", "Rock",
    ]
    res = _FakeTerrainResolver({"Rock_Ter": (strings, bits)}, ["Rock_Ter", "Rock_Ter_Ns"])
    mdef = resolve_terrain_material(res, "Rock_Ter")
    # "DetailTexture" is followed by another input name: the texture is named like the material
    # and was de-duplicated out of the record's string list.
    assert mdef.detail_texture.endswith("Rock_Ter.Htex")
    assert mdef.normal_texture.endswith("Rock_Ter_Ns.Htex")
    assert mdef.scale == (8.0, 8.0) and mdef.scale_decoded
    assert mdef.specular_value == pytest.approx(0.5) and mdef.specular_exponent == pytest.approx(0.04)

    missing = resolve_terrain_material(_FakeTerrainResolver({}, []), "Unknown_Ter")
    assert missing.detail_texture is None and missing.scale == (16.0, 16.0) and not missing.scale_decoded


def test_layer_weights_follow_the_game_shader():
    a, b = _flat_tile(0, 0, 0.0), _flat_tile(1, 0, 0.0)
    # Tile a: one set (Rock by R, Grass by G); tile b: (Grass by B, Sand by A).
    a.weights = np.tile([[0.25, 0.5, 0.0, 0.0]], (6, 1)).astype(np.float32)  # sums to 0.75
    b.weights = np.tile([[0.0, 0.0, 0.6, 0.4]], (6, 1)).astype(np.float32)
    from STO_Blender.core.terrain import TerrainAtlas, TerrainMaterialSet

    a.atlas = TerrainAtlas(["Rock", "Grass"], [TerrainMaterialSet(("Rock", "Grass"), (0, 1))])
    b.atlas = TerrainAtlas(["Grass", "Sand"], [TerrainMaterialSet(("Grass", "Sand"), (2, 3))])
    merged = merge_terrain_tiles(TerrainLoadResult(block="default", lod=0, tiles=[a, b]))
    names, w = compute_layer_weights(merged)
    assert names == ["Rock", "Grass", "Sand"]
    assert w.shape == (12, 3)
    # Slot 0 also takes 1 - saturate(sum): Rock = 0.25 + 0.25.
    assert np.allclose(w[:6], [[0.5, 0.5, 0.0]])
    assert np.allclose(w[6:], [[0.0, 0.6, 0.4]])
    assert np.allclose(w.sum(1), 1.0)
    # UV 1 comes along per tile; without it, the flat-ground projection (-x, z) / 256 is used.
    assert merged["detail_uv"].shape == (12, 2)
    assert np.allclose(merged["detail_uv"][:6], np.c_[-a.tile_uv[:, 0], a.tile_uv[:, 1]])


def test_blend_mode_and_roughness_helpers():
    assert uses_multiply_blend(1.0) and not uses_multiply_blend(0.0) and not uses_multiply_blend(0.4)
    assert roughness_from_exponent(0.0625) == pytest.approx((2 / 10) ** 0.25)
    assert roughness_from_exponent(10.0) == pytest.approx(0.3)  # clamped
    assert roughness_from_exponent(0.0) == pytest.approx(1.0, abs=0.01)


# ---------------------------------------------------------------------------------------------
# Live
# ---------------------------------------------------------------------------------------------


def _collision_vertices(blob: bytes) -> np.ndarray:
    """Vertices of a terrain collision ``.mset``: PhysX-cooked mesh behind the model's 12-byte trailer."""
    name_len = struct.unpack_from(">H", blob, 14)[0]
    o = 16 + name_len
    lod_count = struct.unpack_from(">H", blob, o)[0]
    o += 2 + lod_count * 8
    off, packed, _unpacked = struct.unpack_from(">III", blob, o)
    raw = zlib.decompress(blob[off : off + packed])
    assert raw[:8] == b"NXS\x01MESH"
    n_verts = struct.unpack_from("<I", raw, 20)[0]
    return np.frombuffer(raw, "<f4", n_verts * 3, 28).reshape(-1, 3)


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_live_terrain_matches_collision_mesh():
    vfs = StoVfs(PIGGS_DIR)
    try:
        skip_unless_installed(vfs, SFA_ZONE + "/terrain_default_models_0.hogg")
        blocks = list_terrain_blocks(vfs, SFA_ZONE)
        assert [b.name for b in blocks] == ["default"]
        assert blocks[0].model_lods == [0, 1, 2, 3]

        res = load_terrain(vfs, SFA_ZONE, lod=0)
        assert not res.warnings
        assert len(res.tiles) == 41
        tile = next(t for t in res.tiles if (t.x, t.z) == (0, 0))
        assert tile.atlas is not None and "Sto_Mech_Cliff_01" in tile.atlas.materials
        assert len(tile.atlas.sets) == int(tile.face_set.max()) + 1
        assert tile.color_rgba is not None and tile.color_rgba.shape == (64, 64, 4)
        assert np.allclose(tile.weights.sum(1), 1.0, atol=0.02)  # RGBA blend weights

        coll = HoggArchive.from_bytes(vfs.read_bytes(SFA_ZONE + "/terrain_default_collision.hogg"))
        try:
            ent = next(e for e in coll.entries.values() if e.path.lower().endswith("x0_z0.mset"))
            cverts = _collision_vertices(coll.read_entry(ent))
        finally:
            coll.close()
        # Height = BLK_VERTS.x and (x, z) = UV0 * 256 reproduce every collision vertex
        # (UV0 is quantized, so off-grid points carry up to ~0.08 ft of xz error).
        tp = tile.positions
        dist = np.array([np.min(np.linalg.norm(tp - c, axis=1)) for c in cverts])
        assert dist.max() < 0.1
        on_grid = np.all(np.abs(cverts[:, [0, 2]] / 8.0 - np.round(cverts[:, [0, 2]] / 8.0)) < 1e-6, axis=1)
        assert dist[on_grid].max() < 1e-3

        # Coarser LODs cover the same area with fewer, larger tiles
        far = load_terrain(vfs, SFA_ZONE, lod=3)
        assert len(far.tiles) == 1 and far.tiles[0].span == 2048.0
        lo0, hi0 = res.bounds
        lo3, hi3 = far.bounds
        assert np.allclose(lo0[[0, 2]], lo3[[0, 2]]) and np.allclose(hi0[[0, 2]], hi3[[0, 2]])

        mosaic = build_color_mosaic(res.tiles)
        assert mosaic.rgba.shape == (512, 512, 4)
    finally:
        vfs.close()


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_live_terrain_materials_and_weights():
    from STO_Blender.core.materials import StoMaterialResolver
    from STO_Blender.core.terrain import decode_terrain_tile_mset

    vfs = StoVfs(PIGGS_DIR)
    try:
        res = StoMaterialResolver(vfs)
        expected = {"Desert_Dirt_01_Ter": 7.0, "Sto_Mech_Cliff_01": 8.0, "Virinat_Ground_Grass_01_Ter": 18.0, "Sto_Meadow_Grassmat_01": 25.0}
        for name, scale in expected.items():
            mdef = resolve_terrain_material(res, name)
            assert mdef.scale_decoded and mdef.scale == (scale, scale), name
            assert mdef.detail_texture and mdef.normal_texture, name
        # Detail texture named like the material (de-duplicated from the record's strings).
        lava = resolve_terrain_material(res, "New_Romulus_Lava_Rock_01_Ter")
        assert lava.detail_texture.lower().rsplit("/", 1)[-1].startswith("new_romulus_lava_rock_01_ter.")
        assert lava.scale == (5.0, 5.0)

        # This tile delta-codes its blend weights; they used to drift by -1/255 per vertex.
        zone = "bin/geobin/maps/planets/rom/rom_nopada_desert_ground/rom_nopada_desert_ground.zone"
        skip_unless_installed(vfs, zone + "/terrain_default_models_0.hogg")
        arc = HoggArchive.from_bytes(vfs.read_bytes(zone + "/terrain_default_models_0.hogg"))
        try:
            ent = next(e for e in arc.entries.values() if e.path.lower().endswith("x0_z5.mset"))
            tile = decode_terrain_tile_mset(arc.read_entry(ent), 0, 5, 0)
        finally:
            arc.close()
        assert tile.weights.min() >= 0.0 and tile.weights.max() <= 1.0
        assert np.allclose(tile.weights.sum(1), 1.0, atol=1e-6)
        assert tile.detail_uv is not None and tile.detail_uv.shape == (len(tile.positions), 2)
    finally:
        vfs.close()
