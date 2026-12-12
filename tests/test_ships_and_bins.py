"""Live tests for Cryptic .Bin PSS databases, Costume material resolution, Retail Ships, and Ship Kits."""

from __future__ import annotations

import os

import pytest

from STO_Blender.core.hogg import StoVfs, autodetect_piggs_dir
from STO_Blender.core.materials import StoMaterialResolver
from STO_Blender.core.modelheaders import StoModelHeaders
from STO_Blender.core.ships import StoShipCatalog
from STO_Blender.core.mset import parse_mset_bytes
from STO_Blender.core.skel import _mountpoint_side_swapped, apply_mountpoint_overrides, parse_skel_bytes

PIGGS_DIR = autodetect_piggs_dir()


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_materials_pss_and_tzenkethi_resolution():
    vfs = StoVfs(PIGGS_DIR)
    try:
        res = StoMaterialResolver(vfs)
        res.ensure_loaded()
        assert len(res._mat_index) > 15000
        assert len(res.all_cgeos()) > 25000

        # GEO_Tzenkethi_Chestgear_002 (and _01) must resolve real Tzenkethi textures, never default_M.wtex
        for stem, mod in (
            ("M_Tzenkethi_Chestgear_002", "GEO_Tzenkethi_Chestgear_002"),
            ("M_Tzenkethi_Chestgear_01", "GEO_Tzenkethi_Chestgear_01"),
        ):
            tset = res.resolve_material("Default", model_stem=stem, model_name=mod)
            assert tset.resolved_name == "M_Tzenkethi_Chestgear_Mat_01"
            assert tset.diffuse and "tzenkethi_chestgear_01_d" in tset.diffuse.lower()
            assert tset.normal and "tzenkethi_chestgear_01_nx" in tset.normal.lower()
            assert tset.specular and "tzenkethi_chestgear_01_s" in tset.specular.lower()
            assert tset.specex_lumi_alpha and "tzenkethi_chestgear_01_e" in tset.specex_lumi_alpha.lower()
            assert tset.glow is None
            assert tset.alpha is None
            assert not tset.is_transparent

        # Ship & environment materials via Materials.Bin PSS (_L -> glow, no _M in alpha)
        for mat_name in (
            "Ship_Mat_Fed_Odyssey_Type1",
            "Ship_Mat_Fed_Sovereign_2019_Type1",
            "Ship_Fed_Gc_Type1a",
            "Ship_Fed_Gc_Type8",
            "Stf_Glass_03",
            "STF_Brushed_Metal_01",
        ):
            tset = res.resolve_material(mat_name)
            assert tset.diffuse is not None, f"Missing diffuse for {mat_name}"
            assert "/system/templates/" not in tset.diffuse.lower()
            assert tset.alpha is None
            if mat_name.startswith("Ship_"):
                assert tset.glow is not None and "_l." in tset.glow.lower()
    finally:
        vfs.close()


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_retail_ships_and_selectable_ship_kits():
    vfs = StoVfs(PIGGS_DIR)
    try:
        res = StoMaterialResolver(vfs)
        cat = StoShipCatalog(vfs, res)
        cat.ensure_loaded()

        species_ships = [s for s in cat.retail_ships if s.source == "species"]
        assert len(species_ships) > 700
        assert len(cat.ship_kits) > 400

        # Selectable ship kits include Hermes / Fe5 and Sovereign / Fc4
        hermes_kits = cat.search_ship_kits("hermes")
        assert any(k.prefix.lower() == "ship_fed_fe5" and k.part_count > 50 for k in hermes_kits)
        sov_kits = cat.search_ship_kits("sovereign")
        assert any(k.prefix.lower() == "ship_fed_fc4" and k.part_count > 50 for k in sov_kits)

        # Assembled retail ships resolve exact parts, materials, and skeleton
        for cid, expected_mat in (
            ("Ship_Fed_Fc5fx_Type1", "Ship_Mat_Fed_Odyssey_Type1"),
            ("Ship_Fed_Fc4_Type2", "Ship_Mat_Fed_Sovereign_2019_Type1"),
            ("Ship_Fed_Fe5_Type1", "Ship_Fed_Gc_Type3a"),
        ):
            entry = cat.get_retail_ship(cid)
            assert entry is not None, f"Missing retail ship {cid}"
            parts, skel = cat.resolve_retail_ship_parts(entry)
            assert len(parts) >= 7
            assert skel is not None and skel.lower().endswith(".skel")
            hull_parts = [p for p in parts if p.part_kind == "hull"]
            assert len(hull_parts) >= 5
            assert any(p.material_name.lower() == expected_mat.lower() for p in hull_parts)

        # Ba'ul Sentry variants are disambiguated, resolve 13 parts each, and expose animation counts
        b1 = cat.get_retail_ship("Ship_Bau_Baud1_Type1")
        b1b = cat.get_retail_ship("Ship_Bau_Baud1_Type1b")
        b1c = cat.get_retail_ship("Ship_Bau_Baud1_Type1c")
        assert b1 is not None and b1b is not None and b1c is not None
        assert b1.display_name != b1b.display_name
        assert b1.anim_count == 0
        assert b1b.anim_count == 4
        assert b1c.anim_count == 4
        parts_1, skel_1 = cat.resolve_retail_ship_parts(b1)
        parts_1b, skel_1b = cat.resolve_retail_ship_parts(b1b)
        assert len(parts_1) == 13 and skel_1 and "ship_baud1_skeleton" in skel_1.lower()
        assert len(parts_1b) == 13 and skel_1b and "ship_baud1b_skeleton" in skel_1b.lower()
        assert all(p.material_name == "Ship_Mat_Bau_Baud1_Type1" for p in parts_1b)

        # only_animated filter returns only ships/kits with importable .Atrk animations
        anim_ships = cat.search_retail_ships(only_animated=True)
        assert len(anim_ships) > 100
        assert all(s.anim_count > 0 for s in anim_ships)
        anim_cids = {s.costume_id for s in anim_ships}
        assert "Ship_Bau_Baud1_Type1b" in anim_cids
        assert "Ship_Bau_Baud1_Type1" not in anim_cids

        anim_kits = cat.search_ship_kits(only_animated=True)
        assert len(anim_kits) > 50
        assert all(k.anim_count > 0 for k in anim_kits)

        # Modelheaders.Bin resolves exact skinned bone names for Ba'ul articulated parts
        mh = StoModelHeaders(vfs)
        nac_bones = mh.get_bone_names("Geo_Ship_Bau_Baud1_Nacellel_Type1b")
        assert nac_bones == [
            "Nacellel",
            "Nacellel2",
            "Nacellel6",
            "Nacellel7",
            "Nacellel5",
            "Nacellel3",
            "Nacellel4",
        ]
        st_bones = mh.get_bone_names("Geo_Ship_Bau_Baud1_Stanchionlt_Type1b")
        assert st_bones == ["Stanchionlt", "Stanchionlt2"]
    finally:
        vfs.close()


def _assemble_overridden_skel(vfs: StoVfs, cat: StoShipCatalog, mh: StoModelHeaders, costume_id: str):
    entry = cat.get_retail_ship(costume_id)
    assert entry is not None, f"Missing retail ship {costume_id}"
    parts, skel_path = cat.resolve_retail_ship_parts(entry)
    assert skel_path is not None
    skel = parse_skel_bytes(vfs.read_bytes(skel_path))
    bnames = [b.name for b in skel.bones]
    part_bones = []
    part_mps = {}
    part_meshes = {}
    skinned = set()
    for p in parts:
        if p.part_kind != "hull":
            continue
        pb = mh.resolve_skeleton_bone(p.bone, bnames)
        if not pb:
            continue
        pbl = pb.lower()
        part_bones.append(pbl)
        part_meshes.setdefault(pbl, (p.mset_path, p.model_name))
        stem = os.path.basename(p.mset_path).rsplit(".", 1)[0]
        mod = p.model_name or stem
        mps = mh.get_mountpoints(mod, stem)
        if mps:
            part_mps[pbl] = mps
        sb = mh.get_bone_names(mod, stem)
        if sb and len(sb) > 1:
            skinned.update(bn.lower() for bn in sb[1:])
    def part_x_extent(bone_lower):
        mset_path, model_name = part_meshes[bone_lower]
        mset = parse_mset_bytes(vfs.read_bytes(mset_path), convert_coords=False, max_lod=0)
        model = next(m for m in mset.models if m.name.lower() == model_name.lower())
        xs = model.lods[0].verts[:, 0]
        return float(xs.min()), float(xs.max())

    overridden = apply_mountpoint_overrides(
        skel, part_mps, part_bones=part_bones, skinned_bones=skinned, part_x_extent=part_x_extent
    )
    return parts, skel_path, skel, overridden


def _world_positions(skel) -> dict[str, tuple[float, float, float]]:
    wpos = []
    for b in skel.bones:
        x, y, z = b.local_pos
        if b.parent_index >= 0:
            px, py, pz = wpos[b.parent_index]
            wpos.append((px + x, py + y, pz + z))
        else:
            wpos.append((x, y, z))
    return {b.name.lower(): wpos[b.index] for b in skel.bones}


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_mountpoint_alignment_and_winpod_decal_fixes():
    vfs = StoVfs(PIGGS_DIR)
    try:
        res = StoMaterialResolver(vfs)
        cat = StoShipCatalog(vfs, res)
        mh = StoModelHeaders(vfs)
        cat.ensure_loaded()
        mh.ensure_loaded()

        # 1. Okhala: wing/nacelle mountpoints pull nacelleL/R inward to x = +-1.224
        ok_parts, _ok_skel_path, _ok_raw, ok_skel = _assemble_overridden_skel(vfs, cat, mh, "Ship_Rmn_Rep1_Type3")
        ok_by_name = {b.name.lower(): b for b in ok_skel.bones}
        assert ok_by_name["nacellel"].local_pos[0] == pytest.approx(-1.224, abs=1e-2)
        assert ok_by_name["naceller"].local_pos[0] == pytest.approx(1.224, abs=1e-2)
        assert ok_by_name["nacellel"].local_pos[1] == pytest.approx(-0.404, abs=1e-2)
        ok_winpod = res.resolve_material("Geo_Ship_Rmn_Rf1_Hullwinpods_Type1_Ship_Rmn_Winpods_Type1")
        assert ok_winpod.is_transparent is True
        assert ok_winpod.diffuse and "ship_rmn_rb1_winpods_type1.wtex" in ok_winpod.diffuse.lower()

        # 2. Odyssey: Stanchionlt/rt and Nacellel/r align symmetrically, Hulldecal not overwritten by Idnumberb
        od_parts, _od_skel_path, _od_raw, od_skel = _assemble_overridden_skel(vfs, cat, mh, "Ship_Fed_Fc5fx_Type1")
        od_by_name = {b.name.lower(): b for b in od_skel.bones}
        od_world = _world_positions(od_skel)
        assert od_by_name["stanchionlt"].local_pos == pytest.approx((-2.687, 0.0, -9.563), abs=1e-2)
        assert od_by_name["stanchionrt"].local_pos == pytest.approx((2.687, 0.0, -9.563), abs=1e-2)
        assert od_by_name["nacellel"].local_pos == pytest.approx((-4.455, 2.797, -4.659), abs=1e-2)
        assert od_by_name["naceller"].local_pos == pytest.approx((4.455, 2.797, -4.659), abs=1e-2)
        assert od_world["nacellel"][0] == pytest.approx(-7.142, abs=1e-2)
        assert od_world["naceller"][0] == pytest.approx(7.142, abs=1e-2)
        od_winpod = res.resolve_material("Ship_Fed_Winpods_Typeodyssey")
        assert od_winpod.is_transparent is True
        hulldecal = next(p for p in od_parts if p.cgeo_name == "Geo_Ship_Fed_Fc5fx_Hulldecal_Type1")
        assert hulldecal.material_name != "Ship_Fed_Idnumberb"

        # 3. B'Rel Refit & T1 B'Rel: real Space/ships skeleton, symmetric mountpoints, Sauceridname material intact
        kf1_parts, kf1_skel_path, _kf1_raw, kf1_skel = _assemble_overridden_skel(vfs, cat, mh, "Ship_Klg_Kf1a_Type1")
        assert "/space/ships/" in kf1_skel_path.replace("\\", "/").lower()
        kf1_world = _world_positions(kf1_skel)
        assert "stanchionl" in kf1_world and "saucer" in kf1_world and "nacellel" in kf1_world

        kf5r_parts, _kf5r_skel_path, _kf5r_raw, kf5r_skel = _assemble_overridden_skel(vfs, cat, mh, "Ship_Klg_Kf5r_Type1")
        kf5r_world = _world_positions(kf5r_skel)
        assert kf5r_world["stanchionl"][0] == pytest.approx(-1.141, abs=1e-2)
        assert kf5r_world["stanchionr"][0] == pytest.approx(1.141, abs=1e-2)
        assert kf5r_world["saucer"] == pytest.approx((-0.001, -0.395, 1.109), abs=1e-2)
        assert kf5r_world["missionpod"] == pytest.approx((0.0, 0.502, 0.01), abs=1e-2)
        assert kf5r_world["nacellel"] == pytest.approx((-4.762, -2.266, 1.688), abs=1e-2)
        assert kf5r_world["naceller"] == pytest.approx((4.763, -2.266, 1.688), abs=1e-2)
        kf5r_sid = next(p for p in kf5r_parts if p.cgeo_name == "Geo_Ship_Klg_Kf5r_Sauceridname_Type1_2020")
        assert kf5r_sid.material_name == "Ship_Klg_Idnamea_Red"

        # 4. Regressions: Winpods Type1 uses _D not _C; Fa8 hinge-pivot preserved; Baud1b unchanged; hull opaque
        fed_win1 = res.resolve_material("Ship_Fed_Winpods_Type1")
        assert fed_win1.is_transparent is True
        assert fed_win1.diffuse and "_d." in fed_win1.diffuse.lower()

        _fa8_parts, _fa8_sp, fa8_raw, fa8_ov = _assemble_overridden_skel(vfs, cat, mh, "Ship_Fed_Fa8_Type1")
        fa8_raw_b = {b.name.lower(): b for b in fa8_raw.bones}
        fa8_ov_b = {b.name.lower(): b for b in fa8_ov.bones}
        assert fa8_ov_b["stanchionlbase"].local_pos == pytest.approx(fa8_raw_b["stanchionlbase"].local_pos, abs=1e-4)

        _bau_parts, _bau_sp, bau_raw, bau_ov = _assemble_overridden_skel(vfs, cat, mh, "Ship_Bau_Baud1_Type1b")
        bau_w_raw = _world_positions(bau_raw)
        bau_w_ov = _world_positions(bau_ov)
        for bn in ("saucer", "missionpod", "stanchionlt", "nacellel", "nacellert"):
            assert bau_w_ov[bn] == pytest.approx(bau_w_raw[bn], abs=1e-3)

        # 5. Daeinos (Re3v): every hull names `naceller` at x = -9.64, where the skeleton has Basenacellel.
        #    The right nacelle mesh reaches outboard (+x), so it stays on the right instead of facing inward.
        #    Fc34's pylons and nacelles also cross the centerline, but their meshes stay on their side.
        for cid in ("Ship_Rmn_Re3v_Type1", "Ship_Rmn_Re3v_Type2", "Ship_Rmn_Re3v_Type3"):
            _re_parts, _re_sp, _re_raw, re_ov = _assemble_overridden_skel(vfs, cat, mh, cid)
            re_world = _world_positions(re_ov)
            assert re_world["naceller"][0] == pytest.approx(9.645, abs=1e-2)
            assert re_world["nacellel"][0] == pytest.approx(-9.645, abs=1e-2)
        _fc34_parts, _fc34_sp, _fc34_raw, fc34_ov = _assemble_overridden_skel(vfs, cat, mh, "Ship_Fed_Fc34_Type1")
        fc34_world = _world_positions(fc34_ov)
        assert fc34_world["naceller"][0] == pytest.approx(-3.04, abs=2e-2)
        assert fc34_world["nacellel"][0] == pytest.approx(3.04, abs=2e-2)

        for opaque_mat in ("Ship_Rmn_Mat_Type4", "Ship_Mat_Fed_Odyssey_Type1", "Ship_Mat_Bau_Baud1_Type1"):
            assert res.resolve_material(opaque_mat).is_transparent is False
    finally:
        vfs.close()


def test_mountpoint_side_swap_rule():
    # One-sided right part (Re3v NacelleR, local x 0.17..3.11) moved to x = -9.64: wholly on the left.
    assert _mountpoint_side_swapped(-9.64, (0.17, 3.11)) is True
    assert _mountpoint_side_swapped(9.64, (-3.11, -0.17)) is True
    # Fc34 nacelle: crosses the centerline, but its mesh (local 6.13..6.66) still lands on the right.
    assert _mountpoint_side_swapped(-3.04, (6.13, 6.66)) is False
    # Ris_Sc1 pylon: mesh straddles the centerline after the move, so the mountpoint stands.
    assert _mountpoint_side_swapped(-0.23, (-0.04, 5.05)) is False
    # Symmetric meshes (Ex3s1 nacelles) and unknown extents say nothing about their side.
    assert _mountpoint_side_swapped(4.72, (-0.72, 0.72)) is False
    assert _mountpoint_side_swapped(-9.64, None) is False


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_ship_kits_sharing_a_prefix_stay_selectable():
    vfs = StoVfs(PIGGS_DIR)
    try:
        cat = StoShipCatalog(vfs, StoMaterialResolver(vfs))
        cat.ensure_loaded()
        # Ship_Fed_Fc5f is the Odyssey cruiser kit and three separated-section kits. Each kit id reaches its
        # own kit (the browser passes kit ids), and the bare prefix reaches the largest one, the cruiser.
        fc5f = [k for k in cat.ship_kits if k.prefix.lower() == "ship_fed_fc5f"]
        assert len(fc5f) >= 2
        for kit in fc5f:
            assert cat.get_ship_kit(kit.kit_id) is kit
        assert cat.get_ship_kit("Ship_Fed_Fc5f") is max(fc5f, key=lambda k: k.part_count)
        assert cat.get_ship_kit("Ship_Fed_Fc5f").kit_id == "ship_fc5f"
        # Every kit in the catalog is reachable by its id.
        assert all(cat.get_ship_kit(k.kit_id) is k for k in cat.ship_kits)
    finally:
        vfs.close()
