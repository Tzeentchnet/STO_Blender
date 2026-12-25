"""Live tests for Cryptic .Bin PSS databases, Costume material resolution, Retail Ships, and Ship Kits."""

from __future__ import annotations

import json
import math
import os

import pytest

from STO_Blender.core.hogg import StoVfs, autodetect_piggs_dir
from STO_Blender.core.materials import StoMaterialResolver
from STO_Blender.core.modelheaders import StoModelHeaders
from STO_Blender.core.ships import StoShipCatalog, is_ship_root_proxy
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


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_ship_kit_parts_share_the_default_costume_material():
    vfs = StoVfs(PIGGS_DIR)
    try:
        res = StoMaterialResolver(vfs)
        cat = StoShipCatalog(vfs, res)
        cat.ensure_loaded()
        # Left to their Costumegeometry defaults the Re5 parts came out in two skins: the hull lists only
        # Ship_Rmn_Type2, the nacelles, saucer and stanchions list Ship_Rmn_Typev first. The kit follows its
        # default costume, the Aelahl, which paints every hull part with one material.
        kit = cat.get_ship_kit("ship_re5")
        assert kit.default_costume_id == "Ship_Rmn_Re5_Type1"
        styles = cat.resolve_kit_part_styles(kit)
        hull_parts = [p for p in kit.mset_paths if "winpods" not in p.lower()]
        assert len(hull_parts) == 6
        assert {styles[p.lower()].material_name for p in hull_parts} == {"Ship_Rmn_Mat_Type4"}
        assert all(styles[p.lower()].colors for p in hull_parts)
        # Geo_Ship_Rmn_Re5_Hull_Type1 is not in the costume (it uses Hull_Aelahl): it takes the bucket's material.
        hull = next(p for p in hull_parts if p.lower().endswith("_hull_type1.mset"))
        assert styles[hull.lower()].cgeo_name != "Geo_Ship_Rmn_Re5_Hull_Type1"
        # Window pods take the costume's window material.
        winpods = [p for p in kit.mset_paths if "winpods" in p.lower()]
        assert winpods and all("winpods" in styles[p.lower()].material_name.lower() for p in winpods)
    finally:
        vfs.close()


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_ship_kits_keep_other_species_parts_out():
    vfs = StoVfs(PIGGS_DIR)
    try:
        cat = StoShipCatalog(vfs, StoMaterialResolver(vfs))
        cat.ensure_loaded()
        # 'fc1' is the Federation Fc1 and also the Fek'ihri and Ferengi Ship_Fek_Fc1 / Ship_Fer_Fc1. Their
        # window pods have no bone on the Federation skeleton and floated around the Fc1 kit.
        fc1 = cat.get_ship_kit("ship_fc1")
        stems = [os.path.basename(p).lower() for p in fc1.mset_paths]
        assert not any(s.startswith(("geo_ship_fek_", "geo_ship_fer_", "ship_fek_")) for s in stems)
        # Parts the kit's own Costumegeometry records reference stay, whatever their prefix.
        assert any(s.startswith("geo_ship_fed_fca_") for s in stems)
        # The parts left out form kits of their own, so no part drops out of the catalog.
        fek = cat.get_ship_kit("ship_fek_fc1")
        assert fek is not None and any("fek_fc1_hullwinpods" in p.lower() for p in fek.mset_paths)
        assert cat.get_ship_kit("ship_fer_fc1") is not None
    finally:
        vfs.close()


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_untextured_ship_root_proxies_are_recognised():
    vfs = StoVfs(PIGGS_DIR)
    try:
        res = StoMaterialResolver(vfs)
        mh = StoModelHeaders(vfs)
        # A grey dome carrying only the Ship_Fed_Fc1_Type4 costume's ship-wide mountpoints; it sat at the centre
        # of the Fc1 kit. Greybox hull copies with the same traits are caught too.
        for proxy in ("Geo_Ship_Fed_Fc1_Type4", "Geo_Ship_Gnr_Ge2_Type1", "Geo_Ship_Fer_Fc1_Player_Type1"):
            path = next(p for p in vfs.mset_paths if os.path.basename(p).lower() == f"{proxy.lower()}.mset")
            assert is_ship_root_proxy(vfs, res, mh, path), proxy
        # Textured whole-ship models and real hull parts are not proxies.
        for real in ("Geo_Ship_Gnr_Ge2_Type2", "Geo_Ship_Fed_Fc1_Hull_Type1"):
            path = next(p for p in vfs.mset_paths if os.path.basename(p).lower() == f"{real.lower()}.mset")
            assert not is_ship_root_proxy(vfs, res, mh, path), real
    finally:
        vfs.close()


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_ship_kit_skins_offer_presets_and_tailor_materials():
    from STO_Blender.blender_io.ship_skins import encode_kit_skins

    vfs = StoVfs(PIGGS_DIR)
    try:
        res = StoMaterialResolver(vfs)
        cat = StoShipCatalog(vfs, res)
        cat.ensure_loaded()
        assert res.material_display_name("Ship_Mat_Rmn_Dderidex_Type1b") == "D'Deridex"

        # Rb3: the Thrai preset first (the look it imports in), then the tailor's 14 hull materials.
        kit = cat.get_ship_kit("ship_rb3")
        skins = cat.resolve_kit_skins(kit)
        assert skins[0].skin_id == "preset:Ship_Rmn_Rb3_Type1"
        assert skins[0].styles == cat.resolve_kit_part_styles(kit)
        labels = [s.label for s in skins[1:]]
        assert len(labels) == 14 and labels[0] == "Aged Romulan" and "T'Varo" in labels
        dd = next(s for s in skins if s.skin_id == "material:Ship_Mat_Rmn_Dderidex_Type1b")
        hull = [p for p in kit.mset_paths if classify(p) == "hull"]
        assert hull and all(dd.styles[p.lower()].material_name == "Ship_Mat_Rmn_Dderidex_Type1b" for p in hull)
        assert all(dd.styles[p.lower()].colors is None for p in hull)  # the material's own colours
        # Window pods and decals keep the preset's style.
        for p in kit.mset_paths:
            if classify(p) != "hull":
                assert dd.styles[p.lower()] is skins[0].styles[p.lower()]

        # Fc1: 126 hull parts, the 27 tailor materials each on 39 of them; nacelle caps and bridge overlays
        # (listed by a handful of parts) are not offered.
        fc1 = cat.get_ship_kit("ship_fc1")
        fc1_skins = cat.resolve_kit_skins(fc1)
        fc1_mats = [s.skin_id for s in fc1_skins if s.skin_id.startswith("material:")]
        assert len(fc1_mats) == 27 and "material:Ship_Prt_Brg_Overlay" not in fc1_mats
        assert sum(s.skin_id.startswith("preset:") for s in fc1_skins) == 9

        # A kit with no preset still lists its import-time look first.
        fek = cat.get_ship_kit("ship_fek_fc1")
        fek_skins = cat.resolve_kit_skins(fek)
        assert fek_skins[0].skin_id == "default" and fek_skins[0].styles == {} and len(fek_skins) > 1

        # Recorded on the kit collection as compact JSON: each part path and distinct style once.
        data = json.loads(encode_kit_skins(fc1_skins))
        assert len(data["skins"]) == len(fc1_skins)
        assert len(data["parts"]) == len({p for s in fc1_skins for p in (*s.styles, *(s.parts or ()))})
        assert all(len(s["map"]) == len(data["parts"]) for s in data["skins"])
    finally:
        vfs.close()


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_ship_kit_presets_are_configurations():
    from STO_Blender.blender_io.ship_skins import encode_kit_skins

    vfs = StoVfs(PIGGS_DIR)
    try:
        res = StoMaterialResolver(vfs)
        cat = StoShipCatalog(vfs, res)
        cat.ensure_loaded()

        def stems(paths):
            return {os.path.basename(p).rsplit(".", 1)[0].lower() for p in paths}

        # Aetherian Dreadnought: its Missionpod slot also holds the Nirvana's and the station's pods, and the
        # Nirvana's sorts first. The Harmony preset wears the Dreadnought's own.
        aetd1 = cat.get_ship_kit("ship_aetd1")
        skins = cat.resolve_kit_skins(aetd1)
        assert skins[0].skin_id == "preset:Ship_Aet_Aetd1_Type1"
        worn = stems(skins[0].parts)
        assert "geo_ship_aet_aetd1_missionpod_type1" in worn
        assert not worn & {"geo_ship_aet_aetb1_missionpod_type1", "geo_ship_aet_aetsb1_missionpod_type1"}
        assert skins[0].parts == cat.resolve_kit_preset_parts(aetd1)
        assert skins[0].parts <= {p.lower() for p in aetd1.mset_paths}
        # Hull-material skins leave the parts shown as they are.
        assert all(s.parts is None for s in skins if s.skin_id.startswith("material:"))

        # Fd7: Type1 and Type2 are two configurations; Type2 adds the nacelle grills and Bussard inners.
        fd7 = cat.get_ship_kit("ship_fd7")
        t1 = stems(cat.resolve_kit_preset_parts(fd7, "Ship_Fed_Fd7_Type1"))
        t2 = stems(cat.resolve_kit_preset_parts(fd7, "Ship_Fed_Fd7_Type2"))
        assert t1 and t2 and t1 != t2
        assert not any("warpgrill" in s for s in t1) and any("warpgrill" in s for s in t2)

        # Kazon Kd1 kit, Klingon Kd1a presets: the preset's hull and saucer are not the kit's, so it is no
        # configuration and the kit keeps its first-part-per-slot look.
        kd1 = cat.get_ship_kit("ship_kd1")
        assert cat.resolve_kit_preset_parts(kd1) == frozenset()
        assert all(s.parts is None for s in cat.resolve_kit_skins(kd1))

        # Recorded as indices into the shared part list.
        data = json.loads(encode_kit_skins(skins))
        first = data["skins"][0]
        assert {data["parts"][i] for i in first["show"]} == set(skins[0].parts)
        assert all("show" not in s for s in data["skins"] if s["id"].startswith("material:"))
    finally:
        vfs.close()


def test_preset_skin_switches_kit_parts(monkeypatch):
    from STO_Blender.blender_io import ship_skins
    from STO_Blender.core.ships import ShipKitSkin

    class Obj(dict):
        type = "MESH"

        def __init__(self, path):
            super().__init__({ship_skins.PART_MSET_KEY: path, ship_skins.PART_SLOTS_KEY: "[]"})
            self.hide_viewport = self.hide_render = False

    class Col(dict):
        name = name_full = "STO_Kit_Test"

        def __init__(self, objs):
            super().__init__()
            self.all_objects = objs

    pod_a, pod_b, hull = (Obj(p) for p in ("Bin/A_Pod.Mset", "Bin/B_Pod.Mset", "Bin/Hull.Mset"))
    col = Col([pod_a, pod_b, hull])
    skins = [
        ShipKitSkin("preset:A", "Preset: A", "", {}, frozenset({"bin/a_pod.mset", "bin/hull.mset"})),
        ShipKitSkin("preset:B", "Preset: B", "", {}, frozenset({"bin/b_pod.mset", "bin/hull.mset"})),
        ShipKitSkin("material:M", "M", "", {}),
    ]
    ship_skins.record_kit_skins(col, skins, "preset:A", prefer_htex=True, pack_textures=False)

    assert ship_skins.apply_kit_skin(col, "preset:B", None, None) == 1
    assert pod_a.hide_viewport and pod_a.hide_render and not pod_b.hide_viewport and not hull.hide_viewport
    # A material skin keeps the configuration; the preset brings its own back.
    assert ship_skins.apply_kit_skin(col, "material:M", None, None) == 0
    assert pod_a.hide_viewport and not pod_b.hide_viewport
    assert ship_skins.apply_kit_skin(col, "preset:A", None, None) == 2
    assert not pod_a.hide_viewport and pod_b.hide_viewport and col[ship_skins.KIT_SKIN_ACTIVE_KEY] == "preset:A"



@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_retail_ship_skins():
    vfs = StoVfs(PIGGS_DIR)
    try:
        res = StoMaterialResolver(vfs)
        cat = StoShipCatalog(vfs, res)
        cat.ensure_loaded()

        # The ship's own costume comes first, exactly as imported (keyed by Costumegeometry name).
        con = cat.get_retail_ship("Ship_Fed_Fc1_Type5")
        specs, _ = cat.resolve_retail_ship_parts(con)
        skins = cat.resolve_retail_skins(con)
        assert skins[0].skin_id == "preset:Ship_Fed_Fc1_Type5"
        assert skins[0].styles == {sp.cgeo_name.lower(): sp for sp in specs}
        # Then the species' other presets, then the tailor's hull materials.
        ids = [s.skin_id for s in skins]
        assert "preset:Ship_Fed_Fc1_Type8" in ids
        mats = [i for i in ids if i.startswith("material:")]
        assert len(mats) == 27
        # One-item lists are fixed pieces, not tailor choices: the nacelle caps' material is not offered.
        assert "material:Mat_Ship_Fed_Tos_Nacelle_Outer" not in mats
        # Nacelles and side stanchions list no material but wear the hull's: they follow a material skin.
        t8 = next(s for s in skins if s.skin_id == "material:Ship_Fed_Gc_Type8")
        for name in ("geo_ship_fed_fca_nacellel_type5", "geo_ship_fed_fca_stanchionl_type5", "geo_ship_fed_fca_hull_type5"):
            assert t8.styles[name].material_name == "Ship_Fed_Gc_Type8"
        assert t8.styles["geo_ship_fed_fca_nacellelaa_type5"].material_name == "Mat_Ship_Fed_Tos_Nacelle_Outer"

        # Fs5a draws one mission-pod window mesh twice, once per Costumegeometry record, in two materials.
        fs5a = cat.resolve_retail_skins(cat.get_retail_ship("Ship_Fed_Fs5a_Type1"))[0].styles
        assert fs5a["geo_ship_fed_fs3_missionpodwinpods_type1v"].material_name == "Ship_Fed_Winpods_Voyager_Spot"
        assert fs5a["geo_ship_fed_fs3_missionpodwinpods_aeroshuttle"].material_name == "Ship_Window_Reflective_Type1"
    finally:
        vfs.close()


def classify(mset_path: str) -> str:
    from STO_Blender.core.ships import _classify_material_bucket

    return _classify_material_bucket("", "", mset_path)


def test_kit_part_model_filter(monkeypatch):
    import sys
    import types

    for name in ("bpy", "mathutils", "bpy_extras", "bpy_extras.anim_utils"):
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    from STO_Blender.blender_io.ship_assembler import _filter_mset_models
    from STO_Blender.core.mset import MsetModel

    def names(model_names, **kw):
        return [m.name for m in _filter_mset_models([MsetModel(name=n) for n in model_names], **kw)]

    # Geo_Ship_Rmn_Rica1_Probedoor_Type1 carries copies of the hull and saucer next to its door: the kit leaves
    # those to the parts that own them, so the ship is not imported twice.
    probedoor = [
        "Geo_Ship_Rmn_RICa1_Hull_Type1",
        "Geo_Ship_Rmn_RICa1_Hull_Type1_HIDDEN",
        "Geo_Ship_Rmn_RICa1_Probedoor_Type1",
        "Geo_Ship_Rmn_RICa1_saucer_Type1",
    ]
    owned_elsewhere = {"geo_ship_rmn_rica1_hull_type1", "geo_ship_rmn_rica1_saucer_type1"}
    assert names(probedoor, exclude_model_names=owned_elsewhere) == ["Geo_Ship_Rmn_RICa1_Probedoor_Type1"]
    # Pieces no other part owns stay (the Lukari turret's gun lives in its hull's .mset).
    turret = ["Geo_Ship_Lukari_Turret_Tactical_Hull_Type_01", "GEO_Ship_Lukari_Turret_Tactical_Gun_Type_01"]
    assert names(turret, exclude_model_names={"geo_ship_other_hull"}) == turret
    # Zero-padded LODs, hidden copies and collision meshes are never drawn.
    nacelle = [
        "Geo_Ship_Rmn_RICa1_Hull_Type1_HIDDEN_0",
        "Geo_Ship_Rmn_RICa1_NacelleR_Type1",
        "Geo_Ship_Rmn_RICa1_NacelleR_Type1_L002",
        "Geo_Ship_Rmn_RICa1_NacelleR_Type1_L1",
        "Geo_Ship_Orn_Op1_Hull_Type2_L2_",
        "Geo_Ship_Fed_FD5_Hull_Type1_COLL",
    ]
    assert names(nacelle) == ["Geo_Ship_Rmn_RICa1_NacelleR_Type1"]
    # A model left to another part (or to an FX costume) takes its sub-LODs with it, or they stand in for it.
    missionpod = [
        "Geo_Ship_Aet_AetB1_Missionpod_Type1",
        "Geo_Ship_Aet_AetB1_Missionpod_Type1_L1",
        "Geo_Ship_Aet_AetB1_Missionpod_Type1_L2",
    ]
    assert names(missionpod, exclude_model_names={"geo_ship_aet_aetb1_missionpod_type1"}) == []


def _fx_index(fx_records, skel_strings, chart_strings):
    from STO_Blender.core.fx_costumes import StoFxCostumeIndex

    class FakeFx:
        def get_strings(self, name):
            return [name, f"Dyn/Fx/{name}.Dfx"] + fx_records[name]

        def get_record_bits(self, name):
            return None

    idx = StoFxCostumeIndex(vfs=None)
    idx._loaded = True
    idx._fx = FakeFx()
    idx._fx_names = {n.lower(): n for n in fx_records}
    idx._skel_strings = {k.lower(): v for k, v in skel_strings.items()}
    idx._chart_strings = {k.lower(): v for k, v in chart_strings.items()}
    return idx


def test_fx_costume_attachments_and_chart_moves():
    # Shapes of the Aetherian Dreadnought's records: a costume FX at a bone, or one that inherits its parent's.
    fx = {
        "Cfx_Spinners": ["Start", "C_Corner_Tl", "P_Top", "ParentFX"],
        "C_Corner_Tl": ["Start", "P_Corner_Tl", "Fxspinnercornertl"],
        "P_Corner_Tl": ["Start", "Ship_Triangles_Corner", "Spawnfx", "ParentFX"],
        "P_Top": ["Start", "Ship_Triangles_Top", "Spawnfx", "Fxspinnertop"],
        "P_Nowhere": ["Start", "Ship_Triangles_Top", "Spawnfx"],
        "Cfx_Generic": ["Start", "P_Nowhere"],
    }
    skels = {"Ship_Aetd1_Skeleton": ["Ship_Aetd1_Skeleton", "Aetd1_Hull", "Cfx_Generic", "Cfx_Spinners", "Shipwidefx"]}
    chart = {
        "Core_Uberobject": [
            "Core_Uberobject", "Core/Core_Uberobject", "Base", "Freeze", "Atherianmode", "Aetb1",
            "Atherianmode, Stun", "Default",
            "Default", "Core_Uberobject_Idle",
            "Default", "Core_Uberobject_Stasis_Blob", "Freeze",
            "Default", "Sto_Uberobject_Atherian_Ship_Idle", "Atherianmode",
            "Default", "Sto_Uberobject_Aetb1_Ship_Idle", "Aetb1",
            "Default", "Sto_Uberobject_Atherian_Ship_Disabled", "Atherianmode", "Stun",
            "Uberobject_Deaths",
        ]
    }
    idx = _fx_index(fx, skels, chart)
    costumes = {"ship_triangles_corner": "Ship_Triangles_Corner", "ship_triangles_top": "Ship_Triangles_Top"}
    got = idx.ship_attachments(
        "Ship_Aetd1_Skeleton", ["Hull", "FxSpinnerCornerTl", "FxSpinnerTop"], lambda s: costumes.get(s.lower())
    )
    # Bones come back as the skeleton spells them; an FX with no bone up its chain spawns nothing.
    assert [(a.costume_id, a.bone) for a in got] == [
        ("Ship_Triangles_Corner", "FxSpinnerCornerTl"),
        ("Ship_Triangles_Top", "FxSpinnerTop"),
    ]
    assert idx.ship_attachments("Ship_Other_Skeleton", ["Hull"], lambda s: costumes.get(s.lower())) == []
    assert all(a.transforms == () for a in got)  # no keyframe placements in these records

    # Placements chain down from the FX that names the bone; the FX above it do not carry into the bone.
    from STO_Blender.core.fx_costumes import FxTransform

    turn = FxTransform(orientation=(0.0, 0.7071, 0.0, 0.7071))
    flip = FxTransform(position=(0.0, 0.0, -1.0), orientation=(1.0, 0.0, 0.0, 0.0))
    idx2 = _fx_index(fx, skels, chart)
    idx2._fx_transforms = {"cfx_spinners": FxTransform(scale=(2.0, 2.0, 2.0)), "c_corner_tl": turn, "p_corner_tl": flip}
    got2 = idx2.ship_attachments(
        "Ship_Aetd1_Skeleton", ["Hull", "FxSpinnerCornerTl", "FxSpinnerTop"], lambda s: costumes.get(s.lower())
    )
    assert {a.bone: a.transforms for a in got2} == {"FxSpinnerCornerTl": (turn, flip), "FxSpinnerTop": ()}

    assert idx.pick_move("Core_Uberobject", ["Atherianmode"]) == "Sto_Uberobject_Atherian_Ship_Idle"
    assert idx.pick_move("Core_Uberobject", ["Atherianmode", "Stun"]) == "Sto_Uberobject_Atherian_Ship_Disabled"
    assert idx.pick_move("Core_Uberobject", ["Aetb1"]) == "Sto_Uberobject_Aetb1_Ship_Idle"
    assert idx.pick_move("Core_Uberobject", []) == "Core_Uberobject_Idle"
    # Trailing graph names are not bits of the last entry.
    assert idx.chart_moves("Core_Uberobject")[-1] == (
        "Sto_Uberobject_Atherian_Ship_Disabled",
        frozenset({"atherianmode", "stun"}),
    )


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_aetherian_fx_costumes():
    vfs = StoVfs(PIGGS_DIR)
    try:
        cat = StoShipCatalog(vfs, StoMaterialResolver(vfs))
        cat.ensure_loaded()
        kit = cat.get_ship_kit("ship_aetd1")
        skel = cat.resolve_skeleton_path(kit.skeleton_name, fallback_code=kit.prefix)
        bones = [b.name for b in parse_skel_bytes(vfs.read_bytes(skel)).bones]
        fx = cat.resolve_fx_costumes(kit.skeleton_name, bones)
        # Cfx_Ship_Aetherian_Costume_Spinners: three corner spinners, one on top, one below.
        assert sorted((f.costume_id, f.bone) for f in fx) == [
            ("Ship_Aet_Aetd1_Triangles_Corner", "Fxspinnerbottom"),
            ("Ship_Aet_Aetd1_Triangles_Corner", "Fxspinnercornertf"),
            ("Ship_Aet_Aetd1_Triangles_Corner", "Fxspinnercornertl"),
            ("Ship_Aet_Aetd1_Triangles_Corner", "Fxspinnercornertr"),
            ("Ship_Aet_Aetd1_Triangles_Top", "Fxspinnertop"),
        ]
        for f in fx:
            assert f.skeleton_path.lower().endswith("core_uberobject/skel_uberobject.skel")
            assert f.clip_path.lower().endswith("/sto_uberobject_atherian_ship_idle.atrk")
            assert [p.bone for p in f.parts] == ["Core_Uberobject.Head"]

        # Each spinner's FX keyframes place it: the bottom one upside down, the corners on their sides and turned
        # to their corner, the top one turned onto the triangular opening. Upright, the clip drove them into the hull.
        def rounded(f):
            return [
                (tuple(round(v, 3) for v in t.position), tuple(round(v, 3) for v in t.scale),
                 tuple(round(v, 3) + 0.0 for v in t.orientation))
                for t in f.transforms
            ]

        by_bone = {f.bone: f for f in fx}
        assert rounded(by_bone["Fxspinnertop"]) == [((0, 0, 0), (1, 1, 1), (0, 0.259, 0, 0.966))]
        assert rounded(by_bone["Fxspinnerbottom"]) == [((-0.7, 0, -0.75), (1, 1, 1), (-0.259, 0, -0.966, 0))]
        assert rounded(by_bone["Fxspinnercornertl"]) == [((0, 0, -1), (0.9, 1, 1), (0, 0, -0.707, 0.707))]
        assert rounded(by_bone["Fxspinnercornertr"]) == [
            ((0, 0, 0), (1, 1, 1), (0, 0, 0.707, 0.707)),
            ((-1, 0, -0.6), (1, 1, 1), (0, -0.5, 0, 0.866)),
        ]
        assert rounded(by_bone["Fxspinnercornertf"]) == [
            ((0, 0, 0), (1, 1, 1), (-0.707, 0, 0, 0.707)),
            ((0.75, 0, -0.65), (1, 1, 1), (0, 0.259, 0, 0.966)),
        ]

        # With them, every spinner's up (Cryptic +Y, where its clip moves it) points away from the ship's centre.
        import numpy as np

        def rotate(q, v):  # the stored quaternion is the conjugate, as skeleton rotations are
            x, y, z, w = q
            u = -np.array([x, y, z])
            return v + 2 * np.cross(u, np.cross(u, v) + w * v)

        sk = parse_skel_bytes(vfs.read_bytes(skel))
        world = {}
        for b in sk.bones:  # spinner bones are unrotated, as are their parents: positions add up
            world[b.name] = np.array(b.local_pos) + (world[sk.bones[b.parent_index].name] if b.parent_index >= 0 else 0)
        centre = np.mean([world[f.bone] for f in fx if f.bone != "Fxspinnertop"], axis=0)
        for f in fx:
            up = np.array([0.0, 1.0, 0.0])
            for t in reversed(f.transforms):
                up = rotate(t.orientation, up)
            outward = world[f.bone] - centre
            assert up @ outward / np.linalg.norm(outward) > 0.75, f.bone
        # Ordinary ships spawn no costumes.
        rica = cat.get_ship_kit("ship_rica1")
        rica_skel = cat.resolve_skeleton_path(rica.skeleton_name, fallback_code=rica.prefix)
        rica_bones = [b.name for b in parse_skel_bytes(vfs.read_bytes(rica_skel)).bones]
        assert cat.resolve_fx_costumes(rica.skeleton_name, rica_bones) == []
    finally:
        vfs.close()


def test_mountpoint_rotation_convention():
    from STO_Blender.core.skel import _quat_rotate_vec3, mountpoint_quat

    def turned(pyr, v):
        return _quat_rotate_vec3(mountpoint_quat(pyr), v)

    r = math.radians(90)
    assert turned((0, 0, 0), (1, 2, 3)) == pytest.approx((1, 2, 3))
    assert turned((0, r, 0), (0, 0, 1)) == pytest.approx((1, 0, 0), abs=1e-9)  # yaw as on a map
    assert turned((r, 0, 0), (0, 0, 1)) == pytest.approx((0, 1, 0), abs=1e-9)  # pitch reversed
    assert turned((0, 0, r), (1, 0, 0)) == pytest.approx((0, -1, 0), abs=1e-9)  # roll reversed


def test_mountpoints_turn_direct_parts_and_only_move_wrapped_ones():
    from STO_Blender.core.skel import BoneNode, SkeletonData, mountpoint_quat

    still = (0.0, 0.0, 0.0, 1.0)
    bones = [("Hull", -1, (0, 0, 0)), ("Nacellel", 0, (1, 0, 0)), ("Basesaucer", 0, (0, 0, 5)), ("Saucer", 2, (0, 0, 0))]
    skel = SkeletonData("s", [BoneNode(i, p, n, tuple(map(float, xyz)), still, 0) for i, (n, p, xyz) in enumerate(bones)])
    mps = {"hull": {"nacellel": (2.0, 0.0, 0.0, 0.0, 1.0, 0.0), "saucer": (0.0, 1.0, 7.0, 0.0, 3.0, 0.0)}}
    out = apply_mountpoint_overrides(skel, mps, part_bones=["hull", "nacellel", "saucer"])
    _hull, nacelle, base, saucer = out.bones
    assert nacelle.local_pos == (2.0, 0.0, 0.0) and nacelle.local_quat == mountpoint_quat((0.0, 1.0, 0.0))
    assert (nacelle.skel_pos, nacelle.skel_quat, nacelle.mounted_bone) == ((1.0, 0.0, 0.0), still, "Nacellel")
    assert base.local_pos == (0.0, 1.0, 7.0) and base.local_quat == still
    assert (base.skel_pos, base.mounted_bone) == ((0.0, 0.0, 5.0), "Saucer")
    assert saucer.skel_pos is None and skel.bones[1].local_pos == (1.0, 0.0, 0.0)


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_clips_start_from_the_skeleton_not_from_the_mountpoint():
    """The saucer flies from the skeleton's rest position to exactly the hull's mountpoint."""
    from STO_Blender.core.atrk import parse_atrk_bytes

    clip = "animation_library/space/ships/ship_fc3r/ship_fc3r_combine.atrk"
    vfs = StoVfs(PIGGS_DIR)
    try:
        path = next((p for p in vfs.atrk_paths if p.lower().endswith("ship_fc3r_combine.atrk")), clip)
        if not vfs.exists(path):
            pytest.skip("clip not in this install")
        cat = StoShipCatalog(vfs, StoMaterialResolver(vfs))
        mh = StoModelHeaders(vfs)
        cat.ensure_loaded()
        mh.ensure_loaded()
        _parts, _path, _raw, ov = _assemble_overridden_skel(vfs, cat, mh, "Ship_Fed_Fc3r_Type2")
        saucer = next(b for b in ov.bones if b.name.lower() == "saucer")
        track = next(t for t in parse_atrk_bytes(vfs.read_bytes(path)).tracks if t.bone_name.lower() == "saucer")
        end = [a + b for a, b in zip(saucer.skel_pos, track.pos_values[-1])]
        assert end == pytest.approx(saucer.local_pos, abs=0.1)
        assert abs(saucer.skel_pos[2] - saucer.local_pos[2]) > 200
    finally:
        vfs.close()


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_costume_skeletons_follow_the_game_tables():
    from STO_Blender.core.skeletons import load_costume_skeleton_map

    vfs = StoVfs(PIGGS_DIR)
    try:
        table = load_costume_skeleton_map(vfs)
        assert len(table) > 500 and all(p.lower().endswith(".skel") and vfs.exists(p) for p in table.values())
    finally:
        vfs.close()


def test_packed_string_list_counts():
    """A record's string count is a packed integer: fields of 1, 2, 4, 8 bits, each all ones to go on."""
    from test_zones import BitWriter

    from STO_Blender.core.cryptic_bin import PackedStructBin

    db = PackedStructBin.__new__(PackedStructBin)
    db._pss_ver, db._strs = 0, [f"s{i}" for i in range(40)]
    for count in (0, 1, 2, 3, 4, 5, 18, 19, 30):
        w = BitWriter()
        w.write(16, 16)  # where the list starts
        w.write_packed(count, 1)
        if count:
            w.write(3, 15)
        for _ in range(count - 1):
            w.write(1, 1)  # "the next string"
        w.write(0, 64)
        db._pss_data = w.bytes()
        assert db._decode_slice(0, len(db._pss_data) * 8) == [f"s{3 + i}" for i in range(count)], count
