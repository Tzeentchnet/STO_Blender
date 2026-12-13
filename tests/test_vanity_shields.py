"""Vanity shield swaps read from Dynfx.Bin string lists: detection, merging, labels and bone matching."""

from __future__ import annotations

import pytest

from STO_Blender.core.hogg import StoVfs, autodetect_piggs_dir
from STO_Blender.core.vanity_shields import (
    _KNOWN_LABELS,
    costume_bone_key,
    find_vanity_shields,
    fx_label,
    shield_covers_bone,
)

PIGGS_DIR = autodetect_piggs_dir()

_BONES = ["Shipwidefx", "Nacellel", "Naceller", "Missionpod", "Saucer", "Hull", "Stanchionc"]
_RECORDS = {
    # The usual pair: the Cfx starts the C1 child, which holds the swap.
    "Cfx_Lbfx_Cb32_Borg_Vanity_Shield_Materialswap": ["Start", "C1_Lbfx_Cb32_Borg_Vanity_Shield_Materialswap", "Shipwidefx", "Cloak", "Killshieldswap", "Decloak", "Kill"],
    "C1_Lbfx_Cb32_Borg_Vanity_Shield_Materialswap": ["Start", "Ship_Brg_Typeh3", *_BONES, "Killshieldswap", "Kill"],
    # Two items with one look merge; the dedicated "Materialswap" FX leads.
    "C1_Rep_Und_Shieldfx_Materialswap": ["Start", "Ship_Prt_Antiundine_Type1", *_BONES, "Killshieldswap", "Kill"],
    "Cfx_Ship_Loot_Shieldfx_Antiundine": ["Start", "Ship_Prt_Antiundine_Type1", *_BONES],
    # An unknown item: labelled from its FX name.
    "Cfx_Ship_Bre_Loot_Shieldfx_Materialswap": ["Start", "Ship_Brn_Type2", *_BONES, "Nacellelaa"],
    # Not vanity shields: a combat overlay, a test record, a non-shield FX, a record without hull bones.
    "C1_Ship_Hir_Shielddestabalizer_Proc": ["Start", "Feedback_Shield", *_BONES],
    "C1_Ship_Loot_Shieldfx_Test": ["Start", "Ship_Prt_Dsc_Rep_Overlay", *_BONES],
    "C1_Ship_Cp_Cb32_Nanite_Torpedo_Drone": ["Start", "Ship_Prt_Brg_Overlay", *_BONES],
    "Cfx_Gen_Ship_Tachyon_Shield_Materialswap": ["Start", "Ship_Fx_Glow", "Shipwidefx", "Missionpodglow"],
}
_MATERIALS = {"ship_brg_typeh3", "ship_prt_antiundine_type1", "ship_brn_type2", "feedback_shield",
              "ship_prt_dsc_rep_overlay", "ship_prt_brg_overlay", "ship_fx_glow"}


def _find():
    return find_vanity_shields(
        _RECORDS,
        lambda n: [n, f"Dyn/Fx/{n}.Dfx"] + _RECORDS[n],
        lambda m: m.lower() in _MATERIALS,
    )


def test_vanity_shields_found_merged_and_labelled():
    shields = {s.material: s for s in _find()}
    assert set(shields) == {"Ship_Brg_Typeh3", "Ship_Prt_Antiundine_Type1", "Ship_Brn_Type2"}

    borg = shields["Ship_Brg_Typeh3"]
    assert borg.shield_id == "C1_Lbfx_Cb32_Borg_Vanity_Shield_Materialswap"
    assert borg.label == "Borg Vanity Shield"
    assert borg.bones == frozenset({"nacellel", "naceller", "missionpod", "saucer", "hull", "stanchionc"})

    undine = shields["Ship_Prt_Antiundine_Type1"]
    assert undine.fx_names == ("C1_Rep_Und_Shieldfx_Materialswap", "Cfx_Ship_Loot_Shieldfx_Antiundine")
    assert undine.label == "Counter-Command Covariant Shield Array"

    breen = shields["Ship_Brn_Type2"]
    assert breen.label == "Dielectric Oscillation Resilient Shields"
    assert "nacellelaa" in breen.bones


def test_fx_labels():
    assert fx_label("C1_Rep_Iconian_Ship_Shieldfx_T6_Materialswap") == "Reputation Iconian T6 Shield"
    assert fx_label("C1_Lbfx_Cb26_Ship_Baj_Int_Vanity_Item_Shieldfx_Materialswap") == "Bajoran Intel Vanity Shield (Lockbox 26)"
    assert fx_label("C1_Cryptic20_Vanity_Shield_Materialswap") == "Cryptic20 Vanity Shield"


def test_costume_bones_match_without_ship_prefix():
    (borg,) = [s for s in _find() if s.material == "Ship_Brg_Typeh3"]
    assert costume_bone_key("Fc4_Saucer") == "saucer"
    assert costume_bone_key("Hull") == "hull"
    assert shield_covers_bone(borg, "Fc4_Saucer")
    assert shield_covers_bone(borg, "Aetd1_Stanchionc")
    # Window pods, decals and glass keep their own materials.
    for bone in ("Fc4_Saucerwinpods", "Fc4_Hulldecal", "Aetd1_Sauceraa", ""):
        assert not shield_covers_bone(borg, bone)


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_live_vanity_shields():
    from STO_Blender.core.materials import StoMaterialResolver
    from STO_Blender.core.ships import StoShipCatalog

    vfs = StoVfs(PIGGS_DIR)
    resolver = StoMaterialResolver(vfs)
    cat = StoShipCatalog(vfs, resolver)
    shields = cat.vanity_shields()
    assert len(shields) >= 70
    by_mat = {s.material.lower(): s for s in shields}
    niners = by_mat["ship_mat_baseball_niners"]
    assert niners.label == 'Baseball Vanity Shield: Deep Space "Niners"'
    assert {"hull", "saucer", "nacellel", "naceller"} <= niners.bones
    assert cat.get_vanity_shield(niners.shield_id) is niners
    # Every shield the client ships has a hand-checked name, and no two share one.
    assert all(m in _KNOWN_LABELS for m in by_mat), sorted(set(by_mat) - set(_KNOWN_LABELS))
    assert len({s.label for s in shields}) == len(shields)
    assert cat.get_vanity_shield("Cfx_Ship_Loot_Shieldfx_Antiundine") is by_mat["ship_prt_antiundine_type1"]
    # Combat overlays and damage FX use the same mechanism but are no vanity shields.
    assert not any(m.startswith(("fx_", "mfx_")) or "damage" in m for m in by_mat)
    # Every shield's material resolves to textures.
    for s in shields:
        assert resolver.resolve_material(s.material).diffuse, s.material
