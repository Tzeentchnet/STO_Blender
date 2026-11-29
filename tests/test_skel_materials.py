"""Live tests for STO .skel skeleton parsing and Materials.Bin resolution."""

from __future__ import annotations

import math

import pytest

from STO_Blender.core.hogg import StoVfs, autodetect_piggs_dir
from STO_Blender.core.materials import StoMaterialResolver
from STO_Blender.core.skel import parse_skel_bytes

PIGGS_DIR = autodetect_piggs_dir()


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_all_skeletons_parse_cleanly():
    vfs = StoVfs(PIGGS_DIR)
    try:
        assert len(vfs.skel_paths) > 700
        for sk_path in vfs.skel_paths:
            skel = parse_skel_bytes(vfs.read_bytes(sk_path))
            assert len(skel.bones) > 0
            assert skel.bones[0].parent_index == -1
            for b in skel.bones:
                assert -1 <= b.parent_index < b.index
                qnorm = math.sqrt(sum(c * c for c in b.local_quat))
                assert 0.9 < qnorm < 1.1
    finally:
        vfs.close()


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_materials_bin_resolution():
    vfs = StoVfs(PIGGS_DIR)
    try:
        resolver = StoMaterialResolver(vfs)
        resolver.ensure_loaded()
        assert len(resolver._mat_index) > 5000

        tset = resolver.resolve_material("Ship_Fed_Nacelle_Glass_26c")
        assert tset.diffuse is not None
        assert tset.normal is not None
        assert tset.specular is not None

        # Ba'ul Sentry material resolves all 4 channels
        baud = resolver.resolve_material("Ship_Mat_Bau_Baud1_Type1")
        assert baud.diffuse and "ship_mat_bau_baud1_type1_d" in baud.diffuse.lower()
        assert baud.normal and "ship_mat_bau_baud1_type1_nx" in baud.normal.lower()
        assert baud.specular and "ship_mat_bau_baud1_type1_s" in baud.specular.lower()
        assert baud.glow and "ship_mat_bau_baud1_type1_l" in baud.glow.lower()
        assert baud.alpha is None
        assert not baud.is_transparent
    finally:
        vfs.close()


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_baud1b_skeleton_hierarchy():
    vfs = StoVfs(PIGGS_DIR)
    try:
        sp = "animation_library/skeletons/Space/ships/Ship_Baud1b/Ship_Baud1b_Skeleton.Skel"
        skel = parse_skel_bytes(vfs.read_bytes(sp))
        by_name = {b.name.lower(): b for b in skel.bones}
        parent_of = lambda bn: skel.bones[by_name[bn.lower()].parent_index].name.lower()

        assert parent_of("basesaucer") == "hull"
        assert parent_of("saucer") == "basesaucer"
        assert parent_of("basemissionpod") == "hull"
        assert parent_of("missionpod") == "basemissionpod"
        assert parent_of("basestanchionlt") == "hull"
        assert parent_of("stanchionlt") == "basestanchionlt"
        assert parent_of("basestanchionlt2") == "stanchionlt"
        assert parent_of("stanchionlt2") == "basestanchionlt2"
        assert parent_of("basenacellel") == "missionpod"
        assert parent_of("nacellel") == "basenacellel"
        assert parent_of("basenacellel2") == "nacellel"
        assert parent_of("nacellel2") == "basenacellel2"
    finally:
        vfs.close()
