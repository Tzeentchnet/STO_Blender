"""Live tests for NumPy-accelerated STO .mset model parsing."""

from __future__ import annotations

import random
import time

import numpy as np
import pytest

from STO_Blender.core.hogg import StoVfs, autodetect_piggs_dir
from STO_Blender.core.mset import parse_mset_bytes

PIGGS_DIR = autodetect_piggs_dir()


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_two_sided_triangles_get_their_own_vertices():
    from STO_Blender.core.mset import MsetLod, _split_back_faces

    tris = np.array([[0, 1, 2], [2, 1, 0], [1, 2, 0], [1, 2, 3]], dtype=np.int32)  # front, back, copy, other
    lod = MsetLod(0, 4, 4, tris, np.arange(12, dtype=np.float32).reshape(4, 3), uv0=np.zeros((4, 2), np.float32))
    _split_back_faces(lod)
    assert lod.vert_count == len(lod.verts) == len(lod.uv0) == 7
    assert lod.tris.tolist() == [[0, 1, 2], [4, 5, 6], [1, 2, 0], [1, 2, 3]]
    assert np.array_equal(lod.verts[4:], lod.verts[[2, 1, 0]])


def test_truncated_file_and_dependencies():
    from STO_Blender.core.mset import parse_mset_bytes

    if PIGGS_DIR is None:
        pytest.skip("STO Live piggs directory not present")
    vfs = StoVfs(PIGGS_DIR)
    try:
        data = vfs.read_bytes("Bin/Geobin/Cl/S/K/K/Geo_Ship_Klg_Kd1a_Hull_Type3.Mset")
    finally:
        vfs.close()
    whole = parse_mset_bytes(data)
    assert whole.truncated_lods == 0 and "Character_Library/Lod_Scales.Txt" in whole.dependencies
    assert all(d.startswith("Character_Library/") for d in whole.dependencies)
    assert parse_mset_bytes(data[: len(data) // 2]).truncated_lods > 0


def test_mset_diverse_models_and_stress():
    vfs = StoVfs(PIGGS_DIR)
    try:
        named_cases = [
            "bin/geobin/cl/s/F/F/Geo_Ship_Fed_Fe5s_Nacellelidname_Type3.mset",
            "Bin/Geobin/Ol/S/Geo_Ship_Fed_Fe5_Saucer_Type4_Object.Mset",
            "Bin/Geobin/Ol/T/Testtable.Mset",
            "Bin/Geobin/Ol/T/D/Tos_Ship_Create_01.Mset",
            "Bin/Geobin/Ol/F/P/Fx_Crate_Costume_Geo.Mset",
            "bin/geobin/cl/A/M/M_Head_Tos_Klingon_Kor_01.mset",
        ]
        random.seed(123)
        sample = named_cases + random.sample(vfs.mset_paths, 50)

        t0 = time.perf_counter()
        for path in sample:
            mset = parse_mset_bytes(vfs.read_bytes(path), convert_coords=True)
            assert len(mset.models) >= 1
            for mod in mset.models:
                for lod in mod.lods:
                    assert lod.vert_count > 0
                    assert lod.tri_count > 0
                    assert lod.verts.shape == (lod.vert_count, 3)
                    assert np.all(np.isfinite(lod.verts))
                    assert lod.tris.shape == (lod.tri_count, 3)
                    assert int(lod.tris.min()) >= 0
                    assert int(lod.tris.max()) < lod.vert_count
                    assert sum(s.tri_count for s in lod.subobjects) == lod.tri_count
                    for s in lod.subobjects:
                        assert 0 <= s.material_index < len(lod.materials)
                    if lod.norms is not None:
                        norms_len = np.linalg.norm(lod.norms, axis=1)
                        assert 0.90 < float(norms_len.mean()) < 1.10
        elapsed = time.perf_counter() - t0
        assert elapsed < 15.0

        # Verify saucer normal winding orientation in Blender Z-up space
        saucer = parse_mset_bytes(
            vfs.read_bytes("Bin/Geobin/Ol/S/Geo_Ship_Fed_Fe5_Saucer_Type4_Object.Mset"),
            convert_coords=True,
        )
        slod = saucer.models[0].lods[0]
        v0, v1, v2 = slod.verts[slod.tris[:, 0]], slod.verts[slod.tris[:, 1]], slod.verts[slod.tris[:, 2]]
        dots = np.sum(np.cross(v1 - v0, v2 - v0) * slod.norms[slod.tris[:, 0]], axis=1)
        assert np.sum(dots > 0) > np.sum(dots < 0) * 10

        # Verify multi-model, multi-subobject, multi-LOD, and rigged weights
        crate = parse_mset_bytes(vfs.read_bytes("Bin/Geobin/Ol/F/P/Fx_Crate_Costume_Geo.Mset"))
        assert len(crate.models) == 5

        table = parse_mset_bytes(vfs.read_bytes("Bin/Geobin/Ol/T/Testtable.Mset"))
        assert len(table.models[0].lods[0].subobjects) == 2
        assert len(table.models[0].lods[0].materials) == 2

        lod_model = parse_mset_bytes(vfs.read_bytes("Bin/Geobin/Cl/A/A/A/Geo_Eyes_Anteater_02.Mset"))
        assert len(lod_model.models[0].lods) >= 2
        assert lod_model.models[0].lods[0].tri_count > lod_model.models[0].lods[1].tri_count

        create_ship = parse_mset_bytes(vfs.read_bytes("Bin/Geobin/Ol/T/D/Tos_Ship_Create_01.Mset"))
        assert len(create_ship.models) == 3

        rigged = parse_mset_bytes(vfs.read_bytes("bin/geobin/cl/A/M/M_Head_Tos_Klingon_Kor_01.mset"))
        rlod = rigged.models[0].lods[0]
        assert rlod.weights is not None and rlod.mat_indices is not None
        assert np.allclose(rlod.weights.sum(axis=1), 1.0, atol=0.05)
    finally:
        vfs.close()
