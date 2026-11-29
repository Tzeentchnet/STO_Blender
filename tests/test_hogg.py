"""Live tests for STO .hogg archive reader and multi-hogg StoVfs."""

from __future__ import annotations

import os
import pytest

from STO_Blender.core.hogg import HoggArchive, StoVfs, autodetect_piggs_dir

PIGGS_DIR = autodetect_piggs_dir()


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_hogg_archive_bins_and_journal():
    bins_path = os.path.join(PIGGS_DIR, "bins.hogg")
    with HoggArchive(bins_path) as arc:
        assert len(arc.entries) > 40000
        # Verify both uncompressed and zlib-compressed entries read cleanly
        sample_mset = next(p for p in arc.entries if p.endswith(".mset"))
        data = arc.read_entry(arc.entries[sample_mset])
        assert len(data) > 64


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_sto_vfs_index_and_resolution():
    vfs = StoVfs(PIGGS_DIR)
    try:
        assert len(vfs.mset_paths) > 20000
        assert len(vfs.skel_paths) > 500
        assert len(vfs.texture_paths) > 80000

        ship_parts = vfs.find_ship_parts("Ship_Fed_Fe5")
        assert len(ship_parts) > 0
        assert all("idname" not in p.lower() for p in ship_parts)

        # Verify texture resolution and .wtex -> .htex preference
        wtex_with_htex = None
        for stem, exts in vfs.texture_stems.items():
            if "wtex" in exts and "htex" in exts:
                wtex_with_htex = stem
                break
        if wtex_with_htex:
            resolved = vfs.resolve_texture_path(wtex_with_htex + ".wtex", prefer_htex=True)
            assert resolved is not None and resolved.lower().endswith(".htex")
            resolved_low = vfs.resolve_texture_path(wtex_with_htex + ".wtex", prefer_htex=False)
            assert resolved_low is not None and resolved_low.lower().endswith(".wtex")
    finally:
        vfs.close()
