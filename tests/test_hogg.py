"""Live tests for STO .hogg archive reader and multi-hogg StoVfs."""

from __future__ import annotations

import os
import pytest

from STO_Blender.core.hogg import HoggArchive, StoVfs, autodetect_piggs_dir
from STO_Blender.core.sto_install import is_required_only_install

PIGGS_DIR = autodetect_piggs_dir()


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_hogg_archive_bins_and_journal():
    bins_path = os.path.join(PIGGS_DIR, "bins.hogg")
    with HoggArchive(bins_path) as arc:
        # A launcher install of only the required files lacks most map bins (about 37k entries, not 57k).
        assert len(arc.entries) > (30000 if is_required_only_install(PIGGS_DIR) else 40000)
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


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_live_checksums_journals_and_wtex_headers():
    import random

    with HoggArchive(os.path.join(PIGGS_DIR, "texture.hogg")) as arc:
        assert arc.version == 10 and not arc.op_journal_pending
        sample = random.Random(7).sample(sorted(arc.entries.values(), key=lambda e: e.path), 60)
        assert any(e.is_compressed for e in sample) and any(not e.is_compressed for e in sample)
        for entry in sample:
            data = arc.read_entry(entry, verify=True)  # raises HoggChecksumError on mismatch
            if entry.header_data:  # the .wtex header is duplicated as the entry's header blob
                assert data.startswith(entry.header_data)


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_catalogs_restored_from_cache_match_a_fresh_build(tmp_path):
    from STO_Blender.core.characters import StoCharacterCatalog
    from STO_Blender.core.materials import StoMaterialResolver
    from STO_Blender.core.ships import StoShipCatalog

    def build():
        vfs = StoVfs(PIGGS_DIR, cache_dir=tmp_path)
        resolver = StoMaterialResolver(vfs)
        ships = StoShipCatalog(vfs, resolver)
        ships.ensure_loaded()
        chars = StoCharacterCatalog(vfs, resolver, player_costumes=ships._player_costumes)
        chars.ensure_loaded()
        return vfs, ships, chars

    vfs1, ships1, chars1 = build()
    vfs1.close()
    assert (vfs1.index_cache.directory / "ships.pickle").is_file()
    assert (vfs1.index_cache.directory / "characters.pickle").is_file()

    vfs2, ships2, chars2 = build()
    try:
        assert ships2.retail_ships == ships1.retail_ships
        assert ships2.ship_kits == ships1.ship_kits
        assert chars2.characters == chars1.characters
        assert ships2._player_costumes is not None
        # The restored catalogs still resolve parts (they need the shared, non-cached state).
        entry = chars2.characters[0]
        parts, skel = chars2.resolve_character_parts(entry)
        assert parts and skel
        ship_parts, _ship_skel = ships2.resolve_retail_ship_parts(ships2.retail_ships[0])
        assert ship_parts
    finally:
        vfs2.close()
