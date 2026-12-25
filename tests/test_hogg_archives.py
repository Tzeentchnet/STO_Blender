"""Offline tests for HOGG checksums and journals, install discovery and the catalog disk cache."""

from __future__ import annotations

import hashlib
import os
import struct
import zlib
from pathlib import Path
from typing import Dict, List, Tuple

import pytest

from STO_Blender.core import index_cache, sto_install
from STO_Blender.core.hogg import HoggArchive, HoggChecksumError, StoVfs, hogg_checksum
from STO_Blender.core.index_cache import IndexCache, restore_catalog_state, save_catalog_state


# --------------------------------------------------------------------------- synthetic archives


def build_hogg(
    files: Dict[str, bytes],
    *,
    version: int = 10,
    compress: Tuple[str, ...] = (),
    op_journal: bytes = b"\0" * 1024,
    bad_checksum: Tuple[str, ...] = (),
) -> bytes:
    """A minimal v10 .hogg: header, journals, file list, EA list, then DataList and file data."""
    paths = list(files)
    datalist = struct.pack("<II", 0, len(paths)) + b"".join(
        struct.pack("<I", len(p.encode()) + 1) + p.encode() + b"\0" for p in paths
    )
    blobs: List[Tuple[bytes, int, int]] = [(datalist, 0, 0)]  # (stored, unpacked_size, checksum)
    for p in paths:
        data = files[p]
        stored = zlib.compress(data) if p in compress else data
        cs = hogg_checksum(data) ^ (0xFFFFFFFF if p in bad_checksum else 0)
        blobs.append((stored, len(data) if p in compress else 0, cs))

    n = len(blobs)
    header_size = 24 + len(op_journal)
    data_start = header_size + n * 32 + n * 16
    fl = b""
    ea = b""
    data = b""
    for i, (stored, unpacked, cs) in enumerate(blobs):
        fl += struct.pack("<QIIIIII", data_start + len(data), len(stored), 1_500_000_000, cs, 0, 0, i)
        path_id = 0xFFFFFFFF if i == 0 else i - 1
        ea += struct.pack("<IIII", path_id, 0xFFFFFFFF, unpacked, 0)
        data += stored
    hdr = struct.pack("<IHHIIII", 0xDEADF00D, version, len(op_journal), len(fl), len(ea), 0, 0)
    return hdr + op_journal + fl + ea + data


FILES = {
    "Bin/One.Bin": b"first file " * 20,
    "Texture_Library/A/B.Wtex": b"\x10\x00\x00\x00" + b"texture payload" * 50,
}


def test_checksum_is_md5_prefix():
    data = b"hello hogg"
    assert hogg_checksum(data) == int.from_bytes(hashlib.md5(data).digest()[:4], "little")


def test_reads_and_verifies_raw_and_compressed_entries():
    arc = HoggArchive.from_bytes(build_hogg(FILES, compress=("Texture_Library/A/B.Wtex",)))
    assert arc.version == 10
    assert not arc.op_journal_pending
    arc.verify_checksums = True
    for path, data in FILES.items():
        entry = arc.entries[path.lower()]
        assert arc.read_entry(entry) == data
        assert arc.verify_entry(entry)
    assert arc.find_corrupt_entries() == []


def test_free_slots_are_not_entries():
    blob = bytearray(build_hogg(FILES))
    struct.pack_into("<I", blob, 24 + 1024 + 32 + 8, 0xFFFFFFFF)  # the size of the first file's slot
    arc = HoggArchive.from_bytes(bytes(blob))
    assert list(arc.entries) == ["texture_library/a/b.wtex"]
    assert arc.find_corrupt_entries() == []


def test_cut_off_archive_is_an_error_not_an_empty_archive():
    blob = build_hogg(FILES)
    (names_at,) = struct.unpack_from("<Q", blob, 24 + 1024)  # the first slot holds the file names
    with pytest.raises(ValueError, match="cut off"):
        HoggArchive.from_bytes(blob[: names_at + 4])


def test_checksum_mismatch_is_reported():
    arc = HoggArchive.from_bytes(build_hogg(FILES, bad_checksum=("Bin/One.Bin",)))
    entry = arc.entries["bin/one.bin"]
    assert arc.read_entry(entry) == FILES["Bin/One.Bin"]  # verification is off by default
    with pytest.raises(HoggChecksumError):
        arc.read_entry(entry, verify=True)
    assert not arc.verify_entry(entry)
    seen: List[Tuple[int, int]] = []
    assert arc.find_corrupt_entries(progress=lambda i, n: seen.append((i, n))) == ["Bin/One.Bin"]
    assert seen[-1] == (2, 2)


def test_corrupt_compressed_data_fails_verification():
    blob = bytearray(build_hogg(FILES, compress=("Bin/One.Bin",)))
    arc = HoggArchive.from_bytes(bytes(blob))
    entry = arc.entries["bin/one.bin"]
    blob[entry.offset + 4 : entry.offset + 8] = b"\xff\xff\xff\xff"
    assert not HoggArchive.from_bytes(bytes(blob)).verify_entry(entry)


def test_pending_operation_journal_is_flagged():
    op = bytearray(1024)
    op[10] = 1
    assert HoggArchive.from_bytes(build_hogg(FILES, op_journal=bytes(op))).op_journal_pending


def test_old_versions_are_rejected_with_a_reason(tmp_path: Path):
    with pytest.raises(ValueError, match="Unsupported HOGG version 9"):
        HoggArchive.from_bytes(build_hogg(FILES, version=9))

    (tmp_path / "bins.hogg").write_bytes(build_hogg(FILES))
    (tmp_path / "old.hogg").write_bytes(build_hogg({"x.txt": b"x"}, version=9))
    vfs = StoVfs(tmp_path, verify_checksums=True)
    try:
        assert set(vfs.archives) == {"bins.hogg"}
        assert "Unsupported HOGG version 9" in vfs.failed_archives["old.hogg"]
        assert vfs.archives["bins.hogg"].verify_checksums
        vfs.verify_checksums = False
        assert not vfs.archives["bins.hogg"].verify_checksums
        assert vfs.archives_with_pending_journal == []
    finally:
        vfs.close()


# --------------------------------------------------------------------------- install discovery


def test_parse_vdf_current_and_old_library_formats(tmp_path: Path):
    steam = tmp_path / "Steam"
    (steam / "steamapps").mkdir(parents=True)
    (steam / "steamapps" / "libraryfolders.vdf").write_text(
        '"libraryfolders"\n{\n\t"0"\n\t{\n\t\t"path"\t\t"D:\\\\Steam"\n\t\t"apps"\n\t\t{\n\t\t\t"9900"\t"1"\n\t\t}\n'
        '\t}\n\t"1"\n\t{\n\t\t"path"\t\t"E:\\\\Library \\"Two\\""\n\t}\n}\n'
    )
    assert sto_install.steam_library_paths(str(steam)) == [str(steam), "D:\\Steam", 'E:\\Library "Two"']

    (steam / "steamapps" / "libraryfolders.vdf").write_text(
        '"LibraryFolders"\n{\n\t"TimeNextStatsReport"\t"1"\n\t"1"\t"F:\\\\Games\\\\Steam"\n}\n'
    )
    assert sto_install.steam_library_paths(str(steam)) == [str(steam), "F:\\Games\\Steam"]


def _make_shard(root: Path, shard: str) -> Path:
    piggs = root / "Star Trek Online" / shard / "piggs"
    piggs.mkdir(parents=True)
    (piggs / "bins.hogg").write_bytes(b"")
    return piggs


def test_finds_shards_under_a_steam_library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    lib = tmp_path / "Lib"
    app = lib / "steamapps" / "common" / "STO Custom"
    tribble = _make_shard(app, "Playtest")
    live = _make_shard(app, "Live")
    (lib / "steamapps" / "appmanifest_9900.acf").write_text(
        '"AppState"\n{\n\t"appid"\t"9900"\n\t"installdir"\t"STO Custom"\n}\n'
    )
    steam = tmp_path / "Steam"
    (steam / "steamapps").mkdir(parents=True)
    (steam / "steamapps" / "libraryfolders.vdf").write_text(
        f'"libraryfolders"\n{{\n\t"0"\n\t{{\n\t\t"path"\t"{str(lib).replace(chr(92), chr(92) * 2)}"\n\t}}\n}}\n'
    )
    monkeypatch.setattr(sto_install, "CANDIDATE_PIGGS_DIRS", ())
    monkeypatch.setattr(sto_install, "_steam_roots", lambda: [str(steam)])
    monkeypatch.setattr(sto_install, "_launcher_registry_dirs", lambda: [])
    monkeypatch.setattr(sto_install, "_existing_drives", lambda: [])

    installs = sto_install.find_sto_installs()
    assert [(i.piggs_dir, i.shard, i.source) for i in installs] == [
        (str(live), "Live", "Steam library"),
        (str(tribble), "Playtest", "Steam library"),
    ]
    assert sto_install.autodetect_piggs_dir() == str(live)
    assert sto_install.autodetect_piggs_dir("playtest") == str(tribble)


def test_piggs_dirs_under_accepts_shard_and_piggs_folders(tmp_path: Path):
    piggs = _make_shard(tmp_path, "Live")
    assert sto_install.piggs_dirs_under(str(piggs)) == [(str(piggs), "Live")]
    assert sto_install.piggs_dirs_under(str(piggs.parent)) == [(str(piggs), "Live")]
    assert sto_install.piggs_dirs_under(str(tmp_path / "missing")) == []


def test_required_only_installs_are_recognized(tmp_path: Path):
    piggs = _make_shard(tmp_path, "Live")
    assert sto_install.patch_trivia(str(piggs)) == {}
    assert not sto_install.is_required_only_install(str(piggs))

    patch = piggs.parent / ".patch"
    patch.mkdir()
    trivia = patch / "patch_trivia.txt"
    trivia.write_text(
        "Trivia PatchProject StarTrekClient\n"
        "Trivia PatchName ST.374.20261101a.22\n"
        'Trivia PatchTimeReadable "2026-11-30 12:26:28"\n'
        "Trivia PatchComplete RequiredOnly\n"
    )
    info = sto_install.patch_trivia(str(piggs))
    assert info["PatchName"] == "ST.374.20261101a.22"
    assert info["PatchTimeReadable"] == "2026-11-30 12:26:28"
    assert sto_install.is_required_only_install(str(piggs))

    trivia.write_text("Trivia PatchComplete Full\n")
    assert not sto_install.is_required_only_install(str(piggs))


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (r'"C:\Games\Star Trek Online\GameClient.exe",0', r"C:\Games\Star Trek Online"),
        (r"C:\Games\Star Trek Online\unins000.exe /SILENT", r"C:\Games\Star Trek Online"),
        ("C:\\Games\\Star Trek Online\\", r"C:\Games\Star Trek Online"),
    ],
)
def test_registry_values_become_folders(value: str, expected: str):
    assert sto_install._strip_exe(value) == os.path.normpath(expected)


# --------------------------------------------------------------------------- catalog cache


def _piggs(tmp_path: Path) -> Path:
    piggs = tmp_path / "piggs"
    piggs.mkdir()
    (piggs / "bins.hogg").write_bytes(build_hogg(FILES))
    return piggs


def test_cache_round_trip_and_invalidation(tmp_path: Path):
    piggs = _piggs(tmp_path)
    cache = IndexCache.for_piggs_dir(tmp_path / "cache", piggs)
    assert cache is not None and cache.load("ships") is None
    assert cache.store("ships", {"a": [1, 2, 3]})
    assert IndexCache.for_piggs_dir(tmp_path / "cache", piggs).load("ships") == {"a": [1, 2, 3]}

    # A game patch (archive size/mtime change) invalidates the cache.
    with open(piggs / "bins.hogg", "ab") as fh:
        fh.write(b"\0")
    assert IndexCache.for_piggs_dir(tmp_path / "cache", piggs).load("ships") is None

    # So does a code change.
    stale = IndexCache(cache.directory, (index_cache.CACHE_FORMAT, "other code", *cache.key[2:]))
    assert stale.load("ships") is None

    # A truncated file is a miss, not an error.
    fresh = IndexCache.for_piggs_dir(tmp_path / "cache", piggs)
    fresh.store("ships", list(range(1000)))
    path = fresh.directory / "ships.pickle"
    path.write_bytes(path.read_bytes()[:-10])
    assert fresh.load("ships") is None

    index_cache.clear_cache_dir(tmp_path / "cache")
    assert not fresh.directory.exists()


class _Catalog:
    def __init__(self, vfs: StoVfs) -> None:
        self.vfs = vfs
        self.resolver = object()
        self._player_costumes = None
        self._loaded = False
        self.items: List[str] = []
        self._scratch: Dict[str, int] = {}


def test_catalog_state_restores_only_built_fields(tmp_path: Path):
    piggs = _piggs(tmp_path)
    vfs = StoVfs(piggs, cache_dir=tmp_path / "cache")
    try:
        built = _Catalog(vfs)
        built.items = ["a", "b"]
        built._scratch = {"x": 1}
        save_catalog_state(built, "demo", transient=("_scratch",))

        fresh = _Catalog(vfs)
        resolver = fresh.resolver
        assert restore_catalog_state(fresh, "demo", transient=("_scratch",))
        assert fresh.items == ["a", "b"]
        assert fresh._scratch == {}  # transient: not stored
        assert fresh.resolver is resolver  # shared references are never replaced

        fresh.extra = 1  # a new attribute means the stored state no longer fits the class
        assert not restore_catalog_state(fresh, "demo", transient=("_scratch",))
    finally:
        vfs.close()


def test_no_cache_dir_means_no_caching(tmp_path: Path):
    vfs = StoVfs(_piggs(tmp_path))
    try:
        assert vfs.index_cache is None
        cat = _Catalog(vfs)
        save_catalog_state(cat, "demo")
        assert not restore_catalog_state(cat, "demo")
    finally:
        vfs.close()
