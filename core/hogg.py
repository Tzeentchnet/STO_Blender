"""Cryptic Engine .hogg (v10/v11) archive reader and multi-hogg Virtual File System."""

from __future__ import annotations

import hashlib
import io
import os
import struct
import threading
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Callable, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    from .index_cache import IndexCache

from .sto_install import (  # noqa: F401  (re-exported: callers import these from here)
    CANDIDATE_PIGGS_DIRS,
    StoInstall,
    autodetect_piggs_dir,
    find_sto_installs,
)

HOGG_MAGIC = 0xDEADF00D


class HoggChecksumError(ValueError):
    """An entry's data does not match the checksum stored in the archive's file list."""


def hogg_checksum(data: bytes) -> int:
    """The file-list checksum: the first 4 bytes of the MD5 of the *uncompressed* data, read little-endian."""
    return int.from_bytes(hashlib.md5(data).digest()[:4], "little")


@dataclass(slots=True)
class HoggEntry:
    """Metadata for a single file entry inside a .hogg archive."""

    archive_path: str
    path: str
    offset: int
    size: int
    unpacked_size: int
    flags: int
    timestamp: int  # Unix time (seconds) the file was written into the archive
    checksum: int  # see hogg_checksum()
    # Optional per-file header blob. For .wtex it is a copy of the texture's header (its first hdr_size bytes).
    header_data: bytes = b""

    @property
    def is_compressed(self) -> bool:
        return self.unpacked_size > 0


def _parse_datalist(blob: bytes) -> List[bytes]:
    if len(blob) < 8:
        return []
    _magic, count = struct.unpack_from("<II", blob, 0)
    entries: List[bytes] = []
    pos = 8
    blob_len = len(blob)
    for _ in range(count):
        if pos + 4 > blob_len:
            break
        (slen,) = struct.unpack_from("<I", blob, pos)
        pos += 4
        entries.append(blob[pos : pos + slen])
        pos += slen
    return entries


def _apply_datalist_journal(datalist: List[bytes], journal: bytes) -> None:
    if len(journal) < 12:
        return
    _jver, size1, size2 = struct.unpack_from("<III", journal, 0)
    if size1 == 0 or size1 != size2 or 12 + size1 > len(journal):
        return
    pos = 12
    end = 12 + size1
    while pos < end:
        act = journal[pos]
        pos += 1
        if act == 1:  # Add / replace entry
            if pos + 8 > end:
                break
            idx, slen = struct.unpack_from("<II", journal, pos)
            pos += 8
            val = journal[pos : pos + slen]
            pos += slen
            if idx >= len(datalist):
                datalist.extend([b""] * (idx - len(datalist) + 1))
            datalist[idx] = val
        elif act == 2:  # Remove entry
            if pos + 4 > end:
                break
            (idx,) = struct.unpack_from("<I", journal, pos)
            pos += 4
            if idx < len(datalist):
                datalist[idx] = b""
        else:
            break


class HoggArchive:
    """Lazy reader for a single Cryptic .hogg archive."""

    def __init__(
        self, filepath: str | Path, fileobj: Optional[BinaryIO] = None, *, verify_checksums: bool = False
    ) -> None:
        self.filepath = str(filepath)
        self.name = os.path.basename(self.filepath)
        self._lock = threading.Lock()
        self._fp = fileobj if fileobj is not None else open(self.filepath, "rb")
        self.entries: Dict[str, HoggEntry] = {}
        self.version = 0
        # True when the operation journal holds anything. Every shipped archive has an all-zero journal, so
        # data there probably means a write was interrupted and the index may not match the stored data.
        self.op_journal_pending = False
        # Check every read against the stored checksum and raise HoggChecksumError on a mismatch.
        self.verify_checksums = verify_checksums
        try:
            self._read_index()
        except BaseException:
            if fileobj is None:
                self._fp.close()
            raise

    @classmethod
    def from_bytes(cls, blob: bytes, name: str = "<memory>") -> "HoggArchive":
        """Open a .hogg held in memory (e.g. a zone's nested ``world_*_entries.hogg``)."""
        return cls(name, fileobj=io.BytesIO(blob))

    def _read_index(self) -> None:
        f = self._fp
        f.seek(0)
        hdr = f.read(24)
        if len(hdr) < 24:
            raise ValueError(f"Truncated HOGG header in {self.filepath}")
        magic, ver, op_j_sz, fl_sz, ea_sz, _unk, dl_j_sz = struct.unpack("<IHHIIII", hdr)
        if magic != HOGG_MAGIC:
            raise ValueError(f"Invalid HOGG magic {magic:#x} in {self.filepath}")
        if ver < 10:
            raise ValueError(f"Unsupported HOGG version {ver} in {self.filepath} (only v10 and later are known)")
        self.version = ver

        op_journal = f.read(op_j_sz)
        self.op_journal_pending = op_journal.count(0) != len(op_journal)
        dl_journal = f.read(dl_j_sz)
        fl_raw = f.read(fl_sz)
        ea_raw = f.read(ea_sz)

        n_fl = fl_sz // 32
        n_ea = ea_sz // 16
        if n_fl == 0 or n_ea == 0:
            return

        # Entry 0 holds the base DataList
        off0, sz0, _ts0, _cs0, _u4, _u5, ea0 = struct.unpack_from("<QIIIIII", fl_raw, 0)
        if ea0 >= n_ea or sz0 == 0:
            return
        _p0, _h0, unp0, _flg0 = struct.unpack_from("<IIII", ea_raw, ea0 * 16)
        f.seek(off0)
        dl_raw = f.read(sz0)
        if len(dl_raw) < sz0:
            raise ValueError(f"{self.filepath} is cut off: its list of file names is missing")
        if unp0 > 0:
            dl_raw = zlib.decompress(dl_raw)

        datalist = _parse_datalist(dl_raw)
        _apply_datalist_journal(datalist, dl_journal)
        dl_len = len(datalist)

        entries = self.entries
        for i in range(1, n_fl):
            off, sz, ts, cs, _u4, _u5, ea_id = struct.unpack_from("<QIIIIII", fl_raw, i * 32)
            if sz in (0, 0xFFFFFFFF) or ea_id >= n_ea:
                continue  # a free slot
            pid, hid, unp, flg = struct.unpack_from("<IIII", ea_raw, ea_id * 16)
            if pid >= dl_len or not datalist[pid]:
                continue
            orig_path = datalist[pid].rstrip(b"\x00").decode("utf-8", errors="ignore")
            if not orig_path:
                continue
            hdr_data = datalist[hid] if (hid != 0xFFFFFFFF and hid < dl_len) else b""
            norm = orig_path.replace("\\", "/").lower()
            entries[norm] = HoggEntry(
                archive_path=self.filepath,
                path=orig_path,
                offset=off,
                size=sz,
                unpacked_size=unp,
                flags=flg,
                timestamp=ts,
                checksum=cs,
                header_data=hdr_data,
            )

    def read_entry(self, entry: HoggEntry, verify: Optional[bool] = None) -> bytes:
        """Read and inflate an entry. ``verify`` (default: ``self.verify_checksums``) checks its checksum."""
        with self._lock:
            self._fp.seek(entry.offset)
            raw = self._fp.read(entry.size)
        data = zlib.decompress(raw) if entry.is_compressed else raw
        if self.verify_checksums if verify is None else verify:
            actual = hogg_checksum(data)
            if actual != entry.checksum:
                raise HoggChecksumError(
                    f"Checksum mismatch for {entry.path} in {self.name} "
                    f"(stored {entry.checksum:#010x}, data {actual:#010x})"
                )
        return data

    def verify_entry(self, entry: HoggEntry) -> bool:
        """True if the entry reads, inflates and matches its stored checksum."""
        try:
            self.read_entry(entry, verify=True)
        except (HoggChecksumError, zlib.error, OSError):
            return False
        return True

    def find_corrupt_entries(self, progress: Optional[Callable[[int, int], None]] = None) -> List[str]:
        """Read every entry and return the paths that fail to inflate or do not match their checksum.

        This reads the whole archive, so it takes about as long as copying the file.
        """
        bad: List[str] = []
        ordered = sorted(self.entries.values(), key=lambda e: e.offset)  # sequential disk access
        total = len(ordered)
        for i, entry in enumerate(ordered):
            if not self.verify_entry(entry):
                bad.append(entry.path)
            if progress is not None:
                progress(i + 1, total)
        return bad

    def close(self) -> None:
        with self._lock:
            if self._fp and not self._fp.closed:
                self._fp.close()

    def __enter__(self) -> "HoggArchive":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


def _archive_priority(filename: str) -> int:
    """Lower number = scanned earlier; higher number overrides on collisions."""
    low = filename.lower()
    if low == "texture.hogg":
        return 10
    if low == "texture2.hogg":
        return 20
    if low == "texture3.hogg":
        return 30
    if low == "bins.hogg":
        return 40
    if low == "data.hogg":
        return 50
    return 5


class StoVfs:
    """Unified Virtual File System across all .hogg files in an STO piggs directory."""

    def __init__(
        self,
        piggs_dir: str | Path,
        *,
        cache_dir: Optional[str | Path] = None,
        verify_checksums: bool = False,
    ) -> None:
        self.piggs_dir = str(piggs_dir)
        self.archives: Dict[str, HoggArchive] = {}
        # Archives that could not be opened: lowercase file name -> reason
        self.failed_archives: Dict[str, str] = {}
        self._verify_checksums = verify_checksums
        # On-disk cache for catalogs built from this VFS (None = disabled). See index_cache.py.
        self.index_cache: Optional["IndexCache"] = None
        # Normalized lowercase path -> (HoggArchive, HoggEntry)
        self.files: Dict[str, Tuple[HoggArchive, HoggEntry]] = {}
        # Stem indices for fast texture/skeleton/model resolution
        # stem_lower -> list of (ext_lower, norm_path)
        self.texture_stems: Dict[str, Dict[str, str]] = {}
        self.mset_paths: List[str] = []
        self.skel_paths: List[str] = []
        self.atrk_paths: List[str] = []
        self.texture_paths: List[str] = []
        self._load_all()
        if cache_dir is not None:
            from .index_cache import IndexCache  # noqa: PLC0415  (avoid an import cycle)

            self.index_cache = IndexCache.for_piggs_dir(cache_dir, self.piggs_dir)

    @property
    def verify_checksums(self) -> bool:
        """Check every read against the archive's stored checksum (raises HoggChecksumError on mismatch)."""
        return self._verify_checksums

    @verify_checksums.setter
    def verify_checksums(self, value: bool) -> None:
        self._verify_checksums = bool(value)
        for arc in self.archives.values():
            arc.verify_checksums = self._verify_checksums

    @property
    def archives_with_pending_journal(self) -> List[str]:
        """Archives whose operation journal is not empty (a write to them was probably interrupted)."""
        return sorted(name for name, arc in self.archives.items() if arc.op_journal_pending)

    def _load_all(self) -> None:
        if not os.path.isdir(self.piggs_dir):
            raise FileNotFoundError(f"STO piggs directory not found: {self.piggs_dir}")

        hogg_files = sorted(
            (f for f in os.listdir(self.piggs_dir) if f.lower().endswith(".hogg")),
            key=_archive_priority,
        )
        for fname in hogg_files:
            full = os.path.join(self.piggs_dir, fname)
            try:
                arc = HoggArchive(full, verify_checksums=self._verify_checksums)
            except Exception as exc:  # bad magic, unsupported version, I/O error: skip, but remember why
                self.failed_archives[fname.lower()] = str(exc)
                continue
            self.archives[fname.lower()] = arc
            for norm, entry in arc.entries.items():
                self.files[norm] = (arc, entry)

        # Build categorized lists and stem lookup
        msets: List[str] = []
        skels: List[str] = []
        atrks: List[str] = []
        textures: List[str] = []
        stems = self.texture_stems

        for norm, (_arc, entry) in self.files.items():
            if norm.endswith(".mset"):
                msets.append(entry.path)
            elif norm.endswith(".skel"):
                skels.append(entry.path)
            elif norm.endswith(".atrk"):
                atrks.append(entry.path)
            elif norm.endswith(".wtex") or norm.endswith(".htex"):
                textures.append(entry.path)
                base = norm.rsplit("/", 1)[-1]
                stem, ext = base.rsplit(".", 1)
                bucket = stems.get(stem)
                if bucket is None:
                    stems[stem] = {ext: norm}
                else:
                    bucket[ext] = norm

        msets.sort(key=str.lower)
        skels.sort(key=str.lower)
        atrks.sort(key=str.lower)
        textures.sort(key=str.lower)
        self.mset_paths = msets
        self.skel_paths = skels
        self.atrk_paths = atrks
        self.texture_paths = textures

    def exists(self, path: str) -> bool:
        return path.replace("\\", "/").lower() in self.files

    def get_entry(self, path: str) -> Optional[HoggEntry]:
        hit = self.files.get(path.replace("\\", "/").lower())
        return hit[1] if hit else None

    def read_bytes(self, path: str) -> bytes:
        norm = path.replace("\\", "/").lower()
        hit = self.files.get(norm)
        if hit is None:
            raise FileNotFoundError(f"Asset not found in STO VFS: {path}")
        arc, entry = hit
        return arc.read_entry(entry)

    def resolve_texture_path(self, name_or_stem: str, prefer_htex: bool = True) -> Optional[str]:
        """Resolve a texture path or stem to an archive path, optionally upgrading .wtex -> .htex."""
        clean = name_or_stem.strip().replace("\\", "/").lower()
        if not clean:
            return None

        # Exact path lookup first
        if clean in self.files:
            stem = clean.rsplit("/", 1)[-1].rsplit(".", 1)[0]
            if prefer_htex and clean.endswith(".wtex"):
                bucket = self.texture_stems.get(stem)
                if bucket and "htex" in bucket:
                    return self.files[bucket["htex"]][1].path
            return self.files[clean][1].path

        # Stem lookup (strip extension or path)
        base = clean.rsplit("/", 1)[-1]
        if "." in base:
            stem = base.rsplit(".", 1)[0]
        else:
            stem = base

        bucket = self.texture_stems.get(stem)
        if not bucket:
            return None
        if prefer_htex and "htex" in bucket:
            return self.files[bucket["htex"]][1].path
        if "wtex" in bucket:
            return self.files[bucket["wtex"]][1].path
        if "htex" in bucket:
            return self.files[bucket["htex"]][1].path
        return None

    def search_msets(self, query: str = "", category: str = "ALL", limit: int = 500) -> List[str]:
        q = query.strip().lower()
        out: List[str] = []
        for path in self.mset_paths:
            low = path.lower()
            if category == "SHIPS":
                if "ship" not in low:
                    continue
            elif category == "CHARACTERS":
                if not ("/cl/" in low and "ship" not in low and ("head" in low or "torso" in low or "body" in low or "hair" in low or "arm" in low or "leg" in low or "costume" in low or "m_" in low or "f_" in low)):
                    continue
            elif category == "WEAPONS":
                if not ("wep" in low or "weapon" in low or "gun" in low or "rifle" in low or "pistol" in low or "sword" in low or "batleth" in low):
                    continue
            elif category == "PROPS":
                if "ship" in low or "/maps/" in low:
                    continue
            if q and q not in low:
                continue
            out.append(path)
            if limit > 0 and len(out) >= limit:
                break
        return out

    def search_atrks(self, query: str = "", category: str = "ALL", limit: int = 500) -> List[str]:
        q = query.strip().lower()
        out: List[str] = []
        for path in self.atrk_paths:
            low = path.replace("\\", "/").lower()
            if category == "SHIPS":
                if "space/ships/" not in low and "/ship_" not in low:
                    continue
            if q and q not in low:
                continue
            out.append(path)
            if limit > 0 and len(out) >= limit:
                break
        return out

    def find_ship_parts(self, ship_prefix: str, include_decals: bool = False) -> List[str]:
        """Find all ship .mset parts matching a ship prefix (e.g. 'Ship_Fed_Fe5')."""
        q = ship_prefix.strip().lower()
        if not q:
            return []
        parts: List[str] = []
        for path in self.mset_paths:
            low = path.lower()
            if q not in low:
                continue
            if not include_decals and any(tag in low for tag in ("idname", "idnumber", "decal", "winpods")):
                continue
            parts.append(path)
        return parts

    def close(self) -> None:
        for arc in self.archives.values():
            arc.close()
        self.archives.clear()
