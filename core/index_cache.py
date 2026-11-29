"""On-disk cache for the catalogs built from an STO install (ships, characters, props).

Building the catalogs reads and cross-references several large ``Bin/*.Bin`` databases and takes several
seconds (most of it in the character and prop catalogs). Their finished state is pickled to
``<cache_dir>/<install hash>/<section>.pickle`` and reused while the cache key still matches.

The key combines:

* ``CACHE_FORMAT``, bumped by hand if the file layout here changes;
* a fingerprint of every ``core/*.py`` source file, so any parser or catalog change rebuilds the cache;
* the piggs folder and the name, size and modification time of every ``*.hogg`` in it, so a game patch
  rebuilds the cache.

The archive index itself (``StoVfs.files``) is not cached: it is rebuilt from the archives in well under a
second, and a pickled copy would be larger than 70 MB and save less than 0.3 s.

Cache files are pickles, so they are only ever read from the user's own cache folder.
"""

from __future__ import annotations

import hashlib
import os
import pickle
import shutil
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Optional, Tuple

CACHE_FORMAT = 1

_CORE_DIR = Path(__file__).resolve().parent


def default_cache_dir() -> Path:
    """A per-user cache folder for when Blender's extension folder is not available."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
        return Path(base) / "STO_Blender" / "cache"
    if sys.platform == "darwin":
        return Path(os.path.expanduser("~/Library/Caches/STO_Blender"))
    base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return Path(base) / "sto_blender"


@lru_cache(maxsize=1)
def code_fingerprint() -> str:
    """Hash of the core package's sources: any code change invalidates every cache entry."""
    h = hashlib.sha1()
    for path in sorted(_CORE_DIR.glob("*.py")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def archive_signature(piggs_dir: str | Path) -> Tuple[Tuple[str, int, int], ...]:
    """``(name, size, mtime_ns)`` of every ``*.hogg`` in the folder, sorted by name."""
    out = []
    with os.scandir(piggs_dir) as it:
        for e in it:
            if e.is_file() and e.name.lower().endswith(".hogg"):
                st = e.stat()
                out.append((e.name.lower(), st.st_size, st.st_mtime_ns))
    out.sort()
    return tuple(out)


def _install_id(piggs_dir: str | Path) -> str:
    norm = os.path.normcase(os.path.realpath(str(piggs_dir)))
    return hashlib.sha1(norm.encode("utf-8", "surrogatepass")).hexdigest()[:16]


class IndexCache:
    """Pickled sections for one piggs folder, valid while ``key`` matches."""

    def __init__(self, directory: str | Path, key: Tuple[Any, ...]) -> None:
        self.directory = Path(directory)
        self.key = key

    @classmethod
    def for_piggs_dir(cls, cache_dir: str | Path, piggs_dir: str | Path) -> Optional["IndexCache"]:
        try:
            sig = archive_signature(piggs_dir)
        except OSError:
            return None
        key = (CACHE_FORMAT, code_fingerprint(), os.path.normcase(os.path.realpath(str(piggs_dir))), sig)
        return cls(Path(cache_dir) / _install_id(piggs_dir), key)

    def _path(self, section: str) -> Path:
        return self.directory / f"{section}.pickle"

    def load(self, section: str) -> Optional[Any]:
        """The stored payload, or None if missing, stale or unreadable."""
        path = self._path(section)
        try:
            with open(path, "rb") as fh:
                if pickle.load(fh) != self.key:  # header first: a stale file is not unpickled further
                    return None
                return pickle.load(fh)
        except FileNotFoundError:
            return None
        except Exception:  # truncated, written by another version, class renamed, ...
            return None

    def store(self, section: str, payload: Any) -> bool:
        """Write a payload atomically. Failures (read-only folder, disk full) are ignored."""
        path = self._path(section)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            with open(tmp, "wb") as fh:
                pickle.dump(self.key, fh, protocol=pickle.HIGHEST_PROTOCOL)
                pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, path)
            return True
        except Exception:
            try:
                tmp.unlink()
            except OSError:
                pass
            return False

    def clear(self) -> None:
        shutil.rmtree(self.directory, ignore_errors=True)


def clear_cache_dir(cache_dir: str | Path) -> None:
    """Delete every cached install under ``cache_dir``."""
    root = Path(cache_dir)
    if not root.is_dir():
        return
    for child in root.iterdir():
        if child.is_dir() and len(child.name) == 16 and all(c in "0123456789abcdef" for c in child.name):
            shutil.rmtree(child, ignore_errors=True)


# --------------------------------------------------------------------------- catalog state

# References to shared objects: never pickled, kept from the live catalog.
_SHARED_ATTRS = frozenset({"vfs", "resolver", "model_headers", "_player_costumes", "_loaded"})


def restore_catalog_state(catalog: Any, section: str, transient: Iterable[str] = ()) -> bool:
    """Fill ``catalog`` from the VFS's cache. Returns False (and changes nothing) on a miss."""
    cache: Optional[IndexCache] = getattr(catalog.vfs, "index_cache", None)
    if cache is None:
        return False
    state = cache.load(section)
    if not isinstance(state, dict):
        return False
    skip = _SHARED_ATTRS.union(transient)
    expected = {k for k in vars(catalog) if k not in skip}
    if set(state) != expected:  # attributes added or removed since the file was written
        return False
    for k, v in state.items():
        setattr(catalog, k, v)
    return True


def save_catalog_state(catalog: Any, section: str, transient: Iterable[str] = ()) -> None:
    """Store the catalog's built state (everything but shared references and ``transient`` attributes)."""
    cache: Optional[IndexCache] = getattr(catalog.vfs, "index_cache", None)
    if cache is None:
        return
    skip = _SHARED_ATTRS.union(transient)
    cache.store(section, {k: v for k, v in vars(catalog).items() if k not in skip})
