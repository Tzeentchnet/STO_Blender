"""Costume skeletons: from the name a costume stores to the .skel file it plays on.

The client follows two tables. ``Costumeskeleton.Bin`` (``PCSkeletonDef``) names a skeleton for costumes
and points at an entry of ``Skelinfos.Bin`` (``SkelInfo``), whose ``Skeleton`` is the file's path below
``animation_library/skeletons/``. File names do not follow the costume skeleton's name reliably (two
ships' ``..._Skeleton`` can share one file), so they are only a last resort for the callers.
"""

from __future__ import annotations

import logging
from typing import Dict, Iterator, Optional

from .cryptic_bin import iter_inline_records
from .cryptic_struct import FieldReader, StructDecodeError
from .hogg import StoVfs

_LOG = logging.getLogger(__name__)

_SKELETON_DIR = "animation_library/skeletons/"


def _pairs(vfs: StoVfs, path: str, struct_name: str) -> Iterator[tuple]:
    """``(Name, Skeleton)`` of every record of an inline-string .bin; nothing when it is missing."""
    from .object_schema import OBJECT_SCHEMA

    if not vfs.exists(path):
        return
    reader = FieldReader(OBJECT_SCHEMA, struct_name, {"Name": None, "Skeleton": None})
    for rec in iter_inline_records(vfs.read_bytes(path)):
        try:
            row = reader.read(rec)
        except (StructDecodeError, ValueError, IndexError) as exc:
            _LOG.debug("%s: record does not decode: %s", path, exc)
            continue
        if row.get("Name") and row.get("Skeleton"):
            yield row["Name"].strip().lower(), row["Skeleton"].replace("\\", "/").strip().lower()


def load_skel_info_map(vfs: StoVfs) -> Dict[str, str]:
    """``{lowercase SkelInfo name: .skel path in the VFS}``."""
    by_rel: Dict[str, str] = {}
    for sk in vfs.skel_paths:
        low = sk.replace("\\", "/").lower()
        if _SKELETON_DIR in low:
            by_rel[low.split(_SKELETON_DIR, 1)[1].removesuffix(".skel")] = sk
    out: Dict[str, str] = {}
    for name, rel in _pairs(vfs, "Bin/Skelinfos.Bin", "SkelInfo"):
        path = by_rel.get(rel.removesuffix(".skel"))
        if path is not None:
            out.setdefault(name, path)
    return out


def load_costume_skeleton_map(vfs: StoVfs) -> Dict[str, str]:
    """``{lowercase costume skeleton name: .skel path}``, plus the SkelInfo names themselves."""
    infos = load_skel_info_map(vfs)
    out: Dict[str, str] = {}
    for name, info in _pairs(vfs, "Bin/Costumeskeleton.Bin", "PCSkeletonDef"):
        path: Optional[str] = infos.get(info)
        if path is not None:
            out.setdefault(name, path)
    for name, path in infos.items():
        out.setdefault(name, path)
    return out
