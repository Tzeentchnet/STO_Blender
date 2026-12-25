"""Lazy STO Bin/Modelheaders.Bin & Bin/Costumebone.Bin reader for skinning bone lists and bone mapping."""

from __future__ import annotations

import os
import struct
from typing import Dict, Iterable, List, Optional, Tuple

from .cryptic_bin import iter_inline_records, read_parsen_files1, read_pstr
from .hogg import StoVfs


# (x, y, z, pitch, yaw, roll): where a part's bone sits in the part that carries it, in radians.
Mountpoint = Tuple[float, float, float, float, float, float]


class StoModelHeaders:
    """Lazily indexes per-model bone name tables and mountpoints from Modelheaders.Bin and Costumebone.Bin."""

    def __init__(self, vfs: StoVfs) -> None:
        self.vfs = vfs
        self._bones_by_key: Dict[str, List[str]] = {}
        self._mountpoints_by_key: Dict[str, Dict[str, Mountpoint]] = {}
        self._model_to_mset: Dict[str, Tuple[str, str]] = {}
        self._costume_to_skel_bone: Dict[str, str] = {}
        self._loaded = False

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True

        if self.vfs.exists("Bin/Modelheaders.Bin"):
            try:
                self._load_modelheaders(self.vfs.read_bytes("Bin/Modelheaders.Bin"))
            except Exception:
                pass

        if self.vfs.exists("Bin/Costumebone.Bin"):
            try:
                self._load_costumebones(self.vfs.read_bytes("Bin/Costumebone.Bin"))
            except Exception:
                pass

    def _load_modelheaders(self, blob: bytes) -> None:
        by_key = self._bones_by_key
        mp_by_key = self._mountpoints_by_key
        model_to_mset = self._model_to_mset

        files1 = read_parsen_files1(blob)
        mset_by_stem = {
            os.path.basename(p).rsplit(".", 1)[0].lower(): p
            for p in getattr(self.vfs, "mset_paths", ())
        }

        for rec in iter_inline_records(blob):
            full_name, q = read_pstr(rec, 0)
            if not full_name or q + 12 > len(rec):
                continue
            (fidx,) = struct.unpack_from("<I", rec, q)
            q += 4  # u32 Files1 index (with 2 reserved sentinels)

            low_full = full_name.strip().lower()
            mod_only = low_full.rsplit(".", 1)[-1] if "." in low_full else ""
            if 2 <= fidx < len(files1) + 2:
                mh_path = files1[fidx - 2].replace("\\", "/")
                mh_stem = mh_path.rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()
                mp = mset_by_stem.get(mh_stem)
                if mp:
                    exact_mod = full_name.strip().rsplit(".", 1)[-1] if "." in full_name else full_name.strip()
                    model_to_mset.setdefault(low_full, (mp, exact_mod))
                    if mod_only:
                        model_to_mset.setdefault(mod_only, (mp, exact_mod))

            (ap_cnt,) = struct.unpack_from("<I", rec, q)
            q += 4
            if ap_cnt > 1024:
                continue
            ok = True
            mps: Dict[str, Mountpoint] = {}
            for _ in range(ap_cnt):
                if q + 4 > len(rec):
                    ok = False
                    break
                (sub_sz,) = struct.unpack_from("<I", rec, q)
                sub_end = q + 4 + sub_sz
                if sub_end > len(rec):
                    ok = False
                    break
                sub = rec[q + 4 : sub_end]
                ap_name, sq = read_pstr(sub, 0)
                if ap_name.lower().startswith("mountpoint_") and sq + 36 <= len(sub):
                    fl = struct.unpack_from("<9f", sub, sq)
                    mp_key = ap_name[11:].strip().lower()
                    if mp_key:
                        # Rotation (pitch, yaw, roll), position, scale. The scale is 1 except on a few
                        # hundred parts, where what it applies to is not known: it is left out.
                        mps[mp_key] = tuple(float(x) for x in (*fl[3:6], *fl[0:3]))  # type: ignore[assignment]
                q = sub_end
            if not ok:
                continue

            if mps:
                mp_by_key.setdefault(low_full, mps)
                if mod_only:
                    mp_by_key.setdefault(mod_only, mps)

            if q + 4 > len(rec):
                continue
            (bcnt,) = struct.unpack_from("<I", rec, q)
            q += 4
            if bcnt == 0 or bcnt > 512:
                continue

            bones: List[str] = []
            for _ in range(bcnt):
                if q + 2 > len(rec):
                    break
                bn, q = read_pstr(rec, q)
                if bn:
                    bones.append(bn)
            if not bones:
                continue

            dedup = list(dict.fromkeys(bones))
            by_key.setdefault(low_full, dedup)
            if mod_only:
                by_key.setdefault(mod_only, dedup)

    def _load_costumebones(self, blob: bytes) -> None:
        mapping = self._costume_to_skel_bone
        for rec in iter_inline_records(blob):
            cname, q = read_pstr(rec, 0)
            if not cname or q + 4 > len(rec):
                continue
            (sz0,) = struct.unpack_from("<I", rec, q)
            p = q + 4 + sz0 + 4  # skip DisplayName message + u32 file_idx
            ok = True
            for _ in range(7):
                if p + 4 > len(rec):
                    ok = False
                    break
                (sz,) = struct.unpack_from("<I", rec, p)
                p += 4 + sz
            if not ok or p + 4 > len(rec):
                continue
            _region, p2 = read_pstr(rec, p)
            s_bone, _ = read_pstr(rec, p2)
            if s_bone:
                mapping.setdefault(cname.strip().lower(), s_bone.strip())

    def resolve_model_mset(self, model_name: str) -> Optional[Tuple[str, str]]:
        """Resolve a model name (or 'stem.model') to `(mset_path, exact_model_name)` via Modelheaders.Bin."""
        self.ensure_loaded()
        key = model_name.strip().lower()
        if not key:
            return None
        return self._model_to_mset.get(key)

    def get_bone_names(self, model_name: str, mset_stem: str = "") -> Optional[List[str]]:
        """Return ordered bone names referenced by `lod.mat_indices` for a model, if known."""
        self.ensure_loaded()
        m_low = model_name.strip().lower()
        s_low = mset_stem.strip().lower()
        if s_low and m_low:
            hit = self._bones_by_key.get(f"{s_low}.{m_low}")
            if hit is not None:
                return hit
        if m_low:
            hit = self._bones_by_key.get(m_low)
            if hit is not None:
                return hit
        if s_low:
            hit = self._bones_by_key.get(f"{s_low}.{s_low}") or self._bones_by_key.get(s_low)
            if hit is not None:
                return hit
        return None

    def get_mountpoints(self, model_name: str, mset_stem: str = "") -> Dict[str, Mountpoint]:
        """Return `{bone_lower: (x, y, z, pitch, yaw, roll)}` Cryptic mountpoints of a model, if known."""
        self.ensure_loaded()
        m_low = model_name.strip().lower()
        s_low = mset_stem.strip().lower()
        if s_low and m_low:
            hit = self._mountpoints_by_key.get(f"{s_low}.{m_low}")
            if hit is not None:
                return hit
        if m_low:
            hit = self._mountpoints_by_key.get(m_low)
            if hit is not None:
                return hit
        if s_low:
            hit = self._mountpoints_by_key.get(f"{s_low}.{s_low}") or self._mountpoints_by_key.get(s_low)
            if hit is not None:
                return hit
        return {}

    def resolve_skeleton_bone(
        self,
        costume_bone: str,
        skeleton_bone_names: Iterable[str],
    ) -> Optional[str]:
        """Map a Costumegeometry/Costumebone name to the exact-cased skeleton bone name."""
        self.ensure_loaded()
        skel_map = {bn.lower(): bn for bn in skeleton_bone_names}
        if not skel_map or not costume_bone:
            return None

        low = costume_bone.strip().lower()
        candidates: List[str] = [low]

        mapped = self._costume_to_skel_bone.get(low)
        if mapped:
            candidates.append(mapped.lower())

        if "_" in low:
            candidates.append(low.split("_", 1)[1])

        for cand in candidates:
            if cand in skel_map:
                return skel_map[cand]
            # Strip trailing winpods/decal suffixes if needed
            for sfx in ("winpods", "windows"):
                if cand.endswith(sfx):
                    base = cand[: -len(sfx)]
                    if base in skel_map:
                        return skel_map[base]
        return None
