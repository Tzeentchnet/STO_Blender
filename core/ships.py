"""STO Retail Ship & Ship Kit catalog and assembly resolver."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .atrk import count_importable_animations_for_skeletons
from .cryptic_bin import PackedStructBin, iter_inline_records, load_english_messages, read_pstr
from .hogg import StoVfs
from .index_cache import restore_catalog_state, save_catalog_state
from .materials import CostumeGeoRecord, StoMaterialResolver
from .player_costume import decode_costume

_STR_SCAN_RE = re.compile(rb"[\x20-\x7e]{3,160}")
_KIT_PREFIX_RE = re.compile(r"^(?:geo_)?(ship_[a-z0-9]+_[a-z0-9]+)_", re.IGNORECASE)


@dataclass(slots=True)
class ShipPartSpec:
    cgeo_name: str
    bone: str
    mset_path: str
    model_name: str
    material_name: str
    part_kind: str  # "hull", "winpod", "decal"
    ctex_names: Tuple[str, ...] = ()
    colors: Optional[Tuple[Tuple[int, int, int, int], ...]] = None


@dataclass(slots=True)
class RetailShipEntry:
    costume_id: str
    display_name: str
    class_name: str
    preset_name: str
    species_id: str
    skeleton_name: str
    faction: str
    source: str  # "species" or "costume"
    anim_count: int = 0


@dataclass(slots=True)
class ShipKitEntry:
    kit_id: str
    display_name: str
    prefix: str
    species_id: str
    skeleton_name: str
    part_count: int
    mset_paths: List[str]
    cgeo_names: List[str]
    search_tags: str = ""
    anim_count: int = 0


def classify_ship_part_kind(cgeo_name: str, bone: str = "", mset_path: str = "") -> str:
    low = f"{cgeo_name} {bone} {mset_path}".lower()
    if "winpod" in low:
        return "winpod"
    if any(tag in low for tag in ("decal", "idname", "idnumber", "fleetlogo")):
        return "decal"
    return "hull"


def _classify_material_bucket(cgeo_name: str, bone: str = "", mset_path: str = "") -> str:
    low = f"{cgeo_name} {bone} {mset_path}".lower()
    if "winpod" in low:
        return "winpod"
    if "idname" in low:
        return "idname"
    if "idnumber" in low:
        return "idnumber"
    if "fleetlogo" in low:
        return "fleetlogo"
    if "decal" in low:
        return "decal"
    return "hull"


def _skel_path_priority(path: str) -> int:
    low = path.replace("\\", "/").lower()
    score = 0
    if "/space/ships/" in low:
        score += 100
    if "/old/" in low or "old -" in low or low.endswith("_test.skel"):
        score -= 100
    return score


def _infer_faction(text: str) -> str:
    low = text.lower()
    if "_fed_" in low or "federation" in low:
        return "Federation"
    if "_klg_" in low or "klingon" in low:
        return "Klingon"
    if "_rmn_" in low or "_rom_" in low or "romulan" in low:
        return "Romulan"
    if "_dom_" in low or "_jem_" in low or "dominion" in low:
        return "Dominion"
    return "Other"


def _clean_costume_display_name(costume_id: str) -> str:
    s = costume_id.strip()
    if s.lower().startswith("ship_"):
        s = s[5:]
    s = s.replace("_", " ").strip()
    return f"{s} [{costume_id}]"


class StoShipCatalog:
    """Indexes playable retail ships (Species.Bin + Playercostume.Bin) and ship kits."""

    def __init__(self, vfs: StoVfs, resolver: StoMaterialResolver) -> None:
        self.vfs = vfs
        self.resolver = resolver
        self.retail_ships: List[RetailShipEntry] = []
        self.ship_kits: List[ShipKitEntry] = []
        self._retail_by_id: Dict[str, RetailShipEntry] = {}
        self._kit_by_key: Dict[str, ShipKitEntry] = {}
        self._player_costumes: Optional[PackedStructBin] = None
        self._mset_by_stem: Dict[str, str] = {}
        self._skel_by_stem: Dict[str, str] = {}
        self._skel_resolve_cache: Dict[Tuple[str, str], Optional[str]] = {}
        self._loaded = False

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        self.resolver.ensure_loaded()
        transient = ("_skel_resolve_cache", "_kit_by_key")
        if restore_catalog_state(self, "ships", transient=transient):
            self._load_player_costumes()
            self._index_kits()
            return
        self._build()
        save_catalog_state(self, "ships", transient=transient)

    def _load_player_costumes(self) -> None:
        if self._player_costumes is None and self.vfs.exists("Bin/Playercostume.Bin"):
            try:
                self._player_costumes = PackedStructBin(self.vfs.read_bytes("Bin/Playercostume.Bin"))
            except Exception:
                self._player_costumes = None

    def _build(self) -> None:
        # Index .mset paths by lowercase basename stem
        mset_by_stem: Dict[str, str] = {}
        for p in self.vfs.mset_paths:
            stem = p.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()
            mset_by_stem.setdefault(stem, p)
        self._mset_by_stem = mset_by_stem

        # Index .skel paths by lowercase basename stem for O(1) resolution (preferring /Space/ships/)
        skel_by_stem: Dict[str, str] = {}
        for sk in self.vfs.skel_paths:
            stem = os.path.basename(sk).rsplit(".", 1)[0].lower()
            prev = skel_by_stem.get(stem)
            if prev is None or _skel_path_priority(sk) > _skel_path_priority(prev):
                skel_by_stem[stem] = sk
        self._skel_by_stem = skel_by_stem
        self._skel_resolve_cache.clear()

        # Load Playercostume.Bin
        if self.vfs.exists("Bin/Playercostume.Bin"):
            try:
                self._player_costumes = PackedStructBin(self.vfs.read_bytes("Bin/Playercostume.Bin"))
            except Exception:
                self._player_costumes = None

        # Load English display names
        msgs = load_english_messages(self.vfs, prefixes=("species.ship_", "g."))

        # Group Costumegeometry.Bin ship records by scope prefix (e.g. 'ship_fe5')
        cgeo_by_scope_prefix: Dict[str, List[CostumeGeoRecord]] = {}
        for cg in self.resolver.all_cgeos():
            low_scope = cg.scope.replace("\\", "/").lower()
            if low_scope.startswith("ship_"):
                scope_root = low_scope.split("/", 1)[0]
                cgeo_by_scope_prefix.setdefault(scope_root, []).append(cg)

        # Group ship .mset paths by ship code token (e.g. 'fe5', 'fc5fx') and prefix ('ship_fed_fe5')
        ship_msets_by_code: Dict[str, List[str]] = {}
        ship_msets_by_prefix: Dict[str, List[str]] = {}
        for mp in self.vfs.mset_paths:
            low = mp.replace("\\", "/").lower()
            if "/cl/s/" not in low and "geo_ship_" not in low and "/ship_" not in low:
                continue
            fname = low.rsplit("/", 1)[-1].rsplit(".", 1)[0]
            m = _KIT_PREFIX_RE.match(fname)
            if m:
                full_px = m.group(1)  # e.g. ship_fed_fe5
                ship_msets_by_prefix.setdefault(full_px, []).append(mp)
                code = full_px.rsplit("_", 1)[-1]
                ship_msets_by_code.setdefault(code, []).append(mp)

        seen_costumes = set()
        seen_kit_codes = set()
        species_ships: List[RetailShipEntry] = []
        species_kits: List[ShipKitEntry] = []

        if self.vfs.exists("Bin/Species.Bin"):
            sp_blob = self.vfs.read_bytes("Bin/Species.Bin")
            for rec in iter_inline_records(sp_blob):
                species_id, _ = read_pstr(rec, 0)
                if not species_id.lower().startswith("ship_"):
                    continue

                strs = [s.decode("ascii", errors="ignore") for s in _STR_SCAN_RE.findall(rec)]
                sp_key = species_id.lower()
                if sp_key.endswith("_skeleton"):
                    sp_key = sp_key[:-9]

                name_msg_key = f"species.{sp_key}.name"
                class_name = msgs.get(name_msg_key, "")
                if not class_name:
                    class_name = sp_key.replace("_", " ").title()

                skel_name = next((s for s in strs if s.lower().endswith("_skeleton")), species_id)
                faction = _infer_faction(" ".join(strs[:8]))

                # Collect presets: ('PresetN', 'Species.<sp>.Costume.<Preset>', '<CostumeId>')
                presets: List[Tuple[str, str]] = []
                for idx, s in enumerate(strs):
                    low_s = s.lower()
                    if low_s.startswith("species.") and ".costume." in low_s and idx + 1 < len(strs):
                        pname = msgs.get(low_s, strs[idx - 1] if idx > 0 else s.rsplit(".", 1)[-1])
                        costume_id = strs[idx + 1].strip()
                        if costume_id and (self._player_costumes is None or self._player_costumes.has(costume_id)):
                            presets.append((pname.strip(), costume_id))

                for pname, costume_id in presets:
                    low_cid = costume_id.lower()
                    if low_cid in seen_costumes:
                        continue
                    seen_costumes.add(low_cid)
                    if pname and pname.lower() != class_name.lower():
                        disp = f"{pname} ({class_name})"
                    else:
                        disp = class_name
                    ship_faction = faction if faction != "Other" else _infer_faction(costume_id)
                    entry = RetailShipEntry(
                        costume_id=costume_id,
                        display_name=disp,
                        class_name=class_name,
                        preset_name=pname or class_name,
                        species_id=species_id,
                        skeleton_name=skel_name,
                        faction=ship_faction,
                        source="species",
                    )
                    species_ships.append(entry)

                # Build Ship Kit entry for this species code
                kit_msets, kit_cgeos, kit_prefix = self._collect_kit_assets(
                    sp_key,
                    cgeo_by_scope_prefix,
                    ship_msets_by_code,
                    presets[0][1] if presets else "",
                )
                if kit_msets:
                    code = sp_key[5:] if sp_key.startswith("ship_") else sp_key
                    seen_kit_codes.add(code)
                    if kit_prefix:
                        seen_kit_codes.add(kit_prefix.lower())
                    kit_entry = ShipKitEntry(
                        kit_id=sp_key,
                        display_name=f"{class_name} [{kit_prefix or sp_key}]",
                        prefix=kit_prefix or sp_key,
                        species_id=species_id,
                        skeleton_name=skel_name,
                        part_count=len(kit_msets),
                        mset_paths=kit_msets,
                        cgeo_names=kit_cgeos,
                        search_tags=" ".join(p[0] for p in presets),
                    )
                    species_kits.append(kit_entry)

        # Add standalone / NPC / hero ships from Playercostume.Bin Defs/Costumes/Ships/*
        costume_ships: List[RetailShipEntry] = []
        if self._player_costumes is not None:
            for name, filepath, _ofs in self._player_costumes.entries:
                low_fp = filepath.replace("\\", "/").lower()
                low_name = name.lower()
                if "/ships/" not in low_fp or "/mt/" in low_fp:
                    continue
                if low_name in seen_costumes:
                    continue
                if low_name.endswith("_unlock") or low_name.startswith(("test_", "groundprop_", "ship_prt_")):
                    continue
                seen_costumes.add(low_name)
                skel_name = ""
                for st in self._player_costumes.get_strings(name):
                    if st.lower().endswith("_skeleton"):
                        skel_name = st
                        break
                costume_ships.append(
                    RetailShipEntry(
                        costume_id=name,
                        display_name=_clean_costume_display_name(name),
                        class_name=filepath.replace("\\", "/").rsplit("/", 2)[-2].upper(),
                        preset_name=name,
                        species_id="",
                        skeleton_name=skel_name,
                        faction=_infer_faction(name),
                        source="costume",
                    )
                )

        # Add remaining VFS-only ship kit prefixes not represented by Species.Bin
        extra_kits: List[ShipKitEntry] = []
        for full_px, msets in ship_msets_by_prefix.items():
            code = full_px.rsplit("_", 1)[-1]
            if full_px.lower() in seen_kit_codes or code in seen_kit_codes:
                continue
            dedup_msets = sorted(dict.fromkeys(msets), key=str.lower)
            if not dedup_msets:
                continue
            pretty = full_px.replace("_", " ").title()
            extra_kits.append(
                ShipKitEntry(
                    kit_id=full_px,
                    display_name=f"{pretty} [{full_px}]",
                    prefix=full_px,
                    species_id="",
                    skeleton_name="",
                    part_count=len(dedup_msets),
                    mset_paths=dedup_msets,
                    cgeo_names=[],
                )
            )

        # Disambiguate retail ships sharing identical display names (e.g. Type1 vs Type1b)
        name_counts: Dict[str, int] = {}
        for e in species_ships:
            k = e.display_name.lower()
            name_counts[k] = name_counts.get(k, 0) + 1
        for e in species_ships:
            if name_counts.get(e.display_name.lower(), 0) > 1:
                e.display_name = f"{e.display_name} [{e.costume_id}]"

        species_ships.sort(key=lambda e: e.display_name.lower())
        costume_ships.sort(key=lambda e: e.display_name.lower())
        self.retail_ships = species_ships + costume_ships
        self._retail_by_id = {e.costume_id.lower(): e for e in self.retail_ships}

        species_kits.sort(key=lambda k: k.display_name.lower())
        extra_kits.sort(key=lambda k: k.display_name.lower())
        self.ship_kits = species_kits + extra_kits
        # Kit ids must be unique: the browser selects by id. A VFS-only prefix can equal a species kit id
        # (`ship_nsn_player` is both the Guramba kit and a lone Nsn_Player_Np1 hull), so later ones get a suffix.
        taken: Dict[str, int] = {}
        for k in self.ship_kits:
            low_id = k.kit_id.lower()
            n = taken.get(low_id, 0) + 1
            taken[low_id] = n
            if n > 1:
                while f"{low_id}_{n}" in taken:
                    n += 1
                k.kit_id = f"{k.kit_id}_{n}"
                taken[k.kit_id.lower()] = 1
        self._index_kits()

        # Populate importable animation counts per ship & kit via resolved skeletons
        retail_skels: List[Optional[str]] = []
        kit_skels: List[Optional[str]] = []
        unique_skels: List[str] = []
        seen_skels = set()

        for e in self.retail_ships:
            sk = (
                self.resolve_skeleton_path(e.skeleton_name, fallback_code=e.species_id)
                if (e.skeleton_name or e.species_id)
                else None
            )
            retail_skels.append(sk)
            if sk:
                low_sk = sk.replace("\\", "/").lower()
                if low_sk not in seen_skels:
                    seen_skels.add(low_sk)
                    unique_skels.append(sk)

        for k in self.ship_kits:
            sk = (
                self.resolve_skeleton_path(k.skeleton_name, fallback_code=k.prefix)
                if (k.skeleton_name or k.prefix)
                else None
            )
            kit_skels.append(sk)
            if sk:
                low_sk = sk.replace("\\", "/").lower()
                if low_sk not in seen_skels:
                    seen_skels.add(low_sk)
                    unique_skels.append(sk)

        anim_counts = count_importable_animations_for_skeletons(self.vfs, unique_skels)
        for e, sk in zip(self.retail_ships, retail_skels):
            if sk:
                e.anim_count = anim_counts.get(sk.replace("\\", "/").lower(), 0)
        for k, sk in zip(self.ship_kits, kit_skels):
            if sk:
                k.anim_count = anim_counts.get(sk.replace("\\", "/").lower(), 0)

    def _index_kits(self) -> None:
        """Key kits by their unique `kit_id`, then by prefix.

        A prefix can name several kits (`Ship_Fed_Fc5f` is the Odyssey cruiser and three separated-section
        kits), so the browser passes `kit_id`. A typed prefix resolves to the kit with the most parts.
        """
        by_key: Dict[str, ShipKitEntry] = {}
        for k in self.ship_kits:
            by_key.setdefault(k.kit_id.lower(), k)
        by_prefix: Dict[str, ShipKitEntry] = {}
        for k in self.ship_kits:
            low_px = k.prefix.lower()
            prev = by_prefix.get(low_px)
            if prev is None or k.part_count > prev.part_count:
                by_prefix[low_px] = k
        for low_px, k in by_prefix.items():
            by_key.setdefault(low_px, k)
        self._kit_by_key = by_key

    def _collect_kit_assets(
        self,
        sp_key: str,
        cgeo_by_scope_prefix: Dict[str, List[CostumeGeoRecord]],
        ship_msets_by_code: Dict[str, List[str]],
        sample_costume_id: str,
    ) -> Tuple[List[str], List[str], str]:
        mset_set: Dict[str, str] = {}
        cgeo_names: List[str] = []

        # 1. From Costumegeometry.Bin scope (e.g. 'ship_fe5')
        for cg in cgeo_by_scope_prefix.get(sp_key, ()):
            cgeo_names.append(cg.name)
            mp = self._resolve_mset_for_cgeo(cg)
            if mp:
                mset_set[mp.lower()] = mp

        # 2. Also check VFS ship msets matching code token (e.g. 'fe5')
        code = sp_key[5:] if sp_key.startswith("ship_") else sp_key
        for mp in ship_msets_by_code.get(code, ()):
            mset_set.setdefault(mp.lower(), mp)

        mset_list = sorted(mset_set.values(), key=str.lower)

        # Derive clean prefix like 'Ship_Fed_Fe5' matching species code first
        prefix = ""
        if sample_costume_id:
            m = _KIT_PREFIX_RE.match(sample_costume_id)
            if m and m.group(1).lower().endswith(f"_{code}"):
                prefix = m.group(1)
        if not prefix:
            for mp in mset_list:
                stem = os.path.basename(mp).rsplit(".", 1)[0]
                m = _KIT_PREFIX_RE.match(stem)
                if m and m.group(1).lower().endswith(f"_{code}"):
                    prefix = m.group(1)
                    break
        if not prefix:
            for mp in mset_list:
                stem = os.path.basename(mp).rsplit(".", 1)[0]
                m = _KIT_PREFIX_RE.match(stem)
                if m:
                    prefix = m.group(1)
                    break
        if not prefix and sample_costume_id:
            m = _KIT_PREFIX_RE.match(sample_costume_id)
            if m:
                prefix = m.group(1)

        return mset_list, cgeo_names, prefix

    def _resolve_mset_for_cgeo(self, cgeo: CostumeGeoRecord) -> Optional[str]:
        for cand in (cgeo.mset_name, cgeo.name, cgeo.model_name):
            low = cand.strip().lower()
            if low and low in self._mset_by_stem:
                return self._mset_by_stem[low]
        return None

    def resolve_skeleton_path(self, skeleton_name: str, fallback_code: str = "") -> Optional[str]:
        q = skeleton_name.strip().lower()
        fc = fallback_code.strip().lower()
        cache_key = (q, fc)
        if cache_key in self._skel_resolve_cache:
            return self._skel_resolve_cache[cache_key]

        hit: Optional[str] = None
        if q:
            q_base = q[:-9] if q.endswith("_skeleton") else q
            hit = self._skel_by_stem.get(q) or self._skel_by_stem.get(q_base)
            if hit is None:
                best_score = -10**9
                for sk in self.vfs.skel_paths:
                    stem = os.path.basename(sk).rsplit(".", 1)[0].lower()
                    if stem == q or stem == q_base:
                        sc = _skel_path_priority(sk)
                        if hit is None or sc > best_score:
                            hit = sk
                            best_score = sc
            if hit is None:
                best_score = -10**9
                for sk in self.vfs.skel_paths:
                    low_sk = sk.lower()
                    if q in low_sk or q_base in low_sk:
                        sc = _skel_path_priority(sk)
                        if hit is None or sc > best_score:
                            hit = sk
                            best_score = sc
        if hit is None and fc:
            best_score = -10**9
            for sk in self.vfs.skel_paths:
                low_sk = sk.lower()
                if fc in low_sk and "ship" in low_sk:
                    sc = _skel_path_priority(sk)
                    if hit is None or sc > best_score:
                        hit = sk
                        best_score = sc

        self._skel_resolve_cache[cache_key] = hit
        return hit

    def _parts_from_record(self, record) -> List[ShipPartSpec]:
        """Ship parts of a decoded costume: each with its CGEO, CMAT, CTEX choices and colours."""
        parts: List[ShipPartSpec] = []
        seen_cgeo = set()
        for cp in record.parts:
            cg = self.resolver.get_cgeo(cp.geometry) if cp.geometry else None
            if cg is None:
                continue
            low_cg = cg.name.lower()
            if low_cg in seen_cgeo:
                continue
            seen_cgeo.add(low_cg)
            mset_path = self._resolve_mset_for_cgeo(cg)
            if not mset_path:
                continue
            mat_name = cp.material if cp.material and self.resolver.has_material_def(cp.material) else ""
            if not mat_name and cg.materials:
                mat_name = cg.materials[0]
            parts.append(
                ShipPartSpec(
                    cgeo_name=cg.name,
                    bone=cp.bone or cg.bone,
                    mset_path=mset_path,
                    model_name=cg.model_name,
                    material_name=mat_name,
                    part_kind=classify_ship_part_kind(cg.name, cg.bone, mset_path),
                    ctex_names=cp.ctex_names,
                    colors=cp.colors,
                )
            )
        return parts

    def resolve_retail_ship_parts(
        self,
        entry: RetailShipEntry,
    ) -> Tuple[List[ShipPartSpec], Optional[str]]:
        """Decode Playercostume.Bin + Costumegeometry.Bin into exact ship parts, materials, and skeleton."""
        self.ensure_loaded()
        if self._player_costumes is None:
            return [], None

        record = decode_costume(self._player_costumes, entry.costume_id)
        if record is not None and record.parts:
            parts = self._parts_from_record(record)
            if parts:
                skel_name = record.skeleton or entry.skeleton_name
                return parts, self.resolve_skeleton_path(skel_name, fallback_code=entry.species_id)

        # Fallback: infer parts and materials from the record's string order.
        strings = self._player_costumes.get_strings(entry.costume_id)
        if not strings:
            return [], None

        skel_name = entry.skeleton_name
        for s in strings:
            if s.lower().endswith("_skeleton"):
                skel_name = s
                break

        parts: List[ShipPartSpec] = []
        part_buckets: List[str] = []
        active_mats: Dict[str, str] = {}
        pending_without_mat: Dict[str, List[int]] = {}
        seen_cgeo = set()

        for s in strings:
            cg = self.resolver.get_cgeo(s)
            if cg is not None:
                low_cg = cg.name.lower()
                if low_cg in seen_cgeo:
                    continue
                seen_cgeo.add(low_cg)
                mset_path = self._resolve_mset_for_cgeo(cg)
                if not mset_path:
                    continue
                kind = classify_ship_part_kind(cg.name, cg.bone, mset_path)
                bucket = _classify_material_bucket(cg.name, cg.bone, mset_path)
                mat_name = active_mats.get(bucket, "")
                idx = len(parts)
                parts.append(
                    ShipPartSpec(
                        cgeo_name=cg.name,
                        bone=cg.bone,
                        mset_path=mset_path,
                        model_name=cg.model_name,
                        material_name=mat_name,
                        part_kind=kind,
                    )
                )
                part_buckets.append(bucket)
                if not mat_name:
                    pending_without_mat.setdefault(bucket, []).append(idx)
                continue

            if parts and self.resolver.has_material_def(s):
                last_bucket = part_buckets[-1]
                active_mats[last_bucket] = s
                parts[-1].material_name = s
                for pidx in pending_without_mat.get(last_bucket, ()):
                    if not parts[pidx].material_name:
                        parts[pidx].material_name = s
                pending_without_mat.pop(last_bucket, None)

        # Fill any still-empty materials from Costumegeometry defaults
        for part in parts:
            if not part.material_name:
                cg = self.resolver.get_cgeo(part.cgeo_name)
                if cg and cg.materials:
                    part.material_name = cg.materials[0]

        skel_path = self.resolve_skeleton_path(skel_name, fallback_code=entry.species_id)
        return parts, skel_path

    def search_retail_ships(
        self,
        query: str = "",
        *,
        include_npc: bool = True,
        only_animated: bool = False,
        limit: int = 500,
    ) -> List[RetailShipEntry]:
        self.ensure_loaded()
        q = query.strip().lower()
        out: List[RetailShipEntry] = []
        for entry in self.retail_ships:
            if not include_npc and entry.source != "species":
                continue
            if only_animated and entry.anim_count <= 0:
                continue
            if q:
                hay = f"{entry.display_name} {entry.class_name} {entry.costume_id} {entry.species_id}".lower()
                if q not in hay:
                    continue
            out.append(entry)
            if limit > 0 and len(out) >= limit:
                break
        return out

    def search_ship_kits(
        self,
        query: str = "",
        *,
        only_animated: bool = False,
        limit: int = 500,
    ) -> List[ShipKitEntry]:
        self.ensure_loaded()
        q = query.strip().lower()
        out: List[ShipKitEntry] = []
        for kit in self.ship_kits:
            if only_animated and kit.anim_count <= 0:
                continue
            if q:
                hay = f"{kit.display_name} {kit.prefix} {kit.species_id} {kit.search_tags}".lower()
                if q not in hay:
                    continue
            out.append(kit)
            if limit > 0 and len(out) >= limit:
                break
        return out

    def get_retail_ship(self, costume_id: str) -> Optional[RetailShipEntry]:
        self.ensure_loaded()
        return self._retail_by_id.get(costume_id.strip().lower())

    def get_ship_kit(self, kit_id_or_prefix: str) -> Optional[ShipKitEntry]:
        self.ensure_loaded()
        return self._kit_by_key.get(kit_id_or_prefix.strip().lower())
