"""STO Character catalog and assembly resolver (Playercostume.Bin + Species.Bin + Costumeskeleton.Bin)."""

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
from .player_costume import CostumeRecord, decode_costume

_STR_SCAN_RE = re.compile(rb"[\x20-\x7e]{3,160}")


@dataclass(slots=True)
class CharacterPartSpec:
    cgeo_name: str
    bone: str
    mset_path: str
    model_name: str
    material_name: str
    ctex_names: Tuple[str, ...] = ()
    colors: Optional[Tuple[Tuple[int, int, int, int], ...]] = None
    skin_color: Optional[Tuple[int, int, int, int]] = None


_PSS_C3_MAP = {5: 4, 3: 3, 1: 2}


def _read_pss_u8(val: int, pos: int, nb: int) -> Tuple[Optional[int], int]:
    if pos + 4 > nb or ((val >> pos) & 1):
        return None, pos
    pos += 1
    c3 = (val >> pos) & 7
    pos += 3
    if c3 == 7:
        if pos + 4 > nb:
            return None, pos
        c4 = (val >> pos) & 15
        pos += 4
        if c4 < 15:
            u = 4 + c4
        else:
            if pos + 8 > nb:
                return None, pos
            c8 = (val >> pos) & 255
            pos += 8
            if c8 == 255:
                return None, pos
            u = 19 + c8
    else:
        u = _PSS_C3_MAP.get(c3, c3)
    return (u if u <= 255 else None), pos


def _read_pss_rgba(val: int, pos: int, nb: int) -> Tuple[Optional[Tuple[int, int, int, int]], int]:
    """Read a PackedStructStream RGBA U8[4] color, handling leading-zero compression."""
    if pos + 19 <= nb and ((val >> pos) & 0x3FF) == 0x3FD:
        c8 = (val >> (pos + 10)) & 255
        if c8 != 255:
            u0 = 19 + c8
            sep = (val >> (pos + 18)) & 1
            cur = pos + 19
            if sep == 0:
                return (0, 0, 0, u0), cur
            u1, cur2 = _read_pss_u8(val, cur, nb)
            if u1 is not None and cur2 < nb and ((val >> cur2) & 1) == 0:
                return (0, 0, u0, u1), cur2 + 1
        return None, pos

    if pos + 18 <= nb and ((val >> pos) & 1) == 1:
        cur = pos + 1
        tail: List[int] = []
        for _ in range(3):
            u, cur = _read_pss_u8(val, cur, nb)
            if u is None or cur >= nb:
                return None, pos
            sep = (val >> cur) & 1
            cur += 1
            tail.append(u)
            if sep == 0:
                padded = [0] * (4 - len(tail)) + tail
                return (padded[0], padded[1], padded[2], padded[3]), cur
        return None, pos

    ch: List[int] = []
    cur = pos
    for i in range(4):
        u, cur = _read_pss_u8(val, cur, nb)
        if u is None or cur >= nb:
            return None, pos
        sep = (val >> cur) & 1
        cur += 1
        if (i < 3 and sep != 1) or (i == 3 and sep != 0):
            return None, pos
        ch.append(u)
    return (ch[0], ch[1], ch[2], ch[3]), cur


def extract_costume_colors(
    player_costumes: PackedStructBin,
    costume_id: str,
) -> Tuple[Optional[Tuple[int, int, int, int]], List[Tuple[Tuple[int, int, int, int], ...]]]:
    """Extract `(skin_color, part_color_quads)` RGBA tuples from a Playercostume.Bin record."""
    idx = player_costumes._by_name.get(costume_id.strip().lower())
    if idx is None or idx >= len(player_costumes.entries):
        return None, []

    ofs = player_costumes.entries[idx][2]
    nxt = (
        player_costumes.entries[idx + 1][2]
        if idx + 1 < len(player_costumes.entries)
        else len(player_costumes._pss_data) * 8
    )
    b0 = ofs // 8
    b1 = (nxt + 7) // 8
    if b1 <= b0 or b0 + 4 > len(player_costumes._pss_data):
        return None, []

    raw = player_costumes._pss_data[b0:b1]
    hdr_bytes = 2 if player_costumes._pss_ver == 0 else 3
    if len(raw) <= hdr_bytes:
        return None, []
    p = raw[0] | (raw[1] << 8) if player_costumes._pss_ver == 0 else (raw[0] | (raw[1] << 8) | (raw[2] << 16))
    data_end = p // 8
    if data_end <= hdr_bytes or data_end > len(raw):
        return None, []

    d = raw[hdr_bytes:data_end]
    val = int.from_bytes(d, "little")
    nb = len(d) * 8

    quads: List[Tuple[int, Tuple[Tuple[int, int, int, int], ...]]] = []
    pos = 0
    while pos + 20 <= nb:
        c0, p1 = _read_pss_rgba(val, pos, nb)
        if c0 is not None and c0[3] > 0 and p1 + 4 <= nb and ((val >> p1) & 0xF) == 0x9:
            c1, p2 = _read_pss_rgba(val, p1 + 4, nb)
            if c1 is not None and p2 + 4 <= nb and ((val >> p2) & 0xF) == 0x9:
                c2, p3 = _read_pss_rgba(val, p2 + 4, nb)
                if c2 is not None and p3 + 4 <= nb and ((val >> p3) & 0xF) == 0x9:
                    c3, p4 = _read_pss_rgba(val, p3 + 4, nb)
                    if c3 is not None:
                        quads.append((pos, (c0, c1, c2, c3)))
                        pos = p4
                        continue
        pos += 1

    skin_color: Optional[Tuple[int, int, int, int]] = None
    limit = quads[0][0] if quads else nb
    pos = 0
    while pos + 20 <= limit:
        c0, p1 = _read_pss_rgba(val, pos, limit)
        if c0 is not None and c0[3] == 255 and c0[:3] != (0, 0, 0):
            skin_color = c0
            break
        pos += 1

    return skin_color, [q[1] for q in quads]


@dataclass(slots=True)
class CharacterEntry:
    costume_id: str
    display_name: str
    category: str  # "SPECIES", "BOFF", "NPC", "CREATURES", "OUTFITS", "TEST"
    species_id: str
    costume_skeleton: str
    skel_path: str
    source: str  # "species" or "costume"
    anim_count: int = 0


def _char_skel_priority(path: str) -> int:
    low = path.replace("\\", "/").lower()
    score = 0
    if "/ground/" in low:
        score += 50
    if "/old/" in low or "old -" in low or low.endswith("_test.skel"):
        score -= 100
    if "/face/" in low or "/coredefault/" in low:
        score -= 60
    if "/space/ships/" in low:
        score -= 50
    return score


def _build_skel_stem_index(vfs: StoVfs) -> Dict[str, str]:
    skel_by_stem: Dict[str, str] = {}
    for sk in vfs.skel_paths:
        stem = os.path.basename(sk).rsplit(".", 1)[0].lower()
        prev = skel_by_stem.get(stem)
        if prev is None or _char_skel_priority(sk) > _char_skel_priority(prev):
            skel_by_stem[stem] = sk
    return skel_by_stem


def load_skel_info_map(vfs: StoVfs) -> Dict[str, str]:
    """Parse `Bin/Skelinfos.Bin` and map lowercase skelinfo names to canonical VFS `.skel` paths."""
    if not vfs.exists("Bin/Skelinfos.Bin"):
        return {}
    skel_by_rel: Dict[str, str] = {}
    for sk in vfs.skel_paths:
        low = sk.replace("\\", "/").lower()
        if "animation_library/skeletons/" in low:
            rel = low.split("animation_library/skeletons/", 1)[1]
            if rel.endswith(".skel"):
                rel = rel[:-5]
            skel_by_rel[rel] = sk

    out: Dict[str, str] = {}
    blob = vfs.read_bytes("Bin/Skelinfos.Bin")
    for rec in iter_inline_records(blob):
        name, _ = read_pstr(rec, 0)
        if not name:
            continue
        strs = [s.decode("ascii", errors="ignore") for s in _STR_SCAN_RE.findall(rec)]
        for st in strs[1:8]:
            k = st.replace("\\", "/").strip().lower()
            if k.endswith(".skel"):
                k = k[:-5]
            if k in skel_by_rel:
                out.setdefault(name.strip().lower(), skel_by_rel[k])
                break
    return out


def load_costume_skeleton_map(vfs: StoVfs) -> Dict[str, str]:
    """Map each lowercase costume skeleton name to its canonical VFS `.skel` path via Skelinfos/Costumeskeleton."""
    out = load_skel_info_map(vfs)
    if not vfs.exists("Bin/Costumeskeleton.Bin"):
        return out
    skel_by_stem = _build_skel_stem_index(vfs)
    blob = vfs.read_bytes("Bin/Costumeskeleton.Bin")
    for rec in iter_inline_records(blob):
        name, _ = read_pstr(rec, 0)
        if not name:
            continue
        low_name = name.strip().lower()
        if low_name in out:
            continue
        strs = [s.decode("ascii", errors="ignore") for s in _STR_SCAN_RE.findall(rec)]
        matched: Optional[str] = None
        for s in strs[1:10]:
            low = s.strip().lower()
            if not low:
                continue
            cands = [low, f"skel_{low}"]
            if low.endswith("_skeleton"):
                cands.append(low[:-9])
            for cand in cands:
                if cand in skel_by_stem:
                    matched = skel_by_stem[cand]
                    break
            if matched is not None:
                break
        if matched is not None:
            out.setdefault(low_name, matched)
    return out


def resolve_skeleton_by_name(
    vfs: StoVfs,
    name: str,
    costume_skel_map: Dict[str, str],
    skel_by_stem: Optional[Dict[str, str]] = None,
) -> Optional[str]:
    """Resolve a costume skeleton or raw `.skel` stem name to a VFS `.skel` path."""
    low = name.strip().lower()
    if not low:
        return None
    if low in costume_skel_map:
        return costume_skel_map[low]
    if skel_by_stem is None:
        skel_by_stem = _build_skel_stem_index(vfs)
    cands = [low, f"skel_{low}"]
    if low.endswith("_skeleton"):
        cands.append(low[:-9])
    if low.startswith("animfx_"):
        stripped = low[7:]
        cands.extend((stripped, f"skel_{stripped}"))
    for cand in cands:
        if cand in skel_by_stem:
            return skel_by_stem[cand]
    best: Optional[str] = None
    best_score = -10**9
    for sk in vfs.skel_paths:
        low_sk = sk.lower()
        if low in low_sk:
            sc = _char_skel_priority(sk)
            if best is None or sc > best_score:
                best = sk
                best_score = sc
    return best


def _classify_costume_category(filepath: str, costume_id: str) -> str:
    low_fp = filepath.replace("\\", "/").lower()
    low_id = costume_id.lower()
    if "/test/" in low_fp or "/test_" in low_fp or low_id.startswith("test_"):
        return "TEST"
    if "/items/" in low_fp or "/overlay/" in low_fp:
        return "OUTFITS"
    if "/bridgeofficers/" in low_fp or "/boff/" in low_fp or low_id.startswith("boff_"):
        return "BOFF"
    if "/species/player/" in low_fp or "/tailor_presets/" in low_fp:
        return "SPECIES"
    if any(
        tag in low_fp
        for tag in ("/beasts/", "/spider/", "/scorpion/", "/islandbird/", "/snowman/", "/risian_feather_monkeys/")
    ):
        return "CREATURES"
    return "NPC"


def _clean_display_name(costume_id: str) -> str:
    s = costume_id.strip().replace("_", " ")
    return f"{s} [{costume_id}]"


def _mirror_bone_name(bone: str) -> Optional[str]:
    """Return the symmetric opposite L/R bone name in lowercase, or None if not directional."""
    low = bone.strip().lower()
    if not low:
        return None
    for a, b in (
        ("arml", "armr"),
        ("attachl", "attachr"),
        ("spadl", "spadr"),
        ("earl", "earr"),
        ("legl", "legr"),
    ):
        if a in low:
            return low.replace(a, b)
        if b in low:
            return low.replace(b, a)
    m = re.match(r"^(.*?)([lr])(\d*)$", low)
    if m and m.group(1).endswith(("_", ".")):
        opp = "r" if m.group(2) == "l" else "l"
        return f"{m.group(1)}{opp}{m.group(3)}"
    return None


class StoCharacterCatalog:
    """Indexes preassembled STO Characters, Species presets, BOFFs, NPCs, and Creatures."""

    def __init__(
        self,
        vfs: StoVfs,
        resolver: StoMaterialResolver,
        *,
        player_costumes: Optional[PackedStructBin] = None,
    ) -> None:
        self.vfs = vfs
        self.resolver = resolver
        self._player_costumes = player_costumes
        self.characters: List[CharacterEntry] = []
        self._by_id: Dict[str, CharacterEntry] = {}
        self._mset_by_stem: Dict[str, str] = {}
        self._skel_by_stem: Dict[str, str] = {}
        self._costume_skel_map: Dict[str, str] = {}
        self._loaded = False

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        self.resolver.ensure_loaded()
        if restore_catalog_state(self, "characters"):
            self._load_player_costumes()
            return
        self._build()
        save_catalog_state(self, "characters")

    def _load_player_costumes(self) -> None:
        if self._player_costumes is None and self.vfs.exists("Bin/Playercostume.Bin"):
            try:
                self._player_costumes = PackedStructBin(self.vfs.read_bytes("Bin/Playercostume.Bin"))
            except Exception:
                self._player_costumes = None

    def _build(self) -> None:
        mset_by_stem: Dict[str, str] = {}
        for p in self.vfs.mset_paths:
            stem = p.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()
            mset_by_stem.setdefault(stem, p)
        self._mset_by_stem = mset_by_stem

        self._skel_by_stem = _build_skel_stem_index(self.vfs)
        self._costume_skel_map = load_costume_skeleton_map(self.vfs)

        if self._player_costumes is None and self.vfs.exists("Bin/Playercostume.Bin"):
            try:
                self._player_costumes = PackedStructBin(self.vfs.read_bytes("Bin/Playercostume.Bin"))
            except Exception:
                self._player_costumes = None

        if self._player_costumes is None:
            return

        msgs = load_english_messages(self.vfs, prefixes=("species.",))

        seen_costumes: set[str] = set()
        entries: List[CharacterEntry] = []

        def _extract_skel_and_has_mset(costume_id: str) -> Tuple[str, Optional[str], bool]:
            strings = self._player_costumes.get_strings(costume_id)
            cskel = ""
            if len(strings) > 3:
                cand = strings[3].strip()
                low_c = cand.lower()
                if low_c in self._costume_skel_map or low_c in self._skel_by_stem:
                    cskel = cand
            if not cskel:
                for st in strings[2:8]:
                    low_c = st.strip().lower()
                    if low_c in self._costume_skel_map or low_c in self._skel_by_stem:
                        cskel = st.strip()
                        break
            has_mset = False
            for st in strings:
                cg = self.resolver.get_cgeo(st)
                if cg is not None and self._resolve_mset_for_cgeo(cg) is not None:
                    has_mset = True
                    break
            skel_path = (
                resolve_skeleton_by_name(self.vfs, cskel, self._costume_skel_map, self._skel_by_stem)
                if cskel
                else None
            )
            return cskel, skel_path, has_mset

        # 1. Species.Bin non-ship playable / BOFF presets
        if self.vfs.exists("Bin/Species.Bin"):
            sp_blob = self.vfs.read_bytes("Bin/Species.Bin")
            for rec in iter_inline_records(sp_blob):
                species_id, _ = read_pstr(rec, 0)
                if not species_id or species_id.lower().startswith("ship_"):
                    continue
                strs = [s.decode("ascii", errors="ignore") for s in _STR_SCAN_RE.findall(rec)]
                sp_key = species_id.lower()
                sp_name = msgs.get(f"species.{sp_key}.name", "") or species_id.replace("_", " ").title()
                cat = "BOFF" if sp_key.startswith("boff_") else "SPECIES"

                for idx, s in enumerate(strs):
                    low_s = s.lower()
                    if low_s.startswith("species.") and ".costume." in low_s and idx + 1 < len(strs):
                        pname = msgs.get(low_s, strs[idx - 1] if idx > 0 else s.rsplit(".", 1)[-1]).strip()
                        costume_id = strs[idx + 1].strip()
                        low_cid = costume_id.lower()
                        if not costume_id or low_cid in seen_costumes or not self._player_costumes.has(costume_id):
                            continue
                        cskel, skel_path, has_mset = _extract_skel_and_has_mset(costume_id)
                        if not has_mset:
                            continue
                        seen_costumes.add(low_cid)
                        disp = f"{pname} ({sp_name})" if pname and pname.lower() != sp_name.lower() else sp_name
                        entries.append(
                            CharacterEntry(
                                costume_id=costume_id,
                                display_name=disp,
                                category=cat,
                                species_id=species_id,
                                costume_skeleton=cskel,
                                skel_path=skel_path or "",
                                source="species",
                            )
                        )

        # 2. Playercostume.Bin characters, NPCs, BOFFs, Creatures, Outfits
        skip_folders = ("/ships/", "/costume_fx/", "/objects/", "/turret/", "/drones/")
        for name, filepath, _ofs in self._player_costumes.entries:
            low_fp = filepath.replace("\\", "/").lower()
            low_name = name.lower()
            if any(sf in low_fp for sf in skip_folders):
                continue
            if low_name in seen_costumes or low_name.endswith("_unlock"):
                continue

            cskel, skel_path, has_mset = _extract_skel_and_has_mset(name)
            if not has_mset:
                continue
            seen_costumes.add(low_name)
            cat = _classify_costume_category(filepath, name)
            entries.append(
                CharacterEntry(
                    costume_id=name,
                    display_name=_clean_display_name(name),
                    category=cat,
                    species_id="",
                    costume_skeleton=cskel,
                    skel_path=skel_path or "",
                    source="costume",
                )
            )

        # Disambiguate duplicate display names (e.g. multiple presets of same species)
        name_counts: Dict[str, int] = {}
        for e in entries:
            k = e.display_name.lower()
            name_counts[k] = name_counts.get(k, 0) + 1
        for e in entries:
            if name_counts.get(e.display_name.lower(), 0) > 1:
                e.display_name = f"{e.display_name} [{e.costume_id}]"

        entries.sort(key=lambda e: (0 if e.source == "species" else 1, e.display_name.lower()))
        self.characters = entries
        self._by_id = {e.costume_id.lower(): e for e in entries}

        # Populate animation counts for unique resolved character skeletons
        unique_skels = list(dict.fromkeys(e.skel_path for e in entries if e.skel_path))
        if unique_skels:
            anim_counts = count_importable_animations_for_skeletons(self.vfs, unique_skels)
            for e in entries:
                if e.skel_path:
                    e.anim_count = anim_counts.get(e.skel_path.replace("\\", "/").lower(), 0)

    def _resolve_mset_for_cgeo(self, cgeo: CostumeGeoRecord) -> Optional[str]:
        for cand in (cgeo.mset_name, cgeo.name, cgeo.model_name):
            low = cand.strip().lower()
            if low and low in self._mset_by_stem:
                return self._mset_by_stem[low]
        return None

    def _parts_from_record(self, record: CostumeRecord) -> List[CharacterPartSpec]:
        """Character parts of a decoded costume: each with its CGEO, CMAT, CTEX choices and colours."""
        parts: List[CharacterPartSpec] = []
        seen_cgeo: set[str] = set()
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
                CharacterPartSpec(
                    cgeo_name=cg.name,
                    bone=cg.bone or cp.bone,
                    mset_path=mset_path,
                    model_name=cg.model_name,
                    material_name=mat_name,
                    ctex_names=cp.ctex_names,
                    colors=cp.colors,
                    skin_color=record.skin_color,
                )
            )
        return parts

    def _skel_path_for(self, entry: CharacterEntry) -> Optional[str]:
        skel_path = entry.skel_path or (
            resolve_skeleton_by_name(self.vfs, entry.costume_skeleton, self._costume_skel_map, self._skel_by_stem)
            if entry.costume_skeleton
            else None
        )
        return skel_path or None

    def resolve_character_parts(
        self,
        entry: CharacterEntry,
    ) -> Tuple[List[CharacterPartSpec], Optional[str]]:
        """Decode Playercostume.Bin + Costumegeometry.Bin into character parts, materials, and `.skel` path."""
        self.ensure_loaded()
        if self._player_costumes is None:
            return [], None

        # The costume decoded with the client's ParseTable gives every part's CMAT, CTEX choices and
        # colours exactly. The string scan below is the fallback for records that do not decode.
        record = decode_costume(self._player_costumes, entry.costume_id)
        if record is not None and record.parts:
            parts = self._parts_from_record(record)
            if parts:
                return parts, self._skel_path_for(entry)

        strings = self._player_costumes.get_strings(entry.costume_id)
        if not strings:
            return [], None

        parts: List[CharacterPartSpec] = []
        # Track all CGEO slots (including M_Hair_None with no .mset) for 1:1 alignment with PSS color quads
        part_slot_indices: List[int] = []
        total_cgeo_slots = 0
        seen_cgeo: set[str] = set()
        bone_explicit_mat: Dict[str, str] = {}
        last_part_has_explicit_mat = False
        in_part_ctexs = False

        for s in strings:
            # Inside a part's CTEX list after its CMAT: consume CTEX strings before checking CGEO
            # (prevents CTEX names that collide with another CGEO, like F_Chestblendhead_02, from spawning duplicate parts)
            if in_part_ctexs and parts and last_part_has_explicit_mat and self.resolver.has_ctex_def(s):
                parts[-1].ctex_names = (*parts[-1].ctex_names, s)
                continue

            cg = self.resolver.get_cgeo(s)
            if cg is not None:
                in_part_ctexs = False
                low_cg = cg.name.lower()
                if low_cg in seen_cgeo:
                    last_part_has_explicit_mat = True
                    continue
                seen_cgeo.add(low_cg)
                slot_idx = total_cgeo_slots
                total_cgeo_slots += 1
                mset_path = self._resolve_mset_for_cgeo(cg)
                if not mset_path:
                    last_part_has_explicit_mat = True
                    continue
                parts.append(
                    CharacterPartSpec(
                        cgeo_name=cg.name,
                        bone=cg.bone,
                        mset_path=mset_path,
                        model_name=cg.model_name,
                        material_name="",
                    )
                )
                part_slot_indices.append(slot_idx)
                last_part_has_explicit_mat = False
                continue

            if parts and not last_part_has_explicit_mat and self.resolver.has_material_def(s):
                parts[-1].material_name = s
                last_part_has_explicit_mat = True
                in_part_ctexs = True
                if parts[-1].bone:
                    bone_explicit_mat.setdefault(parts[-1].bone.lower(), s)
                continue

            if self.resolver.has_ctex_def(s):
                if parts:
                    parts[-1].ctex_names = (*parts[-1].ctex_names, s)
                    in_part_ctexs = True
                continue

            # Non-CGEO / non-CMAT / non-CTEX token (e.g. next costume bone header like Stf_Uniformlower)
            in_part_ctexs = False

        # Mirror explicit L/R bone materials (e.g. Sto_Tholian.Arml -> Sto_Tholian.Armr)
        for part in parts:
            if not part.material_name and part.bone:
                mirror = _mirror_bone_name(part.bone)
                if mirror and mirror in bone_explicit_mat:
                    part.material_name = bone_explicit_mat[mirror]

        # Fill any still-empty materials from Costumegeometry defaults
        for part in parts:
            if not part.material_name:
                cg = self.resolver.get_cgeo(part.cgeo_name)
                if cg and cg.materials:
                    part.material_name = cg.materials[0]

        skin_color, quads = extract_costume_colors(self._player_costumes, entry.costume_id)
        for part in parts:
            part.skin_color = skin_color
        if quads and len(quads) == total_cgeo_slots:
            for part, slot_idx in zip(parts, part_slot_indices):
                part.colors = quads[slot_idx]
        elif quads and len(quads) == len(parts):
            for part, quad in zip(parts, quads):
                part.colors = quad

        return parts, self._skel_path_for(entry)

    def search_characters(
        self,
        query: str = "",
        *,
        category: str = "ALL",
        include_overlays: bool = False,
        include_test: bool = False,
        only_animated: bool = False,
        limit: int = 500,
    ) -> List[CharacterEntry]:
        self.ensure_loaded()
        q = query.strip().lower()
        cat = category.strip().upper()
        out: List[CharacterEntry] = []
        for entry in self.characters:
            if entry.category == "TEST" and not include_test and cat != "TEST":
                continue
            if entry.category == "OUTFITS" and not include_overlays and cat != "OUTFITS":
                continue
            if cat and cat != "ALL" and entry.category != cat:
                continue
            if only_animated and entry.anim_count <= 0:
                continue
            if q:
                hay = f"{entry.display_name} {entry.costume_id} {entry.species_id} {entry.costume_skeleton} {entry.category}".lower()
                if q not in hay:
                    continue
            out.append(entry)
            if limit > 0 and len(out) >= limit:
                break
        return out

    def get_character(self, costume_id: str) -> Optional[CharacterEntry]:
        self.ensure_loaded()
        return self._by_id.get(costume_id.strip().lower())
