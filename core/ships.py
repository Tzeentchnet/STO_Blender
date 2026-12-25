"""STO Retail Ship & Ship Kit catalog and assembly resolver."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

from .atrk import count_importable_animations_for_skeletons, find_animations_for_skeleton
from .cryptic_bin import PackedStructBin, iter_inline_records, load_english_messages, read_pstr
from .fx_costumes import FxTransform, StoFxCostumeIndex
from .hogg import StoVfs
from .index_cache import restore_catalog_state, save_catalog_state
from .material_db import MaterialOverrides
from .materials import CostumeGeoRecord, StoMaterialResolver
from .modelheaders import StoModelHeaders
from .mset import parse_mset_bytes
from .player_costume import CostumeRecord, decode_costume
from .skeletons import load_costume_skeleton_map
from .vanity_shields import StoVanityShieldIndex, VanityShield

_STR_SCAN_RE = re.compile(rb"[\x20-\x7e]{3,160}")
_SHIP_WIDE_MOUNTPOINTS = ("shipcenter", "shipwidefx")
_KIT_PREFIX_RE = re.compile(r"^(?:geo_)?(ship_[a-z0-9]+_[a-z0-9]+)_", re.IGNORECASE)
# (style key, .mset path, Costumegeometry record) of a part a skin can restyle
_StylePart = Tuple[str, str, CostumeGeoRecord]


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
    overrides: Optional[MaterialOverrides] = None  # the costume's changes to the material's constants


@dataclass(slots=True)
class ShipFxCostume:
    """A costume an FX of the ship's skeleton spawns on one of its bones (see `core/fx_costumes.py`).

    It runs on its own skeleton (`skeleton_path`), which follows `bone`, and plays `clip_path` in a loop.
    `transforms` place that skeleton relative to the bone: the FX keyframes down its chain, outermost first.
    """

    costume_id: str
    bone: str
    skeleton_path: str
    parts: List[ShipPartSpec]
    clip_path: Optional[str] = None
    transforms: Tuple[FxTransform, ...] = ()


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
    default_costume_id: str = ""  # the species' first preset: the look the kit's parts are styled after


@dataclass(slots=True)
class ShipKitSkin:
    """One look a kit can be shown in: a preset costume of its species, or a hull material from the tailor.

    `styles` maps a part's style key (a kit part's lowercase .mset path, a retail ship part's lowercase
    Costumegeometry name) to its material, Ctex choices and colours; a part with no entry takes its
    Costumegeometry default material.

    `parts`, set on a kit's preset skins, holds the style keys of the kit parts the preset wears: the skin
    shows those and hides the kit's other parts, so each preset is also a configuration (the Aetherian
    Dreadnought's own mission pod rather than the Nirvana's). None leaves the parts shown as they are.
    """

    skin_id: str  # "preset:<costume id>" or "material:<material name>"
    label: str
    description: str
    styles: Dict[str, ShipPartSpec]
    parts: Optional[FrozenSet[str]] = None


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


def is_ship_root_proxy(
    vfs: StoVfs,
    resolver: StoMaterialResolver,
    model_headers: StoModelHeaders,
    mset_path: str,
) -> bool:
    """True if the .mset is a ship's untextured root proxy: a mesh the game never draws.

    Geo_Ship_Fed_Fc1_Type4 is a 1.4-unit grey dome that only carries the ship-wide mountpoints (shipcenter,
    shipwidefx, every weapon hardpoint) of the Ship_Fed_Fc1_Type4 costume; it imported at the centre of the
    Fc1 kit. Gnr_Gd2_Type1, Gnr_Ge2_Type1 and Fer_Fc1_Player_Type1 are greybox copies of hulls their kits
    already show. Such a file has ship-wide mountpoints and no material that finds a diffuse or normal
    texture. Callers also check that the part has no Costumegeometry record and no part token in its name.
    """
    stem = os.path.basename(mset_path).rsplit(".", 1)[0]
    try:
        mset = parse_mset_bytes(vfs.read_bytes(mset_path), max_lod=0)
    except Exception:
        return False
    shown = [m for m in mset.models if m.lods and not m.name.lower().endswith("_hidden")]
    if not shown:
        return False
    if not any(
        key in (model_headers.get_mountpoints(m.name, stem) or {}) for m in shown for key in _SHIP_WIDE_MOUNTPOINTS
    ):
        return False
    for model in shown:
        for mat in model.lods[0].materials:
            ts = resolver.resolve_material(mat, model_stem=stem, model_name=model.name)
            if ts.diffuse or ts.normal:
                return False
    return True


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
        self._costume_skel_map: Dict[str, str] = {}  # lowercase costume skeleton name -> .skel path
        self._fx_index: Optional[StoFxCostumeIndex] = None
        self._costume_names: Optional[Dict[str, str]] = None  # lowercase -> Playercostume.Bin record name
        self._vanity_index: Optional[StoVanityShieldIndex] = None
        self._loaded = False

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        self.resolver.ensure_loaded()
        transient = ("_skel_resolve_cache", "_kit_by_key", "_fx_index", "_costume_names", "_vanity_index")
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
        self._costume_skel_map = load_costume_skeleton_map(self.vfs)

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
        kit_claimed: set = set()  # lowercase .mset paths held by a species kit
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
                    kit_claimed.update(mp.lower() for mp in kit_msets)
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
                        default_costume_id=presets[0][1] if presets else "",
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

        # Add remaining VFS-only ship kit prefixes not represented by Species.Bin. A prefix whose code a
        # species kit uses is skipped unless that kit left some of its msets out (another species' parts
        # under the same code, such as Ship_Fek_Fc1 next to the Federation Fc1): those form their own kit.
        extra_kits: List[ShipKitEntry] = []
        for full_px, msets in ship_msets_by_prefix.items():
            code = full_px.rsplit("_", 1)[-1]
            if full_px.lower() in seen_kit_codes:
                continue
            if code in seen_kit_codes:
                msets = [mp for mp in msets if mp.lower() not in kit_claimed]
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

        cgeo_msets = set(mset_set)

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

        # The code token is shared across species: 'fc1' is also the Fek'ihri and Ferengi Ship_Fek_Fc1 /
        # Ship_Fer_Fc1, whose window pods have no bone on the Federation skeleton and floated at its origin.
        # An mset found only by code stays if it is of the kit's own prefix, or of a prefix the kit's
        # Costumegeometry records already use.
        if prefix:
            families = {prefix.lower()}
            for low_mp in cgeo_msets:
                m = _KIT_PREFIX_RE.match(os.path.basename(low_mp))
                if m:
                    families.add(m.group(1).lower())

            def _own_family(mp: str) -> bool:
                if mp.lower() in cgeo_msets:
                    return True
                m = _KIT_PREFIX_RE.match(os.path.basename(mp))
                return m is None or m.group(1).lower() in families

            mset_list = [mp for mp in mset_list if _own_family(mp)]

        return mset_list, cgeo_names, prefix

    def _resolve_mset_for_cgeo(self, cgeo: CostumeGeoRecord) -> Optional[str]:
        for cand in (cgeo.mset_name, cgeo.name, cgeo.model_name):
            low = cand.strip().lower()
            if low and low in self._mset_by_stem:
                return self._mset_by_stem[low]
        return None

    def resolve_skeleton_path(self, skeleton_name: str, fallback_code: str = "") -> Optional[str]:
        """The .skel of a costume skeleton, as the client looks it up (``core/skeletons.py``).

        A name missing from those tables (a kit found only by its files has none) is matched against
        the .skel file names instead, then ``fallback_code``.
        """
        q = skeleton_name.strip().lower()
        if q in self._costume_skel_map:
            return self._costume_skel_map[q]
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

    def _decode_costume(self, costume_id: str) -> Optional[CostumeRecord]:
        return decode_costume(self._player_costumes, costume_id, self.resolver.material_db.costume_texture)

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
                    overrides=cp.overrides or None,
                )
            )
        return parts

    def resolve_fx_costumes(self, costume_skeleton: str, skel_bone_names: Sequence[str]) -> List[ShipFxCostume]:
        """Costumes the FX of a ship's costume skeleton spawn on its bones, ready to import.

        Empty for nearly every ship; the Aetherian ships wear their spinning, resizing pieces this way.
        """
        self.ensure_loaded()
        if self._player_costumes is None or not costume_skeleton:
            return []
        if self._fx_index is None:
            self._fx_index = StoFxCostumeIndex(self.vfs)
        if self._costume_names is None:
            self._costume_names = {n.lower(): n for n in self._player_costumes.all_names()}
        names = self._costume_names
        attachments = self._fx_index.ship_attachments(
            costume_skeleton, skel_bone_names, lambda s: names.get(s.strip().lower())
        )
        out: List[ShipFxCostume] = []
        records: Dict[str, object] = {}
        for att in attachments:
            if att.costume_id not in records:
                records[att.costume_id] = self._decode_costume(att.costume_id)
            record = records[att.costume_id]
            if record is None or not record.skeleton:
                continue
            parts = self._parts_from_record(record)
            skel_path = self.resolve_skeleton_path(record.skeleton)
            if not parts or not skel_path:
                continue
            move = self._fx_index.pick_move(record.skeleton, record.anim_bits)
            clip = self._find_clip(move, skel_path) if move else None
            out.append(ShipFxCostume(att.costume_id, att.bone, skel_path, parts, clip, att.transforms))
        return out

    def _vanity(self) -> StoVanityShieldIndex:
        if self._vanity_index is None:
            if self._fx_index is None:
                self._fx_index = StoFxCostumeIndex(self.vfs)
            self._vanity_index = StoVanityShieldIndex(self._fx_index.fx_bin(), self.resolver.has_material_def)
        return self._vanity_index

    def vanity_shields(self) -> List[VanityShield]:
        """Every vanity shield hull look (see `core/vanity_shields.py`), sorted by label."""
        return self._vanity().shields()

    def get_vanity_shield(self, shield_id: str) -> Optional[VanityShield]:
        """A vanity shield by its id or any FX that gives its look, or None."""
        return self._vanity().get(shield_id)

    def _find_clip(self, move: str, skel_path: str) -> Optional[str]:
        """The .atrk a chart move plays: the skeleton's clip of that name, else any clip of that name."""
        low = move.strip().lower()

        def stem(p: str) -> str:
            return p.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()

        for p in find_animations_for_skeleton(self.vfs, skel_path):
            if stem(p) == low:
                return p
        return next((p for p in self.vfs.atrk_paths if stem(p) == low), None)

    def resolve_retail_ship_parts(
        self,
        entry: RetailShipEntry,
    ) -> Tuple[List[ShipPartSpec], Optional[str]]:
        """Decode Playercostume.Bin + Costumegeometry.Bin into exact ship parts, materials, and skeleton."""
        self.ensure_loaded()
        if self._player_costumes is None:
            return [], None

        record = self._decode_costume(entry.costume_id)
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

    def _kit_part_cgeos(self, kit: ShipKitEntry) -> List[_StylePart]:
        """`(style key, mset path, Costumegeometry record)` of each kit part that has a record.

        A kit part is keyed by its lowercase .mset path: each kit .mset is imported once.
        """
        out: List[_StylePart] = []
        for mset_path in kit.mset_paths:
            stem = os.path.basename(mset_path).rsplit(".", 1)[0]
            cg = self.resolver._find_cgeo(stem, stem)
            if cg is not None:
                out.append((mset_path.lower(), mset_path, cg))
        return out

    def _styles_from_costume(self, parts: List[_StylePart], costume_id: str) -> Dict[str, ShipPartSpec]:
        """Material, Ctex choices and colours for `parts`, taken from a preset costume.

        Left alone, each part takes the first material its Costumegeometry record lists, and those lists
        differ between parts of one ship: the Re5 hull lists only `Ship_Rmn_Type2` while its nacelles,
        saucer and stanchions list `Ship_Rmn_Typev` first, so the kit came out in two skins. In game one
        material is chosen per bucket (hull, windows, ...) and shared by every part in it.

        A part the costume uses gets that part's spec. Any other part gets the costume's material for its
        bucket: window pods always, other parts only if their material list overlaps those of the costume's
        parts in that bucket, so a glass or power-core part keeps its own material. Keys are the parts'
        style keys; a part with no entry keeps its default material.
        """
        entry = self.get_retail_ship(costume_id) if costume_id else None
        if entry is None:
            return {}
        specs, _ = self.resolve_retail_ship_parts(entry)
        if not specs:
            return {}

        by_cgeo: Dict[str, ShipPartSpec] = {}
        bucket_specs: Dict[str, List[ShipPartSpec]] = {}
        bucket_allowed: Dict[str, set] = {}
        for spec in specs:
            if not spec.material_name:
                continue
            by_cgeo.setdefault(spec.cgeo_name.lower(), spec)
            bucket = _classify_material_bucket(spec.cgeo_name, spec.bone, spec.mset_path)
            bucket_specs.setdefault(bucket, []).append(spec)
            allowed = bucket_allowed.setdefault(bucket, set())
            allowed.add(spec.material_name.lower())
            cg = self.resolver.get_cgeo(spec.cgeo_name)
            if cg is not None:
                allowed.update(m.lower() for m in cg.materials)

        # The bucket's material is the one most of its parts use; its first part supplies Ctex and colours.
        bucket_rep: Dict[str, ShipPartSpec] = {}
        for bucket, group in bucket_specs.items():
            counts: Dict[str, int] = {}
            for spec in group:
                low = spec.material_name.lower()
                counts[low] = counts.get(low, 0) + 1
            top = max(counts, key=lambda m: counts[m])  # ties: first seen
            bucket_rep[bucket] = next(s for s in group if s.material_name.lower() == top)

        out: Dict[str, ShipPartSpec] = {}
        for key, mset_path, cg in parts:
            spec = by_cgeo.get(cg.name.lower())
            if spec is None:
                bucket = _classify_material_bucket(cg.name, cg.bone, mset_path)
                rep = bucket_rep.get(bucket)
                if rep is None:
                    continue
                # Window pods are lit glass whatever their list says; other parts must share a material family.
                if bucket != "winpod" and not any(m.lower() in bucket_allowed[bucket] for m in cg.materials):
                    continue
                spec = rep
            out[key] = spec
        return out

    def resolve_kit_part_styles(self, kit: ShipKitEntry, costume_id: str = "") -> Dict[str, ShipPartSpec]:
        """A kit's parts styled after a preset costume (see `_styles_from_costume`).

        `costume_id` defaults to the kit's default costume, the species' first preset.
        """
        self.ensure_loaded()
        return self._styles_from_costume(self._kit_part_cgeos(kit), costume_id or kit.default_costume_id)

    def resolve_kit_preset_parts(self, kit: ShipKitEntry, costume_id: str = "") -> FrozenSet[str]:
        """Lowercase .mset paths of the kit parts a preset costume wears (its configuration).

        `costume_id` defaults to the kit's default costume. Empty unless at least half of the costume's hull
        parts (not window pods or decals) are the kit's: a kit keyed by a shared species code can carry
        another faction's preset (the Kazon Kd1 kit and the Klingon Kd1a presets), which wears the kit's
        window pods and decals but none of its hull.
        """
        self.ensure_loaded()
        entry = self.get_retail_ship(costume_id or kit.default_costume_id)
        if entry is None:
            return frozenset()
        specs, _ = self.resolve_retail_ship_parts(entry)
        kit_paths = {mp.lower() for mp in kit.mset_paths}
        worn = frozenset(low for spec in specs if (low := spec.mset_path.lower()) in kit_paths)
        structure = [spec for spec in specs if spec.part_kind == "hull"] or specs
        if 2 * sum(spec.mset_path.lower() in kit_paths for spec in structure) < len(structure):
            return frozenset()
        return worn

    def _species_preset_ids(self, species_id: str) -> List[str]:
        if not species_id:
            return []
        return [e.costume_id for e in self.retail_ships if e.source == "species" and e.species_id == species_id]

    def _preset_skin(self, costume_id: str, styles: Dict[str, ShipPartSpec]) -> Optional[ShipKitSkin]:
        entry = self.get_retail_ship(costume_id)
        if not styles or entry is None:
            return None
        return ShipKitSkin(
            skin_id=f"preset:{costume_id}",
            label=f"Preset: {entry.preset_name}",
            description=f"{entry.display_name} [{costume_id}]: the preset's materials and colours",
            styles=styles,
        )

    def _material_skins(self, parts: List[_StylePart], base: Dict[str, ShipPartSpec]) -> List[ShipKitSkin]:
        """One skin per hull material the ship tailor offers for `parts`, each on top of `base`.

        Only hull parts whose Costumegeometry record lists two or more materials offer a choice; a one-item
        list is a fixed piece (the Constitution's `Tos_Nacelle_Outer` caps). Offered are the materials listed
        by at least half as many of those parts as the most-listed material (Rb3's 14, from "Aged Romulan"
        to "T'Varo"), so a material only a few bridge-overlay parts list is not offered.

        A material skin puts that material, with its own default colours, on every hull part that lists it,
        and on every hull part that lists none but wears one of the offered materials in `base` (a few
        parts, such as damaged versions, have empty lists).
        Window pods, decals and the other parts keep their `base` style.
        """
        hull_parts = [
            (key, mp, cg) for key, mp, cg in parts if _classify_material_bucket(cg.name, cg.bone, mp) == "hull"
        ]
        counts: Dict[str, int] = {}
        spelling: Dict[str, str] = {}
        for _key, _mp, cg in hull_parts:
            listed = list(dict.fromkeys(m.lower() for m in cg.materials))
            if len(listed) < 2:
                continue
            for m in listed:
                counts[m] = counts.get(m, 0) + 1
            for m in cg.materials:
                spelling.setdefault(m.lower(), m)
        need = (max(counts.values(), default=0) + 1) // 2
        offered = [
            spelling[m] for m, n in counts.items() if n >= need and self.resolver.has_material_def(spelling[m])
        ]  # first-listed order
        offered_low = {m.lower() for m in offered}

        skins: List[ShipKitSkin] = []
        for mat in offered:
            low_mat = mat.lower()
            styles = dict(base)
            for key, mset_path, cg in hull_parts:
                listed = {m.lower() for m in cg.materials}
                if low_mat in listed:
                    pass
                elif listed or key not in base or base[key].material_name.lower() not in offered_low:
                    continue
                styles[key] = ShipPartSpec(
                    cgeo_name=cg.name,
                    bone=cg.bone,
                    mset_path=mset_path,
                    model_name=cg.model_name,
                    material_name=mat,
                    part_kind="hull",
                )
            nice = self.resolver.material_display_name(mat)
            skins.append(
                ShipKitSkin(
                    skin_id=f"material:{mat}",
                    label=nice or mat,
                    description=f"Hull material {mat}" + (f" ({nice})" if nice else ""),
                    styles=styles,
                )
            )
        return skins

    def resolve_kit_skins(self, kit: ShipKitEntry) -> List[ShipKitSkin]:
        """Every look the kit can take, the one it imports in first.

        First come the species' preset costumes, the default one leading, each styling the kit's parts as
        `resolve_kit_part_styles` does and showing the parts it wears (`resolve_kit_preset_parts`); then the
        tailor's hull materials (`_material_skins`) on top of the default preset, which keep the parts shown.
        A kit with no preset leads with "Default", each part's own default material.
        """
        self.ensure_loaded()
        parts = self._kit_part_cgeos(kit)
        preset_ids = [kit.default_costume_id] if kit.default_costume_id else []
        preset_ids += [c for c in self._species_preset_ids(kit.species_id) if c not in preset_ids]
        skins: List[ShipKitSkin] = []
        for cid in preset_ids:
            skin = self._preset_skin(cid, self._styles_from_costume(parts, cid))
            if skin is not None:
                skin.parts = self.resolve_kit_preset_parts(kit, cid) or None
                skins.append(skin)
        if not skins:  # no preset: the parts' own Costumegeometry defaults are the look to come back to
            skins.append(
                ShipKitSkin(skin_id="default", label="Default", description="Each part's default material", styles={})
            )
        return skins + self._material_skins(parts, skins[0].styles)

    def resolve_retail_skins(self, entry: RetailShipEntry) -> List[ShipKitSkin]:
        """Every look an assembled retail ship can take, its own costume first. Styles are keyed by lowercase
        Costumegeometry name.

        Its own costume's parts are the look it imports in. The other presets of its species come next: each
        restyles the parts it can (see `_styles_from_costume`) and leaves the rest as imported. Then come the
        tailor's hull materials (`_material_skins`) on top of the ship's own look. NPC and hero ships (no
        species) get their own look and the hull materials.
        """
        self.ensure_loaded()
        specs, _ = self.resolve_retail_ship_parts(entry)
        own: Dict[str, ShipPartSpec] = {}
        parts: List[_StylePart] = []
        for spec in specs:
            # Keyed by Costumegeometry name: Fs5a shows one mission-pod window mesh twice, once per CGEO,
            # with two materials.
            key = spec.cgeo_name.lower()
            if key in own:
                continue
            own[key] = spec
            cg = self.resolver.get_cgeo(spec.cgeo_name)
            if cg is not None:
                parts.append((key, spec.mset_path, cg))
        if not own:
            return []
        first = self._preset_skin(entry.costume_id, own)
        if first is None:
            return []
        if entry.source != "species":
            first.label = "Default"
            first.description = f"{entry.display_name}: the ship's own materials and colours"
        skins = [first]
        for cid in self._species_preset_ids(entry.species_id):
            if cid.lower() == entry.costume_id.lower():
                continue
            restyled = self._styles_from_costume(parts, cid)
            if restyled:
                skin = self._preset_skin(cid, {**own, **restyled})
                if skin is not None:
                    skins.append(skin)
        return skins + self._material_skins(parts, own)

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
