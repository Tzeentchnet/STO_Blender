"""Vanity shields: shield items that re-skin a ship's hull while they are equipped.

A vanity shield (and a reputation or lockbox shield set with a hull look) runs an FX on the ship. The FX
names one ``Materials.Bin`` material and the costume bones whose parts take it. The client does the rest:
every part on one of those bones is drawn with that material. The ships' hull textures share one atlas
layout per faction, so a single material fits every hull. The Baseball shields' ``Ship_Mat_Baseball_*``
materials reuse the Risian ``Ship_Mat_Ris_Type2_D`` texture under each team's colours.

The FX is usually a pair in ``Dynfx.Bin``: ``Cfx_<item>_Materialswap`` starts the swap and kills it on
cloak, and its child ``C1_<item>_Materialswap`` holds the swap itself:

    C1_Lbfx_Cb32_Borg_Vanity_Shield_Materialswap, <.Dfx path>, Start, Ship_Brg_Typeh3, Shipwidefx,
    Nacellel, Naceller, ..., Missionpod, Saucer, Hull, ..., Stanchionrgun, Killshieldswap, Kill

The bone names are costume bones without their ship prefix: ``Saucer`` stands for ``Fc4_Saucer`` and
``Aetd1_Saucer``. Window pods (``Fc4_Saucerwinpods``), decals (``Fc4_Saucerdecal``) and the ``*aa`` glass and
accent pieces are not listed, so they keep their own materials. The Omega shield adds ``Nacellelaa``.

The records are read as string lists, like the FX-spawned costumes (`fx_costumes.py`). A record is a
vanity shield swap when its name mentions a shield (not a test), it lists the core hull bones, and it names
a ship hull material (``Ship_*`` / ``Mat_Ship_*``). That leaves out combat overlays (``Fx_*`` / ``Mfx_*``
materials), damage decals and cloak effects, which use the same mechanism. Records that swap in the same
material are one look and are merged.

The item names the game shows (``Itemdef``) are server data: the client keeps no link from an item to its
FX. Labels come from `_KNOWN_LABELS` for shields matched by hand to their in-game names, and from the FX
name otherwise.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Dict, FrozenSet, Iterable, List, Optional, Tuple

# A swap record lists these (all of them); no other FX that names a hull material does.
_CORE_HULL_BONES = frozenset({"hull", "saucer", "nacellel", "naceller"})
# Event and attachment names in a swap record's string list that are not costume bones.
_NOT_BONES = frozenset({"start", "kill", "killshieldswap", "cloak", "decloak", "shipwidefx"})
_HULL_MATERIAL_PREFIXES = ("ship_", "mat_ship_")

# FX name tokens that say nothing about which item it is.
_DROP_TOKENS = frozenset(
    {
        "c", "c1", "cfx", "materialswap", "shieldfx", "costumefx", "lbfx", "lockboxfx", "ship", "item",
        "eventreward", "reputationpowers", "loot", "summer", "er",
    }
)
_LOCKBOX_RE = re.compile(r"^cb(\d+)$")
# FX name abbreviations spelled out in labels.
_WORDS: Dict[str, str] = {
    "bre": "Breen", "jem": "Jem'Hadar", "rom": "Romulan", "rmn": "Romulan", "rem": "Reman", "und": "Undine",
    "thol": "Tholian", "neut": "Neutral", "klg": "Klingon", "fed": "Federation", "baj": "Bajoran",
    "ico": "Iconian", "fek": "Fek'Ihri", "fekihri": "Fek'Ihri", "disco": "Discovery", "pvp": "PvP",
    "rp": "Reputation", "rep": "Reputation", "memalpha": "Memory Alpha", "aegisset": "Aegis Set", "int": "Intel",
}

# Names the game shows, keyed by the lowercase swap material. They were matched by hand to the game's vanity
# shield list, which runs in release order: lockbox shields by their FX's lockbox number (Cb25 Tzenkethi ...
# Cb42 Platinum), reputation sets in reputation order (tier set, then T6 vanity), each checked against the
# look. "(no item)" marks a swap that no item costume (``Defs/Costumes/Ships/Prt``) uses. Shields not listed
# are labelled from their FX name.
_KNOWN_LABELS: Dict[str, str] = {
    "ship_mat_baseball_niners": 'Baseball Vanity Shield: Deep Space "Niners"',
    "ship_mat_baseball_logicians": "Baseball Vanity Shield: Vulcan Logicians",
    "ship_mat_baseball_claws": "Baseball Vanity Shield: Caitian Claws",
    "ship_mat_baseball_liquidators": "Baseball Vanity Shield: Ferenginar Liquidators",
    "ship_mat_baseball_titans": "Baseball Vanity Shield: Bozeman Titans",
    "ship_mat_baseball_slime_devils": "Baseball Vanity Shield: Denebian Slime Devils",
    "ship_mat_baseball_workbees": "Baseball Vanity Shield: Workbees",
    "ship_mat_baseball_stem_bolts": "Baseball Vanity Shield: Stem Bolts",
    "ship_mat_baseball_blue_bores": "Baseball Vanity Shield: Andorian Blue Bores",
    "ship_tzn_mat_type1": "Tzenkethi Vanity Shield",
    "ship_mat_fed_dsc_type1": "Discovery Vanity Shield (FED)",
    "ship_mat_klg_src_type1": "Discovery Vanity Shield (KDF)",
    "ship_fer_type4_summer2015": "Ferengi Vanity Shield",
    "ship_drz_type1": "Hur'q Vanity Shield",
    "ship_mat_ter_type1": "Emperor's Vanity Shield",
    "ship_mat_fed_dsc_section_31_type1": "Section 31 Vanity Shield",
    "mat_ship_fed_kelvin_type2": "Kelvin Divergence Vanity Shield (FED)",
    "ship_mat_klg_kelvin_type2": "Kelvin Divergence Vanity Shield (KDF)",
    "ship_brg_typeh3": "Borg Vanity Shield",
    "ship_mat_bau_baud1_type1": "Ba'ul Vanity Shield",
    "ship_mat_fed_discovery_refit_type1": "Discovery Refit Vanity Shield",
    "ship_mat_fed_protostar_type1": "Prodigy Vanity Shield",
    "ship_mat_shrike_type1_vanity": "Shrike Vanity Shield",
    "ship_mat_brn_courier_type1": "Breen Courier Vanity Shield",
    "ship_mat_aet_hull_type1": "Platinum Vanity Shield",
    "ship_mat_fed_starfleet_32c": "32nd Century Federation Vanity Shield",
    "ship_mat_kfa_khitomer_vanity_type1": "Alliance Vanity Shield",
    "ship_prt_endeavor_vanity": "Endeavour Vanity Shield",
    "ship_prt_medical_tribute_vanity": "Medical Vanity Shield",
    "ship_prt_breast_cancer_awareness_overlay": "Pink Vanity Shield",
    "ship_mat_fed_dsc_section_31_type1_brg": "Omega Vanity Shield (no item)",
    "ship_prt_fed_overlay": "M.A.C.O. Resilient Shield Array",
    "ship_prt_klg_overlay": "Klingon Honor Guard Covariant Shield Array",
    "ship_prt_brg_overlay": "Assimilated Regenerative Shield Array",
    "ship_prt_antiiconian_type1": "Iconian Resistance Resilient Shield Array",
    "ship_prt_antiiconian_t6_type1": "Iconian Resistance Vanity Shield",
    "ship_prt_ex3_type1": "Temporal Defense Initiative Regenerative Shield Array",
    "ship_prt_ex3_t6_type1": "Temporal Defense Initiative Vanity Shield",
    "ship_mat_luk_shield": "Lukari Restoration Initiative Regenerative Shield Array",
    "ship_mat_luk_shield_t6": "Lukari Restoration Initiative Vanity Shield",
    "ship_mat_klg_s11": "Terran Task Force Covariant Shield Array",
    "ship_mat_klg_t6_s11": "Terran Task Force Vanity Shield",
    "ship_prt_uni_overlay": "Delta Alliance Unimatrix Shield Array",
    "ship_prt_uni_t6_overlay": "Delta Alliance Vanity Shield",
    "ship_prt_dsc_rep_overlay": "Tilly's Review-Pending Modified Shield",
    "ship_prt_dsc_rep_overlay_t6": "Discovery Legends Vanity Shield",
    "ship_tholian_type1": "Nukara Crystalline Resilient Shields",
    "ship_tholian_t6_type1": "Nukara Strikeforce Vanity Shield",
    "ship_mat_anc_prt_type1": "Dyson Regenerative Shield Array",
    "ship_mat_anc_prt_t6_type1": "Dyson Joint Command Vanity Shield",
    "ship_prt_neut_overlay": "Omega Force Shield Array",
    "ship_prt_antiundine_type1": "Counter-Command Covariant Shield Array",
    "ship_prt_antiundine_t6_type1": "8472 Counter-Command Vanity Shield",
    "ship_gamma_mat_rep_t6": "Gamma Task Force Vanity Shield",
    "ship_rem_rc1_type1": "Reman Advanced Prototype Covariant Shield Array",
    "ship_rmn_prt_type2": "Romulan Advanced Prototype Covariant Shield Array",
    "ship_prt_mem_overlay1": "Aegis Covariant Shield Array (FED)",
    "ship_prt_mem_overlay1klg": "Aegis Covariant Shield Array (KDF)",
    "ship_mat_pvp_t6_type2": "Competitive Wargames Vanity Shield",
    "ship_fek_type3": "Fek'Ihri Vanity Shield",
    "ship_mat_fek_feks1_vanity": "Fek'Ihri Soulfire Vanity Shield",
    "ship_mat_ec_viridian_type1": "Emerald Chain Intel Juggernaut Vanity Shield",
    "ship_prt_neut_overlay_t6": "Omega Force Vanity Shield",
    "ship_mat_rmn_re8_vanity": "Zhat Vash Vanity Shield",
    "ship_mat_cos_cose1_type1": "Courier Raider Vanity Shield",
    "ship_prt_cb38_confed_vanity": "A Safe Galaxy Refit Vanity Shield",
    "ship_rem_rc1_t6_type1": "New Romulus Reman Vanity Shield",
    "ship_jem_jf1_type1": "Jem'Hadar Resilient Shields",
    "ship_jem_mat_type5b": "Gamma Synergistic Resilient Shield Array",
    "ship_mat_baj_type1": "Bajor Defense Covariant Shield Array",
    "ship_mat_pvp_type2": "Prevailing Resilient Shield Array",
    "ship_brn_type2": "Dielectric Oscillation Resilient Shields",
    # Not in the item list the names above were matched against: named from their item costumes.
    "ship_prt_cryptic20_vanity": "Cryptic 20th Anniversary Vanity Shield",
    "ship_ela_type3_nvidia_vanity": "NVIDIA Vanity Shield",
    "ship_mat_vot_type1": "Voth Shield Set",
    "ship_ico_all_type2_zwrite": "Iconian Herald Vanity Shield (2026)",
    "ship_ico_all_type3_zwrite": "Iconian Herald Vanity Shield, Alternate (2026)",
    "ship_dis_mat_type1": "Lockbox 26 Vanity Shield (no item)",
}


@dataclass(frozen=True, slots=True)
class VanityShield:
    """One hull look a shield item gives: `material` on every part whose costume bone is in `bones`.

    `shield_id` is the FX that holds the swap (``C1_..._Materialswap``); `fx_names` lists every swap FX
    with this material (items that share a look), the first one being `shield_id`.
    """

    shield_id: str
    label: str
    material: str
    bones: FrozenSet[str]  # lowercase costume bone names without the ship prefix ("saucer", "nacellel")
    fx_names: Tuple[str, ...] = ()

    @property
    def description(self) -> str:
        return f"{self.label}: hull material {self.material} (FX {', '.join(self.fx_names or (self.shield_id,))})"


def costume_bone_key(bone: str) -> str:
    """A costume bone as a swap FX names it: lowercase, without the ship prefix (``Fc4_Saucer`` -> ``saucer``)."""
    low = (bone or "").strip().lower()
    return low.split("_", 1)[1] if "_" in low else low


def shield_covers_bone(shield: VanityShield, costume_bone: str) -> bool:
    """Whether `shield` re-skins a part on `costume_bone` (a Costumegeometry / costume part bone)."""
    return bool(costume_bone) and costume_bone_key(costume_bone) in shield.bones


def fx_label(fx_name: str) -> str:
    """A readable label from a swap FX name: ``C1_Rep_Iconian_Ship_Shieldfx_T6_Materialswap`` -> ``Rep Iconian T6``.

    A lockbox number (``Cb32``) goes last, as ``(Lockbox 32)``.
    """
    words: List[str] = []
    lockbox = ""
    for tok in fx_name.split("_"):
        low = tok.lower()
        if not low or low in _DROP_TOKENS:
            continue
        m = _LOCKBOX_RE.match(low)
        if m:
            lockbox = f"(Lockbox {int(m.group(1))})"
            continue
        if low in _WORDS:
            words.append(_WORDS[low])
        else:
            words.append(tok.upper() if re.fullmatch(r"t\d+|\d+c", low) else tok[:1].upper() + tok[1:])
    if words and not any(w.lower() == "shield" for w in words):
        words.append("Shield")
    if lockbox:
        words.append(lockbox)
    return " ".join(words) or fx_name


def _is_hull_material(name: str) -> bool:
    return name.strip().lower().startswith(_HULL_MATERIAL_PREFIXES)


def find_vanity_shields(
    names: Iterable[str],
    get_strings: Callable[[str], List[str]],
    has_material: Callable[[str], bool],
) -> List[VanityShield]:
    """Vanity shield swaps among FX records, sorted by label.

    `names` are the ``Dynfx.Bin`` record names, `get_strings` gives a record's string list (its name and
    ``.Dfx`` path first) and `has_material` says whether a name is a material the resolver can build.
    """
    by_material: Dict[str, Tuple[str, Dict[str, FrozenSet[str]]]] = {}  # material -> (spelling, {fx: bones})
    for name in names:
        low_name = name.lower()
        if "shield" not in low_name or "test" in low_name:
            continue
        try:
            strs = [s for s in get_strings(name)[2:] if isinstance(s, str)]
        except Exception:
            continue
        lows = [s.strip().lower() for s in strs]
        if not _CORE_HULL_BONES.issubset(lows):
            continue
        material = next((s for s in strs if _is_hull_material(s) and has_material(s)), None)
        if material is None:
            continue
        low_mat = material.lower()
        bones = frozenset(s for s in lows if s and s != low_mat and s not in _NOT_BONES)
        by_material.setdefault(low_mat, (material, {}))[1][name] = bones

    out: List[VanityShield] = []
    for low_mat, (material, fx_bones) in by_material.items():
        # Prefer a dedicated swap FX ("..._Materialswap") as the shield's id and label source.
        fx_names = sorted(fx_bones, key=lambda n: ("materialswap" not in n.lower(), n.lower()))
        lead = fx_names[0]
        label = _KNOWN_LABELS.get(low_mat) or fx_label(lead)
        out.append(
            VanityShield(shield_id=lead, label=label, material=material, bones=fx_bones[lead], fx_names=tuple(fx_names))
        )
    out.sort(key=lambda s: (s.label.lower(), s.shield_id.lower()))
    return out


class StoVanityShieldIndex:
    """Vanity shields read from a loaded ``Dynfx.Bin`` (`PackedStructBin`), on first use."""

    def __init__(self, fx_bin, has_material: Callable[[str], bool]) -> None:
        self._fx_bin = fx_bin
        self._has_material = has_material
        self._shields: Optional[List[VanityShield]] = None
        self._by_id: Dict[str, VanityShield] = {}

    def shields(self) -> List[VanityShield]:
        if self._shields is None:
            if self._fx_bin is None:
                self._shields = []
            else:
                self._shields = find_vanity_shields(self._fx_bin.all_names(), self._fx_bin.get_strings, self._has_material)
            self._by_id = {s.shield_id.lower(): s for s in self._shields}
            for s in self._shields:
                for fx in s.fx_names:
                    self._by_id.setdefault(fx.lower(), s)
        return self._shields

    def get(self, shield_id: str) -> Optional[VanityShield]:
        self.shields()
        return self._by_id.get((shield_id or "").strip().lower())
