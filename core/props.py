"""STO Prop, Prefab, Weapon, and Animated Object catalog and resolver (Objlib.Bin + Dyncostume.Bin + Playercostume.Bin)."""

from __future__ import annotations

import os
import re
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .atrk import count_importable_animations_for_skeletons
from .characters import _build_skel_stem_index, load_costume_skeleton_map, resolve_skeleton_by_name
from .cryptic_bin import PackedStructBin, get_parsen_payload_start, iter_inline_records, read_pstr
from .hogg import StoVfs
from .index_cache import restore_catalog_state, save_catalog_state
from .materials import CostumeGeoRecord, StoMaterialResolver
from .modelheaders import StoModelHeaders
from .world_anim import AnimLoop, parse_objlib_anim

_STR_SCAN_RE = re.compile(rb"[\x20-\x7e]{3,160}")

# "_coll" marks collision proxies (and typos like "_Collison", "_Colll"), but must not catch
# real words: Collector (Tzenkethi asteroid collectors, Dyson waste collectors), Collect, Collar,
# Collapse(d).
_COLLISION_TOKEN_RE = re.compile(r"_coll(?!ect|ar|aps)")

_COLLISION_OR_HELPER_TOKENS = (
    "_occluder",
    "diffuse_probe",
    "light_probe",
    "specular_probe",
    "sound_emitter",
    "invisible",
)

# Editor markers for light kits (Bin/Geobin/Ol/S/L/Lights.Mset, material Light_Objects): the
# engine draws a light there, not this mesh. Matched on the model name only, as the group
# holding one is named after the light (e.g. Gen_Weapons_Platform_Green_Ulight_01).
_LIGHT_MARKER_MODELS = frozenset(
    (
        "omni_light",
        "omni_light_character",
        "spot_light",
        "spot_light_character",
        "spot_light_shadowson",
        "vertex_light",
    )
)


@dataclass(slots=True)
class ObjlibChildRef:
    child_uid: int
    name: str
    pos: Tuple[float, float, float]
    rot_pyr: Tuple[float, float, float]
    scale: Tuple[float, float, float]


@dataclass(slots=True)
class ObjlibGroupDef:
    uid: int
    name: str
    scope: str
    tags: str
    children: List[ObjlibChildRef]
    model_name: str
    mset_path: str
    material_swaps: Dict[str, str] = field(default_factory=dict)
    anim: Optional[AnimLoop] = None  # looping animation (WorldAnimationProperties), if any


@dataclass(slots=True)
class ObjlibInstanceNode:
    name: str
    uid: int
    pos: Tuple[float, float, float]
    rot_pyr: Tuple[float, float, float]
    scale: Tuple[float, float, float]
    mset_path: str
    model_name: str
    material_swaps: Dict[str, str] = field(default_factory=dict)
    children: List["ObjlibInstanceNode"] = field(default_factory=list)
    anim: Optional[AnimLoop] = None


# Defaults for Objlib tree expansion. The largest live prefab (a Shuttlebay wall kit)
# expands to ~12,200 mesh instances and the deepest GroupDef chain is 17 levels, so both
# defaults leave headroom while still guarding against runaway or corrupt data.
DEFAULT_MAX_TREE_DEPTH = 64
DEFAULT_MAX_TREE_INSTANCES = 25000


@dataclass(slots=True)
class ObjlibTreeStats:
    """What one ``resolve_objlib_tree`` call expanded, and what it had to leave out."""

    instances: int = 0
    deepest_level: int = 0
    max_instances: int = 0
    max_depth: int = 0
    # Mesh instances dropped because the instance cap was reached (best-effort count).
    skipped_by_instance_limit: int = 0
    # Child subtrees not expanded because they sat deeper than ``max_depth``.
    skipped_by_depth_limit: int = 0
    # References back into a GroupDef that was already being expanded (cyclic data).
    cycles_skipped: int = 0

    @property
    def truncated(self) -> bool:
        return self.skipped_by_instance_limit > 0 or self.skipped_by_depth_limit > 0

    def summary(self) -> str:
        parts = []
        if self.skipped_by_instance_limit:
            total = self.instances + self.skipped_by_instance_limit
            parts.append(
                f"instance limit {self.max_instances:,} reached: imported {self.instances:,} "
                f"of ~{total:,} mesh instances"
            )
        if self.skipped_by_depth_limit:
            parts.append(
                f"depth limit {self.max_depth} reached: {self.skipped_by_depth_limit:,} nested group(s) skipped"
            )
        return "; ".join(parts)


@dataclass(slots=True)
class PropPartSpec:
    bone: str
    mset_path: str
    model_name: str
    material_name: str


@dataclass(slots=True)
class PropEntry:
    prop_id: str  # "objlib:<uid>", "dyncostume:<name>", "costume:<name>"
    display_name: str
    category: str  # "PREFABS", "ANIMATED", "WEAPONS", "ENVIRONMENT"
    source: str  # "objlib", "dyncostume", "costume_prop"
    scope: str
    mesh_count: int
    child_count: int
    skeleton_name: str
    skel_path: str
    anim_count: int = 0
    uid: int = 0
    animated_parts: int = 0  # Objlib: animated groups in the expanded tree (looping animations)

    @property
    def is_prefab(self) -> bool:
        """Listed in the Prefabs browser: multi-part Objlib groups, and any with animated parts."""
        return self.source == "objlib" and self.category != "WEAPONS" and (
            self.category == "PREFABS" or self.animated_parts > 0
        )


def is_collision_or_helper_name(name: str, model_name: str = "") -> bool:
    """Return True if an Objlib GroupDef / model is a collision proxy or lighting/sound helper."""
    if model_name.strip().lower() in _LIGHT_MARKER_MODELS:
        return True
    low = f"{name} {model_name}".lower()
    if _COLLISION_TOKEN_RE.search(low) or any(tok in low for tok in _COLLISION_OR_HELPER_TOKENS):
        return True
    for part in (name.strip().lower(), model_name.strip().lower()):
        if not part:
            continue
        if part.endswith(("_coll", "_col", "_volume", "_trigger", "_spawn")):
            return True
    return False


def parse_objlib_material_swaps(tail: bytes, resolver: StoMaterialResolver) -> Dict[str, str]:
    """Extract `{orig_mat_lower: replacement_mat}` swaps from an `Objlib.Bin` GroupDef tail."""
    if len(tail) < 24:
        return {}
    scan_start = 640 if len(tail) > 680 else 0
    sub_slice = tail[scan_start:]
    strs = [s.decode("ascii", errors="ignore") for s in _STR_SCAN_RE.findall(sub_slice)]
    if len(strs) < 2 or not any(resolver.has_material_def(s) for s in strs):
        return {}

    swaps: Dict[str, str] = {}
    n = len(tail)
    off = scan_start
    while off + 16 <= n:
        (sub_sz,) = struct.unpack_from("<I", tail, off)
        if 12 <= sub_sz <= 512 and off + 4 + sub_sz <= n:
            sub = tail[off + 4 : off + 4 + sub_sz]
            s1, p1 = read_pstr(sub, 0)
            if s1 and p1 + 4 <= len(sub):
                s2, _p2 = read_pstr(sub, p1)
                if (
                    s2
                    and s1.lower() != s2.lower()
                    and resolver.has_material_def(s1)
                    and resolver.has_material_def(s2)
                ):
                    swaps[s1.strip().lower()] = s2.strip()
                    off += 4 + sub_sz
                    continue
        off += 4
    return swaps


def parse_dyncostume_bin(
    blob: bytes,
    mset_by_stem: Dict[str, str],
) -> List[Tuple[str, str, List[PropPartSpec]]]:
    """Parse `Bin/Dyncostume.Bin` into `(name, skeleton_name, parts)` tuples."""
    out: List[Tuple[str, str, List[PropPartSpec]]] = []
    for rec in iter_inline_records(blob):
        name, p0 = read_pstr(rec, 0)
        if not name or p0 + 6 > len(rec):
            continue
        p0 += 4  # u32 file_idx
        skel_name, p1 = read_pstr(rec, p0)
        if p1 + 4 > len(rec):
            continue
        (part_cnt,) = struct.unpack_from("<I", rec, p1)
        q = p1 + 4
        if part_cnt > 256:
            continue
        parts: List[PropPartSpec] = []
        for _ in range(part_cnt):
            if q + 4 > len(rec):
                break
            (sub_sz,) = struct.unpack_from("<I", rec, q)
            sub_end = q + 4 + sub_sz
            if sub_end > len(rec):
                break
            sub = rec[q + 4 : sub_end]
            q = sub_end
            bone, sq = read_pstr(sub, 0)
            _attach, sq = read_pstr(sub, sq)
            geo_spec, sq = read_pstr(sub, sq)
            _extra, sq = read_pstr(sub, sq)
            mat_name, _ = read_pstr(sub, sq)
            if not mat_name and _extra:
                mat_name = _extra
            if not geo_spec:
                continue
            if "." in geo_spec:
                stem, mod_name = geo_spec.split(".", 1)
            else:
                stem, mod_name = geo_spec, geo_spec
            mp = mset_by_stem.get(stem.strip().lower())
            if not mp:
                continue
            clean_mat = mat_name.strip()
            if clean_mat.lower() in ("white", "none", "default"):
                clean_mat = ""
            parts.append(
                PropPartSpec(
                    bone=bone.strip() or "Base",
                    mset_path=mp,
                    model_name=mod_name.strip(),
                    material_name=clean_mat,
                )
            )
        if parts:
            out.append((name.strip(), skel_name.strip(), parts))
    return out


class StoPropCatalog:
    """Indexes Objlib.Bin prefabs/weapons/props, Dyncostume.Bin, and animated Playercostume.Bin props."""

    def __init__(
        self,
        vfs: StoVfs,
        resolver: StoMaterialResolver,
        model_headers: StoModelHeaders,
        *,
        player_costumes: Optional[PackedStructBin] = None,
    ) -> None:
        self.vfs = vfs
        self.resolver = resolver
        self.model_headers = model_headers
        self._player_costumes = player_costumes
        self.props: List[PropEntry] = []
        self._by_id: Dict[str, PropEntry] = {}
        self._objlib_groups: Dict[int, ObjlibGroupDef] = {}
        self._dyncostume_parts: Dict[str, Tuple[str, List[PropPartSpec]]] = {}
        self._costume_prop_ids: Dict[str, str] = {}
        self._mset_by_stem: Dict[str, str] = {}
        self._skel_by_stem: Dict[str, str] = {}
        self._costume_skel_map: Dict[str, str] = {}
        self._loaded = False

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        self.resolver.ensure_loaded()
        self.model_headers.ensure_loaded()
        if restore_catalog_state(self, "props"):
            self._load_player_costumes()
            return
        self._build()
        save_catalog_state(self, "props")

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

        entries: List[PropEntry] = []

        # 1. Objlib.Bin hierarchical prefabs, weapons, and static environment props
        if self.vfs.exists("Bin/Objlib.Bin"):
            self._load_objlib(entries)

        # 2. Dyncostume.Bin animated props/drones/FX objects
        if self.vfs.exists("Bin/Dyncostume.Bin"):
            dc_blob = self.vfs.read_bytes("Bin/Dyncostume.Bin")
            for name, skel_name, parts in parse_dyncostume_bin(dc_blob, mset_by_stem):
                low_n = name.lower()
                self._dyncostume_parts[low_n] = (skel_name, parts)
                skel_path = (
                    resolve_skeleton_by_name(self.vfs, skel_name, self._costume_skel_map, self._skel_by_stem)
                    if skel_name
                    else None
                )
                entries.append(
                    PropEntry(
                        prop_id=f"dyncostume:{name}",
                        display_name=f"{name.replace('_', ' ')} [{name}]",
                        category="ANIMATED",
                        source="dyncostume",
                        scope="Dyncostume",
                        mesh_count=len(parts),
                        child_count=len(parts),
                        skeleton_name=skel_name,
                        skel_path=skel_path or "",
                    )
                )

        # 3. Playercostume.Bin animated Objects, Turrets, and Drones
        if self._player_costumes is None and self.vfs.exists("Bin/Playercostume.Bin"):
            try:
                self._player_costumes = PackedStructBin(self.vfs.read_bytes("Bin/Playercostume.Bin"))
            except Exception:
                self._player_costumes = None

        if self._player_costumes is not None:
            for name, filepath, _ofs in self._player_costumes.entries:
                low_fp = filepath.replace("\\", "/").lower()
                if not any(tag in low_fp for tag in ("/objects/", "/turret/", "/drones/")):
                    continue
                if name.lower().endswith("_unlock"):
                    continue
                parts, skel_name, skel_path = self._inspect_costume_prop(name)
                if not parts:
                    continue
                self._costume_prop_ids[name.lower()] = name
                scope = filepath.replace("\\", "/").rsplit("/", 1)[0]
                entries.append(
                    PropEntry(
                        prop_id=f"costume:{name}",
                        display_name=f"{name.replace('_', ' ')} [{name}]",
                        category="ANIMATED",
                        source="costume_prop",
                        scope=scope,
                        mesh_count=len(parts),
                        child_count=len(parts),
                        skeleton_name=skel_name,
                        skel_path=skel_path or "",
                    )
                )

        # Populate animation counts for animated props
        unique_skels = list(dict.fromkeys(e.skel_path for e in entries if e.skel_path))
        if unique_skels:
            anim_counts = count_importable_animations_for_skeletons(self.vfs, unique_skels)
            for e in entries:
                if e.skel_path:
                    e.anim_count = anim_counts.get(e.skel_path.replace("\\", "/").lower(), 0)

        entries.sort(
            key=lambda e: (
                {"PREFABS": 0, "ANIMATED": 1, "WEAPONS": 2, "ENVIRONMENT": 3}.get(e.category, 9),
                e.display_name.lower(),
            )
        )
        self.props = entries
        self._by_id = {e.prop_id.lower(): e for e in entries}

    def _load_objlib(self, entries: List[PropEntry]) -> None:
        blob = self.vfs.read_bytes("Bin/Objlib.Bin")
        pos = get_parsen_payload_start(blob)
        groups: Dict[int, ObjlibGroupDef] = {}
        mh = self.model_headers
        res = self.resolver

        for rec in iter_inline_records(blob, pos):
            if len(rec) < 40:
                continue
            (uid,) = struct.unpack_from("<i", rec, 0)
            name, p1 = read_pstr(rec, 4)
            if p1 + 6 > len(rec):
                continue
            scope, p2 = read_pstr(rec, p1 + 4)
            if p2 + 4 > len(rec):
                continue
            _tags, p3 = read_pstr(rec, p2)
            cc_off = p3 + 25
            if cc_off + 4 > len(rec):
                continue
            (child_cnt,) = struct.unpack_from("<I", rec, cc_off)
            if child_cnt > 5000:
                continue
            q = cc_off + 4
            children: List[ObjlibChildRef] = []
            ok = True
            for _ in range(child_cnt):
                if q + 4 > len(rec):
                    ok = False
                    break
                (csz,) = struct.unpack_from("<I", rec, q)
                cend = q + 4 + csz
                if cend > len(rec) or csz < 12:
                    ok = False
                    break
                sub = rec[q + 4 : cend]
                (cuid,) = struct.unpack_from("<i", sub, 0)
                # Two padded strings precede the transform. Most refs leave the first empty and
                # name the instance in the second; about half (e.g. the orbital platform kits)
                # do the reverse, so the transform offset depends on both lengths.
                first, sq = read_pstr(sub, 4)
                second, sq = read_pstr(sub, sq)
                cname = second or first
                pos3 = (0.0, 0.0, 0.0)
                rot3 = (0.0, 0.0, 0.0)
                scl3 = (1.0, 1.0, 1.0)
                if sq + 36 <= len(sub):
                    fl = struct.unpack_from("<9f", sub, sq)
                    pos3 = (float(fl[0]), float(fl[1]), float(fl[2]))
                    rot3 = (float(fl[3]), float(fl[4]), float(fl[5]))
                    scl3 = (float(fl[6]), float(fl[7]), float(fl[8]))
                children.append(ObjlibChildRef(cuid, cname, pos3, rot3, scl3))
                q = cend
            if not ok:
                continue

            tail = rec[q:]
            model_name = ""
            mset_path = ""
            if len(tail) > 640:
                tail_slice = tail[640:]
            else:
                tail_slice = tail
            for m in _STR_SCAN_RE.findall(tail_slice):
                s = m.decode("ascii", errors="ignore")
                hit = mh.resolve_model_mset(s)
                if hit is not None:
                    mset_path, model_name = hit
                    break

            swaps = parse_objlib_material_swaps(tail, res) if len(tail) > 680 else {}
            anim = parse_objlib_anim(rec, q)
            groups[uid] = ObjlibGroupDef(
                uid=uid,
                name=name,
                scope=scope,
                tags="",
                children=children,
                model_name=model_name,
                mset_path=mset_path,
                material_swaps=swaps,
                anim=anim,
            )

        self._objlib_groups = groups
        del blob

        # Memoized non-collision mesh count across the GroupDef graph
        memo_counts: Dict[int, int] = {}
        visiting: set[int] = set()

        def _count_meshes(g_uid: int) -> int:
            cached = memo_counts.get(g_uid)
            if cached is not None:
                return cached
            if g_uid in visiting:
                return 0
            gd = groups.get(g_uid)
            if gd is None:
                return 0
            visiting.add(g_uid)
            total = 0
            if gd.mset_path and not is_collision_or_helper_name(gd.name, gd.model_name):
                total += 1
            for ch in gd.children:
                if is_collision_or_helper_name(ch.name):
                    continue
                total += _count_meshes(ch.child_uid)
            visiting.remove(g_uid)
            memo_counts[g_uid] = total
            return total

        memo_anim: Dict[int, int] = {}

        def _count_animated(g_uid: int) -> int:
            """Animated groups (with geometry below them) in the expanded tree, with repeats."""
            cached = memo_anim.get(g_uid)
            if cached is not None:
                return cached
            if g_uid in visiting:
                return 0
            gd = groups.get(g_uid)
            if gd is None:
                return 0
            total = 1 if gd.anim is not None and _count_meshes(g_uid) > 0 else 0
            visiting.add(g_uid)
            for ch in gd.children:
                if not is_collision_or_helper_name(ch.name):
                    total += _count_animated(ch.child_uid)
            visiting.remove(g_uid)
            memo_anim[g_uid] = total
            return total

        for uid, gd in groups.items():
            if not gd.name or is_collision_or_helper_name(gd.name, gd.model_name):
                continue
            low_scope = gd.scope.lower()
            if low_scope.startswith("encounters/ugc/"):
                continue
            mcnt = _count_meshes(uid)
            if mcnt <= 0:
                continue
            low_name = gd.name.lower()
            if low_scope.startswith("weapons/") or low_name.startswith("wep_"):
                cat = "WEAPONS"
            elif gd.children and mcnt >= 2:
                cat = "PREFABS"
            else:
                cat = "ENVIRONMENT"
            disp = f"{gd.name} [{gd.scope}]" if gd.scope else gd.name
            entries.append(
                PropEntry(
                    prop_id=f"objlib:{uid}",
                    display_name=disp,
                    category=cat,
                    source="objlib",
                    scope=gd.scope,
                    mesh_count=mcnt,
                    child_count=len(gd.children),
                    skeleton_name="",
                    skel_path="",
                    uid=uid,
                    animated_parts=_count_animated(uid),
                )
            )

    def _inspect_costume_prop(self, costume_id: str) -> Tuple[List[PropPartSpec], str, Optional[str]]:
        if self._player_costumes is None:
            return [], "", None
        strings = self._player_costumes.get_strings(costume_id)
        if not strings:
            return [], "", None
        cskel = ""
        if len(strings) > 3:
            cand = strings[3].strip()
            if cand.lower() in self._costume_skel_map or cand.lower() in self._skel_by_stem:
                cskel = cand
        if not cskel:
            for st in strings[2:8]:
                low_c = st.strip().lower()
                if low_c in self._costume_skel_map or low_c in self._skel_by_stem:
                    cskel = st.strip()
                    break

        parts: List[PropPartSpec] = []
        seen_cgeo: set[str] = set()
        last_has_mat = False
        for s in strings:
            cg: Optional[CostumeGeoRecord] = self.resolver.get_cgeo(s)
            if cg is not None:
                low_cg = cg.name.lower()
                if low_cg in seen_cgeo:
                    last_has_mat = True
                    continue
                seen_cgeo.add(low_cg)
                mp = None
                for cand in (cg.mset_name, cg.name, cg.model_name):
                    low = cand.strip().lower()
                    if low and low in self._mset_by_stem:
                        mp = self._mset_by_stem[low]
                        break
                if not mp:
                    last_has_mat = True
                    continue
                parts.append(
                    PropPartSpec(
                        bone=cg.bone,
                        mset_path=mp,
                        model_name=cg.model_name,
                        material_name=cg.materials[0] if cg.materials else "",
                    )
                )
                last_has_mat = False
                continue
            if parts and not last_has_mat and self.resolver.has_material_def(s):
                parts[-1].material_name = s
                last_has_mat = True

        skel_path = (
            resolve_skeleton_by_name(self.vfs, cskel, self._costume_skel_map, self._skel_by_stem)
            if cskel
            else None
        )
        return parts, cskel, skel_path

    def resolve_objlib_tree(
        self,
        uid: int,
        *,
        skip_collision: bool = True,
        max_depth: int = DEFAULT_MAX_TREE_DEPTH,
        max_instances: int = DEFAULT_MAX_TREE_INSTANCES,
        stats: Optional[ObjlibTreeStats] = None,
    ) -> Optional[ObjlibInstanceNode]:
        """Expand an Objlib GroupDef into a transformed, material-swapped instance tree.

        ``max_depth`` and ``max_instances`` bound the expansion; ``0`` (or less) means no
        limit. Pass an ``ObjlibTreeStats`` as ``stats`` to learn whether, and how much,
        the tree was truncated.
        """
        self.ensure_loaded()
        groups = self._objlib_groups
        if stats is None:
            stats = ObjlibTreeStats()
        stats.max_depth = max(0, max_depth)
        stats.max_instances = max(0, max_instances)
        depth_cap = max_depth if max_depth > 0 else None
        inst_cap = max_instances if max_instances > 0 else None
        visiting: set[int] = set()
        count_memo: Dict[int, int] = {}

        def _subtree_meshes(g_uid: int, counting: set[int]) -> int:
            """Mesh instances a GroupDef would expand to with no limits (memoized, cycle-safe)."""
            cached = count_memo.get(g_uid)
            if cached is not None:
                return cached
            gd = groups.get(g_uid)
            if gd is None or g_uid in counting:
                return 0
            if skip_collision and is_collision_or_helper_name(gd.name, gd.model_name):
                count_memo[g_uid] = 0
                return 0
            counting.add(g_uid)
            total = 1 if gd.mset_path else 0
            for ch in gd.children:
                if skip_collision and is_collision_or_helper_name(ch.name):
                    continue
                total += _subtree_meshes(ch.child_uid, counting)
            counting.discard(g_uid)
            count_memo[g_uid] = total
            return total

        def _build(
            cur_uid: int,
            node_name: str,
            pos: Tuple[float, float, float],
            rot_pyr: Tuple[float, float, float],
            scl: Tuple[float, float, float],
            inherited_swaps: Dict[str, str],
            depth: int,
        ) -> Optional[ObjlibInstanceNode]:
            gd = groups.get(cur_uid)
            if gd is None:
                return None
            if cur_uid in visiting:
                stats.cycles_skipped += 1
                return None
            if skip_collision and is_collision_or_helper_name(node_name or gd.name, gd.model_name):
                return None
            if depth_cap is not None and depth > depth_cap:
                stats.skipped_by_depth_limit += 1
                return None
            if inst_cap is not None and stats.instances >= inst_cap:
                stats.skipped_by_instance_limit += _subtree_meshes(cur_uid, set())
                return None
            stats.deepest_level = max(stats.deepest_level, depth)

            merged_swaps = dict(inherited_swaps)
            if gd.material_swaps:
                merged_swaps.update(gd.material_swaps)

            has_self_mesh = bool(gd.mset_path) and not (
                skip_collision and is_collision_or_helper_name(gd.name, gd.model_name)
            )
            if has_self_mesh:
                stats.instances += 1

            visiting.add(cur_uid)
            child_nodes: List[ObjlibInstanceNode] = []
            for ch in gd.children:
                if skip_collision and is_collision_or_helper_name(ch.name):
                    continue
                cnode = _build(
                    ch.child_uid,
                    ch.name or str(ch.child_uid),
                    ch.pos,
                    ch.rot_pyr,
                    ch.scale,
                    merged_swaps,
                    depth + 1,
                )
                if cnode is not None:
                    child_nodes.append(cnode)
            visiting.remove(cur_uid)

            if not has_self_mesh and not child_nodes:
                return None

            return ObjlibInstanceNode(
                name=node_name or gd.name,
                uid=cur_uid,
                pos=pos,
                rot_pyr=rot_pyr,
                scale=scl,
                mset_path=gd.mset_path if has_self_mesh else "",
                model_name=gd.model_name if has_self_mesh else "",
                material_swaps=merged_swaps,
                children=child_nodes,
                anim=gd.anim,
            )

        root_gd = groups.get(uid)
        if root_gd is None:
            return None
        return _build(uid, root_gd.name, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), {}, 0)

    def resolve_animated_prop_parts(self, entry: PropEntry) -> Tuple[List[PropPartSpec], Optional[str]]:
        self.ensure_loaded()
        if entry.source == "dyncostume":
            raw_name = entry.prop_id.split(":", 1)[-1].lower()
            hit = self._dyncostume_parts.get(raw_name)
            if hit is None:
                return [], None
            _skel_name, parts = hit
            return list(parts), entry.skel_path or None
        if entry.source == "costume_prop":
            raw_name = entry.prop_id.split(":", 1)[-1]
            parts, _cskel, skel_path = self._inspect_costume_prop(raw_name)
            return parts, skel_path
        return [], None

    def search_props(
        self,
        query: str = "",
        *,
        category: str = "ALL",
        only_animated: bool = False,
        limit: int = 0,
    ) -> List[PropEntry]:
        """Search props. ``category`` "PREFABS" lists the Prefabs browser (``PropEntry.is_prefab``);
        "ALL" lists everything else. ``only_animated`` means skeletal (.Atrk) animations for props,
        and looping animated parts for prefabs. ``limit`` 0 = no limit."""
        self.ensure_loaded()
        q = query.strip().lower()
        cat = category.strip().upper()
        out: List[PropEntry] = []
        for entry in self.props:
            if cat == "PREFABS":
                if not entry.is_prefab:
                    continue
                if only_animated and entry.animated_parts <= 0:
                    continue
            else:
                if entry.is_prefab and entry.category == "PREFABS":
                    continue
                if cat and cat != "ALL" and entry.category != cat:
                    continue
                if only_animated and entry.anim_count <= 0:
                    continue
            if q:
                hay = f"{entry.display_name} {entry.prop_id} {entry.scope} {entry.category}".lower()
                if q not in hay:
                    continue
            out.append(entry)
            if limit > 0 and len(out) >= limit:
                break
        return out

    def get_prop(self, prop_id: str) -> Optional[PropEntry]:
        self.ensure_loaded()
        return self._by_id.get(prop_id.strip().lower())
