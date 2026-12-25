"""STO Material & Texture resolver using Cryptic .Bin databases and STO naming conventions."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .cryptic_bin import PackedStructBin, iter_inline_records, load_english_messages
from .cryptic_struct import FieldReader, StructDecodeError
from .hogg import StoVfs
from .material_db import MaterialDatabase, MaterialGraph, MaterialOverrides
from .object_schema import OBJECT_SCHEMA

_LOG = logging.getLogger(__name__)

# Known STO texture channel suffixes (ordered longest-first where needed)
_DIFFUSE_SUFFIXES = ("_d", "_diff", "_diffuse", "_albedo", "_color")
_TINT_SUFFIXES = ("_c",)
_NORMAL_SUFFIXES = ("_nx", "_ns", "_n", "_norm", "_normal", "_nrm")
_SPEC_SUFFIXES = ("_s", "_spec", "_specular", "_r", "_rough", "_gloss")
_GLOW_SUFFIXES = ("_l", "_g", "_e", "_emissive", "_emit", "_glow", "_i", "_illum")
_MASK_SUFFIXES = ("_m", "_mm", "_mask")
_ALPHA_SUFFIXES = ("_a", "_alpha", "_op", "_opacity")

_PLACEHOLDER_MAT_NAMES = frozenset({
    "",
    "default",
    "white",
    "black",
    "gray",
    "grey",
    "material",
    "none",
    "unassigned",
    "checker_grey_512",
    "default_material",
})

_IGNORED_TEX_STEMS = frozenset({
    "0_from_sky_file",
    "64x64white",
    "64x64black",
    "black8x8",
    "white8x8",
    "blue8x8",
    "white",
    "black",
    "default",
    "default_n",
    "default_nx",
    "default_l",
    "default_m",
    "default_d",
    "default_alpha",
    "default_alpha_01_a",
    "default_alpha_d",
    "default_normal_n",
    "default_basediffuse_01_d",
    "default_basenormal_01_n",
    "default_overall_01_n",
    "default_overall_solidcolor_skin_01_n",
    "default_overall_solidcolor_bodyskin_01_n",
    "default_roving_01_n",
    "default_diffuse_d",
    "default_diffuse_alpha_d",
    "default_detail_n",
    "default_flatnormal_n",
    "default_flatnormal_nx",
    "default_dxt5nm_n",
    "default_colortint_alpha_c",
    "default_colortint_skin_c",
    "default_color_mm",
    "default_color_skin_mm",
    "default_4color_mm",
    "default_specular_02_s",
    "default_forehead_01_d",
    "default_forehead_01_n",
    "trimlink_c",
    "chrome_spheremap",
    "c_blackalpha_01_mm",
    "c_white_01_mm",
    "hair_anisotropic_reflection_01",
    "default_colortint_01_c",
    "default_normal_reflection_01_n",
    "default_diffuse_01_d",
    "default_specularcolor_01_s",
    "default_specex_lumi_alpha_01_e",
    "default_lume_01_l",
})

_MAT_SLOT_LABELS = {
    "diffusemap": "diffuse",
    "diffuse map": "diffuse",
    "diffuse": "diffuse",
    "diffuse_texture": "diffuse",
    "diffuse_and_alpha": "diffuse",
    "normalmap": "normal",
    "normal map": "normal",
    "normallmap": "normal",
    "texturenormaldxt5nm": "normal",
    "normal_reflection_texture": "normal",
    "basenormal": "normal",
    "specularmap": "specular",
    "specular map": "specular",
    "colorspecmap": "specular",
    "specular_color_texture": "specular",
    "specex_lumi_alpha_texture": "specex_lumi_alpha",
    "spec_lumi_alpha_texture": "specex_lumi_alpha",
    "scrollmask_lumi_alpha_texture": "specex_lumi_alpha",
    "lumi": "glow",
    "lumimap": "glow",
    "lumimap_1": "glow",
    "lumimap_2": "glow",
    "lumi_1": "glow",
    "lumi_2": "glow",
    "luminance reflection": "glow",
    "luminosity_texture": "glow",
    "emissivemap": "glow",
    "glowmap": "glow",
    "alphamap": "alpha",
    "opacitymap": "alpha",
    "tintcolormap": "tint",
    "tint map": "tint",
    "colortint_texture": "tint",
    "reflectiontexture": "ignore",
    "colorspec_reflection_map": "ignore",
    "tesselation_heightmap": "ignore",
    "detainl_texturenormal": "ignore",
    "detail": "ignore",
    "overalldetailnormal": "ignore",
    "rovingnormal": "ignore",
    "anisotropic/reflection map": "ignore",
}

_TRAILING_NUM_RE = re.compile(r"^(.*_)0*(\d+)$")


@dataclass(slots=True)
class MaterialTextureSet:
    material_name: str
    resolved_name: str = ""
    diffuse: Optional[str] = None
    normal: Optional[str] = None
    specular: Optional[str] = None
    glow: Optional[str] = None
    alpha: Optional[str] = None
    specex_lumi_alpha: Optional[str] = None
    color_tint: Optional[str] = None
    shader_kind: str = ""
    is_transparent: bool = False
    extra_textures: List[str] = field(default_factory=list)


@dataclass(slots=True)
class CostumeGeoRecord:
    name: str
    scope: str
    msg_key: str
    bone: str
    mset_name: str
    model_name: str
    materials: List[str]


def classify_texture_channel(tex_name: str) -> str:
    """Classify a texture stem into diffuse/normal/specular/glow/alpha/mask/tint/extra."""
    stem = tex_name.replace("\\", "/").rsplit("/", 1)[-1]
    if "." in stem:
        stem = stem.rsplit(".", 1)[0]
    low = stem.lower()

    for sfx in _NORMAL_SUFFIXES:
        if low.endswith(sfx):
            return "normal"
    for sfx in _DIFFUSE_SUFFIXES:
        if low.endswith(sfx):
            return "diffuse"
    for sfx in _TINT_SUFFIXES:
        if low.endswith(sfx):
            return "tint"
    for sfx in _SPEC_SUFFIXES:
        if low.endswith(sfx):
            return "specular"
    for sfx in _GLOW_SUFFIXES:
        if low.endswith(sfx):
            return "glow"
    for sfx in _MASK_SUFFIXES:
        if low.endswith(sfx):
            return "mask"
    for sfx in _ALPHA_SUFFIXES:
        if low.endswith(sfx):
            return "alpha"
    return "extra"


def is_placeholder_material(name: str) -> bool:
    return name.strip().lower() in _PLACEHOLDER_MAT_NAMES


def _is_ignored_tex(stem_or_name: str) -> bool:
    low = stem_or_name.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()
    if low in _IGNORED_TEX_STEMS:
        return True
    if low.startswith("trim_") or low.endswith("_spheremap") or low.endswith("_cubemap"):
        return True
    return False


def _stem_variants(name: str) -> List[str]:
    """Generate ordered lookup variants (exact, geo_-stripped, numeric-normalized, _01 fallback)."""
    clean = name.strip().lower()
    if not clean:
        return []
    out: List[str] = []
    seen = set()

    def _add(s: str) -> None:
        if s and s not in seen:
            seen.add(s)
            out.append(s)

    bases = [clean]
    if clean.startswith("geo_"):
        bases.append(clean[4:])

    for b in bases:
        _add(b)
        m = _TRAILING_NUM_RE.match(b)
        if m:
            prefix, digits = m.group(1), m.group(2)
            num = int(digits)
            _add(f"{prefix}{num:02d}")
            _add(f"{prefix}{num}")

    # Last-resort _01 fallback for numbered variants like M_Tzenkethi_Chestgear_002
    for b in bases:
        m = _TRAILING_NUM_RE.match(b)
        if m:
            prefix = m.group(1)
            _add(f"{prefix}01")
            _add(f"{prefix}1")

    return out


class StoMaterialResolver:
    """Lazily indexes Materials.Bin, Costumematerial.Bin, Costumetexture.Bin, and Costumegeometry.Bin."""

    def __init__(self, vfs: StoVfs) -> None:
        self.vfs = vfs
        # Build materials from the game's shader-template graphs (``core/material_db.py``) when
        # the material has one; otherwise (or when False) use the texture-channel heuristics below.
        self.use_shader_graphs = True
        # Graph materials that read the screen colour use a Refraction BSDF instead of transparency.
        self.use_refraction = False
        self._material_db: Optional[MaterialDatabase] = None
        self._mat_index: Dict[str, List[str]] = {}
        self._materials_bin: Optional[PackedStructBin] = None
        self._cmat_bin: Optional[PackedStructBin] = None
        self._ctex_bin: Optional[PackedStructBin] = None
        self._cgeo_list: List[CostumeGeoRecord] = []
        self._cgeo_by_name: Dict[str, CostumeGeoRecord] = {}
        self._cgeo_by_mset: Dict[str, List[CostumeGeoRecord]] = {}
        self._cgeo_by_model: Dict[str, List[CostumeGeoRecord]] = {}
        self._material_messages: Optional[Dict[str, str]] = None
        self._index_loaded = False

    def ensure_loaded(self) -> None:
        if self._index_loaded:
            return
        self._index_loaded = True

        if self.vfs.exists("Bin/Materials.Bin"):
            try:
                self._materials_bin = PackedStructBin(
                    self.vfs.read_bytes("Bin/Materials.Bin"),
                    is_materials_bin=True,
                )
                for name, _fp, _ofs in self._materials_bin.entries:
                    low = name.lower()
                    if low and low not in self._mat_index:
                        self._mat_index[low] = []
            except Exception:
                self._materials_bin = None

        if self.vfs.exists("Bin/Costumematerial.Bin"):
            try:
                self._cmat_bin = PackedStructBin(self.vfs.read_bytes("Bin/Costumematerial.Bin"))
            except Exception:
                self._cmat_bin = None

        if self.vfs.exists("Bin/Costumetexture.Bin"):
            try:
                self._ctex_bin = PackedStructBin(self.vfs.read_bytes("Bin/Costumetexture.Bin"))
            except Exception:
                self._ctex_bin = None

        if self.vfs.exists("Bin/Costumegeometry.Bin"):
            try:
                self._load_costume_geometry(self.vfs.read_bytes("Bin/Costumegeometry.Bin"))
            except Exception:
                pass

    def _load_costume_geometry(self, blob: bytes) -> None:
        reader = FieldReader(
            OBJECT_SCHEMA,
            "PCGeometryDef",
            {
                **dict.fromkeys(("Name", "Scope", "Bone", "Geometry", "Model", "DefaultMaterial", "Material")),
                "displayNameMsg": FieldReader(OBJECT_SCHEMA, "DisplayMessage", {"Message": None}),
            },
        )
        for rec in iter_inline_records(blob):
            try:
                row = reader.read(rec)
            except (StructDecodeError, ValueError, IndexError) as exc:
                _LOG.debug("Costumegeometry record does not decode: %s", exc)
                continue
            name = row.get("Name") or ""
            if not name:
                continue
            scope, bone = row.get("Scope") or "", row.get("Bone") or ""
            mset_name, model_name = row.get("Geometry") or "", row.get("Model") or ""
            msg_key = (row.get("displayNameMsg") or {}).get("Message") or ""
            mats = [m for m in (row.get("DefaultMaterial"), *(row.get("Material") or ())) if m]

            cgeo = CostumeGeoRecord(
                name=name,
                scope=scope,
                msg_key=msg_key,
                bone=bone,
                mset_name=mset_name,
                model_name=model_name,
                materials=list(dict.fromkeys(mats)),
            )
            self._cgeo_list.append(cgeo)
            low_name = name.lower()
            self._cgeo_by_name.setdefault(low_name, cgeo)
            if mset_name:
                self._cgeo_by_mset.setdefault(mset_name.lower(), []).append(cgeo)
            if model_name:
                self._cgeo_by_model.setdefault(model_name.lower(), []).append(cgeo)

    @property
    def material_db(self) -> MaterialDatabase:
        """Shader templates and decoded material records (shares this resolver's Materials.Bin)."""
        if self._material_db is None:
            self.ensure_loaded()
            self._material_db = MaterialDatabase(self.vfs, self._materials_bin)
        return self._material_db

    def material_graph(
        self,
        name: str,
        preferred_ctexs: Sequence[str] = (),
        overrides: Optional[MaterialOverrides] = None,
        *,
        as_costume: bool = True,
    ) -> Optional[MaterialGraph]:
        """The game's shader graph for a resolved material (Materials.Bin or CMAT name), or None.

        ``as_costume=False``: a prop or map asks, so a costume material of that name does not count.
        """
        if not name or is_placeholder_material(name):
            return None
        try:
            return self.material_db.resolve_graph(name, preferred_ctexs, overrides, as_costume=as_costume)
        except Exception:  # noqa: BLE001 - a graph that cannot be resolved falls back to heuristics
            return None

    def relevant_overrides(self, name: str, overrides: Optional[MaterialOverrides]) -> Optional[MaterialOverrides]:
        """The part of ``overrides`` that names a texture or constant of a prefab's material ``name``, or None."""
        if not overrides:
            return None
        graph = self.material_graph(name, as_costume=False)
        if graph is None:
            return None
        textures = {t.lower() for t in (*graph.texture_names(), *graph.default_texture_names())}
        kept = MaterialOverrides(
            tuple(t for t in overrides.textures if t[0].lower() in textures),
            tuple(v for v in overrides.values if v[0].lower() in graph.ops),
            overrides.movable,
        )
        return kept or None

    def baked_overrides(self, name: str, baked: Sequence[str]) -> Optional[MaterialOverrides]:
        """The texture swaps of a material drawn on a map with the textures ``baked`` (file names)."""
        graph = self.material_graph(name, as_costume=False)
        if graph is None:
            return None
        own = graph.shader_textures()
        if len(own) != len(baked):
            _LOG.debug("%s: the map lists %d textures, the shader has %d", name, len(baked), len(own))
            return None
        swaps = {}
        for old, new in zip(own, baked):
            new = re.sub(r"\.(wtex|htex|tga)$", "", new, flags=re.IGNORECASE)
            if old and new and old.lower() != new.lower():
                swaps[old.lower()] = new
        return MaterialOverrides(textures=tuple(sorted(swaps.items()))) if swaps else None

    def get_cgeo(self, name: str) -> Optional[CostumeGeoRecord]:
        self.ensure_loaded()
        return self._cgeo_by_name.get(name.strip().lower())

    def all_cgeos(self) -> List[CostumeGeoRecord]:
        self.ensure_loaded()
        return self._cgeo_list

    def has_ctex_def(self, name: str) -> bool:
        self.ensure_loaded()
        low = name.strip().lower()
        return bool(low and self._ctex_bin is not None and self._ctex_bin.has(low))

    def resolve_texture_vpath(self, stem_or_name: str, *, prefer_htex: bool = True) -> Optional[str]:
        """Archive path of a texture stem (``None`` for placeholders, system templates and unknown stems)."""
        self.ensure_loaded()
        return self._resolve_tex_vpath(stem_or_name.strip().lower(), prefer_htex=prefer_htex)

    def has_material_def(self, name: str) -> bool:
        self.ensure_loaded()
        low = name.strip().lower()
        if not low or is_placeholder_material(low):
            return False
        if self._cmat_bin is not None and self._cmat_bin.has(low):
            return True
        if self._materials_bin is not None and self._materials_bin.has(low):
            return True
        return False

    def material_display_name(self, name: str) -> str:
        """The English name the game's tailor shows for a costume material, or "" if it has none.

        A Cmat record's fourth string is its `M.*` message key: `Ship_Rmn_Type0` is "Aged Romulan",
        `Ship_Mat_Rmn_Dderidex_Type1b` is "D'Deridex".
        """
        self.ensure_loaded()
        low = name.strip().lower()
        if not low or self._cmat_bin is None or not self._cmat_bin.has(low):
            return ""
        key = next((s for s in self._cmat_bin.get_strings(low)[1:5] if s.lower().startswith("m.")), "")
        if not key:
            return ""
        if self._material_messages is None:
            self._material_messages = load_english_messages(self.vfs, prefixes=("m.",))
        return self._material_messages.get(key.lower(), "").strip()

    def _assign_channel(
        self,
        mset: MaterialTextureSet,
        channel: str,
        vpath: str,
        *,
        allow_alpha: bool = True,
        allow_extra: bool = True,
    ) -> None:
        if channel == "diffuse" and mset.diffuse is None:
            mset.diffuse = vpath
        elif channel == "normal" and mset.normal is None:
            mset.normal = vpath
        elif channel == "specular" and mset.specular is None:
            mset.specular = vpath
        elif channel == "glow" and mset.glow is None:
            mset.glow = vpath
        elif channel == "specex_lumi_alpha" and mset.specex_lumi_alpha is None:
            mset.specex_lumi_alpha = vpath
        elif channel == "tint" and mset.color_tint is None:
            mset.color_tint = vpath
        elif channel == "alpha" and allow_alpha and mset.alpha is None:
            mset.alpha = vpath
        elif allow_extra and vpath not in (
            mset.diffuse,
            mset.normal,
            mset.specular,
            mset.glow,
            mset.specex_lumi_alpha,
            mset.color_tint,
            mset.alpha,
        ):
            if vpath not in mset.extra_textures:
                mset.extra_textures.append(vpath)

    def _resolve_tex_vpath(
        self,
        stem_or_name: str,
        *,
        prefer_htex: bool,
        reject_system_templates: bool = True,
    ) -> Optional[str]:
        if _is_ignored_tex(stem_or_name):
            return None
        vpath = self.vfs.resolve_texture_path(stem_or_name, prefer_htex=prefer_htex)
        if vpath is None:
            return None
        low_vp = vpath.replace("\\", "/").lower()
        if reject_system_templates and ("/system/templates/" in low_vp or "/avatars/defaults/" in low_vp):
            return None
        return vpath

    def _populate_from_materials_bin(
        self,
        mat_name: str,
        mset: MaterialTextureSet,
        *,
        prefer_htex: bool,
    ) -> bool:
        if self._materials_bin is None or not self._materials_bin.has(mat_name):
            return False

        strings = self._materials_bin.get_strings(mat_name)
        if not strings:
            return False

        low_mat = mat_name.strip().lower()
        found_refs: List[str] = []
        active_slot: Optional[str] = None
        fallback_tint_diffuse: Optional[str] = None

        # Check shader template string (typically index 2) and material name for transparency and shader kind
        tmpl = strings[2].lower() if len(strings) >= 3 else ""
        no_cutout = "nocutout" in tmpl or "noalphacutout" in tmpl
        if not mset.shader_kind:
            if "character_skin" in tmpl or "character_skin" in low_mat:
                mset.shader_kind = "character_skin"
            elif "hair_" in tmpl or "avatar_hair" in low_mat:
                mset.shader_kind = "character_hair"
            elif (
                "character_master" in tmpl
                or "character_master" in low_mat
                or any(s.strip().lower() == "specex_lumi_alpha_texture" for s in strings)
            ):
                mset.shader_kind = "character_master"
            elif "translucent" in tmpl:
                # e.g. Standard_Translucent_Veryhigh (Tholian crystal shells): refractive, mostly see-through
                mset.shader_kind = "translucent"
            elif "multi_scroll" in tmpl:
                # e.g. Multi_Scroll_Template_01 (Tholian inner energy body): scrolling, partly self-lit layers
                mset.shader_kind = "multi_scroll"

        if not no_cutout and (
            mset.shader_kind in ("character_hair", "translucent")
            or any(
                k in tmpl
                for k in (
                    "glass",
                    "holo",
                    "decal",
                    "transparent",
                    "cutout",
                    "additive",
                    "winpod",
                    "window",
                    "emblem",
                    "alpha",
                )
            )
            or any(
                k in low_mat
                for k in (
                    "glass",
                    "decal",
                    "holo",
                    "winpod",
                    "window",
                    "idname",
                    "idnumber",
                    "fleetlogo",
                    "emblem",
                )
            )
        ):
            mset.is_transparent = True

        for s in strings:
            low_s = s.strip().lower()
            if not low_s:
                continue
            slot = _MAT_SLOT_LABELS.get(low_s)
            if slot is not None:
                active_slot = slot
                continue
            if "/" in low_s or "\\" in low_s or "." in low_s or " " in low_s:
                continue
            if low_s == low_mat:
                continue
            if _is_ignored_tex(low_s):
                continue
            if low_s in self.vfs.texture_stems:
                vpath = self._resolve_tex_vpath(low_s, prefer_htex=prefer_htex)
                if vpath is None:
                    continue
                found_refs.append(low_s)
                if active_slot == "ignore":
                    continue
                ch = classify_texture_channel(low_s)
                if active_slot == "specex_lumi_alpha":
                    self._assign_channel(mset, "specex_lumi_alpha", vpath)
                    active_slot = None
                    continue
                if ch in ("mask", "tint"):
                    if ch == "tint":
                        self._assign_channel(mset, "tint", vpath)
                        if fallback_tint_diffuse is None:
                            fallback_tint_diffuse = vpath
                    elif vpath not in mset.extra_textures:
                        mset.extra_textures.append(vpath)
                    continue
                target_ch = active_slot if (active_slot and ch == "extra") else ch
                if target_ch == "extra" and active_slot in ("diffuse", "normal", "specular", "glow", "alpha", "tint"):
                    target_ch = active_slot
                self._assign_channel(mset, target_ch, vpath)
                active_slot = None

        if mset.diffuse is None and fallback_tint_diffuse is not None:
            mset.diffuse = fallback_tint_diffuse

        if mset.shader_kind == "translucent":
            # Translucent templates feed tiny constant *_Alpha helper maps into Specularmap/opacity slots
            # (e.g. Tholian_Alpha_02, Common_Alpha); they are shader constants, not real spec/opacity art.
            for ch in ("specular", "alpha"):
                vp = getattr(mset, ch)
                if vp and "alpha" in vp.replace("\\", "/").rsplit("/", 1)[-1].lower():
                    setattr(mset, ch, None)
                    if vp not in mset.extra_textures:
                        mset.extra_textures.append(vp)

        if found_refs:
            self._mat_index[low_mat] = found_refs
        return True

    def _populate_from_ctex(
        self,
        ctex_name: str,
        mset: MaterialTextureSet,
        *,
        prefer_htex: bool,
        apply_tint_fallback: bool = True,
    ) -> Optional[str]:
        if self._ctex_bin is None or not self._ctex_bin.has(ctex_name):
            return None
        strings = self._ctex_bin.get_strings(ctex_name)
        if not strings:
            return None

        fallback_tint: Optional[str] = None
        pending_slot: Optional[str] = None
        for s in strings:
            low_s = s.strip().lower()
            if not low_s or "/" in low_s or "\\" in low_s or "." in low_s:
                continue
            if low_s.startswith("default_specex_lumi_alpha"):
                pending_slot = "specex_lumi_alpha"
                continue
            if low_s.startswith("default_colortint"):
                pending_slot = "tint"
                continue
            if low_s.startswith(("default_basediffuse", "default_diffuse", "default_alpha_d")):
                pending_slot = "diffuse"
                continue
            if low_s.startswith(("default_basenormal", "default_normal")):
                pending_slot = "normal"
                continue
            if low_s.startswith("default_specular"):
                pending_slot = "specular"
                continue
            if low_s.startswith(("default_overall", "default_roving", "default_forehead")):
                pending_slot = "ignore"
                continue
            if _is_ignored_tex(low_s):
                continue
            if low_s not in self.vfs.texture_stems:
                continue
            vpath = self._resolve_tex_vpath(low_s, prefer_htex=prefer_htex)
            if vpath is None:
                continue
            if pending_slot == "ignore":
                pending_slot = None
                continue
            ch = classify_texture_channel(low_s)
            if pending_slot == "specex_lumi_alpha" or (
                mset.shader_kind == "character_master" and ch == "glow" and low_s.endswith("_e")
            ):
                self._assign_channel(mset, "specex_lumi_alpha", vpath)
            elif pending_slot == "tint" or ch == "tint":
                self._assign_channel(mset, "tint", vpath)
                if fallback_tint is None:
                    fallback_tint = vpath
            elif ch == "mask":
                if vpath not in mset.extra_textures:
                    mset.extra_textures.append(vpath)
            else:
                target_ch = pending_slot if (pending_slot and ch == "extra") else ch
                self._assign_channel(mset, target_ch, vpath)
            pending_slot = None

        # If a preferred CTEX name is itself a texture stem (e.g. M_Head_Basic_Asian_03_Nx) or only yielded one channel,
        # probe its sibling _nx/_n/_d channels when missing.
        low_ctex = ctex_name.strip().lower()
        if low_ctex in self.vfs.texture_stems and not _is_ignored_tex(low_ctex):
            vpath = self._resolve_tex_vpath(low_ctex, prefer_htex=prefer_htex)
            if vpath is not None:
                ch = classify_texture_channel(low_ctex)
                if ch not in ("mask", "tint"):
                    self._assign_channel(mset, ch, vpath)

        if apply_tint_fallback and mset.diffuse is None and fallback_tint is not None:
            mset.diffuse = fallback_tint
        return fallback_tint

    def _populate_from_cmat(
        self,
        cmat_name: str,
        mset: MaterialTextureSet,
        *,
        prefer_htex: bool,
        preferred_ctexs: Sequence[str] = (),
    ) -> bool:
        if self._cmat_bin is None or not self._cmat_bin.has(cmat_name):
            return False
        strings = self._cmat_bin.get_strings(cmat_name)
        if not strings:
            return False

        # Skip header strings: [0]=name, scope, .Cmat path, M.* msg key, Trim_*
        ctex_refs: List[str] = []
        mat_refs: List[str] = []
        tex_refs: List[str] = []
        for s in strings[1:]:
            low_s = s.strip().lower()
            if not low_s or "/" in low_s or "\\" in low_s or "." in low_s:
                continue
            if _is_ignored_tex(low_s):
                continue
            if self._ctex_bin is not None and self._ctex_bin.has(low_s):
                ctex_refs.append(s)
            elif self._materials_bin is not None and self._materials_bin.has(low_s):
                mat_refs.append(s)
            elif low_s in self.vfs.texture_stems:
                tex_refs.append(s)

        # Prefer Ctex entries whose name shares prefix/tokens with cmat_name
        cmat_tokens = {t for t in cmat_name.lower().split("_") if len(t) > 2 and t not in ("mat", "01", "02")}
        ctex_refs.sort(
            key=lambda x: len(cmat_tokens & set(x.lower().split("_"))),
            reverse=True,
        )

        # Direct Material in Materials.Bin sharing the Cmat name (if any) + referenced materials
        # Populate shader_kind & transparency before CTEX resolution (Default_* placeholders are filtered)
        no_cutout_seen = False
        if self._materials_bin is not None and self._materials_bin.has(cmat_name):
            mstrs = self._materials_bin.get_strings(cmat_name)
            mtmpl = mstrs[2].lower() if len(mstrs) >= 3 else ""
            if "nocutout" in mtmpl or "noalphacutout" in mtmpl:
                no_cutout_seen = True
            self._populate_from_materials_bin(cmat_name, mset, prefer_htex=prefer_htex)

        mat_refs.sort(key=lambda x: x.lower().startswith("character_master_"))
        for mref in mat_refs:
            mstrs = self._materials_bin.get_strings(mref) if self._materials_bin is not None else ()
            mtmpl = mstrs[2].lower() if len(mstrs) >= 3 else ""
            if "nocutout" in mtmpl or "noalphacutout" in mtmpl:
                no_cutout_seen = True
            self._populate_from_materials_bin(mref, mset, prefer_htex=prefer_htex)

        ctex_tint_fallback: Optional[str] = None
        seen_ctex: set[str] = set()
        for pref in preferred_ctexs:
            low_p = pref.strip().lower()
            if not low_p or low_p in seen_ctex:
                continue
            seen_ctex.add(low_p)
            tint = self._populate_from_ctex(pref, mset, prefer_htex=prefer_htex, apply_tint_fallback=False)
            if ctex_tint_fallback is None and tint is not None:
                ctex_tint_fallback = tint
            # Also probe sibling channels for direct texture-stem CTEX names (e.g. M_Head_Basic_Asian_03_Nx -> _D)
            if (mset.diffuse is None or mset.normal is None) and low_p in self.vfs.texture_stems:
                base_stem = low_p
                for sfx in _NORMAL_SUFFIXES + _DIFFUSE_SUFFIXES + _TINT_SUFFIXES + _SPEC_SUFFIXES + _GLOW_SUFFIXES:
                    if base_stem.endswith(sfx):
                        base_stem = base_stem[: -len(sfx)]
                        break
                for sfx in ("_d", "_nx", "_n"):
                    cand = base_stem + sfx
                    if cand in self.vfs.texture_stems:
                        vp = self._resolve_tex_vpath(cand, prefer_htex=prefer_htex)
                        if vp is not None:
                            self._assign_channel(mset, classify_texture_channel(cand), vp)

        for cref in ctex_refs:
            low_c = cref.strip().lower()
            if low_c in seen_ctex:
                continue
            seen_ctex.add(low_c)
            tint = self._populate_from_ctex(cref, mset, prefer_htex=prefer_htex, apply_tint_fallback=False)
            if ctex_tint_fallback is None and tint is not None:
                ctex_tint_fallback = tint

        # Direct texture stems inside Cmat
        for tref in tex_refs:
            vpath = self._resolve_tex_vpath(tref, prefer_htex=prefer_htex)
            if vpath is None:
                continue
            ch = classify_texture_channel(tref)
            if ch == "glow" and mset.shader_kind == "character_master" and tref.lower().endswith("_e"):
                self._assign_channel(mset, "specex_lumi_alpha", vpath)
            elif ch == "tint":
                self._assign_channel(mset, "tint", vpath)
            elif ch != "mask":
                self._assign_channel(mset, ch, vpath)

        if mset.diffuse is None and ctex_tint_fallback is not None:
            mset.diffuse = ctex_tint_fallback

        if not mset.is_transparent and not no_cutout_seen and any(
            k in cmat_name.lower()
            for k in ("winpod", "decal", "holo", "idname", "idnumber", "fleetlogo", "emblem", "avatar_hair")
        ):
            mset.is_transparent = True

        return True

    def _find_cgeo(self, model_name: str, model_stem: str) -> Optional[CostumeGeoRecord]:
        for candidate in (model_name, model_stem):
            for v in _stem_variants(candidate):
                if v in self._cgeo_by_name:
                    return self._cgeo_by_name[v]
                hits = self._cgeo_by_model.get(v)
                if hits:
                    return hits[0]
                hits = self._cgeo_by_mset.get(v)
                if hits:
                    return hits[0]
        return None

    def _pick_default_cmat(self, cgeo: CostumeGeoRecord, model_stem: str) -> str:
        if not cgeo.materials:
            return ""
        # Filter out mirror/destroyed variants when picking default appearance
        clean = [
            m for m in cgeo.materials
            if not any(tag in m.lower() for tag in ("mirror", "destroyed", "terran", "remastered_old"))
        ]
        pool = clean or cgeo.materials
        stem_tokens = set(model_stem.lower().split("_"))
        for m in pool:
            if len(stem_tokens & set(m.lower().split("_"))) >= 2:
                return m
        return pool[0]

    def resolve_material(
        self,
        mat_name: str,
        *,
        model_stem: str = "",
        model_name: str = "",
        material_override: str = "",
        prefer_htex: bool = True,
        preferred_ctexs: Sequence[str] = (),
    ) -> MaterialTextureSet:
        """Resolve a material name (or placeholder via Costumegeometry/Costumematerial) into VFS textures."""
        self.ensure_loaded()

        override = material_override.strip()
        raw_mat = mat_name.strip()
        mset = MaterialTextureSet(material_name=raw_mat)

        # 1. Explicit override (e.g. from Playercostume.Bin) or non-placeholder MSET material
        target_mat = ""
        if override and not is_placeholder_material(override):
            target_mat = override
        elif not is_placeholder_material(raw_mat):
            target_mat = raw_mat
        else:
            # Placeholder ('Default', 'white', etc.) -> look up Costumegeometry.Bin
            cgeo = self._find_cgeo(model_name, model_stem)
            if cgeo is not None:
                target_mat = self._pick_default_cmat(cgeo, model_stem or model_name)

        if target_mat:
            mset.resolved_name = target_mat
            # Try Costumematerial.Bin (which chains Ctex + Materials.Bin) and/or Materials.Bin directly
            self._populate_from_cmat(
                target_mat,
                mset,
                prefer_htex=prefer_htex,
                preferred_ctexs=preferred_ctexs,
            )
            self._populate_from_materials_bin(target_mat, mset, prefer_htex=prefer_htex)
        else:
            fallback_id = model_name or model_stem or raw_mat
            mset.resolved_name = f"{fallback_id}_Mat" if fallback_id else "STO_Default"

        # 2. Fallback: probe vfs.texture_stems directly using non-placeholder stems
        probe_roots: List[str] = []
        if target_mat and not is_placeholder_material(target_mat):
            probe_roots.append(target_mat)
        if not is_placeholder_material(raw_mat):
            probe_roots.append(raw_mat)
        if model_stem:
            probe_roots.append(model_stem)
        if model_name:
            probe_roots.append(model_name)

        probe_stems: List[str] = []
        for root in probe_roots:
            for v in _stem_variants(root):
                if v not in probe_stems:
                    probe_stems.append(v)

        tint_fallback: Optional[str] = None
        for stem in probe_stems:
            for sfx in ("_d", "_nx", "_n", "_ns", "_s", "_l", "_g", "_e", "_c"):
                cand = stem + sfx
                if cand not in self.vfs.texture_stems:
                    continue
                vpath = self._resolve_tex_vpath(cand, prefer_htex=prefer_htex)
                if vpath is None:
                    continue
                ch = classify_texture_channel(cand)
                if ch == "tint":
                    self._assign_channel(mset, "tint", vpath, allow_extra=False)
                    if tint_fallback is None:
                        tint_fallback = vpath
                elif ch == "glow" and mset.shader_kind == "character_master" and cand.endswith("_e"):
                    self._assign_channel(mset, "specex_lumi_alpha", vpath, allow_extra=False)
                elif ch != "mask":
                    self._assign_channel(mset, ch, vpath, allow_extra=False)

        if mset.diffuse is None and tint_fallback is not None:
            mset.diffuse = tint_fallback

        return mset
