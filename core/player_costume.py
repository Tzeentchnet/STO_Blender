"""Structured ``Playercostume.Bin`` records (``PlayerCostume`` / ``PCPart``, decoded with the client's ParseTable).

Each costume part names its bone, its geometry (CGEO), its costume material (CMAT), the costume
textures (CTEX) chosen for the CMAT's pattern / detail / specular / diffuse / movable slots, its four
tint colours ``Color_0`` .. ``Color_3``, and further changes to the material's constants
(:func:`_part_overrides`). See ``docs/formats/bin-databases.md``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .cryptic_bin import PackedStructBin
from .cryptic_struct import StructDecodeError
from .material_db import MaterialOverrides, MovablePlacement

_LOG = logging.getLogger(__name__)

RGBA = Tuple[int, int, int, int]

# PCPart texture slots, in the order their CTEX swaps are applied (earlier wins).
PART_TEXTURE_SLOTS = ("PatternTexture", "DetailTexture", "SpecularTexture", "DiffuseTexture")

# PCMaterialConstant.constantType (StaticDefine in the client) of values not stored as percentages
_CONST_TILE = 2
_CONST_ROTATE_SCALE = 5
_CONST_ROTATIONS = (7, 9, 12)  # ROTATE_ONLY, TEX_ROTATE, DECAL_ROTATE: one turn, a percentage too

CostumeTextureLookup = Callable[[str], Optional[dict]]  # a decoded PCTextureDef by name


@dataclass(slots=True)
class CostumePart:
    bone: str
    geometry: str
    material: str
    ctex_names: Tuple[str, ...]
    colors: Tuple[RGBA, RGBA, RGBA, RGBA]  # a glowing colour is scaled up and can pass 255
    overrides: MaterialOverrides = MaterialOverrides()


@dataclass(slots=True)
class CostumeRecord:
    name: str
    skeleton: str
    skin_color: Optional[RGBA]
    parts: List[CostumePart]
    anim_bits: Tuple[str, ...] = ()  # ArtistData.ConstantBits: pick the clips its skeleton's anim chart plays


def _rgba(v) -> RGBA:
    """A sparse ``U8[4]`` (omitted elements are None = 0) as a 4-tuple."""
    vals = list(v or ())[:4] + [None] * 4
    return tuple(int(x or 0) for x in vals[:4])  # type: ignore[return-value]


def _slider(value: float, default: float, low: float, high: float) -> float:
    """A costume slider (-100 .. 100, 0 = the default) between the limits its texture allows."""
    value = max(-100.0, min(100.0, float(value)))
    return default + (value / 100.0) * ((high - default) if value >= 0.0 else (default - low))


def _texture_constant(rec: Optional[dict], value: float) -> Optional[Tuple[str, Tuple[float, ...]]]:
    """The material constant a costume texture drives by its slider (``ValueOptions``, percentages)."""
    opts = (rec or {}).get("ValueOptions") or {}
    name = opts.get("ValueConstant")
    if not name:
        return None
    low, high = float(opts.get("ConstValueMin") or 0.0), float(opts.get("ConstValueMax") or 0.0)
    v = _slider(value, float(opts.get("ConstValueDefault") or 0.0), low, high) / 100.0
    return name, (v,)


def _movable_placement(rec: dict, mv: dict) -> Optional[MovablePlacement]:
    """Where the part's movable texture (a scar or tattoo) sits, from its sliders and the texture's limits."""
    opts = rec.get("MovableOptions") or {}
    if not opts or not rec.get("OrigTexture"):
        return None

    def at(axis: str) -> float:
        lo, hi, mid = (float(opts.get(f"Movable{k}{axis}") or 0.0) for k in ("Min", "Max", "Default"))
        return _slider(float(mv.get(f"Movable{axis}") or 0.0), mid, lo, hi)

    turns = float(mv.get("MovableRotation") or 0.0) / 100.0 + float(opts.get("MovableDefaultRotation") or 0.0)
    return MovablePlacement(
        rec["OrigTexture"].lower(), (at("X"), at("Y")), (at("ScaleX"), at("ScaleY")), turns
    )


def _part_overrides(p: dict, costume_texture: Optional[CostumeTextureLookup]) -> MaterialOverrides:
    """The part's changes to its material's named constants.

    * Each chosen texture may drive one constant by a slider (``TextureValues``; scar strength, shininess).
    * ``ArtistData.ExtraColor`` / ``ExtraValue`` set constants by name. Values are percentages, except
      tilings and the scale half of a rotate-and-scale.
    * ``CustomColors`` holds reflection and specular weights per tint region, as percentages.
    """
    values: Dict[str, Tuple[float, ...]] = {}
    movable = None
    if costume_texture is not None:
        sliders = p.get("TextureValues") or {}
        for slot in PART_TEXTURE_SLOTS:
            hit = _texture_constant(
                costume_texture(p[slot]) if p.get(slot) else None,
                float(sliders.get(slot.replace("Texture", "Value")) or 0.0),
            )
            if hit is not None:
                values[hit[0].lower()] = hit[1]
        mv = p.get("Movable") or {}
        rec = costume_texture(mv["MovableTexture"]) if mv.get("MovableTexture") else None
        if rec is not None:
            movable = _movable_placement(rec, mv)
            hit = _texture_constant(rec, float(mv.get("MovableValue") or 0.0))
            if hit is not None:
                values[hit[0].lower()] = hit[1]

    custom = p.get("CustomColors") or {}
    for flag, field, name in (
        ("CustomReflection", "Reflection", "reflectionweight"),
        ("CustomSpecularity", "specularity", "specularweight"),
    ):
        if custom.get(flag) and custom.get(field):
            values[name] = tuple(c / 100.0 for c in _rgba(custom[field]))

    artist = p.get("ArtistData") or {}
    for c in artist.get("ExtraColor") or ():
        if c and c.get("pcName"):
            values[c["pcName"].lower()] = tuple(x / 255.0 for x in _rgba(c.get("color")))
    for c in artist.get("ExtraValue") or ():
        if not c or not c.get("pcName"):
            continue
        v = [float(x or 0.0) for x in (*(c.get("values") or ()), *(None,) * 4)][:4]
        kind = int(c.get("constantType") or 0)
        if kind == _CONST_TILE:
            if v[0] <= 0.0 or v[1] <= 0.0:
                continue
        elif kind == _CONST_ROTATE_SCALE:
            v = [v[0], v[1], v[2] / 100.0]
        elif kind in _CONST_ROTATIONS:
            v = [v[0] / 100.0]
        else:
            v = [x / 100.0 for x in v]
        values[c["pcName"].lower()] = tuple(v)
    return MaterialOverrides(values=tuple(sorted(values.items())), movable=movable)


def _part_colors(p: dict) -> Tuple[RGBA, RGBA, RGBA, RGBA]:
    """The four tint colours, each scaled by its glow (``CustomColors.glowScale``, 0 or 1 = none)."""
    glow: Sequence[int] = _rgba((p.get("CustomColors") or {}).get("glowScale"))
    out = []
    for i in range(4):
        r, g, b, a = _rgba(p.get(f"Color_{i}"))
        k = max(1, glow[i])
        out.append((r * k, g * k, b * k, a))
    return tuple(out)  # type: ignore[return-value]


def decode_costume(
    player_costumes: PackedStructBin,
    costume_id: str,
    costume_texture: Optional[CostumeTextureLookup] = None,
) -> Optional[CostumeRecord]:
    """Decode one costume, or None when it is unknown or does not match the schema.

    ``costume_texture`` looks up a costume texture's record (``MaterialDatabase.costume_texture``). It is
    needed for the constants that textures drive; without it only the part's own values are returned.
    """
    from .costume_schema import COSTUME_SCHEMA

    try:
        rec = player_costumes.decode_record(costume_id, COSTUME_SCHEMA, "PlayerCostume")
    except (StructDecodeError, ValueError, IndexError) as exc:
        _LOG.debug("Costume %s does not decode: %s", costume_id, exc)
        return None
    if rec is None:
        return None

    parts: List[CostumePart] = []
    for p in rec.get("Part") or ():
        if not p:
            continue
        chosen = [p.get(slot) for slot in PART_TEXTURE_SLOTS]
        chosen.append((p.get("Movable") or {}).get("MovableTexture"))
        chosen.extend(t.get("Name") for t in (p.get("ArtistData") or {}).get("ExtraTexture") or () if t)
        ctexs = tuple(dict.fromkeys(c for c in chosen if c and str(c).strip().lower() != "none"))
        parts.append(
            CostumePart(
                bone=p.get("Bone") or "",
                geometry=p.get("Geometry") or "",
                material=p.get("Material") or "",
                ctex_names=ctexs,
                colors=_part_colors(p),
                overrides=_part_overrides(p, costume_texture),
            )
        )
    skin = rec.get("ColorSkin")
    artist = rec.get("ArtistData") or {}
    bits = tuple(b["Name"] for b in (artist.get("ConstantBits") or ()) if b and b.get("Name"))
    return CostumeRecord(
        name=rec.get("Name") or costume_id,
        skeleton=rec.get("Skeleton") or "",
        skin_color=_rgba(skin) if skin else None,
        parts=parts,
        anim_bits=bits,
    )
