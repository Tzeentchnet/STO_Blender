"""Structured ``Playercostume.Bin`` records (``PlayerCostume`` / ``PCPart``, decoded with the client's ParseTable).

Each costume part names its bone, its geometry (CGEO), its costume material (CMAT), the costume
textures (CTEX) chosen for the CMAT's pattern / detail / specular / diffuse slots, and its four
tint colours ``Color_0`` .. ``Color_3``. See ``docs/formats/bin-databases.md``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

from .cryptic_bin import PackedStructBin
from .cryptic_struct import StructDecodeError

_LOG = logging.getLogger(__name__)

RGBA = Tuple[int, int, int, int]

# PCPart texture slots, in the order their CTEX swaps are applied (earlier wins).
PART_TEXTURE_SLOTS = ("PatternTexture", "DetailTexture", "SpecularTexture", "DiffuseTexture")


@dataclass(slots=True)
class CostumePart:
    bone: str
    geometry: str
    material: str
    ctex_names: Tuple[str, ...]
    colors: Tuple[RGBA, RGBA, RGBA, RGBA]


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


def decode_costume(player_costumes: PackedStructBin, costume_id: str) -> Optional[CostumeRecord]:
    """Decode one costume, or None when it is unknown or does not match the schema."""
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
        ctexs = tuple(
            p[slot] for slot in PART_TEXTURE_SLOTS if p.get(slot) and str(p[slot]).strip().lower() != "none"
        )
        parts.append(
            CostumePart(
                bone=p.get("Bone") or "",
                geometry=p.get("Geometry") or "",
                material=p.get("Material") or "",
                ctex_names=ctexs,
                colors=tuple(_rgba(p.get(f"Color_{i}")) for i in range(4)),  # type: ignore[arg-type]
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
