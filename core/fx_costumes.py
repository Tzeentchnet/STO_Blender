"""Costumes the game spawns on a ship through FX, and the clip each one plays.

Some ships wear more than their costume parts. A costume skeleton (``Costumeskeleton.Bin``) lists FX
the ship always runs, and an FX (``Dynfx.Bin``) can spawn a whole costume at a bone. The Aetherian
Dreadnought's ``Cfx_Ship_Aetherian_Costume_Spinners`` puts ``Ship_Aet_Aetd1_Triangles_Corner`` on the
``Fxspinnercorner*`` bones and ``..._Triangles_Top`` on ``Fxspinnertop``, through child FX that each
name their bone. Those costumes run on their own small skeleton (``Core_Uberobject``), whose clip
(``Sto_Uberobject_Atherian_Ship_Idle``) spins and resizes them.

The clip comes from the spawned costume's skeleton's anim chart (``Dynanimchart.Bin``): each entry is
``Default, <move>, <bits...>``, and the costume's ``ArtistData.ConstantBits`` pick the entry whose bits
they hold the most of.

The FX and chart records are read as their string lists, not decoded with a schema: an FX's strings
are its child FX, the costumes it spawns and the bone it attaches to, told apart by which of the
three name sets they belong to.

An FX also places what it spawns: its keyframe holds a ``Position``, ``Scale`` and ``Orientation``
relative to its parent FX (see `decode_fx_keyframe`). The Dreadnought's bottom spinner is turned
upside down and its corner spinners tipped onto their sides this way; upright, their clip drove them
into the hull.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, FrozenSet, Iterable, List, Optional, Tuple

from .cryptic_bin import PackedStructBin, iter_inline_records, read_pstr
from .cryptic_struct import BitReader
from .hogg import StoVfs

_STR_SCAN_RE = re.compile(rb"[\x20-\x7e]{3,160}")
_MAX_FX_DEPTH = 8

# The FX keyframe's columns from "Position" on, in ParseTable order (GameClient.exe, the table that holds
# DynFxCostume): (name, element count), 0 for a single float. Every one is a 32-bit float or a fixed float array.
_KEYFRAME_COLS: Tuple[Tuple[str, int], ...] = (
    ("Position", 3), ("DrawOffset", 3), ("Velocity", 3), ("Scale", 3), ("HSVShift", 3), ("TexOffset", 2),
    ("TexScale", 2), ("Color", 3), ("Alpha", 0), ("Drag", 0), ("TightenUp", 0), ("Gravity", 0),
    ("Orientation", 4), ("Spin", 3), ("SpriteSpin", 0), ("SpriteOrientation", 0), ("StreakScale", 0),
    ("GoToSpeed", 0), ("GoToGravity", 0), ("GoToGravityFalloff", 0), ("GoToApproachSpeed", 0),
    ("GoToSpringEquilibrium", 0), ("GoToSpringConstant", 0), ("ParentVelocityOffset", 0), ("Color1", 4),
    ("Color2", 4), ("Color3", 4), ("LightPbrIntensity", 0), ("LightDiffuseHSV", 3), ("LightSpecularHSV", 3),
    ("LightRadius", 0), ("LightInnerRadiusPercentage", 0), ("LightInnerCone", 0), ("LightOuterCone", 0),
    ("TrailKey1Time", 0), ("TrailKey2Time", 0), ("TrailKey3Time", 0), ("TrailKey4Time", 0),
    ("TrailKey1Width", 0), ("TrailKey2Width", 0), ("TrailKey3Width", 0), ("TrailKey4Width", 0),
    ("TrailKey1Alpha", 0), ("TrailKey2Alpha", 0), ("TrailKey3Alpha", 0), ("TrailKey4Alpha", 0),
    ("TrailKey1Color", 3), ("TrailKey2Color", 3), ("TrailKey3Color", 3), ("TrailKey4Color", 3),
    ("TrailFadeIn", 0), ("TrailFadeOut", 0), ("TrailTexDensity", 0), ("TrailEmitRate", 0),
    ("TrailEmitDistance", 0), ("TrailMinSpeed", 0), ("TrailCurveDir", 3), ("TrailSpeedThreshold", 0),
    ("TrailShiftSpeed", 0), ("ShakePower", 0), ("ShakeRadius", 0), ("ShakeVertical", 0), ("ShakePan", 0),
    ("ShakeSpeed", 0), ("FOV", 0), ("CameraDistance", 0), ("CameraControlInfluence", 0),
    ("CameraDelaySpeed", 0), ("RumbleIntensity", 0), ("SplatRadius", 0), ("SplatLength", 0),
    ("SplatScale", 3), ("SplatProjectionOrientation", 4),
)
_QUAT_COLS = frozenset({"Orientation", "SplatProjectionOrientation"})


@dataclass(frozen=True, slots=True)
class FxTransform:
    """Where an FX puts what it spawns, relative to its parent FX, in Cryptic axes and feet.

    `orientation` is ``(x, y, z, w)`` as stored, the conjugate convention of skeleton rotations.
    """

    position: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    scale: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    orientation: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)

    @property
    def is_identity(self) -> bool:
        return self == _IDENTITY


_IDENTITY = FxTransform()


@dataclass(slots=True)
class FxCostumeAttachment:
    costume_id: str
    bone: str  # the ship skeleton bone it spawns at, as the skeleton spells it
    fx_name: str  # the FX that spawns it
    # Keyframe placements down the FX chain from the FX that names the bone, outermost first; compose them in order.
    transforms: Tuple[FxTransform, ...] = field(default_factory=tuple)


def _read_keyframe(br: BitReader, col: int) -> Optional[Dict[str, List[float]]]:
    """Fields of a keyframe read from `col` on, or None unless every value is plausible and the struct ends."""
    out: Dict[str, List[float]] = {}
    while True:
        name, count = _KEYFRAME_COLS[col]
        if count:
            vals = [0.0] * count
            idx = -1
            while br.read(1):
                idx += br.read_packed(1) + 1
                if idx >= count:
                    return None
                vals[idx] = br.read_f32()
        else:
            vals = [br.read_f32()]
        if not any(vals):  # a field at its default (all zero) is never written: two 0 bits are not a keyframe
            return None
        # Authored rotations keep float noise (the bottom spinner's w is -8e-08); denormal-size values are not data.
        if not all(math.isfinite(v) and abs(v) <= 1e5 and (v == 0.0 or abs(v) >= 1e-12) for v in vals):
            return None
        if name in _QUAT_COLS and abs(math.sqrt(sum(v * v for v in vals)) - 1.0) > 2e-3:
            return None
        if name == "Scale" and not all(vals):
            return None
        out[name] = vals
        if not br.read(1):
            return out
        col += br.read_packed(2) + 1
        if col >= len(_KEYFRAME_COLS):
            return None


def decode_fx_keyframe(bits: int, nbits: int) -> FxTransform:
    """The ``Position`` / ``Scale`` / ``Orientation`` of an FX record's keyframe (identity if it sets none).

    The FX record's root struct is assembled at run time, so the record is not decoded from its start. Its
    keyframe fields are found instead: from each bit and column, the fields are read as the client's table
    lays them out (a sparse float array is ``{1 bit present, packed(1) index step, f32}`` ending in a 0 bit, a
    single float an f32, each field followed by a ``more`` bit and a ``packed(2)`` column step). A read counts
    only if every field holds a non-default, finite value, its scales have no zero component, it holds a unit
    quaternion and the struct ends there. Every keyframe the client writes holds one: ``Orientation`` if set,
    and ``SplatProjectionOrientation`` (0, 0, 0, -1) always; random bits almost never decode to one, so a bare
    float in the record's header or string indices does not pass (``Position`` (0, 0, -272) did, without it).

    The earliest read wins. Every later one ends at the same bit and reads a tail of the same fields, with
    element indices shifted when it starts inside the first array (the Dreadnought's top-left corner offset
    read as -1 on X instead of Z).
    """
    br = BitReader(bits.to_bytes((nbits + 7) // 8 + 1, "little"))
    br.nbits = nbits
    for start in range(0, max(0, nbits - 33)):
        for col in range(len(_KEYFRAME_COLS)):
            br.pos = start
            try:
                kf = _read_keyframe(br, col)
            except Exception:
                continue
            if kf is None or not (_QUAT_COLS & kf.keys()):
                continue
            pos = kf.get("Position", [0.0, 0.0, 0.0])
            scale = kf.get("Scale", [1.0, 1.0, 1.0])
            quat = kf.get("Orientation", [0.0, 0.0, 0.0, 1.0])
            norm = math.sqrt(sum(v * v for v in quat))
            sign = -1.0 if quat[3] < 0.0 else 1.0  # q and -q are one rotation: keep w >= 0, so identity reads as one
            quat = [sign * v / norm for v in quat]
            return FxTransform(tuple(pos), tuple(scale), tuple(quat))  # type: ignore[arg-type]
    return _IDENTITY


class StoFxCostumeIndex:
    """Reads ``Dynfx.Bin``, ``Costumeskeleton.Bin`` and ``Dynanimchart.Bin`` on first use."""

    def __init__(self, vfs: StoVfs) -> None:
        self.vfs = vfs
        self._loaded = False
        self._fx: Optional[PackedStructBin] = None
        self._fx_names: Dict[str, str] = {}  # lowercase -> record name
        self._fx_transforms: Dict[str, FxTransform] = {}
        self._skel_strings: Dict[str, List[str]] = {}  # lowercase costume skeleton -> its record's strings
        self._chart_strings: Dict[str, List[str]] = {}  # lowercase anim chart -> its record's strings

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if self.vfs.exists("Bin/Dynfx.Bin"):
            try:
                self._fx = PackedStructBin(self.vfs.read_bytes("Bin/Dynfx.Bin"))
                self._fx_names = {n.lower(): n for n in self._fx.all_names()}
            except Exception:
                self._fx = None
                self._fx_names = {}
        self._skel_strings = _inline_record_strings(self.vfs, "Bin/Costumeskeleton.Bin")
        self._chart_strings = _inline_record_strings(self.vfs, "Bin/Dynanimchart.Bin")

    def fx_bin(self) -> Optional[PackedStructBin]:
        """The loaded ``Dynfx.Bin`` (None if it is missing or unreadable), for other readers of FX records."""
        self._ensure_loaded()
        return self._fx

    def _fx_strings(self, fx_name: str) -> List[str]:
        if self._fx is None:
            return []
        try:
            strs = self._fx.get_strings(fx_name)
        except Exception:
            return []
        # The record's own name and its .Dfx file name lead the list; neither is a reference.
        low_name = fx_name.lower()
        return [s for s in strs if isinstance(s, str) and s.lower() != low_name and not s.lower().endswith(".dfx")]

    def fx_transform(self, fx_name: str) -> FxTransform:
        """Where FX `fx_name` places what it spawns, relative to its parent FX (`decode_fx_keyframe`)."""
        key = fx_name.lower()
        hit = self._fx_transforms.get(key)
        if hit is None:
            rec = self._fx.get_record_bits(fx_name) if self._fx is not None else None
            hit = decode_fx_keyframe(*rec) if rec else _IDENTITY
            self._fx_transforms[key] = hit
        return hit

    def ship_attachments(
        self,
        costume_skeleton: str,
        skel_bone_names: Iterable[str],
        is_costume: Callable[[str], Optional[str]],
    ) -> List[FxCostumeAttachment]:
        """Costumes the skeleton's FX spawn on its bones.

        `is_costume` maps a name to the costume id it names (exact case), or None. An FX that names no bone of
        the skeleton spawns at its parent FX's bone; one with no bone anywhere up its chain is skipped.

        Each attachment carries the keyframe placements (`fx_transform`) of the FX from the one that names its
        bone down to the one that spawns it: an FX that names a bone is placed at that bone, not under its parent.
        """
        self._ensure_loaded()
        root_strings = self._skel_strings.get(costume_skeleton.strip().lower())
        if not root_strings or self._fx is None:
            return []
        bones = {b.lower(): b for b in skel_bone_names}
        out: List[FxCostumeAttachment] = []
        seen_walk: set = set()
        seen_out: set = set()

        def walk(fx_name: str, parent_bone: Optional[str], chain: Tuple[FxTransform, ...], depth: int) -> None:
            key = (fx_name.lower(), parent_bone)
            if key in seen_walk or depth > _MAX_FX_DEPTH:
                return
            seen_walk.add(key)
            strs = self._fx_strings(fx_name)
            own_bone = next((bones[s.lower()] for s in strs if s.lower() in bones), None)
            bone = own_bone or parent_bone
            tf = self.fx_transform(fx_name)
            here = () if own_bone else chain
            if not tf.is_identity:
                here = here + (tf,)
            for s in strs:
                low = s.lower()
                if low == fx_name.lower():
                    continue
                child = self._fx_names.get(low)
                if child is not None:
                    walk(child, bone, here, depth + 1)
                    continue
                costume = is_costume(s)
                if costume is not None and bone and (costume.lower(), bone.lower()) not in seen_out:
                    seen_out.add((costume.lower(), bone.lower()))
                    out.append(FxCostumeAttachment(costume_id=costume, bone=bone, fx_name=fx_name, transforms=here))

        for s in root_strings:
            fx_name = self._fx_names.get(s.lower())
            if fx_name is not None:
                walk(fx_name, None, (), 0)
        return out

    def chart_moves(self, chart: str) -> List[Tuple[str, FrozenSet[str]]]:
        """`(move, bits)` of each entry of an anim chart, in chart order."""
        self._ensure_loaded()
        strs = self._chart_strings.get(chart.strip().lower())
        if not strs:
            return []
        try:
            first = strs.index("Default")
        except ValueError:
            return []
        # The header lists every bit (and bit combination) the chart's entries use.
        known_bits = {b.strip().lower() for s in strs[2:first] for b in s.split(",") if b.strip()}
        out: List[Tuple[str, FrozenSet[str]]] = []
        i = first
        while i < len(strs):
            if strs[i] != "Default" or i + 1 >= len(strs) or strs[i + 1] == "Default":
                i += 1
                continue
            move = strs[i + 1]
            bits = []
            j = i + 2
            while j < len(strs) and strs[j].lower() in known_bits:
                bits.append(strs[j].lower())
                j += 1
            out.append((move, frozenset(bits)))
            i = j
        return out

    def pick_move(self, chart: str, bits: Iterable[str]) -> Optional[str]:
        """The chart entry a costume with `bits` plays: the one whose bits it holds the most of."""
        have = {b.strip().lower() for b in bits if b and b.strip()}
        best: Optional[str] = None
        best_n = -1
        for move, need in self.chart_moves(chart):
            if need <= have and len(need) > best_n:
                best, best_n = move, len(need)
        return best


def _inline_record_strings(vfs: StoVfs, path: str) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    if not vfs.exists(path):
        return out
    try:
        blob = vfs.read_bytes(path)
        for rec in iter_inline_records(blob):
            name, _ = read_pstr(rec, 0)
            if name:
                out.setdefault(name.strip().lower(), [s.decode("ascii", errors="ignore") for s in _STR_SCAN_RE.findall(rec)])
    except Exception:
        return out
    return out
