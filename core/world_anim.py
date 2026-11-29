"""Looping object animation (``WorldAnimationProperties``) for Objlib prefab groups and map entries.

The same struct is stored in two places:

* **Objlib.Bin** GroupDef tails, at a fixed offset after the children (see ``parse_objlib_anim``).
* **Maps**, as ``WorldAnimationEntryParsed.animation_properties``. Models, lights and FX link to
  an entry by ``animation_entry_id``, and the entry's own transform is the pivot frame.

Fields (Cryptic space: Y-up, feet, radians, seconds):

=================  ====================================================================
TimeOffset         phase in seconds; ``-1`` (in 92 % of Objlib groups) asks for a random phase
SwayAngle[3]       peak angle per axis (radians)
SwayTime[3]        period per axis
RotationTime[3]    seconds per full turn per axis; the sign is the direction
ScaleAmount[3]     peak scale per axis (1 = no change)
ScaleTime[3]       period per axis
TranslationAmount  peak offset per axis (feet)
TranslationTime    period per axis
TranslationLoop    1: move 0 -> amount and jump back; 0: move 0 -> amount -> 0
LocalSpace         1: translate along the node's own axes; 0: along its parent's axes
=================  ====================================================================

The waveforms are not taken from the game's code. They are the simplest reading of the field
names, checked only against the data (e.g. the Tzenkethi accelerator rings spin about the
axis of the accelerator tube): rotation is linear, sway is ``A * sin``, and scale and
non-looping translation ease from rest to the amount and back with ``(1 - cos) / 2``.
"""

from __future__ import annotations

import math
import struct
import zlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

Vec3 = Tuple[float, float, float]

# Offset of the animation block from the end of a GroupDef's children, and the serialized size
# of WorldAnimationProperties (f32 + 7 x f32[3] + 2 x u8).
OBJLIB_ANIM_TAIL_OFFSET = 164
ANIM_PROPS_SIZE = 90

_EPS = 1e-6
# Samples per period for the eased (sine-like) curves. Bezier keys at 1/8 period keep the error
# under 0.5 % of the amplitude.
_SAMPLES_PER_PERIOD = 8


@dataclass(slots=True, frozen=True)
class AnimLoop:
    time_offset: float = 0.0
    sway_angle: Vec3 = (0.0, 0.0, 0.0)
    sway_time: Vec3 = (0.0, 0.0, 0.0)
    rotation_time: Vec3 = (0.0, 0.0, 0.0)
    scale_amount: Vec3 = (1.0, 1.0, 1.0)
    scale_time: Vec3 = (0.0, 0.0, 0.0)
    translation_amount: Vec3 = (0.0, 0.0, 0.0)
    translation_time: Vec3 = (0.0, 0.0, 0.0)
    translation_loop: bool = False
    local_space: bool = False

    # -- which components move -----------------------------------------------------------------

    def spin_axes(self) -> List[int]:
        return [i for i in range(3) if abs(self.rotation_time[i]) > _EPS]

    def sway_axes(self) -> List[int]:
        return [i for i in range(3) if abs(self.sway_angle[i]) > _EPS and self.sway_time[i] > _EPS]

    def scale_axes(self) -> List[int]:
        return [i for i in range(3) if abs(self.scale_amount[i] - 1.0) > _EPS and self.scale_time[i] > _EPS]

    def translation_axes(self) -> List[int]:
        return [i for i in range(3) if abs(self.translation_amount[i]) > _EPS and self.translation_time[i] > _EPS]

    @property
    def is_animated(self) -> bool:
        return bool(self.spin_axes() or self.sway_axes() or self.scale_axes() or self.translation_axes())

    @property
    def random_phase(self) -> bool:
        return self.time_offset < 0.0

    def summary(self) -> str:
        """Short human-readable description, e.g. ``spin Z 10s; sway X 5s``."""
        names = "XYZ"
        parts = []
        for label, axes, times in (
            ("spin", self.spin_axes(), self.rotation_time),
            ("sway", self.sway_axes(), self.sway_time),
            ("scale", self.scale_axes(), self.scale_time),
            ("move", self.translation_axes(), self.translation_time),
        ):
            if axes:
                parts.append(f"{label} " + ",".join(f"{names[i]} {abs(times[i]):g}s" for i in axes))
        return "; ".join(parts)

    # -- construction --------------------------------------------------------------------------

    @classmethod
    def from_values(cls, f: Sequence[float], translation_loop: int, local_space: int) -> "AnimLoop":
        """From the 22 floats of the struct body (TimeOffset, then the seven vec3s in order)."""

        def v(i: int) -> Vec3:
            return (float(f[i]), float(f[i + 1]), float(f[i + 2]))

        return cls(
            time_offset=float(f[0]),
            sway_angle=v(1),
            sway_time=v(4),
            rotation_time=v(7),
            scale_amount=v(10),
            scale_time=v(13),
            translation_amount=v(16),
            translation_time=v(19),
            translation_loop=bool(translation_loop),
            local_space=bool(local_space),
        )

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> Optional["AnimLoop"]:
        """From a decoded ``WorldAnimationProperties`` dict (map ``animation_entries``)."""
        if not d:
            return None

        def v(key: str, default: float) -> Vec3:
            raw = list(d.get(key) or [])
            return tuple(float(raw[i]) if i < len(raw) and raw[i] is not None else default for i in range(3))  # type: ignore[return-value]

        return cls(
            time_offset=float(d.get("TimeOffset") or 0.0),
            sway_angle=v("SwayAngle", 0.0),
            sway_time=v("SwayTime", 0.0),
            rotation_time=v("RotationTime", 0.0),
            scale_amount=v("ScaleAmount", 1.0),
            scale_time=v("ScaleTime", 0.0),
            translation_amount=v("TranslationAmount", 0.0),
            translation_time=v("TranslationTime", 0.0),
            translation_loop=bool(d.get("TranslationLoop")),
            local_space=bool(d.get("LocalSpace")),
        )


def parse_objlib_anim(rec: bytes, tail_start: int) -> Optional[AnimLoop]:
    """Read the animation block of an Objlib GroupDef record, or ``None``.

    ``tail_start`` is the offset just past the record's children. The block is ``u32 present``,
    then (if 1) ``u32 size`` = 90 and the struct body. About 3 % of records (mostly generated
    ``…&`` variants) lay their tail out differently; the present / size check rejects them.
    """
    at = tail_start + OBJLIB_ANIM_TAIL_OFFSET
    if at + 8 + ANIM_PROPS_SIZE > len(rec):
        return None
    present, size = struct.unpack_from("<II", rec, at)
    if present != 1 or size != ANIM_PROPS_SIZE:
        return None
    body = at + 8
    f = struct.unpack_from("<22f", rec, body)
    if not all(math.isfinite(x) for x in f):
        return None
    anim = AnimLoop.from_values(f, rec[body + 88], rec[body + 89])
    return anim if anim.is_animated else None


def phase_seconds(anim: AnimLoop, key: str) -> float:
    """The phase to use: the stored ``TimeOffset``, or for ``-1`` (random) a stable pseudo-random
    value derived from ``key`` so the same prefab imports the same way every time."""
    if not anim.random_phase:
        return anim.time_offset
    return (zlib.crc32(key.encode("utf-8", "replace")) % 100000) / 1000.0  # 0 .. 100 s


# ---------------------------------------------------------------------------------------------
# Blender-space curves


@dataclass(slots=True)
class LoopCurve:
    """One looping F-curve: keys over one period, repeated by a Cycles modifier."""

    stage: str  # "translate", "sway", "spin", "scale": which empty in the chain it animates
    data_path: str  # "location", "rotation_euler", "scale"
    index: int  # Blender axis
    frames: np.ndarray
    values: np.ndarray
    interpolation: str  # "LINEAR" or "BEZIER"
    cycle: str  # Cycles modifier mode: "REPEAT" or "REPEAT_OFFSET" (continuous spin)


# Cryptic axis -> (Blender axis, sign): (x, y, z) -> (x, -z, y)
_AXIS = ((0, 1.0), (2, 1.0), (1, -1.0))
# For scale only the axis is swapped (no sign)
_SCALE_AXIS = (0, 2, 1)


def _eased(phase: np.ndarray) -> np.ndarray:
    """0 -> 1 -> 0 over one period, starting at rest."""
    return 0.5 - 0.5 * np.cos(2.0 * math.pi * phase)


def loop_curves(
    anim: AnimLoop,
    *,
    fps: float,
    scale: float = 0.3048,
    phase: float = 0.0,
    rest_location: Optional[Vec3] = None,
    start_frame: float = 1.0,
) -> List[LoopCurve]:
    """Blender F-curves (one period each) for ``anim``.

    ``phase`` (seconds) shifts every component so that at ``start_frame`` the motion is that far
    into its cycle. Translation in parent space (``local_space`` off) animates the node's own
    location, so ``rest_location`` (Blender units) is added to it.
    """
    out: List[LoopCurve] = []

    def times(period: float, n: int) -> np.ndarray:
        # Keys from the phase-shifted start of one cycle, in frames
        t = np.linspace(0.0, period, n + 1)
        return start_frame + (t - (phase % period)) * fps, t / period

    for i in anim.spin_axes():
        period = abs(anim.rotation_time[i])
        bax, sign = _AXIS[i]
        direction = 1.0 if anim.rotation_time[i] > 0 else -1.0
        frames, u = times(period, 1)
        out.append(
            LoopCurve("spin", "rotation_euler", bax, frames, sign * direction * 2.0 * math.pi * u, "LINEAR", "REPEAT_OFFSET")
        )

    for i in anim.sway_axes():
        period = anim.sway_time[i]
        bax, sign = _AXIS[i]
        frames, u = times(period, _SAMPLES_PER_PERIOD)
        vals = sign * anim.sway_angle[i] * np.sin(2.0 * math.pi * u)
        out.append(LoopCurve("sway", "rotation_euler", bax, frames, vals, "BEZIER", "REPEAT"))

    for i in anim.scale_axes():
        period = anim.scale_time[i]
        frames, u = times(period, _SAMPLES_PER_PERIOD)
        vals = 1.0 + (anim.scale_amount[i] - 1.0) * _eased(u)
        out.append(LoopCurve("scale", "scale", _SCALE_AXIS[i], frames, vals, "BEZIER", "REPEAT"))

    for i in anim.translation_axes():
        period = anim.translation_time[i]
        bax, sign = _AXIS[i]
        amount = sign * anim.translation_amount[i] * scale
        if anim.translation_loop:
            frames, u = times(period, 1)
            vals, interp = amount * u, "LINEAR"
        else:
            frames, u = times(period, _SAMPLES_PER_PERIOD)
            vals, interp = amount * _eased(u), "BEZIER"
        stage = "translate"
        if not anim.local_space and rest_location is not None:
            vals = vals + rest_location[bax]
            stage = "node"
        out.append(LoopCurve(stage, "location", bax, frames, vals, interp, "REPEAT"))
    return out
