"""Cryptic Engine .skel skeleton parser."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple


@dataclass(slots=True)
class BoneNode:
    index: int
    parent_index: int
    name: str
    local_pos: Tuple[float, float, float]   # Cryptic space (x, y, z)
    local_quat: Tuple[float, float, float, float]  # (x, y, z, w)
    flags: int
    # Of a bone that a mountpoint placed: the skeleton's own position and rotation, which clips start
    # from, and the bone the mountpoint names (this one, or a part bone below this wrapper).
    skel_pos: Optional[Tuple[float, float, float]] = None
    skel_quat: Optional[Tuple[float, float, float, float]] = None
    mounted_bone: str = ""


@dataclass(slots=True)
class SkeletonData:
    name: str
    bones: List[BoneNode] = field(default_factory=list)


def parse_skel_bytes(data: bytes) -> SkeletonData:
    """Parse an STO .skel binary buffer (handles both legacy and v1 header variants)."""
    if len(data) < 12:
        raise ValueError("SKEL buffer too small")

    (first_i32,) = struct.unpack_from("<i", data, 0)
    if first_i32 == -1:
        # Newer format: 16-byte header (-1, version, unk1, unk2) before name_len
        pos = 16
    else:
        # Legacy format: starts directly with u32 name_len
        pos = 0

    (name_len,) = struct.unpack_from("<I", data, pos)
    pos += 4
    skel_name = data[pos : pos + name_len].decode("utf-8", errors="ignore")
    pos += name_len + 1  # null terminator

    bones: List[BoneNode] = []

    def _read_node(parent_idx: int) -> None:
        nonlocal pos
        if pos + 4 > len(data):
            raise ValueError(f"Unexpected EOF reading bone at offset {pos}")
        (blen,) = struct.unpack_from("<I", data, pos)
        pos += 4
        bname = data[pos : pos + blen].decode("utf-8", errors="ignore")
        pos += blen + 1  # null terminator

        px, py, pz, qx, qy, qz, qw = struct.unpack_from("<7f", data, pos)
        pos += 28
        flags = data[pos]
        pos += 1

        idx = len(bones)
        bones.append(
            BoneNode(
                index=idx,
                parent_index=parent_idx,
                name=bname,
                local_pos=(px, py, pz),
                local_quat=(qx, qy, qz, qw),
                flags=flags,
            )
        )
        # Right-sibling (bit 0) is serialized before left-child (bit 1) in Cryptic .skel
        if flags & 1:
            _read_node(parent_idx)
        if flags & 2:
            _read_node(idx)

    _read_node(-1)
    return SkeletonData(name=skel_name, bones=bones)


def _quat_rotate_vec3(
    q: Tuple[float, float, float, float],
    v: Tuple[float, float, float],
) -> Tuple[float, float, float]:
    """Rotate 3D vector `v` by Cryptic conjugate quaternion `q = (qx, qy, qz, qw)`."""
    # Negate imaginary part to convert Cryptic's conjugate convention to active rotation
    qx, qy, qz, qw = -q[0], -q[1], -q[2], q[3]
    norm2 = qx * qx + qy * qy + qz * qz + qw * qw
    if norm2 > 1e-12 and abs(norm2 - 1.0) > 1e-6:
        inv = norm2 ** -0.5
        qx *= inv
        qy *= inv
        qz *= inv
        qw *= inv
    vx, vy, vz = v
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    )


Quat = Tuple[float, float, float, float]


def _quat_mul(a: Quat, b: Quat) -> Quat:
    """Hamilton product `a * b` of `(x, y, z, w)` quaternions."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _quat_conj(q: Quat) -> Quat:
    return (-q[0], -q[1], -q[2], q[3])


def mountpoint_quat(pyr: Sequence[float]) -> Quat:
    """A mountpoint's `(pitch, yaw, roll)` as a bone's stored (conjugate) quaternion.

    The bone turns by `R_y(yaw) @ R_x(-pitch) @ R_z(-roll)`: a map placement's matrix with pitch and roll
    reversed. Of all axis orders and signs only this one lets the five nacelles of Ship_Bau_Baud1, set
    evenly around the hull, share one orientation (0.0 degrees), and it matches the four Ship_Ela_Eb1x
    nacelles whose skeleton already holds the same turn (0.7 degrees).
    """
    hp, hy, hr = (0.5 * float(a) for a in pyr[:3])
    qx: Quat = (math.sin(-hp), 0.0, 0.0, math.cos(hp))
    qy: Quat = (0.0, math.sin(hy), 0.0, math.cos(hy))
    qz: Quat = (0.0, 0.0, math.sin(-hr), math.cos(hr))
    return _quat_conj(_quat_mul(_quat_mul(qy, qx), qz))


def apply_mountpoint_overrides(
    skel: SkeletonData,
    part_mountpoints: Dict[str, Dict[str, Sequence[float]]],
    part_bones: Iterable[str] = (),
    skinned_bones: Iterable[str] = (),
    part_x_extent: Optional[Callable[[str], Optional[Tuple[float, float]]]] = None,
) -> SkeletonData:
    """Return a copy of `skel` with child bones placed (and turned) by per-part Mountpoints.

    A mountpoint is `(x, y, z)` or `(x, y, z, pitch, yaw, roll)` in the space of the part that has it.

    Mountpoints only place what a clip leaves alone. A clip that has a bone places it from the skeleton's
    own rest pose, mountpoint included: `Ship_Fc3r_Combine` moves the saucer from the skeleton's rest
    position, 259 ft away, to exactly the mountpoint, and about 9,700 keys on 54 ship skeletons are exactly
    the mountpoint's rotation. So a moved bone keeps the skeleton's values (`skel_pos`, `skel_quat`), and
    the clip builder starts from those.

    A part behind a wrapper bone only gets the mountpoint's position: with its rotation the Borg
    `Ship_Brg_Bd3` cubes would face inside out and the Ba'ul `Ship_Bau_Baud1_Type1b` arms, which its clips
    keep folded, would stick through the hull.

    `part_x_extent(bone_lower)` may return a part mesh's `(min_x, max_x)` in its own bone space. It is
    asked only when a mountpoint would move that part bone across the centerline, to catch mountpoints
    whose left/right labels are swapped (see `_mountpoint_side_swapped`).
    """
    bones = [
        BoneNode(
            index=b.index,
            parent_index=b.parent_index,
            name=b.name,
            local_pos=b.local_pos,
            local_quat=b.local_quat,
            flags=b.flags,
        )
        for b in skel.bones
    ]
    by_name = {b.name.lower(): b.index for b in bones}
    part_bone_set = {bn.lower() for bn in part_bones if bn}
    skinned_set = {bn.lower() for bn in skinned_bones if bn}

    def _rel_pos_from_ancestor(bone_idx: int, ancestor_idx: int) -> Tuple[float, float, float]:
        px, py, pz = 0.0, 0.0, 0.0
        cur = bone_idx
        while cur >= 0 and cur != ancestor_idx:
            bn = bones[cur]
            rx, ry, rz = _quat_rotate_vec3(bn.local_quat, (px, py, pz))
            px = bn.local_pos[0] + rx
            py = bn.local_pos[1] + ry
            pz = bn.local_pos[2] + rz
            cur = bn.parent_index
        return (px, py, pz)

    def _to_world(bone_idx: int, v: Tuple[float, float, float]) -> Tuple[float, float, float]:
        px, py, pz = v
        cur = bone_idx
        while cur >= 0:
            bn = bones[cur]
            rx, ry, rz = _quat_rotate_vec3(bn.local_quat, (px, py, pz))
            px = bn.local_pos[0] + rx
            py = bn.local_pos[1] + ry
            pz = bn.local_pos[2] + rz
            cur = bn.parent_index
        return (px, py, pz)

    def _checked_mp(t_idx: int, p_idx: int, mp: Sequence[float]) -> Tuple[float, float, float]:
        """The position of `mp`, mirrored in x when it would put part bone `t_idx`'s mesh on the wrong side."""
        mp_pos = (mp[0], mp[1], mp[2])
        if part_x_extent is None:
            return mp_pos
        t_low = bones[t_idx].name.lower()
        if t_low not in part_bone_set:
            return mp_pos
        cur_x = _rel_pos_from_ancestor(t_idx, -1)[0]
        new_x = _to_world(p_idx, mp_pos)[0]
        if min(abs(cur_x), abs(new_x)) < 1e-3 or (cur_x > 0) == (new_x > 0):
            return mp_pos
        if _mountpoint_side_swapped(new_x, part_x_extent(t_low)):
            return (-mp_pos[0], mp_pos[1], mp_pos[2])
        return mp_pos

    valid_parents = [
        (pbone.lower(), mps)
        for pbone, mps in part_mountpoints.items()
        if pbone and pbone.lower() in by_name and mps
    ]
    valid_parents.sort(key=lambda item: by_name[item[0]])

    overridden_bones: Dict[int, int] = {}  # bone moved -> bone its mountpoint names
    for pbone_l, mps in valid_parents:
        p_idx = by_name[pbone_l]

        # Pass 1: exact direct children of p_idx
        for b in bones:
            if b.parent_index != p_idx:
                continue
            b_low = b.name.lower()
            if b_low in mps and b_low not in skinned_set:
                b.local_pos = _checked_mp(b.index, p_idx, mps[b_low])
                if len(mps[b_low]) >= 6:
                    b.local_quat = mountpoint_quat(mps[b_low][3:6])
                overridden_bones[b.index] = b.index

        # Pass 2: wrapped descendants via non-part Base/Crank wrapper bones
        for mp_key, mp in mps.items():
            b_idx = by_name.get(mp_key)
            if b_idx is None or bones[b_idx].parent_index == p_idx or mp_key in skinned_set:
                continue

            chain: List[int] = []
            cur = bones[b_idx].parent_index
            while cur >= 0 and cur != p_idx and len(chain) < 3:
                chain.append(cur)
                cur = bones[cur].parent_index
            if cur != p_idx or not chain:
                continue

            ok_chain = True
            for w_idx in chain:
                w_low = bones[w_idx].name.lower()
                if w_low in part_bone_set or ("base" not in w_low and "crank" not in w_low):
                    ok_chain = False
                    break
            if not ok_chain:
                continue

            direct_child_idx = chain[-1]
            if direct_child_idx in overridden_bones:
                continue

            mp_pos = _checked_mp(b_idx, p_idx, mp)
            dc = bones[direct_child_idx]
            cur_rel = _rel_pos_from_ancestor(b_idx, p_idx)
            dx = mp_pos[0] - cur_rel[0]
            dy = mp_pos[1] - cur_rel[1]
            dz = mp_pos[2] - cur_rel[2]
            dc.local_pos = (dc.local_pos[0] + dx, dc.local_pos[1] + dy, dc.local_pos[2] + dz)
            overridden_bones[direct_child_idx] = b_idx

    for idx, mounted_idx in overridden_bones.items():
        b, own = bones[idx], skel.bones[idx]
        if max(abs(x - y) for x, y in zip((*b.local_pos, *b.local_quat), (*own.local_pos, *own.local_quat))) < 1e-4:
            continue
        b.skel_pos, b.skel_quat, b.mounted_bone = own.local_pos, own.local_quat, bones[mounted_idx].name
    return SkeletonData(name=skel.name, bones=bones)


def _mountpoint_side_swapped(new_x: float, extent: Optional[Tuple[float, float]]) -> bool:
    """True when a part mesh built on one side of its bone would land wholly on the other side of the ship.

    A side part is modeled reaching outboard from its bone (Re3v's NacelleR spans local x 0.17..3.11). Its
    hull mountpoint sometimes names the opposite side: all three Re3v hulls put `naceller` at x = -9.64,
    where the skeleton has `Basenacellel`. Moved there, the right nacelle sits on the left, facing inward.
    Mountpoints that cross the centerline but keep the mesh on its side (Fc34 and Ris_Sc1 pylons) are real,
    and so are those for symmetric meshes, which do not say which side they belong to.
    """
    if not extent:
        return False
    lo, hi = extent
    tol = 0.02 * (hi - lo) + 1e-3
    if lo >= -tol:
        return new_x + hi < 0.0
    if hi <= tol:
        return new_x + lo > 0.0
    return False


def parse_skel_file(filepath: str | Path) -> SkeletonData:
    with open(filepath, "rb") as f:
        return parse_skel_bytes(f.read())
