"""Cryptic Engine .Atrk animation track parser and skeleton-to-animation matcher."""

from __future__ import annotations

import os
import re
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np

from .hogg import StoVfs

STO_FPS = 30.0  # every clip, object loop and material animation runs on this clock

_POS_KEY_DTYPE = np.dtype([("frame", "<u4"), ("val", "<3f4")])
_ROT_KEY_DTYPE = np.dtype([("frame", "<u4"), ("val", "<4f4")])


class AtrkCompressedError(NotImplementedError):
    """Raised when an .Atrk file uses an unknown compression scheme (compression_flag not in {0, 1})."""


# Wavelet-compressed clips (compression_flag == 1) store each bone as up to 9 scalar channels:
#   0..2  Euler angles in radians (ch2 is the middle angle, clamped to ±pi/2)
#   3..5  translation (same space as uncompressed position keys: delta from rest)
#   6..8  scale
# Bit `ch` of the per-bone flags marks a constant channel (one f32); bit `ch + 16` marks an
# animated channel (f32 offset, f32 step, u32 zlib length, zlib blob of u16 coefficients).
_N_COMPRESSED_CHANNELS = 9
_SUPPORTED_COMPRESSION_FLAGS = (0, 1)

# CDF 9/7 lifting constants (JPEG 2000 irreversible filter)
_CDF97_A1 = -1.586134342
_CDF97_A2 = -0.05298011854
_CDF97_A3 = 0.8829110762
_CDF97_A4 = 0.4435068522
_CDF97_K = 1.149604398


def _inverse_cdf97(coeffs: np.ndarray) -> np.ndarray:
    """One-level inverse CDF 9/7 lifting with whole-sample symmetric extension.

    `coeffs` is Mallat-ordered: the low band in the first half, the high band in the second.
    """
    n = len(coeffs) // 2
    e = coeffs[:n] / _CDF97_K
    o = coeffs[n:] * _CDF97_K

    def prev(a: np.ndarray) -> np.ndarray:  # a[i-1], with a[-1] = a[0]
        return np.concatenate((a[:1], a[:-1]))

    def nxt(a: np.ndarray) -> np.ndarray:  # a[i+1], with a[n] = a[n-1]
        return np.concatenate((a[1:], a[-1:]))

    e = e - _CDF97_A4 * (prev(o) + o)
    o = o - _CDF97_A3 * (e + nxt(e))
    e = e - _CDF97_A2 * (prev(o) + o)
    o = o - _CDF97_A1 * (e + nxt(e))
    out = np.empty(2 * n, dtype=np.float64)
    out[0::2] = e
    out[1::2] = o
    return out


def _decode_wavelet_channel(offset: float, step: float, blob: bytes, total_frames: int) -> np.ndarray:
    """Decode one animated channel: dequantize u16 coefficients and run the inverse wavelet."""
    words = np.frombuffer(blob, dtype="<u2").astype(np.float64)
    if len(words) < 2 or len(words) % 2:
        raise ValueError(f"ATRK wavelet channel has invalid coefficient count {len(words)}")
    # Word 0 marks a dropped coefficient; every other word w dequantizes to offset + w * step.
    coeffs = np.where(words != 0, offset + words * step, 0.0)
    signal = _inverse_cdf97(coeffs)
    if total_frames > len(signal):
        raise ValueError(f"ATRK wavelet channel shorter ({len(signal)}) than clip ({total_frames} frames)")
    return signal[:total_frames]


def _euler_to_track_quats(rx: np.ndarray, ry: np.ndarray, rz: np.ndarray) -> np.ndarray:
    """Convert compressed Euler channels to (x, y, z, w) quats in the uncompressed key convention.

    Verified against clips stored both ways: q = Ry(-ch1) * Rz(ch2) * Rx(ch0).
    """
    hx, hy, hz = rx * 0.5, -ry * 0.5, rz * 0.5
    cx, sx = np.cos(hx), np.sin(hx)
    cy, sy = np.cos(hy), np.sin(hy)
    cz, sz = np.cos(hz), np.sin(hz)
    # (Ry * Rz)
    yz_x = sy * sz
    yz_y = sy * cz
    yz_z = cy * sz
    yz_w = cy * cz
    # (Ry * Rz) * Rx
    out = np.empty((len(rx), 4), dtype=np.float32)
    out[:, 0] = yz_w * sx + yz_x * cx
    out[:, 1] = yz_y * cx + yz_z * sx
    out[:, 2] = yz_z * cx - yz_y * sx
    out[:, 3] = yz_w * cx - yz_x * sx
    return out


def _parse_compressed_tracks(data: bytes, pos: int, bone_cnt: int) -> tuple[List[tuple], int]:
    """Read the raw per-bone channel table of a compressed clip. Returns ([(name, consts, anims)], pos)."""
    n_bytes = len(data)
    raw: List[tuple] = []
    for _ in range(bone_cnt):
        if pos + 4 > n_bytes:
            raise ValueError(f"ATRK truncated reading compressed bone name length at {pos}")
        (blen,) = struct.unpack_from("<I", data, pos)
        pos += 4
        if blen > 512 or pos + blen + 1 + 4 > n_bytes:
            raise ValueError(f"ATRK truncated reading compressed bone entry at {pos}")
        bname = data[pos : pos + blen].decode("utf-8", errors="ignore")
        pos += blen + 1
        (flags,) = struct.unpack_from("<I", data, pos)
        pos += 4

        consts: Dict[int, float] = {}
        for ch in range(16):
            if flags & (1 << ch):
                if pos + 4 > n_bytes:
                    raise ValueError(f"ATRK truncated reading constant channel at {pos}")
                consts[ch] = struct.unpack_from("<f", data, pos)[0]
                pos += 4

        anims: Dict[int, tuple[float, float, bytes]] = {}
        for ch in range(16):
            if flags & (1 << (ch + 16)):
                if pos + 12 > n_bytes:
                    raise ValueError(f"ATRK truncated reading animated channel header at {pos}")
                off, step, zlen = struct.unpack_from("<ffI", data, pos)
                pos += 12
                if pos + zlen > n_bytes:
                    raise ValueError(f"ATRK truncated reading animated channel data at {pos}")
                try:
                    blob = zlib.decompress(data[pos : pos + zlen])
                except zlib.error as exc:
                    raise ValueError(f"ATRK channel {ch} of bone {bname!r}: bad zlib stream ({exc})") from exc
                pos += zlen
                anims[ch] = (off, step, blob)

        raw.append((bname, consts, anims))
    return raw, pos


def _build_compressed_tracks(raw: List[tuple], total_frames: int) -> List[BoneAnimTrack]:
    """Turn decoded channels into per-frame keyframe tracks (single keys for all-constant groups)."""
    all_frames = np.arange(total_frames, dtype=np.int32)
    zero_frame = np.zeros(1, dtype=np.int32)
    tracks: List[BoneAnimTrack] = []

    for bname, consts, anims in raw:
        def group(channels: range, default: float):
            if not any(ch in consts or ch in anims for ch in channels):
                return None, None
            animated = any(ch in anims for ch in channels)
            n = total_frames if animated else 1
            cols = []
            for ch in channels:
                if ch in anims:
                    cols.append(_decode_wavelet_channel(*anims[ch], total_frames))
                else:
                    cols.append(np.full(n, consts.get(ch, default), dtype=np.float64))
            return (all_frames if animated else zero_frame), cols

        rf, rot_cols = group(range(0, 3), 0.0)
        if rf is None:  # listed bone without rotation channels: identity (rest) rotation
            rf, rot_cols = zero_frame, [np.zeros(1)] * 3
        rot_vals = _euler_to_track_quats(*rot_cols)

        pf, pos_cols = group(range(3, 6), 0.0)
        sf, scl_cols = group(range(6, 9), 1.0)

        tracks.append(
            BoneAnimTrack(
                bone_name=bname,
                pos_frames=pf.copy() if pf is not None else np.zeros((0,), dtype=np.int32),
                pos_values=np.stack(pos_cols, 1).astype(np.float32) if pf is not None else np.zeros((0, 3), dtype=np.float32),
                rot_frames=rf.copy(),
                rot_values=rot_vals,
                scale_frames=sf.copy() if sf is not None else np.zeros((0,), dtype=np.int32),
                scale_values=np.stack(scl_cols, 1).astype(np.float32) if sf is not None else np.zeros((0, 3), dtype=np.float32),
            )
        )
    return tracks


@dataclass(slots=True)
class BoneAnimTrack:
    bone_name: str
    pos_frames: np.ndarray    # (P,) int32
    pos_values: np.ndarray    # (P, 3) float32 in Cryptic space (delta from rest local_pos)
    rot_frames: np.ndarray    # (R,) int32
    rot_values: np.ndarray    # (R, 4) float32 in Cryptic (x, y, z, w)
    scale_frames: np.ndarray  # (S,) int32
    scale_values: np.ndarray  # (S, 3) float32 in Cryptic space


@dataclass(slots=True)
class AnimTrackData:
    name: str
    version: int
    total_frames: int
    fps: float = STO_FPS
    tracks: List[BoneAnimTrack] = field(default_factory=list)
    source_path: str = ""


_MAX_BONE_NAME = 512


def _is_name(data: bytes, pos: int, length: int) -> bool:
    """Whether a printable, zero-terminated name of ``length`` bytes starts at ``pos + 4``."""
    raw = data[pos + 4 : pos + 4 + length]
    return (
        0 < length <= _MAX_BONE_NAME
        and data[pos + 4 + length : pos + 5 + length] == b"\0"
        and raw.isascii()
        and raw.decode("ascii").isprintable()
    )


def _read_key_block(
    buf: bytes,
    pos: int,
    count: int,
    dtype: np.dtype,
    width: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    if count <= 0:
        return (
            np.zeros((0,), dtype=np.int32),
            np.zeros((0, width), dtype=np.float32),
            pos,
        )
    byte_len = count * dtype.itemsize
    if pos + byte_len > len(buf):
        raise ValueError(f"ATRK keyframe block truncated at offset {pos} ({byte_len} bytes needed)")
    arr = np.frombuffer(buf, dtype=dtype, count=count, offset=pos)
    frames = np.ascontiguousarray(arr["frame"], dtype=np.int32)
    vals = np.ascontiguousarray(arr["val"], dtype=np.float32)
    return frames, vals, pos + byte_len


def parse_atrk_bytes(data: bytes, *, source_path: str = "") -> AnimTrackData:
    """Parse an STO .Atrk binary animation buffer into per-bone keyframe tracks."""
    if len(data) < 16:
        raise ValueError("ATRK buffer too small")

    (magic,) = struct.unpack_from("<i", data, 0)
    if magic == -1:
        (version,) = struct.unpack_from("<I", data, 4)
        pos = 8
    else:
        version = 0
        pos = 0

    if pos + 4 > len(data):
        raise ValueError("ATRK header truncated before name length")
    (name_len,) = struct.unpack_from("<I", data, pos)
    pos += 4
    if name_len > 1024 or pos + name_len + 1 > len(data):
        raise ValueError(f"Invalid ATRK name length {name_len} at offset {pos - 4}")
    name = data[pos : pos + name_len].decode("utf-8", errors="ignore")
    pos += name_len + 1

    has_scale = True
    if version >= 200:
        if pos + 8 > len(data):
            raise ValueError("ATRK v200 header truncated")
        compression_flag, bone_cnt = struct.unpack_from("<II", data, pos)
        pos += 8
        if compression_flag not in _SUPPORTED_COMPRESSION_FLAGS:
            raise AtrkCompressedError(
                f"Unknown .Atrk compression (flag={compression_flag}): {source_path or name}"
            )
        if compression_flag == 1:
            # Wavelet-compressed: no data_size field; the channel table is followed by total_frames.
            raw, pos = _parse_compressed_tracks(data, pos, bone_cnt)
            if pos + 4 > len(data):
                raise ValueError("ATRK compressed clip truncated before total_frames")
            (total_frames,) = struct.unpack_from("<I", data, pos)
            total_frames = max(1, int(total_frames))
            return AnimTrackData(
                name=name,
                version=version,
                total_frames=total_frames,
                tracks=_build_compressed_tracks(raw, total_frames),
                source_path=source_path,
            )
        if pos + 4 > len(data):
            raise ValueError("ATRK v200 header truncated")
        pos += 4  # data_size (unused)
    else:
        if pos + 8 > len(data):
            raise ValueError("ATRK legacy header truncated")
        bone_cnt, data_size = struct.unpack_from("<II", data, pos)
        pos += 4
        # The oldest clip (core_pistol_idol) has neither data_size nor scale keys: the first bone's name
        # follows the bone count directly.
        has_scale = not _is_name(data, pos, data_size)
        if has_scale:
            pos += 4

    counts = struct.Struct("<III" if has_scale else "<II")
    tracks: List[BoneAnimTrack] = []
    max_frame = 0
    n_bytes = len(data)

    for _ in range(bone_cnt):
        if pos + 4 > n_bytes:
            raise ValueError(f"ATRK truncated reading bone name length at {pos}")
        (blen,) = struct.unpack_from("<I", data, pos)
        pos += 4
        if blen > _MAX_BONE_NAME or pos + blen + 1 + counts.size > n_bytes:
            raise ValueError(f"ATRK truncated reading bone entry at {pos}")
        bname = data[pos : pos + blen].decode("utf-8", errors="ignore")
        pos += blen + 1

        pos_cnt, rot_cnt, *rest = counts.unpack_from(data, pos)
        scale_cnt = rest[0] if rest else 0
        pos += counts.size

        pf, pv, pos = _read_key_block(data, pos, pos_cnt, _POS_KEY_DTYPE, 3)
        rf, rv, pos = _read_key_block(data, pos, rot_cnt, _ROT_KEY_DTYPE, 4)
        sf, sv, pos = _read_key_block(data, pos, scale_cnt, _POS_KEY_DTYPE, 3)

        if len(pf):
            max_frame = max(max_frame, int(pf[-1]))
        if len(rf):
            max_frame = max(max_frame, int(rf[-1]))
        if len(sf):
            max_frame = max(max_frame, int(sf[-1]))

        tracks.append(
            BoneAnimTrack(
                bone_name=bname,
                pos_frames=pf,
                pos_values=pv,
                rot_frames=rf,
                rot_values=rv,
                scale_frames=sf,
                scale_values=sv,
            )
        )

    if pos + 4 <= n_bytes:
        (total_frames,) = struct.unpack_from("<I", data, pos)
    else:
        total_frames = max_frame + 1

    return AnimTrackData(
        name=name,
        version=version,
        total_frames=max(1, int(total_frames)),
        tracks=tracks,
        source_path=source_path,
    )


def parse_atrk_file(filepath: str | Path) -> AnimTrackData:
    p = Path(filepath)
    with open(p, "rb") as f:
        return parse_atrk_bytes(f.read(), source_path=str(p))


_VARIANT_SKEL_DIR_RE = re.compile(r"^(.+)_[a-z]$")


def _skeleton_anim_dirs(norm_skel_path: str) -> List[str]:
    """Return `animation_library/<dir>` folders whose clips drive this skeleton (own folder first).

    Variant skeletons such as `Core_Alien_H6_B` (Tholian Evsuit) or `STO_Tzenkethi_B` are bone supersets of
    their base skeleton (extra suit/fin bones only) and ship just a few overlay clips of their own, so they
    also inherit the base skeleton's animation folder.
    """
    if "animation_library/skeletons/" not in norm_skel_path:
        return []
    own = norm_skel_path.replace("animation_library/skeletons/", "animation_library/", 1).rsplit("/", 1)[0]
    dirs = [own]
    leaf = own.rsplit("/", 1)[-1]
    m = _VARIANT_SKEL_DIR_RE.match(leaf)
    if m:
        dirs.append(own[: len(own) - len(leaf)] + m.group(1))
    return dirs


def _extra_anim_prefixes_for_skeleton(norm_skel_path: str) -> List[str]:
    """Return bounded shared animation directories for canonical humanoid skeletons."""
    low = norm_skel_path.replace("\\", "/").lower()
    if low.endswith("/startrekmale02/skel_startrekmale02.skel"):
        return [
            "animation_library/ground/male/",
            "animation_library/sto_face/combat/",
            "animation_library/sto_face/emotes/",
            "animation_library/sto_face/unarmed/",
        ]
    if low.endswith("/startrekfemale02/skel_startrekfemale02.skel"):
        return [
            "animation_library/sto_female/",
            "animation_library/startrekfemale02/",
            "animation_library/ground/male/",
        ]
    return []


def find_animations_for_skeleton(vfs: StoVfs, skel_path: str) -> List[str]:
    """Find matching .Atrk animation paths in StoVfs for a given .Skel path."""
    if not skel_path:
        return []

    norm = skel_path.replace("\\", "/").lower()
    extra_prefixes = _extra_anim_prefixes_for_skeleton(norm)
    if extra_prefixes:
        hits = [
            p
            for p in vfs.atrk_paths
            if any(p.replace("\\", "/").lower().startswith(px) for px in extra_prefixes)
        ]
        if hits:
            return sorted(dict.fromkeys(hits), key=str.lower)

    anim_dirs = _skeleton_anim_dirs(norm)
    if anim_dirs:
        hits = []
        for anim_dir in anim_dirs:
            prefix = anim_dir + "/"
            hits.extend(sorted((p for p in vfs.atrk_paths if p.replace("\\", "/").lower().startswith(prefix)), key=str.lower))
        if hits:
            return list(dict.fromkeys(hits))

    stem = os.path.basename(norm).rsplit(".", 1)[0]
    for strip_sfx in ("_skeleton", "_skel"):
        if stem.endswith(strip_sfx):
            stem = stem[: -len(strip_sfx)]
    if stem.startswith("skel_"):
        stem = stem[5:]

    if not stem:
        return []

    token = f"/{stem}/"
    hits = [p for p in vfs.atrk_paths if token in p.replace("\\", "/").lower()]
    return sorted(hits, key=str.lower)


def is_uncompressed_atrk_bytes(data: bytes) -> bool:
    """Fast header check returning True when an .Atrk buffer is uncompressed and importable."""
    if len(data) < 16:
        return False

    (magic,) = struct.unpack_from("<i", data, 0)
    if magic == -1:
        (version,) = struct.unpack_from("<I", data, 4)
        pos = 8
    else:
        version = 0
        pos = 0

    if pos + 4 > len(data):
        return False
    (name_len,) = struct.unpack_from("<I", data, pos)
    pos += 4
    if name_len > 1024 or pos + name_len + 1 > len(data):
        return False
    pos += name_len + 1

    if version >= 200:
        return pos + 4 <= len(data) and struct.unpack_from("<I", data, pos)[0] == 0
    return pos + 8 <= len(data)


def is_importable_atrk_bytes(data: bytes) -> bool:
    """Fast header check returning True when an .Atrk buffer uses a supported (raw or wavelet) encoding."""
    if len(data) < 16:
        return False

    (magic,) = struct.unpack_from("<i", data, 0)
    if magic == -1:
        (version,) = struct.unpack_from("<I", data, 4)
        pos = 8
    else:
        version = 0
        pos = 0

    if pos + 4 > len(data):
        return False
    (name_len,) = struct.unpack_from("<I", data, pos)
    pos += 4
    if name_len > 1024 or pos + name_len + 1 > len(data):
        return False
    pos += name_len + 1

    if version >= 200:
        return pos + 8 <= len(data) and struct.unpack_from("<I", data, pos)[0] in _SUPPORTED_COMPRESSION_FLAGS
    return pos + 8 <= len(data)


def count_importable_animations_for_skeletons(
    vfs: StoVfs,
    skel_paths: Iterable[str],
) -> Dict[str, int]:
    """Batch-count importable (raw or wavelet-compressed) .Atrk animations per skeleton path (lowercase key)."""
    atrk_by_dir: Dict[str, List[str]] = {}
    atrk_by_token: Dict[str, List[str]] = {}
    for p in vfs.atrk_paths:
        norm = p.replace("\\", "/").lower()
        parent_dir = norm.rsplit("/", 1)[0] if "/" in norm else ""
        atrk_by_dir.setdefault(parent_dir, []).append(p)
        segs = norm.split("/")
        for seg in segs[1:-1]:
            if seg:
                atrk_by_token.setdefault(seg, []).append(p)

    uncomp_cache: Dict[str, bool] = {}
    result: Dict[str, int] = {}

    for sk in skel_paths:
        if not sk:
            continue
        norm = sk.replace("\\", "/").lower()
        if norm in result:
            continue

        hits: List[str] = []
        extra_prefixes = _extra_anim_prefixes_for_skeleton(norm)
        if extra_prefixes:
            for d, plist in atrk_by_dir.items():
                d_slash = d + "/"
                if any(d_slash.startswith(px) for px in extra_prefixes):
                    hits.extend(plist)
        else:
            for anim_dir in _skeleton_anim_dirs(norm):
                prefix = anim_dir + "/"
                for d, plist in atrk_by_dir.items():
                    if d == anim_dir or d.startswith(prefix):
                        hits.extend(plist)

        if not hits:
            stem = os.path.basename(norm).rsplit(".", 1)[0]
            for strip_sfx in ("_skeleton", "_skel"):
                if stem.endswith(strip_sfx):
                    stem = stem[: -len(strip_sfx)]
            if stem.startswith("skel_"):
                stem = stem[5:]
            if stem:
                hits = list(atrk_by_token.get(stem, ()))

        if not hits:
            result[norm] = 0
            continue

        count = 0
        for ap in dict.fromkeys(hits):
            low_ap = ap.lower()
            ok = uncomp_cache.get(low_ap)
            if ok is None:
                try:
                    ok = is_importable_atrk_bytes(vfs.read_bytes(ap))
                except Exception:
                    ok = False
                uncomp_cache[low_ap] = ok
            if ok:
                count += 1
        result[norm] = count

    return result
