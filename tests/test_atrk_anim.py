"""Tests for Cryptic .Atrk parsing, skeleton animation matching, and Blender 5.2 Action building."""

from __future__ import annotations

import struct
import zlib
import sys
import types

import numpy as np
import pytest

from STO_Blender.core.atrk import (
    AnimTrackData,
    AtrkCompressedError,
    BoneAnimTrack,
    count_importable_animations_for_skeletons,
    find_animations_for_skeleton,
    is_importable_atrk_bytes,
    is_uncompressed_atrk_bytes,
    parse_atrk_bytes,
)
from STO_Blender.core.hogg import StoVfs, autodetect_piggs_dir
from STO_Blender.core.skel import SkeletonData

PIGGS_DIR = autodetect_piggs_dir()


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_baud1b_atrk_matching_and_parsing():
    vfs = StoVfs(PIGGS_DIR)
    try:
        skel_path = "animation_library/skeletons/Space/ships/Ship_Baud1b/Ship_Baud1b_Skeleton.Skel"
        matched = find_animations_for_skeleton(vfs, skel_path)
        names = {p.replace("\\", "/").rsplit("/", 1)[-1].lower() for p in matched}
        assert names == {
            "baud1b_idle.atrk",
            "baud1b_siegemode.atrk",
            "baud1b_siegemode_support_exit.atrk",
            "baud1b_siegemode_vert.atrk",
        }

        parsed = {}
        for ap in matched:
            anim = parse_atrk_bytes(vfs.read_bytes(ap), source_path=ap)
            parsed[ap.rsplit("/", 1)[-1].lower()] = anim
            assert anim.version == 200
            assert anim.total_frames >= 1
            assert len(anim.tracks) > 0

        siege = parsed["baud1b_siegemode.atrk"]
        assert siege.total_frames == 500
        assert len(siege.tracks) == 135
        by_bone = {t.bone_name.lower(): t for t in siege.tracks}
        assert len(by_bone["base"].rot_frames) == 181
        assert len(by_bone["saucer"].pos_frames) == 203
        assert len(by_bone["missionpod"].rot_frames) == 182
        assert len(by_bone["nacellel"].rot_frames) == 123

        # Legacy uncompressed ver=160 parses cleanly
        v160_path = "animation_library/Core_Raptor/raptor_roar_post.atrk"
        if vfs.exists(v160_path):
            v160_raw = vfs.read_bytes(v160_path)
            assert is_uncompressed_atrk_bytes(v160_raw) is True
            raptor = parse_atrk_bytes(v160_raw, source_path=v160_path)
            assert raptor.version == 160
            assert len(raptor.tracks) == 29

        # Wavelet-compressed (flag=1) clips are not "uncompressed" but are importable and decode
        comp_path = "animation_library/ship_Rmn_RD1/Rmn_idle_shoot.atrk"
        rd1_comp_available = vfs.exists(comp_path)
        if rd1_comp_available:
            comp_raw = vfs.read_bytes(comp_path)
            assert is_uncompressed_atrk_bytes(comp_raw) is False
            assert is_importable_atrk_bytes(comp_raw) is True
            comp = parse_atrk_bytes(comp_raw, source_path=comp_path)
            assert comp.total_frames >= 1 and len(comp.tracks) > 0
            for t in comp.tracks:
                assert np.allclose(np.linalg.norm(t.rot_values, axis=1), 1.0, atol=1e-4)

        # Fast header check & batch counter: Ship_Baud1b_Skeleton (4); RD1's compressed clips now count
        assert is_uncompressed_atrk_bytes(vfs.read_bytes(matched[0])) is True
        rd1_skel = "animation_library/skeletons/ship_Rmn_RD1/ship_Rmn_RD1_skeleton.skel"
        counts = count_importable_animations_for_skeletons(vfs, [skel_path, rd1_skel])
        assert counts[skel_path.lower()] == 4
        if rd1_comp_available:
            assert counts[rd1_skel.lower()] > 0
    finally:
        vfs.close()


def test_blender_52_slotted_action_builder_mocked(monkeypatch):
    class _FakeKeyframePoints:
        def __init__(self):
            self.items = []
            self.co = None

        def add(self, n):
            self.items.extend([types.SimpleNamespace(interpolation="BEZIER") for _ in range(n)])

        def foreach_set(self, attr, arr):
            if attr == "co":
                self.co = list(arr)

        def __iter__(self):
            return iter(self.items)

    class _FakeFCurve:
        def __init__(self, data_path, index, group_name=""):
            self.data_path = data_path
            self.array_index = index
            self.group_name = group_name
            self.keyframe_points = _FakeKeyframePoints()
            self.updated = False

        def update(self):
            self.updated = True

    class _FakeFCurveColl(list):
        def ensure(self, data_path, index=0, group_name=""):
            fc = _FakeFCurve(data_path, index, group_name)
            self.append(fc)
            return fc

    class _FakeSlot:
        def __init__(self, id_type, name):
            self.target_id_type = id_type
            self.name = name

    class _FakeSlots(list):
        def new(self, id_type="OBJECT", name=""):
            s = _FakeSlot(id_type, name)
            self.append(s)
            return s

    class _FakeChannelbag:
        def __init__(self, slot):
            self.slot = slot
            self.fcurves = _FakeFCurveColl()

    class _FakeStrip:
        def __init__(self):
            self.channelbags = []

        def channelbag(self, slot, ensure=False):
            for cb in self.channelbags:
                if cb.slot is slot:
                    return cb
            if ensure:
                cb = _FakeChannelbag(slot)
                self.channelbags.append(cb)
                return cb
            return None

    class _FakeLayer:
        def __init__(self):
            self.strips = _FakeStripList([_FakeStrip()])

    class _FakeStripList(list):
        def new(self, type="KEYFRAME"):
            st = _FakeStrip()
            self.append(st)
            return st

    class _FakeLayerList(list):
        def new(self, name="Layer"):
            ly = _FakeLayer()
            self.append(ly)
            return ly

    class _FakeAction:
        def __init__(self, name):
            self.name = name
            self.use_fake_user = False
            self.use_frame_range = False
            self.frame_start = 1.0
            self.frame_end = 1.0
            self.slots = _FakeSlots()
            self.layers = _FakeLayerList([_FakeLayer()])

    class _FakeActions(list):
        def new(self, name):
            a = _FakeAction(name)
            self.append(a)
            return a

    fake_bpy = types.ModuleType("bpy")
    fake_bpy.data = types.SimpleNamespace(actions=_FakeActions())
    fake_extras = types.ModuleType("bpy_extras")
    fake_anim_utils = types.ModuleType("bpy_extras.anim_utils")
    fake_anim_utils.action_ensure_channelbag_for_slot = (
        lambda action, slot: action.layers[0].strips[0].channelbag(slot, ensure=True)
    )
    fake_extras.anim_utils = fake_anim_utils
    fake_mathutils = types.ModuleType("mathutils")

    monkeypatch.setitem(sys.modules, "bpy", fake_bpy)
    monkeypatch.setitem(sys.modules, "bpy_extras", fake_extras)
    monkeypatch.setitem(sys.modules, "bpy_extras.anim_utils", fake_anim_utils)
    monkeypatch.setitem(sys.modules, "mathutils", fake_mathutils)

    from STO_Blender.blender_io.anim_builder import build_blender_action

    # Mock Armature with Base bone and test quaternion hemisphere continuity (q vs -q flip)
    pb_base = types.SimpleNamespace(name="Base", rotation_mode="XYZ")
    arm_data = types.SimpleNamespace(bones=[])

    class _FakeAnimData:
        def __init__(self):
            self.action = None
            self.action_slot = None

    class _FakeArmatureObj:
        def __init__(self):
            self.name = "Ship_Baud1b_Skeleton"
            self.pose = types.SimpleNamespace(bones=[pb_base])
            self.data = arm_data
            self.animation_data = None

        def animation_data_create(self):
            self.animation_data = _FakeAnimData()
            return self.animation_data

    arm_obj = _FakeArmatureObj()

    anim = AnimTrackData(
        name="Baud1b_Siegemode",
        version=200,
        total_frames=10,
        tracks=[
            BoneAnimTrack(
                bone_name="base",
                pos_frames=np.array([0, 9], dtype=np.int32),
                pos_values=np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]], dtype=np.float32),
                rot_frames=np.array([0, 9], dtype=np.int32),
                # Second quaternion is in opposite hemisphere (-w, -x, -y, -z) -> must be flipped!
                rot_values=np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, -1.0]], dtype=np.float32),
                scale_frames=np.zeros((0,), dtype=np.int32),
                scale_values=np.zeros((0, 3), dtype=np.float32),
            )
        ],
        source_path="animation_library/Space/ships/Ship_Baud1b/Baud1b_Siegemode.Atrk",
    )

    act, slot = build_blender_action(anim, arm_obj, scale=0.5, assign_to_armature=True)
    assert act.name == "Baud1b_Siegemode"
    assert act.use_fake_user is True
    assert arm_obj.animation_data.action is act
    assert arm_obj.animation_data.action_slot is slot
    assert pb_base.rotation_mode == "QUATERNION"

    cb = act.layers[0].strips[0].channelbag(slot)
    fcs = cb.fcurves
    assert len(fcs) == 7  # 3 location + 4 rotation_quaternion

    # Check Cryptic (1, 2, 3) * 0.5 -> Blender (0.5, -1.5, 1.0) at frame 10 (9 + 1)
    loc_y = next(fc for fc in fcs if fc.data_path.endswith(".location") and fc.array_index == 1)
    assert loc_y.keyframe_points.co == [1.0, 0.0, 10.0, -1.5]

    # Check hemisphere continuity kept W = +1.0 instead of flipping to -1.0
    rot_w = next(fc for fc in fcs if fc.data_path.endswith(".rotation_quaternion") and fc.array_index == 0)
    assert rot_w.keyframe_points.co[1] == pytest.approx(1.0)
    assert rot_w.keyframe_points.co[3] == pytest.approx(1.0)

    # A bone placed by a mountpoint: its keys start from the skeleton's own rest pose, 2 ft back in X and
    # half a turn about Blender Z. A mounted wrapper goes there too when the clip only has the part below it,
    # and stays at its mountpoint when the clip has neither.
    from STO_Blender.blender_io.armature_builder import CLIP_REST_KEY, MOUNTED_BONE_KEY

    class _Bone(dict):
        def __init__(self, name, parent=None, mounted=None):
            super().__init__({CLIP_REST_KEY: [-2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], MOUNTED_BONE_KEY: mounted} if mounted else {})
            self.name, self.parent = name, parent

    class _Bones(list):
        def get(self, name, default=None):
            return next((b for b in self if b.name == name), default)

    wrapper, other = _Bone("WingBase", mounted="Wing"), _Bone("Tail", mounted="Tail")
    arm_data.bones = _Bones([_Bone("Base", mounted="Base"), wrapper, _Bone("Wing", parent=wrapper), other])
    arm_obj.pose.bones.extend(types.SimpleNamespace(name=n, rotation_mode="XYZ") for n in ("WingBase", "Wing", "Tail"))
    none = {f"{k}_{v}": np.zeros((0, n) if v == "values" else (0,), np.float32) for k, n in (("pos", 3), ("rot", 4), ("scale", 3)) for v in ("frames", "values")}
    anim.tracks.append(BoneAnimTrack(bone_name="wing", **none))
    act, slot = build_blender_action(anim, arm_obj, SkeletonData("s"), scale=0.5)
    keys = {(fc.data_path.split('"')[1], fc.data_path.rsplit(".", 1)[1], fc.array_index): fc.keyframe_points.co for fc in act.layers[0].strips[0].channelbag(slot).fcurves}
    assert {k[0] for k in keys} == {"Base", "WingBase"}
    assert keys["Base", "location", 0] == [1.0, -1.0, 10.0, -0.5]
    assert [abs(keys["Base", "rotation_quaternion", i][1]) for i in range(4)] == pytest.approx([0.0, 0.0, 0.0, 1.0])
    assert keys["WingBase", "location", 0] == [1.0, -1.0]
    assert [keys["WingBase", "rotation_quaternion", i][1] for i in range(4)] == [0.0, 0.0, 0.0, 1.0]


def _install_fake_mathutils(monkeypatch):
    class _FakeVector(np.ndarray):
        def __new__(cls, seq):
            return np.asarray(seq, dtype=np.float64).view(cls)

    class _FakeMatrix:
        def __init__(self, mat=None):
            self._m = np.eye(4, dtype=np.float64) if mat is None else np.asarray(mat, dtype=np.float64)

        @classmethod
        def Translation(cls, vec):
            m = np.eye(4, dtype=np.float64)
            m[:3, 3] = np.asarray(vec, dtype=np.float64)
            return cls(m)

        def to_4x4(self):
            if self._m.shape == (4, 4):
                return self
            m = np.eye(4, dtype=np.float64)
            m[:3, :3] = self._m
            return _FakeMatrix(m)

        def __matmul__(self, other):
            if isinstance(other, _FakeMatrix):
                return _FakeMatrix(self._m @ other._m)
            return self._m @ np.asarray(other, dtype=np.float64)

    class _FakeQuaternion:
        def __init__(self, wxyz=(1.0, 0.0, 0.0, 0.0)):
            self.w, self.x, self.y, self.z = (float(c) for c in wxyz)

        def normalized(self):
            n = float(np.sqrt(self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z))
            if n > 1e-8:
                return _FakeQuaternion((self.w / n, self.x / n, self.y / n, self.z / n))
            return _FakeQuaternion((1.0, 0.0, 0.0, 0.0))

        def inverted(self):
            n2 = self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z
            if n2 > 1e-12:
                return _FakeQuaternion((self.w / n2, -self.x / n2, -self.y / n2, -self.z / n2))
            return _FakeQuaternion((1.0, 0.0, 0.0, 0.0))

        def to_matrix(self):
            q = self.normalized()
            w, x, y, z = q.w, q.x, q.y, q.z
            return np.array(
                [
                    [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
                    [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
                    [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
                ],
                dtype=np.float64,
            )

    fake_mathutils = types.ModuleType("mathutils")
    fake_mathutils.Quaternion = _FakeQuaternion
    fake_mathutils.Vector = _FakeVector
    fake_mathutils.Matrix = _FakeMatrix
    monkeypatch.setitem(sys.modules, "mathutils", fake_mathutils)
    if "STO_Blender.blender_io.armature_builder" in sys.modules:
        monkeypatch.setattr(sys.modules["STO_Blender.blender_io.armature_builder"], "mathutils", fake_mathutils)
    return fake_mathutils


def test_cryptic_conjugate_quaternion_conversion(monkeypatch):
    _install_fake_mathutils(monkeypatch)
    from STO_Blender.blender_io.anim_builder import _convert_quat_array
    from STO_Blender.blender_io.armature_builder import _cryptic_quat_to_blender, _cryptic_vec3_to_blender
    from STO_Blender.core.skel import _quat_rotate_vec3

    s45 = float(np.sin(np.pi / 4.0))
    c45 = float(np.cos(np.pi / 4.0))

    # 1. _convert_quat_array maps Cryptic (qx, qy, qz, qw) -> Blender (qw, -qx, qz, -qy)
    raw = np.array(
        [
            [s45, 0.0, 0.0, c45],       # X-axis rotation
            [0.0, s45, 0.0, c45],       # Y-axis rotation
            [0.0, 0.0, s45, c45],       # Z-axis rotation
            [0.0, 0.0, -s45, -c45],     # Same Z-axis rotation in opposite hemisphere
        ],
        dtype=np.float32,
    )
    out = _convert_quat_array(raw)
    assert np.allclose(out[0], [c45, -s45, 0.0, 0.0], atol=1e-6)
    assert np.allclose(out[1], [c45, 0.0, 0.0, -s45], atol=1e-6)
    assert np.allclose(out[2], [c45, 0.0, s45, 0.0], atol=1e-6)
    assert np.allclose(out[3], [c45, 0.0, s45, 0.0], atol=1e-6)

    # 2. _cryptic_quat_to_blender and core.skel._quat_rotate_vec3 agree on conjugate convention
    q_x90 = (s45, 0.0, 0.0, c45)
    v_down = (0.0, -1.0, 0.0)
    rot_c = _quat_rotate_vec3(q_x90, v_down)
    assert rot_c == pytest.approx((0.0, 0.0, 1.0), abs=1e-6)

    q_bl = _cryptic_quat_to_blender(q_x90)
    v_bl = _cryptic_vec3_to_blender(v_down, scale=1.0)
    rot_bl = q_bl.to_matrix() @ v_bl
    assert rot_bl == pytest.approx(_cryptic_vec3_to_blender(rot_c, scale=1.0), abs=1e-6)


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_live_fk_character_and_ship_animations(monkeypatch):
    fake_mathutils = _install_fake_mathutils(monkeypatch)
    from STO_Blender.blender_io.anim_builder import _convert_pos_array, _convert_quat_array
    from STO_Blender.blender_io.armature_builder import _cryptic_quat_to_blender, _cryptic_vec3_to_blender
    from STO_Blender.core.skel import parse_skel_bytes

    def eval_fk_positions(skel, anim, frame_idx: int) -> dict[str, np.ndarray]:
        tracks = {t.bone_name.lower(): t for t in anim.tracks}
        world_mats = []
        by_name: dict[str, np.ndarray] = {}
        for b in skel.bones:
            pos_rest = _cryptic_vec3_to_blender(b.local_pos, scale=1.0)
            q_rest = _cryptic_quat_to_blender(b.local_quat)
            r_rest = q_rest.to_matrix()
            m_rest = np.eye(4, dtype=np.float64)
            m_rest[:3, :3] = r_rest
            m_rest[:3, 3] = pos_rest

            t = tracks.get(b.name.lower())
            dp = np.zeros(3, dtype=np.float64)
            r_anim = np.eye(3, dtype=np.float64)
            if t is not None:
                if len(t.pos_frames) > 0:
                    idx = max(0, min(int(np.searchsorted(t.pos_frames, frame_idx, side="right") - 1), len(t.pos_frames) - 1))
                    dp = _convert_pos_array(t.pos_values[idx : idx + 1], 1.0, q_rest.inverted())[0]
                if len(t.rot_frames) > 0:
                    idx = max(0, min(int(np.searchsorted(t.rot_frames, frame_idx, side="right") - 1), len(t.rot_frames) - 1))
                    q_anim = fake_mathutils.Quaternion(_convert_quat_array(t.rot_values)[idx])
                    r_anim = q_anim.to_matrix()

            m_basis = np.eye(4, dtype=np.float64)
            m_basis[:3, :3] = r_anim
            m_basis[:3, 3] = dp
            m_local = m_rest @ m_basis
            m_world = world_mats[b.parent_index] @ m_local if b.parent_index >= 0 else m_local
            world_mats.append(m_world)
            by_name[b.name.lower()] = m_world[:3, 3]
        return by_name

    vfs = StoVfs(PIGGS_DIR)
    try:
        char_skel = parse_skel_bytes(vfs.read_bytes("animation_library/skeletons/Ground/male/Skel_StarTrekMale.skel"))

        # 1. Devidian_Pisonic_Attack_Cone: uncrossed feet, locked left plant foot, forward left hand reach
        dev_anim = parse_atrk_bytes(vfs.read_bytes("animation_library/Ground/male/Devidians/Devidian_Pisonic_Attack_Cone.atrk"))
        dev_f0 = eval_fk_positions(char_skel, dev_anim, 0)
        dev_f20 = eval_fk_positions(char_skel, dev_anim, 20)
        assert dev_f0["footr"][0] > dev_f0["footl"][0] + 1.0
        assert dev_f20["footr"][0] > dev_f20["footl"][0] + 1.0
        assert np.linalg.norm(dev_f20["footl"] - dev_f0["footl"]) < 0.05
        assert dev_f0["footl"][2] == pytest.approx(0.29, abs=0.05)
        assert dev_f20["handl"][1] < -2.0

        # 2. Sto_Male_Console_Sit_Idle: knees bend forward (-Y) and feet drop below knees (-Z)
        sit_anim = parse_atrk_bytes(vfs.read_bytes("animation_library/Ground/male/Face/Sto_Male_Console_Sit_Idle.atrk"))
        sit_f0 = eval_fk_positions(char_skel, sit_anim, 0)
        assert sit_f0["llegl"][1] < sit_f0["hips"][1] - 1.0
        assert sit_f0["llegr"][1] < sit_f0["hips"][1] - 1.0
        assert sit_f0["footl"][2] < sit_f0["llegl"][2] - 1.0
        assert sit_f0["footr"][2] < sit_f0["llegr"][2] - 1.0

        # 3. STO_Emote_Salute (frame 0): hanging arms rest below shoulders (-Z)
        sal_anim = parse_atrk_bytes(vfs.read_bytes("animation_library/Ground/male/Face/STO_Emote_Salute.atrk"))
        sal_f0 = eval_fk_positions(char_skel, sal_anim, 0)
        assert sal_f0["handl"][2] < sal_f0["uarml"][2] - 1.0
        assert sal_f0["handr"][2] < sal_f0["uarmr"][2] - 1.0

        # 4. Ship_Baud1b Siegemode (frame 250): petals bloom outward
        ship_skel = parse_skel_bytes(vfs.read_bytes("animation_library/skeletons/Space/ships/Ship_Baud1b/Ship_Baud1b_Skeleton.Skel"))
        siege_anim = parse_atrk_bytes(vfs.read_bytes("animation_library/Space/ships/Ship_Baud1b/Baud1b_Siegemode.Atrk"))
        siege_f250 = eval_fk_positions(ship_skel, siege_anim, 250)
        assert abs(siege_f250["nacellel2"][0]) > 15.0
        assert abs(siege_f250["naceller2"][0]) > 15.0
    finally:
        vfs.close()


# --- Wavelet-compressed (compression_flag == 1) clips -------------------------------------------

_A97 = (-1.586134342, -0.05298011854, 0.8829110762, 0.4435068522)
_K97 = 1.149604398


def _forward_cdf97(x: np.ndarray) -> np.ndarray:
    """One-level forward CDF 9/7 lifting with whole-sample symmetric extension (test-side encoder)."""
    e = x[0::2].astype(np.float64).copy()
    o = x[1::2].astype(np.float64).copy()
    nxt = lambda a: np.concatenate((a[1:], a[-1:]))
    prv = lambda a: np.concatenate((a[:1], a[:-1]))
    o += _A97[0] * (e + nxt(e))
    e += _A97[1] * (prv(o) + o)
    o += _A97[2] * (e + nxt(e))
    e += _A97[3] * (prv(o) + o)
    return np.concatenate((e * _K97, o / _K97))


def _encode_channel(signal: np.ndarray, total_frames: int) -> bytes:
    p = 1
    while p < total_frames:
        p *= 2
    padded = np.zeros(2 * p)
    padded[:total_frames] = signal
    coeffs = _forward_cdf97(padded)
    off = float(coeffs.min()) - 1e-6
    step = float(coeffs.max() - off) / 65534.0
    words = np.clip(np.rint((coeffs - off) / step), 1, 65535).astype("<u2")
    blob = zlib.compress(words.tobytes())
    return struct.pack("<ffI", off, step, len(blob)) + blob


def _build_compressed_atrk(bones, total_frames: int) -> bytes:
    """bones: list of (name, {ch: const_float}, {ch: signal_array})."""
    name = b"Test/clip"
    out = struct.pack("<iI", -1, 200) + struct.pack("<I", len(name)) + name + b"\0"
    out += struct.pack("<II", 1, len(bones))
    for bname, consts, anims in bones:
        flags = 0
        for ch in consts:
            flags |= 1 << ch
        for ch in anims:
            flags |= 1 << (ch + 16)
        out += struct.pack("<I", len(bname)) + bname.encode() + b"\0" + struct.pack("<I", flags)
        for ch in sorted(consts):
            out += struct.pack("<f", consts[ch])
        for ch in sorted(anims):
            out += _encode_channel(anims[ch], total_frames)
    return out + struct.pack("<I", total_frames)


def test_compressed_atrk_synthetic_roundtrip():
    frames = 55
    t = np.arange(frames) / frames
    rx = 0.6 * np.sin(2 * np.pi * t)
    py = 1.5 + 0.25 * np.cos(2 * np.pi * t)
    data = _build_compressed_atrk(
        [
            ("Root", {1: 0.25, 5: -2.0}, {0: rx, 4: py}),
            ("Hull", {0: -np.pi / 2}, {}),
            ("Empty", {}, {}),
            ("Grow", {}, {6: np.linspace(1.0, 2.0, frames)}),
        ],
        frames,
    )
    assert is_importable_atrk_bytes(data) is True
    assert is_uncompressed_atrk_bytes(data) is False

    anim = parse_atrk_bytes(data)
    assert anim.version == 200 and anim.total_frames == frames
    root, hull, empty, grow = anim.tracks

    # Animated position group: one key per frame; missing x defaults to 0, constant z holds
    assert root.pos_frames.tolist() == list(range(frames))
    assert np.allclose(root.pos_values[:, 0], 0.0)
    assert np.allclose(root.pos_values[:, 1], py, atol=1e-3)
    assert np.allclose(root.pos_values[:, 2], -2.0)
    assert len(root.scale_frames) == 0

    # Rotation: q = Ry(-ch1) * Rz(ch2) * Rx(ch0), in the uncompressed (x, y, z, w) key convention
    hx, hy = rx / 2, -0.25 / 2
    expected = np.stack(
        [np.cos(hy) * np.sin(hx), np.sin(hy) * np.cos(hx), -np.sin(hy) * np.sin(hx), np.cos(hy) * np.cos(hx)], 1
    )
    dots = np.abs(np.sum(root.rot_values * expected, axis=1))
    assert dots.min() > 1 - 1e-5

    # All-constant group collapses to a single key; -90 deg about X matches the uncompressed twin
    assert hull.rot_frames.tolist() == [0]
    assert np.allclose(hull.rot_values[0], [-np.sqrt(0.5), 0, 0, np.sqrt(0.5)], atol=1e-6)

    # Bone with no channels keeps an identity rotation key; scale defaults to 1 for absent axes
    assert np.allclose(empty.rot_values, [[0, 0, 0, 1]])
    assert np.allclose(grow.scale_values[:, 0], np.linspace(1.0, 2.0, frames), atol=1e-3)
    assert np.allclose(grow.scale_values[:, 1:], 1.0)


def test_oldest_layout_without_data_size_and_scale():
    import struct

    def name(s: str) -> bytes:
        return struct.pack("<I", len(s)) + s.encode() + b"\0"

    bone = name("Hips") + struct.pack("<II", 1, 1) + struct.pack("<I3f", 0, 1, 2, 3) + struct.pack("<I4f", 7, 0, 0, 0, 1)
    anim = parse_atrk_bytes(name("Dir/old_clip") + struct.pack("<I", 1) + bone + struct.pack("<I", 8))
    assert [t.bone_name for t in anim.tracks] == ["Hips"] and anim.total_frames == 8
    assert anim.tracks[0].pos_values.tolist() == [[1.0, 2.0, 3.0]] and len(anim.tracks[0].scale_frames) == 0


def test_compressed_atrk_rejects_unknown_flag_and_truncation():
    data = bytearray(_build_compressed_atrk([("Hull", {0: 1.0}, {})], 10))
    flag_pos = 8 + 4 + len(b"Test/clip") + 1
    struct.pack_into("<I", data, flag_pos, 7)
    assert is_importable_atrk_bytes(bytes(data)) is False
    with pytest.raises(AtrkCompressedError):
        parse_atrk_bytes(bytes(data))

    good = _build_compressed_atrk([("Root", {}, {3: np.linspace(0, 1, 10)})], 10)
    with pytest.raises(ValueError):
        parse_atrk_bytes(good[:-20])


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_compressed_atrk_matches_uncompressed_twin():
    """ship_federation/Ship_Fed_Float_Deaths ships both wavelet-compressed and raw: they must agree."""
    vfs = StoVfs(PIGGS_DIR)
    try:
        comp_p = "animation_library/ship_federation/Ship_Fed_Float_Deaths.atrk"
        raw_p = "animation_library/Space/ships/ship_federation/Ship_Fed_Float_Deaths.atrk"
        if not (vfs.exists(comp_p) and vfs.exists(raw_p)):
            pytest.skip("twin clips not present in this install")
        comp = parse_atrk_bytes(vfs.read_bytes(comp_p))
        raw = parse_atrk_bytes(vfs.read_bytes(raw_p))
        assert comp.total_frames == raw.total_frames
        c, r = comp.tracks[0], raw.tracks[0]
        frames = np.arange(comp.total_frames)
        rp = np.stack([np.interp(frames, r.pos_frames, r.pos_values[:, i]) for i in range(3)], 1)
        assert np.abs(c.pos_values - rp).max() < 0.01
        rq = np.stack([np.interp(frames, r.rot_frames, r.rot_values[:, i]) for i in range(4)], 1)
        rq /= np.linalg.norm(rq, axis=1, keepdims=True)
        assert np.abs(np.sum(c.rot_values * rq, axis=1)).min() > 0.9999
    finally:
        vfs.close()
