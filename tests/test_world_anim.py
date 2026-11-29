"""Looping object animation (WorldAnimationProperties): Objlib decoding, curves, live prefabs and maps."""

from __future__ import annotations

import math
import struct

import numpy as np
import pytest

from STO_Blender.core.hogg import StoVfs, autodetect_piggs_dir
from STO_Blender.core.world_anim import (
    ANIM_PROPS_SIZE,
    OBJLIB_ANIM_TAIL_OFFSET,
    AnimLoop,
    loop_curves,
    parse_objlib_anim,
    phase_seconds,
)

PIGGS_DIR = autodetect_piggs_dir()
GONCRA = "bin/geobin/maps/solar_system/season_12/luk_goncra_bz_system/luk_goncra_bz_system.zone"


def _objlib_record(values, translation_loop=0, local_space=0, present=1, size=ANIM_PROPS_SIZE) -> bytes:
    tail = bytearray(OBJLIB_ANIM_TAIL_OFFSET)
    tail += struct.pack("<II", present, size)
    tail += struct.pack("<22f", *values) + bytes([translation_loop, local_space])
    return bytes(8) + bytes(tail) + bytes(32)


def _values(**kw):
    v = [0.0] * 22
    v[0] = kw.get("offset", -1.0)
    for name, at in (("sway", 1), ("sway_t", 4), ("rot", 7), ("scale", 10), ("scale_t", 13), ("move", 16), ("move_t", 19)):
        v[at : at + 3] = kw.get(name, [1.0, 1.0, 1.0] if name == "scale" else [0.0, 0.0, 0.0])
    return v


def test_parse_objlib_anim_reads_block_and_rejects_other_layouts():
    rec = _objlib_record(_values(rot=[0.0, 0.0, -20.0]))
    anim = parse_objlib_anim(rec, 8)
    assert anim is not None and anim.rotation_time == (0.0, 0.0, -20.0) and anim.random_phase
    assert anim.spin_axes() == [2] and anim.summary() == "spin Z 20s"
    # absent, wrong size, or present but not moving
    assert parse_objlib_anim(_objlib_record(_values(rot=[0, 0, 5]), present=0), 8) is None
    assert parse_objlib_anim(_objlib_record(_values(rot=[0, 0, 5]), size=88), 8) is None
    assert parse_objlib_anim(_objlib_record(_values()), 8) is None
    assert parse_objlib_anim(b"\0" * 40, 8) is None


def test_anim_loop_from_map_dict():
    anim = AnimLoop.from_dict({"TimeOffset": 38.9, "RotationTime": [0.0, 35.0, 0.0], "ScaleAmount": [1.0, 1.0, 1.0]})
    assert anim is not None and anim.spin_axes() == [1] and not anim.scale_axes()
    assert phase_seconds(anim, "x") == pytest.approx(38.9)
    rnd = AnimLoop(time_offset=-1.0, rotation_time=(1.0, 0.0, 0.0))
    assert phase_seconds(rnd, "a/b") == phase_seconds(rnd, "a/b") and 0.0 <= phase_seconds(rnd, "a/b") < 100.0
    assert AnimLoop.from_dict(None) is None


def test_loop_curves_axes_units_and_phase():
    fps = 24.0
    # Cryptic Z spin (the accelerator rings) -> Blender -Y, one turn per |T| seconds, continuous
    (spin,) = loop_curves(AnimLoop(rotation_time=(0.0, 0.0, 10.0)), fps=fps)
    assert (spin.stage, spin.data_path, spin.index, spin.cycle) == ("spin", "rotation_euler", 1, "REPEAT_OFFSET")
    assert spin.frames[-1] - spin.frames[0] == pytest.approx(10.0 * fps)
    assert spin.values[-1] - spin.values[0] == pytest.approx(-2.0 * math.pi)
    # A negative time turns the other way
    (rev,) = loop_curves(AnimLoop(rotation_time=(0.0, 0.0, -10.0)), fps=fps)
    assert rev.values[-1] == pytest.approx(2.0 * math.pi)
    # Cryptic Y (up) -> Blender Z
    (up,) = loop_curves(AnimLoop(rotation_time=(0.0, 35.0, 0.0)), fps=fps)
    assert up.index == 2 and up.values[-1] == pytest.approx(2.0 * math.pi)

    # Sway: A*sin over one period, centred on rest
    (sw,) = loop_curves(AnimLoop(sway_angle=(0.2, 0.0, 0.0), sway_time=(4.0, 0.0, 0.0)), fps=fps)
    assert sw.cycle == "REPEAT" and sw.values.max() == pytest.approx(0.2) and sw.values.min() == pytest.approx(-0.2)
    assert sw.values[0] == pytest.approx(0.0, abs=1e-9)

    # Scale pulses from 1 to the amount and back; Cryptic Y scale -> Blender Z
    (sc,) = loop_curves(AnimLoop(scale_amount=(1.0, 1.5, 1.0), scale_time=(0.0, 2.0, 0.0)), fps=fps)
    assert sc.index == 2 and sc.values[0] == pytest.approx(1.0) and sc.values.max() == pytest.approx(1.5)

    # Translation: feet -> metres, Cryptic Z -> Blender -Y; parent-space translation keys the node
    # itself on top of its rest location, local translation keys a chain empty
    move = AnimLoop(translation_amount=(0.0, 0.0, 10.0), translation_time=(0.0, 0.0, 5.0))
    (tr,) = loop_curves(move, fps=fps, rest_location=(1.0, 2.0, 3.0))
    assert tr.stage == "node" and tr.index == 1
    assert tr.values[0] == pytest.approx(2.0) and tr.values.min() == pytest.approx(2.0 - 10.0 * 0.3048)
    local = AnimLoop(translation_amount=(0.0, 0.0, 10.0), translation_time=(0.0, 0.0, 5.0), local_space=True)
    assert loop_curves(local, fps=fps, rest_location=(1.0, 2.0, 3.0))[0].stage == "translate"
    looped = AnimLoop(translation_amount=(4.0, 0.0, 0.0), translation_time=(2.0, 0.0, 0.0), translation_loop=True)
    (lp,) = loop_curves(looped, fps=fps)
    assert lp.interpolation == "LINEAR" and len(lp.values) == 2 and lp.values[-1] == pytest.approx(4.0 * 0.3048)

    # Phase shifts the keys so that the start frame is `phase` seconds into the cycle
    (ph,) = loop_curves(AnimLoop(rotation_time=(0.0, 0.0, 10.0)), fps=fps, phase=2.5, start_frame=1.0)
    assert ph.frames[0] == pytest.approx(1.0 - 2.5 * fps)
    assert np.interp(1.0, ph.frames, ph.values) == pytest.approx(-0.25 * 2.0 * math.pi)


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_live_tzenkethi_accelerator_rings_spin():
    from STO_Blender.core.materials import StoMaterialResolver
    from STO_Blender.core.modelheaders import StoModelHeaders
    from STO_Blender.core.props import StoPropCatalog

    vfs = StoVfs(PIGGS_DIR)
    try:
        cat = StoPropCatalog(vfs, StoMaterialResolver(vfs), StoModelHeaders(vfs))
        hits = [p for p in cat.search_props("Tzenkethi_Space_Asteroid_Accelerator_01", category="PREFABS")]
        assert hits and hits[0].animated_parts == 9
        assert hits[0] in cat.search_props("Tzenkethi_Space_Asteroid_Accelerator_01", category="PREFABS", only_animated=True)
        tree = cat.resolve_objlib_tree(hits[0].uid)
        spins = []

        def walk(n):
            if n.anim is not None:
                spins.append(n.anim.rotation_time[2])
            for c in n.children:
                walk(c)

        walk(tree)
        assert sorted(spins) == [-20.0, -12.0, -5.0, 2.0, 7.0, 10.0, 17.0, 30.0, 50.0]
        # Prefabs have their own tab: multi-part prefabs are no longer listed under Props
        assert not [p for p in cat.search_props("Tzenkethi_Space_Asteroid_Accelerator_01") if p.uid == hits[0].uid]
    finally:
        vfs.close()


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_live_map_animation_entries_link_to_models():
    from STO_Blender.core.modelheaders import StoModelHeaders
    from STO_Blender.core.zones import StoZoneCatalog

    vfs = StoVfs(PIGGS_DIR)
    try:
        cat = StoZoneCatalog(vfs, StoModelHeaders(vfs))
        zone = cat.load_zone(cat.get_zone(GONCRA))
        ids = {a.id for a in zone.animations}
        assert len(ids) == 33
        animated = [p for p in zone.placements if p.animation_id]
        assert animated and all(p.animation_id in ids for p in animated)
        rings = {a.anim.rotation_time[2] for a in zone.animations if a.anim.spin_axes() == [2]}
        assert {10.0, -20.0, 50.0} <= rings
    finally:
        vfs.close()
