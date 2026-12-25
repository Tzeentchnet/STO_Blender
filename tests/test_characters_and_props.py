"""Live and mocked tests for Preassembled Characters, Props/Prefabs, Costumebone, and Modelheaders Files1."""

from __future__ import annotations

import math
import sys
import types

import numpy as np
import pytest

from STO_Blender.core.characters import StoCharacterCatalog
from STO_Blender.core.hogg import StoVfs, autodetect_piggs_dir
from STO_Blender.core.materials import MaterialTextureSet, StoMaterialResolver
from STO_Blender.core.modelheaders import StoModelHeaders
from STO_Blender.core.mset import MsetFile, MsetLod, MsetModel, SubObject
from STO_Blender.core.props import (
    ObjlibChildRef,
    ObjlibGroupDef,
    ObjlibInstanceNode,
    ObjlibTreeStats,
    PropEntry,
    StoPropCatalog,
)

PIGGS_DIR = autodetect_piggs_dir()


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_costumebone_and_modelheaders_files1():
    vfs = StoVfs(PIGGS_DIR)
    try:
        mh = StoModelHeaders(vfs)
        mh.ensure_loaded()

        # Costumebone.Bin DisplayMessage-block skipping fixes humanoid Stm_Head / Stm_Uniformupper / lower -> Base
        assert mh.resolve_skeleton_bone("Stm_Head", ["Base", "Head"]) == "Base"
        assert mh.resolve_skeleton_bone("Stm_Uniformupper", ["Base", "Chest"]) == "Base"
        assert mh.resolve_skeleton_bone("Stm_Uniformlower", ["Base", "Hips"]) == "Base"
        assert mh.resolve_skeleton_bone("Sto_Tholian.Legs", ["Base", "Legs"]) == "Base"
        assert mh.resolve_skeleton_bone("Core_Floating_Drone.Hips", ["Base", "Hips"]) == "Base"
        assert mh.resolve_skeleton_bone("Sto_Tholian.Head", ["Base", "Head"]) == "Head"
        assert mh.resolve_skeleton_bone("Sto_Tholian.Arml", ["Base", "UarmL"]) == "UarmL"
        assert mh.resolve_skeleton_bone("Fe5_Saucer", ["Hull", "Saucer"]) == "Saucer"

        # Modelheaders.Bin Files1 (2-sentinel offset) maps Object Library model names -> .mset paths
        hit_door = mh.resolve_model_mset("_Tholian_Ship_2410_Door_01_Top_02")
        assert hit_door is not None
        assert hit_door[0].lower().endswith("tholian_ship_2410_doors_01.mset")

        hit_gun = mh.resolve_model_mset("Wep_Tho_Heavy_Assault_Gun_01")
        assert hit_gun is not None
        assert hit_gun[0].lower().endswith("wep_tho_heavy_assault_gun_01.mset")

        hit_sword = mh.resolve_model_mset("Wep_Tho_Melee_Crystal_Sword_01")
        assert hit_sword is not None
        assert hit_sword[0].lower().endswith("wep_tho_melee_crystal_sword_01.mset")

        hit_dead = mh.resolve_model_mset("Object_Tholian_Dead_01")
        assert hit_dead is not None
        assert hit_dead[0].lower().endswith("object_tholian_dead_01.mset")
    finally:
        vfs.close()


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_character_catalog_tholian_and_species():
    vfs = StoVfs(PIGGS_DIR)
    try:
        res = StoMaterialResolver(vfs)
        cat = StoCharacterCatalog(vfs, res)
        cat.ensure_loaded()

        assert len(cat.characters) > 5000
        assert any(e.category == "SPECIES" for e in cat.characters)
        assert any(e.category == "BOFF" for e in cat.characters)
        assert any(e.category == "NPC" for e in cat.characters)

        # Tholian Captain (Core_Alien_H6, 11 parts, L/R arm material mirroring; 97 animations in 2026-11, 108 by 2026-12)
        cap = cat.get_character("Tholian_Captain_01")
        assert cap is not None
        assert "skel_core_alien_h6.skel" in cap.skel_path.lower()
        assert cap.anim_count >= 97  # patches keep adding clips
        cap_parts, cap_skel = cat.resolve_character_parts(cap)
        assert len(cap_parts) == 11
        assert cap_skel and "skel_core_alien_h6.skel" in cap_skel.lower()
        by_cgeo = {p.cgeo_name: p for p in cap_parts}
        assert by_cgeo["M_Tholian_Arml_01"].material_name == "M_Tholian_Captain_Torsob_02_Character_Tholian_Translucent_Dkred"
        assert by_cgeo["M_Tholian_Armr_01"].material_name == "M_Tholian_Captain_Torsob_02_Character_Tholian_Translucent_Dkred"
        assert by_cgeo["M_Tholian_Captain_Torso_2023_01"].material_name == "M_Tholian_Captain_Torso_2023_01_Character_Tholian_Test_03"

        # Tholian EV-Suit Combat Captain (Core_Alien_H6_B, 10 parts): 4 own backpack clips + the inherited Core_Alien_H6 clips
        ev = cat.get_character("Tholian_Evsuit_Combat_Captain_01")
        assert ev is not None
        assert "skel_core_alien_h6_b.skel" in ev.skel_path.lower()
        assert ev.anim_count == cap.anim_count + 4
        ev_parts, _ = cat.resolve_character_parts(ev)
        assert len(ev_parts) == 10

        # Humanoid Tholian workforce prisoner (canonical Skel_StarTrekMale02.skel, >=10 parts)
        pris = cat.get_character("Msn_Tholianworkforce_Prisoner_Human_M_01")
        assert pris is not None
        assert "skel_startrekmale02.skel" in pris.skel_path.lower()
        assert pris.anim_count > 100
        pris_parts, _ = cat.resolve_character_parts(pris)
        assert len(pris_parts) >= 10
        assert all(p.colors is not None for p in pris_parts)

        # Parts, CTEXs and colours come from the decoded PlayerCostume record
        azura = cat.get_character("Msn_Strandedinspace_Azuracrew_F_04")
        azura_parts, _ = cat.resolve_character_parts(azura)
        assert len(azura_parts) == 10  # no spurious part for the Kreetassan_01 CMAT
        assert all(p.colors is not None for p in azura_parts)
        lower = next(p for p in azura_parts if p.cgeo_name == "F_Uniforml_G0_02")
        assert lower.colors[0] == (46, 42, 38, 255)
        worf = cat.get_character("Boff_Holo_Unique_Worf_M_01")
        worf_head = next(p for p in cat.resolve_character_parts(worf)[0] if p.cgeo_name == "M_Head_Worf_01")
        assert "M_Head_Worf_01" in worf_head.ctex_names
        assert worf_head.skin_color == (80, 68, 56, 255)

        # Filters work cleanly
        anim_chars = cat.search_characters("tholian", only_animated=True)
        assert len(anim_chars) >= 10
        assert all(c.anim_count > 0 for c in anim_chars)
        species_only = cat.search_characters(category="SPECIES")
        assert len(species_only) > 100
        assert all(c.category == "SPECIES" for c in species_only)
    finally:
        vfs.close()


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_prop_catalog_objlib_dyncostume_and_objects():
    vfs = StoVfs(PIGGS_DIR)
    try:
        res = StoMaterialResolver(vfs)
        mh = StoModelHeaders(vfs)
        pcat = StoPropCatalog(vfs, res, mh)
        pcat.ensure_loaded()

        prefabs = [p for p in pcat.props if p.category == "PREFABS"]
        weapons = [p for p in pcat.props if p.category == "WEAPONS"]
        animated = [p for p in pcat.props if p.category == "ANIMATED"]
        # ~25.5k: light kits holding only Lights.Mset markers (~15k groups) are not listed
        assert len(prefabs) > 20000
        assert len(weapons) > 500
        assert len(animated) > 500

        # 1. Tholian multi-part Objlib door prefab (8 positioned children)
        doors = pcat.search_props("Tholain_Door_Vertical_Anim_02", category="PREFABS")
        assert doors
        door_tree = pcat.resolve_objlib_tree(doors[0].uid)
        assert door_tree is not None
        assert len(door_tree.children) == 8
        assert all(c.mset_path.lower().endswith("tholian_ship_2410_doors_01.mset") for c in door_tree.children)
        assert any(abs(c.pos[1]) > 10.0 or abs(c.pos[2]) > 5.0 for c in door_tree.children)
        assert any(abs(c.rot_pyr[1] - 1.5708) < 0.01 for c in door_tree.children)

        # 2. Tholian Bridge Group & Material Swaps on 2410 Room
        bridges = pcat.search_props("Tholian_Bridge_Group", category="PREFABS")
        assert bridges and bridges[0].mesh_count > 500
        rooms = pcat.search_props("Tholian_Ship_2410_Room_Sm_02_Structure", category="PREFABS")
        assert rooms
        room_tree = pcat.resolve_objlib_tree(rooms[0].uid)
        assert room_tree is not None
        assert room_tree.material_swaps.get("tholian_bridge_base_metal_01") == "Tholian_Ship_2410_Metal_01"

        # 3. Tholian Weapons
        thol_weps = pcat.search_props("Wep_Tho_", category="WEAPONS")
        wep_names = {w.display_name.split(" [", 1)[0] for w in thol_weps}
        assert "Wep_Tho_Heavy_Assault_Gun_01" in wep_names
        assert "Wep_Tho_Melee_Crystal_Sword_01" in wep_names

        # 4. Animated Tholian props (Playercostume Objects + Dyncostume.Bin)
        exo = pcat.get_prop("costume:Tholian_Exocomp_01")
        assert exo is not None and exo.anim_count == 26
        exo_parts, exo_skel = pcat.resolve_animated_prop_parts(exo)
        assert len(exo_parts) == 1 and exo_skel and "core_floating_drone" in exo_skel.lower()

        web = pcat.get_prop("dyncostume:Animfx_Tholian_Web")
        assert web is not None and web.anim_count == 1
        web_parts, web_skel = pcat.resolve_animated_prop_parts(web)
        assert len(web_parts) == 1
        assert web_parts[0].material_name == "Tholian_Ship_Material_01"
        assert web_skel and "skel_tholian_web.skel" in web_skel.lower()

        drone = pcat.get_prop("dyncostume:Fx_Thol_Drone")
        assert drone is not None and drone.anim_count == 26

        # 5. Dyncostume parts keep their textures and colours
        leeta = pcat.resolve_animated_prop_parts(pcat.get_prop("dyncostume:Bajoran_Mirror_Admiral_Leeta_F_01"))[0]
        assert any(p.overrides and p.overrides.textures for p in leeta) and any(p.colors for p in leeta)
        assert all(p.model_name for p in leeta)
        # Its skin parts carry clothing colours; the skin colour is that of the player costume it is made from
        assert {p.skin_color for p in leeta} == {(182, 149, 138, 255)}
        # Its material is a Materials.Bin record; a costume material of that name has a Vedek robe's textures
        top = next(p for p in leeta if p.model_name == "Geo_Uniformu_Terran_Odyssey_Tactical_01")
        assert top.material_name == "Character_Master_Fresnel_01" and not top.as_costume
        resolver = pcat.resolver
        robe = resolver.material_graph(top.material_name, (), top.overrides).texture_names()
        drawn = resolver.material_graph(top.material_name, (), top.overrides, as_costume=False).texture_names()
        assert any("Vedek" in t for t in robe) and not any("Vedek" in t for t in drawn)
        assert "M_Uniformu_Terran_Odyssey_Tactical_01_D" in drawn
        assert resolver.material_db.differs_as_costume(top.material_name)
        assert not resolver.material_db.differs_as_costume("M_Uniformu_Terran_Odyssey_Tactical_01")

        # 6. A costume's collision shape is not one of its parts
        comm = pcat.resolve_animated_prop_parts(pcat.get_prop("costume:Fed_Commarray_Tier01"))[0]
        assert comm and not any("collision" in p.model_name.lower() for p in comm)

        # 7. Rooms named No_Coll / Room_Volume are real; editor markers are not listed; ModelScale is read
        hall = pcat.search_props("Tzen_Ship_Hall_4way_01", category="PREFABS")[0]
        assert hall.mesh_count > 40
        assert pcat.search_props("Room_Volume", category="PREFABS")[0].mesh_count > 200
        assert not [p for p in pcat.search_props("Anim_Node_Generic") if p.display_name.startswith("Anim_Node_Generic [")]
        sign = next(p for p in pcat.search_props("Sector_Edgesignage_01") if p.source == "objlib")
        node = pcat.resolve_objlib_tree(sign.uid)
        assert node.model_scale == pytest.approx((0.5, 0.5, 0.5)) and node.tint is not None
        # animated prefabs, including two whose record is laid out unusually
        assert sum(p.is_prefab and p.animated_parts > 0 for p in pcat.props) > 5300
    finally:
        vfs.close()


def test_cryptic_trs_to_blender_matrix_math(monkeypatch):
    monkeypatch.setitem(sys.modules, "mathutils", types.ModuleType("mathutils"))
    from STO_Blender.blender_io.prop_assembler import cryptic_trs_to_blender_matrix_4x4

    # Translation (x, y, z) -> (x*s, -z*s, y*s) and Scale (sx, sy, sz) -> (sx, sz, sy)
    mat_t = cryptic_trs_to_blender_matrix_4x4((10.0, 2.0, -4.0), (0.0, 0.0, 0.0), (2.0, 3.0, 5.0), scale=0.5)
    assert np.allclose(mat_t[:3, 3], [5.0, 2.0, 1.0])
    assert np.allclose(np.diag(mat_t[:3, :3]), [2.0, 5.0, 3.0])

    # Cryptic +90 deg Yaw around +Y_c maps +X_c=(1,0,0) -> (0,0,-1)_c -> +Y_b=(0,1,0) in Blender
    mat_r = cryptic_trs_to_blender_matrix_4x4((0.0, 0.0, 0.0), (0.0, math.pi / 2.0, 0.0), (1.0, 1.0, 1.0), scale=1.0)
    v_out = mat_r[:3, :3] @ np.array([1.0, 0.0, 0.0])
    assert np.allclose(v_out, [0.0, 1.0, 0.0], atol=1e-6)


def test_mocked_prop_assembler_instancing_and_swaps(monkeypatch):
    class _FakeCollectionProp:
        def __init__(self, item_factory=None):
            self._items = []
            self._factory = item_factory
            self._attrs = {}

        def add(self, n):
            for _ in range(n):
                self._items.append(self._factory() if self._factory else {})

        def new(self, name="", **_kw):
            obj = self._factory(name) if self._factory else {"name": name}
            self._items.append(obj)
            return obj

        def append(self, obj):
            self._items.append(obj)

        def link(self, obj):
            self._items.append(obj)

        def foreach_set(self, attr, arr):
            self._attrs[attr] = np.array(arr, copy=True)

        def __iter__(self):
            return iter(self._items)

        def __len__(self):
            return len(self._items)

        def __getitem__(self, idx):
            return self._items[idx]

    class _FakeMaterial:
        def __init__(self, name):
            self.name = name

    class _FakeMesh:
        def __init__(self, name):
            self.name = name
            self.vertices = _FakeCollectionProp()
            self.loops = _FakeCollectionProp()
            self.polygons = _FakeCollectionProp()
            self.materials = _FakeCollectionProp(_FakeMaterial)
            self.uv_layers = _FakeCollectionProp(lambda n: types.SimpleNamespace(name=n, data=_FakeCollectionProp()))
            self.color_attributes = _FakeCollectionProp(lambda n: types.SimpleNamespace(name=n, data=_FakeCollectionProp()))

        def update(self, **_kw):
            pass

        def validate(self, **_kw):
            pass

        def normals_split_custom_set_from_vertices(self, _norms):
            pass

    class _FakeObject:
        def __init__(self, name, data):
            self.name = name
            self.data = data
            self.parent = None
            self.matrix_local = None

    class _FakeCollection:
        def __init__(self, name):
            self.name = name
            self.objects = _FakeCollectionProp()
            self.children = _FakeCollectionProp()
            self.custom = {}

        def __setitem__(self, key, value):
            self.custom[key] = value

    created_meshes = _FakeCollectionProp(_FakeMesh)
    created_objs = _FakeCollectionProp()
    created_cols = _FakeCollectionProp(_FakeCollection)
    scene_col = _FakeCollection("Scene Collection")

    def _new_obj(name, data):
        obj = _FakeObject(name, data)
        created_objs.append(obj)
        return obj

    fake_bpy = types.ModuleType("bpy")
    fake_bpy.data = types.SimpleNamespace(
        meshes=created_meshes,
        objects=types.SimpleNamespace(new=_new_obj),
        collections=created_cols,
        materials=_FakeCollectionProp(_FakeMaterial),
    )
    fake_bpy.context = types.SimpleNamespace(scene=types.SimpleNamespace(collection=scene_col))

    fake_mathutils = types.ModuleType("mathutils")
    fake_mathutils.Matrix = lambda rows: [list(r) for r in rows]

    monkeypatch.setitem(sys.modules, "bpy", fake_bpy)
    monkeypatch.setitem(sys.modules, "mathutils", fake_mathutils)

    import STO_Blender.blender_io.prop_assembler as pa

    lod = MsetLod(
        lod_index=0,
        vert_count=3,
        tri_count=1,
        tris=np.array([[0, 1, 2]], dtype=np.int32),
        verts=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
        norms=np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]], dtype=np.float32),
        uv0=np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32),
        subobjects=[SubObject(material_index=0, tri_count=1, tri_start=0)],
        materials=["Orig_Mat_01"],
    )
    fake_mset = MsetFile(version=0, crc=0, models=[MsetModel(name="DoorLeaf", lods=[lod])])

    monkeypatch.setattr(pa, "parse_mset_bytes", lambda *_a, **_kw: fake_mset)
    monkeypatch.setattr(
        pa,
        "resolve_and_build_materials",
        lambda mats, *_a, **_kw: {m: _FakeMaterial(m) for m in mats},
    )

    tree = ObjlibInstanceNode(
        name="DoorAssembly",
        uid=1,
        pos=(0.0, 0.0, 0.0),
        rot_pyr=(0.0, 0.0, 0.0),
        scale=(1.0, 1.0, 1.0),
        mset_path="",
        model_name="",
        material_swaps={},
        children=[
            ObjlibInstanceNode(
                name="Leaf_A",
                uid=2,
                pos=(10.0, 0.0, 0.0),
                rot_pyr=(0.0, 0.0, 0.0),
                scale=(1.0, 1.0, 1.0),
                mset_path="Doors.mset",
                model_name="DoorLeaf",
                material_swaps={},
            ),
            ObjlibInstanceNode(
                name="Leaf_B_Instanced",
                uid=3,
                pos=(-10.0, 0.0, 0.0),
                rot_pyr=(0.0, 0.0, 0.0),
                scale=(1.0, 1.0, 1.0),
                mset_path="Doors.mset",
                model_name="DoorLeaf",
                material_swaps={},
            ),
            ObjlibInstanceNode(
                name="Leaf_C_Swapped",
                uid=4,
                pos=(0.0, 5.0, 0.0),
                rot_pyr=(0.0, 0.0, 0.0),
                scale=(1.0, 1.0, 1.0),
                mset_path="Doors.mset",
                model_name="DoorLeaf",
                material_swaps={"orig_mat_01": "Swapped_Mat_02"},
            ),
        ],
    )

    fake_vfs = types.SimpleNamespace(read_bytes=lambda _p: b"dummy")
    fake_cat = types.SimpleNamespace(resolve_objlib_tree=lambda _uid, **_kw: tree)
    entry = PropEntry(
        prop_id="objlib:1",
        display_name="DoorAssembly",
        category="PREFABS",
        source="objlib",
        scope="Test",
        mesh_count=3,
        child_count=3,
        skeleton_name="",
        skel_path="",
        uid=1,
    )

    resolver = types.SimpleNamespace(has_material_def=lambda _m: True, relevant_overrides=lambda _m, _o: None)
    col, objs = pa.import_prop(fake_vfs, resolver, fake_cat, entry, scale=0.5)
    assert col.name == "STO_Prop_DoorAssembly"
    assert col.custom["sto_tree_truncated"] is False
    assert len(objs) == 3
    # Leaf_A and Leaf_B share 1 mesh datablock; Leaf_C has its own swapped mesh datablock -> 2 meshes total
    assert len(created_meshes) == 2
    assert objs[0].data is objs[1].data
    assert objs[2].data is not objs[0].data
    assert objs[2].data.materials[0].name == "Swapped_Mat_02"
    assert objs[0].parent is not None and objs[0].parent.name == "DoorAssembly"
    assert objs[0].matrix_local[0][3] == pytest.approx(5.0)
    assert objs[1].matrix_local[0][3] == pytest.approx(-5.0)


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_humanoid_teeth_rigging_and_character_materials():
    import os

    from STO_Blender.core.atrk import find_animations_for_skeleton, parse_atrk_bytes
    from STO_Blender.core.skel import parse_skel_bytes

    vfs = StoVfs(PIGGS_DIR)
    try:
        res = StoMaterialResolver(vfs)
        mh = StoModelHeaders(vfs)
        cat = StoCharacterCatalog(vfs, res)
        mh.ensure_loaded()
        cat.ensure_loaded()

        # 1. Canonical skeletons & zero missing bones for GEO_Teeth_Human_01 on Male & Female Andorians
        for cid, exp_skel, exp_parts in (
            ("Species_Tos_Sf_Andorian_M_01", "skel_startrekmale02.skel", 11),
            ("Species_Sf_Andorian_M_01", "skel_startrekmale02.skel", 14),
            ("Species_Tos_Sf_Andorian_F_01", "skel_startrekfemale02.skel", 14),
            ("Species_Sf_Human_M_01", "skel_startrekmale02.skel", 13),
        ):
            entry = cat.get_character(cid)
            assert entry is not None, f"Missing character {cid}"
            assert exp_skel in entry.skel_path.lower()
            assert entry.anim_count > 50

            parts, skel_path = cat.resolve_character_parts(entry)
            assert len(parts) == exp_parts
            assert all(p.colors is not None for p in parts)
            assert parts[0].skin_color is not None and parts[0].skin_color[3] == 255

            skel = parse_skel_bytes(vfs.read_bytes(skel_path))
            skel_bones = {b.name.lower() for b in skel.bones}
            assert "teethu" in skel_bones and "teethl" in skel_bones

            teeth = next(p for p in parts if "teeth" in p.cgeo_name.lower())
            teeth_bones = mh.get_bone_names(teeth.model_name, os.path.basename(teeth.mset_path).rsplit(".", 1)[0])
            assert teeth_bones is not None
            assert all(bn.lower() in skel_bones for bn in teeth_bones)

        # 2. Live FK check on Skel_StarTrekMale02: Teethu/Teethl follow Head/Jaw rigidly without stretching
        sk2 = parse_skel_bytes(vfs.read_bytes("animation_library/skeletons/StarTrekMale02/Skel_StarTrekMale02.skel"))
        anims = find_animations_for_skeleton(vfs, "animation_library/skeletons/StarTrekMale02/Skel_StarTrekMale02.skel")
        assert any("devidian_pisonic_attack_cone.atrk" in a.lower() for a in anims)
        assert any("combat_idle.atrk" in a.lower() for a in anims)

        def _qmat(w, x, y, z):
            n = math.sqrt(w * w + x * x + y * y + z * z)
            w, x, y, z = w / n, x / n, y / n, z / n
            return np.array(
                [
                    [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
                ]
            )

        def _eval_fk(skel, anim, frame_idx):
            tracks = {t.bone_name.lower(): t for t in anim.tracks}
            wm = []
            out = {}
            for b in skel.bones:
                pr = np.array([b.local_pos[0], -b.local_pos[2], b.local_pos[1]], dtype=np.float64)
                qx, qy, qz, qw = b.local_quat
                rr = _qmat(qw, -qx, qz, -qy)
                mr = np.eye(4)
                mr[:3, :3] = rr
                mr[:3, 3] = pr
                t = tracks.get(b.name.lower())
                dp = np.zeros(3)
                ra = np.eye(3)
                if t is not None:
                    if len(t.pos_frames):
                        i = max(0, min(int(np.searchsorted(t.pos_frames, frame_idx, side="right") - 1), len(t.pos_frames) - 1))
                        pv = t.pos_values[i]
                        dp = rr.T @ np.array([pv[0], -pv[2], pv[1]], dtype=np.float64)
                    if len(t.rot_frames):
                        i = max(0, min(int(np.searchsorted(t.rot_frames, frame_idx, side="right") - 1), len(t.rot_frames) - 1))
                        rv = t.rot_values[i]
                        ra = _qmat(rv[3], -rv[0], rv[2], -rv[1])
                mb = np.eye(4)
                mb[:3, :3] = ra
                mb[:3, 3] = dp
                mw = wm[b.parent_index] @ (mr @ mb) if b.parent_index >= 0 else (mr @ mb)
                wm.append(mw)
                out[b.name.lower()] = mw[:3, 3]
            return out

        for ap in (
            "animation_library/Ground/male/Devidians/Devidian_Pisonic_Attack_Cone.atrk",
            "animation_library/STO_Face/Combat/Combat_Idle.atrk",
        ):
            anim = parse_atrk_bytes(vfs.read_bytes(ap))
            f0 = _eval_fk(sk2, anim, 0)
            f20 = _eval_fk(sk2, anim, min(20, anim.total_frames - 1))
            assert np.linalg.norm(f0["teethu"] - f0["head"]) == pytest.approx(0.409, abs=0.01)
            assert np.linalg.norm(f20["teethu"] - f20["head"]) == pytest.approx(0.409, abs=0.01)
            assert np.linalg.norm(f0["teethl"] - f0["jaw"]) == pytest.approx(0.291, abs=0.01)
            assert np.linalg.norm(f20["teethl"] - f20["jaw"]) == pytest.approx(0.291, abs=0.01)

        # 3. Character material & texture resolution on Species_Tos_Sf_Andorian_M_01
        tos_and = cat.get_character("Species_Tos_Sf_Andorian_M_01")
        tos_parts, _ = cat.resolve_character_parts(tos_and)
        by_cgeo = {p.cgeo_name: p for p in tos_parts}
        assert by_cgeo["M_Head_Male_01_Andorian_1_Tos"].skin_color == (98, 157, 201, 255)

        def _res_part(p):
            return res.resolve_material(
                "Default",
                model_stem=os.path.basename(p.mset_path).rsplit(".", 1)[0],
                model_name=p.model_name,
                material_override=p.material_name,
                preferred_ctexs=p.ctex_names,
            )

        m_head = _res_part(by_cgeo["M_Head_Male_01_Andorian_1_Tos"])
        assert m_head.shader_kind == "character_skin"
        assert m_head.diffuse and "/avatars/defaults/" not in m_head.diffuse.lower()
        assert m_head.normal and "/avatars/defaults/" not in m_head.normal.lower()

        m_hair = _res_part(by_cgeo["M_Hair_Andorian_Short_02"])
        assert m_hair.shader_kind == "character_hair"
        assert m_hair.is_transparent is True
        assert m_hair.diffuse and "m_hair_andorian_short_02_d" in m_hair.diffuse.lower()

        m_unif = _res_part(by_cgeo["M_Uniformu_Tos_01"])
        assert m_unif.shader_kind == "character_master"
        assert m_unif.glow is None
        assert m_unif.specex_lumi_alpha and "m_uniformu_tos_01_e" in m_unif.specex_lumi_alpha.lower()
        assert m_unif.color_tint and "m_uniformu_tos_01_c" in m_unif.color_tint.lower()

        m_badge = _res_part(by_cgeo["M_Badge_Tos_01"])
        assert m_badge.is_transparent is True
        assert m_badge.glow is None
        assert m_badge.specex_lumi_alpha and "m_badge_tos_01_e" in m_badge.specex_lumi_alpha.lower()

        m_teeth = _res_part(by_cgeo["M_Teeth_Human_01"])
        assert m_teeth.glow is None
        assert m_teeth.specex_lumi_alpha and "c_mouth_interior_human_01_e" in m_teeth.specex_lumi_alpha.lower()
    finally:
        vfs.close()


def test_apply_skin_weights_missing_bone_remapping_and_fallback():
    from STO_Blender.blender_io.mesh_builder import apply_skin_weights

    class _FakeVG:
        def __init__(self, name):
            self.name = name
            self.weights = {}

        def add(self, indices, weight, mode):
            for idx in indices:
                if mode == "REPLACE":
                    self.weights[idx] = weight
                else:
                    self.weights[idx] = self.weights.get(idx, 0.0) + weight

    class _FakeVGColl(dict):
        def get(self, name):
            return super().get(name)

        def new(self, name):
            vg = _FakeVG(name)
            self[name] = vg
            return vg

    obj = types.SimpleNamespace(vertex_groups=_FakeVGColl())
    lod = MsetLod(
        lod_index=0,
        vert_count=4,
        tri_count=1,
        tris=np.array([[0, 1, 2]], dtype=np.int32),
        verts=np.zeros((4, 3), dtype=np.float32),
        # v0: Teethu -> Head; v1: Teethl -> Jaw; v2: Teethu + Head -> Head (sum); v3: Unknown -> fallback_bone
        weights=np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.4, 0.6, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        ),
        mat_indices=np.array(
            [
                [0, 0, 0, 0],
                [1, 0, 0, 0],
                [0, 2, 0, 0],
                [3, 0, 0, 0],
            ],
            dtype=np.uint8,
        ),
    )

    apply_skin_weights(
        obj,
        lod,
        bone_names=["Teethu", "Teethl", "Head", "Completely_Unknown_Bone"],
        skel_bone_lookup={"head": "Head", "jaw": "Jaw", "base": "Base"},
        fallback_bone="Base",
    )

    assert set(obj.vertex_groups.keys()) == {"Head", "Jaw", "Base"}
    assert obj.vertex_groups["Head"].weights[0] == pytest.approx(1.0)
    assert obj.vertex_groups["Jaw"].weights[1] == pytest.approx(1.0)
    assert obj.vertex_groups["Head"].weights[2] == pytest.approx(1.0)
    assert obj.vertex_groups["Base"].weights[3] == pytest.approx(1.0)


def test_build_blender_material_character_shaders_mocked(monkeypatch):
    class _FakeSocket:
        def __init__(self, name, stype="RGBA"):
            self.name = name
            self.type = stype
            self.default_value = None

    class _FakeNode:
        def __init__(self, bl_idname):
            self.bl_idname = bl_idname
            self.label = ""
            self.location = (0, 0)
            self.image = None
            self.operation = ""
            self.use_clamp = False
            self.interpolation_type = "LINEAR"
            self.clamp = False
            self.space = "TANGENT"
            self.data_type = "RGBA"
            self.blend_type = "MIX"
            self.clamp_factor = False
            self.clamp_result = False

            if bl_idname == "ShaderNodeBsdfPrincipled":
                self.inputs = {
                    k: _FakeSocket(k)
                    for k in (
                        "Base Color",
                        "Metallic",
                        "Roughness",
                        "Alpha",
                        "Specular Tint",
                        "Specular IOR Level",
                        "Normal",
                        "Emission Color",
                        "Emission Strength",
                        "Thin Wall",
                        "Transmission Weight",
                    )
                }
                self.outputs = {"BSDF": _FakeSocket("BSDF", "SHADER")}
            elif bl_idname == "ShaderNodeOutputMaterial":
                self.inputs = {"Surface": _FakeSocket("Surface", "SHADER")}
                self.outputs = {}
            elif bl_idname == "ShaderNodeTexImage":
                self.inputs = {}
                self.outputs = {"Color": _FakeSocket("Color"), "Alpha": _FakeSocket("Alpha", "VALUE")}
            elif bl_idname == "ShaderNodeSeparateColor":
                self.mode = "RGB"
                self.inputs = {"Color": _FakeSocket("Color")}
                self.outputs = {
                    "Red": _FakeSocket("Red", "VALUE"),
                    "Green": _FakeSocket("Green", "VALUE"),
                    "Blue": _FakeSocket("Blue", "VALUE"),
                }
            elif bl_idname == "ShaderNodeMix":
                self.inputs = [
                    _FakeSocket("Factor", "VALUE"),
                    _FakeSocket("Factor", "VECTOR"),
                    _FakeSocket("A", "VALUE"),
                    _FakeSocket("B", "VALUE"),
                    _FakeSocket("A", "VECTOR"),
                    _FakeSocket("B", "VECTOR"),
                    _FakeSocket("A", "RGBA"),
                    _FakeSocket("B", "RGBA"),
                ]
                self.outputs = [
                    _FakeSocket("Result", "VALUE"),
                    _FakeSocket("Result", "VECTOR"),
                    _FakeSocket("Result", "RGBA"),
                ]
            elif bl_idname == "ShaderNodeVectorMath":
                self.inputs = {0: _FakeSocket("Vector", "VECTOR"), 1: _FakeSocket("Vector", "VECTOR"), "Scale": _FakeSocket("Scale", "VALUE")}
                self.outputs = {0: _FakeSocket("Vector", "VECTOR")}
            elif bl_idname == "ShaderNodeRGBToBW":
                self.inputs = {"Color": _FakeSocket("Color")}
                self.outputs = {"Val": _FakeSocket("Val", "VALUE")}
            elif bl_idname == "ShaderNodeMapRange":
                self.inputs = {k: _FakeSocket(k, "VALUE") for k in ("From Min", "From Max", "To Min", "To Max", "Value")}
                self.outputs = {"Result": _FakeSocket("Result", "VALUE")}
            else:
                self.inputs = {0: _FakeSocket("0", "VALUE"), 1: _FakeSocket("1", "VALUE"), "Color": _FakeSocket("Color")}
                self.outputs = {0: _FakeSocket("0", "VALUE"), "Normal": _FakeSocket("Normal", "VECTOR")}

    class _FakeNodes(list):
        def new(self, bl_idname):
            n = _FakeNode(bl_idname)
            self.append(n)
            return n

    class _FakeLinks(list):
        def new(self, src, dst):
            self.append((src, dst))

    class _FakeMaterial(dict):
        def __init__(self, name):
            super().__init__()
            self.name = name
            self.use_nodes = False
            self.node_tree = types.SimpleNamespace(nodes=_FakeNodes(), links=_FakeLinks())

    class _FakeMatStore(dict):
        def new(self, name):
            m = _FakeMaterial(name)
            self[name] = m
            return m

    fake_mats = _FakeMatStore()
    fake_bpy = types.ModuleType("bpy")
    fake_bpy.data = types.SimpleNamespace(materials=fake_mats)
    monkeypatch.setitem(sys.modules, "bpy", fake_bpy)

    import STO_Blender.blender_io.material_builder as mb

    def _fake_load(_vfs, path, **_kw):
        if path.endswith("_e_opaque.wtex"):
            return {"sto_has_gloss_alpha": False, "sto_has_lumi_g": False, "sto_has_alpha_b": False}
        if path.endswith("_e_cutout.wtex"):
            return {"sto_has_gloss_alpha": False, "sto_has_lumi_g": False, "sto_has_alpha_b": True}
        if path.endswith("_e_glow.wtex"):
            return {"sto_has_gloss_alpha": False, "sto_has_lumi_g": True, "sto_has_alpha_b": False}
        return {"sto_has_gloss_alpha": False, "sto_has_lumi_g": False, "sto_has_alpha_b": False}

    monkeypatch.setattr(mb, "load_vfs_texture", _fake_load)
    dummy_vfs = object()

    # 1. Opaque uniform with _E (G=0, B=0): NO emission link, NO alpha link
    unif_set = MaterialTextureSet(
        material_name="Default",
        resolved_name="M_Uniformu_Tos_01",
        diffuse="u_d.wtex",
        specex_lumi_alpha="u_e_opaque.wtex",
        color_tint="u_c.wtex",
        shader_kind="character_master",
        is_transparent=False,
    )
    mat_unif = mb.build_blender_material(
        "Default",
        unif_set,
        dummy_vfs,
        tint_colors=((200, 150, 40, 255), (10, 10, 10, 255), (10, 10, 10, 255), (10, 10, 10, 255)),
    )
    bsdf_u = next(n for n in mat_unif.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    links_u = mat_unif.node_tree.links
    assert all(dst is not bsdf_u.inputs["Emission Color"] for _s, dst in links_u)
    assert all(dst is not bsdf_u.inputs["Emission Strength"] for _s, dst in links_u)
    assert all(dst is not bsdf_u.inputs["Alpha"] for _s, dst in links_u)
    assert any(dst is bsdf_u.inputs["Base Color"] for _s, dst in links_u)
    assert any(dst is bsdf_u.inputs["Roughness"] for _s, dst in links_u)

    # 2. Cutout badge with _E (B cutout): Alpha IS wired, Emission is NOT wired
    badge_set = MaterialTextureSet(
        material_name="Default",
        resolved_name="M_Badge_Tos_01",
        diffuse="b_d.wtex",
        specex_lumi_alpha="b_e_cutout.wtex",
        shader_kind="character_master",
        is_transparent=True,
    )
    mat_badge = mb.build_blender_material("Default", badge_set, dummy_vfs, tint_colors=((200, 150, 40, 255),))
    bsdf_b = next(n for n in mat_badge.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    links_b = mat_badge.node_tree.links
    assert any(dst is bsdf_b.inputs["Alpha"] for _s, dst in links_b)
    assert all(dst is not bsdf_b.inputs["Emission Color"] for _s, dst in links_b)

    # 3. Glowing Borg _E (G > 0.02): Emission Strength IS wired
    borg_set = MaterialTextureSet(
        material_name="Default",
        resolved_name="Borg_Eye_Mat",
        diffuse="borg_d.wtex",
        specex_lumi_alpha="borg_e_glow.wtex",
        shader_kind="character_master",
        is_transparent=False,
    )
    mat_borg = mb.build_blender_material("Default", borg_set, dummy_vfs)
    bsdf_g = next(n for n in mat_borg.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    links_g = mat_borg.node_tree.links
    assert any(dst is bsdf_g.inputs["Emission Strength"] for _s, dst in links_g)

    # 4. Different skin_color produces distinct material names (no cache collision across characters)
    skin_set = MaterialTextureSet(
        material_name="Default",
        resolved_name="Character_Skin_Body_01",
        diffuse="head_d.wtex",
        shader_kind="character_skin",
    )
    m_blue = mb.build_blender_material("Default", skin_set, dummy_vfs, skin_color=(98, 157, 201, 255))
    m_human = mb.build_blender_material("Default", skin_set, dummy_vfs, skin_color=(156, 135, 120, 255))
    assert m_blue is not m_human
    assert m_blue.name != m_human.name


def _synthetic_prop_catalog(groups):
    cat = StoPropCatalog.__new__(StoPropCatalog)
    cat._loaded = True
    cat._objlib_groups = {g.uid: g for g in groups}
    return cat


def _gd(uid, children=(), mesh=True, name=None):
    refs = [ObjlibChildRef(c, f"c{c}", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)) for c in children]
    return ObjlibGroupDef(
        uid=uid,
        name=name or f"G{uid}",
        scope="Test",
        tags="",
        children=refs,
        model_name=f"M{uid}" if mesh else "",
        mset_path=f"m{uid}.mset" if mesh else "",
    )


def _count_meshes(node):
    return (1 if node.mset_path else 0) + sum(_count_meshes(c) for c in node.children)


def test_collision_filter_keeps_collectors_and_collars():
    from STO_Blender.core.props import is_collision_or_helper_name as is_helper

    for real in (
        "_Tzenkethi_Space_Asteroid_Collector_Fed_01",
        "Tzenkethi_Asteroid_Collector_Full_Tank_01",
        "Dyson_Sphere_Waste_Collectior_Lrg_01",
        "_Ancient_Hurq_Player_Collect_Room_01",
        "_Stf_Bridge_Yorktown_Ceiling_Collar_01",
        "Geo_Vortex_Collapse_Version",
    ):
        assert not is_helper(real), real
    for helper in (
        "_Brg_Ship_Floor_Plate_04_Coll",
        "Coll_Wall",
        "_Tzenkethi_Dreadnaut_Ring_01_Coll",
        "Bridge_Spoke_02_Collision_Walls",
        "_Mu_Stairs_Collison",
        "_Risa_Ropebridge_Higher_01_Colll",
        "_X_Collector_Coll",
    ):
        assert is_helper(helper), helper


def test_helper_filter_keeps_drawn_geometry_without_collision():
    from STO_Blender.core.props import is_collision_or_helper_name as is_helper

    # Said to have no collision, or named like a volume: rooms and hulls that the game draws.
    for real in (
        "No_Coll",
        "Brg_Table_No_Coll",
        "Rope_No_Collsion",
        "No_Mapsnap_No_Coll",
        "Collision_Removal",
        "Room_Volume",
        "Delphic_Sphere_Interior_Platform_Spawn",
    ):
        assert not is_helper(real), real


def test_light_marker_models_are_helpers():
    from STO_Blender.core.props import is_collision_or_helper_name as is_helper

    # Light kits place the Lights.Mset marker meshes; the group is named after the light.
    assert is_helper("Gen_Weapons_Platform_Green_Ulight_01", "Omni_Light")
    assert is_helper("Some_Spot", "Spot_Light_ShadowsON")
    assert is_helper("Some_Light", "Vertex_Light")
    # The light fixture geometry itself stays.
    assert not is_helper("_Gen_Weapons_Platform_Ulight_01", "_Gen_Weapons_Platform_ULight_01")
    assert not is_helper("Omni_Light_Fixture_01", "Omni_Light_Fixture_01")


def test_objlib_tree_scale_tint_swaps_and_random_children():
    from STO_Blender.core.props import compose_swaps

    # Swaps chain from the inner group to the outer one, through placeholders too.
    assert compose_swaps({"white": "A"}, {"a": "B", "c": "D"}) == {"white": "B", "a": "B", "c": "D"}

    root, mid, leaf = _gd(1, [2, 3], mesh=False), _gd(2, [4], mesh=False), _gd(4)
    root.material_swaps = {"steel": "Gold"}
    root.texture_swaps = {"label_01": "Label_Qonos"}
    root.tint_hsv = (0.0, 1.0, 1.0)
    root.material_values = {"color1": (1.0, 0.0, 0.0, 1.0)}
    mid.material_swaps = {"default": "Steel"}
    mid.tint_hsv = (120.0, 1.0, 2.0)
    leaf.model_scale = (5.0, 5.0, 5.0)
    leaf.tint_offset_hsv = (120.0, 0.0, -1.0)
    editor_only = _gd(3)
    editor_only.hidden = True
    cat = _synthetic_prop_catalog([root, mid, leaf, editor_only])
    tree = cat.resolve_objlib_tree(1)
    assert _count_meshes(tree) == 1  # the hidden model is left out ...
    assert _count_meshes(cat.resolve_objlib_tree(1, skip_collision=False)) == 2  # ... unless asked for
    node = tree.children[0].children[0]
    assert node.material_swaps["default"] == "Gold" and node.material_swaps["steel"] == "Gold"
    assert node.model_scale == (5.0, 5.0, 5.0) and node.scale == (1.0, 1.0, 1.0)
    # The inner tint wins; an offset is added in HSV: (120 + 120, 1, 2 - 1) is blue.
    assert node.tint == pytest.approx((0.0, 0.0, 1.0))
    assert node.overrides.textures == (("label_01", "Label_Qonos"),)
    assert node.overrides.values == (("color1", (1.0, 0.0, 0.0, 1.0)),)

    # A RandomSelect group shows one child, the same one every time, and never an empty one.
    groups = [_gd(1, [2, 2, 2, 2], mesh=False), _gd(2, [10, 11, 12, 13], mesh=False)]
    groups[1].random_select = True
    groups += [_gd(10), _gd(11), _gd(12, [10]), _gd(13, mesh=False)]
    cat = _synthetic_prop_catalog(groups)
    stats = ObjlibTreeStats()
    tree = cat.resolve_objlib_tree(1, stats=stats)
    picks = [n.children[0].uid for n in tree.children]
    assert len(tree.children) == 4 and all(len(n.children) == 1 for n in tree.children)
    assert set(picks) <= {10, 11, 12} and stats.instances == _count_meshes(tree)
    assert picks == [n.children[0].uid for n in cat.resolve_objlib_tree(1).children]


def test_objlib_tree_instance_limit_reports_truncation():
    # Root (no mesh) -> 10 groups, each holding 1 mesh + 4 leaf meshes = 50 instances in all.
    groups = [_gd(1, children=range(10, 20), mesh=False)]
    for g in range(10, 20):
        leaves = [100 + g * 10 + k for k in range(4)]
        groups.append(_gd(g, children=leaves))
        groups.extend(_gd(leaf) for leaf in leaves)
    cat = _synthetic_prop_catalog(groups)

    stats = ObjlibTreeStats()
    tree = cat.resolve_objlib_tree(1, max_instances=0, stats=stats)
    assert _count_meshes(tree) == 50
    assert stats.instances == 50 and not stats.truncated and stats.summary() == ""

    stats = ObjlibTreeStats()
    tree = cat.resolve_objlib_tree(1, max_instances=12, stats=stats)
    assert _count_meshes(tree) == 12 == stats.instances
    assert stats.truncated
    assert stats.instances + stats.skipped_by_instance_limit == 50
    assert "12 of ~50" in stats.summary()


def test_objlib_tree_depth_limit_and_cycles():
    # Chain 1 -> 2 -> 3 -> 4 -> 5, and 5 points back at 1 (a cycle).
    groups = [_gd(1, [2]), _gd(2, [3]), _gd(3, [4]), _gd(4, [5]), _gd(5, [1])]
    cat = _synthetic_prop_catalog(groups)

    stats = ObjlibTreeStats()
    tree = cat.resolve_objlib_tree(1, max_depth=0, stats=stats)
    assert _count_meshes(tree) == 5
    assert stats.cycles_skipped == 1 and not stats.truncated and stats.deepest_level == 4

    stats = ObjlibTreeStats()
    tree = cat.resolve_objlib_tree(1, max_depth=2, stats=stats)
    assert _count_meshes(tree) == 3
    assert stats.skipped_by_depth_limit == 1 and stats.truncated
    assert "depth limit 2" in stats.summary()


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_largest_live_prefab_expands_fully_by_default():
    vfs = StoVfs(PIGGS_DIR)
    try:
        pcat = StoPropCatalog(vfs, StoMaterialResolver(vfs), StoModelHeaders(vfs))
        pcat.ensure_loaded()
        biggest = max((p for p in pcat.props if p.source == "objlib"), key=lambda p: p.mesh_count)
        assert biggest.mesh_count > 3000  # used to be cut off silently at 3,000

        stats = ObjlibTreeStats()
        tree = pcat.resolve_objlib_tree(biggest.uid, stats=stats)
        assert not stats.truncated
        assert _count_meshes(tree) == stats.instances == biggest.mesh_count

        stats = ObjlibTreeStats()
        pcat.resolve_objlib_tree(biggest.uid, max_instances=3000, stats=stats)
        assert stats.truncated and stats.instances == 3000
        assert stats.instances + stats.skipped_by_instance_limit == biggest.mesh_count
    finally:
        vfs.close()


@pytest.mark.skipif(PIGGS_DIR is None, reason="STO Live piggs directory not present")
def test_objlib_child_refs_named_in_first_string_keep_their_transforms():
    # Orbitalplatform_Romulan_Xl_02_53& names its children in the first of the two strings
    # before the transform; reading the name at a fixed offset dropped every placement.
    vfs = StoVfs(PIGGS_DIR)
    try:
        pcat = StoPropCatalog(vfs, StoMaterialResolver(vfs), StoModelHeaders(vfs))
        pcat.ensure_loaded()
        hits = [p for p in pcat.search_props("Orbitalplatform_Romulan_Xl_02_53&", category="PREFABS")]
        assert hits
        gd = pcat._objlib_groups[hits[0].uid]
        assert len(gd.children) == 5
        for ch in gd.children:
            assert ch.name.startswith(("Gen_Weapons_Platform_Ulight_01", "_Gen_Space_Weaponplatform_Prop_Sm_02"))
            assert ch.scale == pytest.approx((1.0, 1.0, 1.0))
        assert len({tuple(round(v, 3) for v in ch.pos) for ch in gd.children}) == 5
    finally:
        vfs.close()
