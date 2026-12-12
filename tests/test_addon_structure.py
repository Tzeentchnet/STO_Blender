"""Addon manifest, Python syntax, and mocked Blender 5.2 builder pipeline tests."""

from __future__ import annotations

import py_compile
import struct
import sys
import tomllib
import types
from pathlib import Path

import numpy as np

from STO_Blender.core.mset import MsetLod, SubObject
from STO_Blender.core.wtex import DecodedTexture

ROOT = Path(__file__).resolve().parents[1]


def test_blender_manifest_valid():
    manifest_path = ROOT / "blender_manifest.toml"
    assert manifest_path.is_file()
    with open(manifest_path, "rb") as f:
        data = tomllib.load(f)
    assert data["schema_version"] == "1.0.0"
    assert data["type"] == "add-on"
    assert data["blender_version_min"] >= "5.2.0"
    assert data["id"] == "sto_importer"


def test_all_python_files_compile():
    for py_file in ROOT.rglob("*.py"):
        py_compile.compile(str(py_file), doraise=True)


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

    def get(self, name):
        for it in self._items:
            if getattr(it, "name", None) == name:
                return it
        return None

    def append(self, obj):
        self._items.append(obj)

    def remove(self, obj):
        self._items.remove(obj)

    def foreach_set(self, attr, arr):
        self._attrs[attr] = np.array(arr, copy=True)

    def __iter__(self):
        return iter(self._items)

    def __len__(self):
        return len(self._items)


class _FakePixels:
    def __init__(self):
        self.data = None

    def foreach_set(self, arr):
        self.data = np.array(arr, copy=True)


class _FakeColorspaceSettings:
    def __init__(self, img):
        self._img = img
        self._name = "sRGB"

    @property
    def name(self):
        return self._name

    @name.setter
    def name(self, value):
        self._name = value
        if self._img.pixels.data is not None and not self._img.packed:
            buf = np.zeros_like(self._img.pixels.data).reshape(-1, 4)
            buf[:, 3] = 1.0
            self._img.pixels.data = buf.ravel()
            self._img.was_wiped = True


class _FakeImage:
    def __init__(self, name, width=0, height=0, **_kw):
        self.name = name
        self.size = [width, height]
        self._meta = {}
        self.pixels = _FakePixels()
        self.packed = False
        self.was_wiped = False
        self.colorspace_settings = _FakeColorspaceSettings(self)
        self.alpha_mode = "STRAIGHT"
        self.file_format = "TARGA"

    def __setitem__(self, k, v):
        self._meta[k] = v

    def get(self, k, default=None):
        return self._meta.get(k, default)

    def update(self):
        pass

    def pack(self):
        if not self.was_wiped:
            self.packed = True


class _FakeSocket:
    def __init__(self, name):
        self.name = name
        self.default_value = None


class _FakeSocketCollection(dict):
    def __init__(self, sockets):
        super().__init__()
        self._list = list(sockets)
        for s in self._list:
            self.setdefault(s.name, s)

    def __getitem__(self, key):
        if isinstance(key, int):
            return self._list[key]
        return super().__getitem__(key)


class _FakeNode:
    def __init__(self, ntype):
        self.type = ntype
        self.location = (0, 0)
        self.label = ""
        self.image = None
        self.space = "TANGENT"
        self.operation = "ADD"
        self.use_clamp = False
        self.interpolation_type = "LINEAR"
        self.clamp = True
        self.data_type = "FLOAT"
        self.blend_type = "MIX"

        if ntype == "ShaderNodeMath":
            self.inputs = _FakeSocketCollection([_FakeSocket("Value"), _FakeSocket("Value")])
            self.outputs = _FakeSocketCollection([_FakeSocket("Value")])
        elif ntype == "ShaderNodeMapRange":
            self.inputs = _FakeSocketCollection([
                _FakeSocket("Value"),
                _FakeSocket("From Min"),
                _FakeSocket("From Max"),
                _FakeSocket("To Min"),
                _FakeSocket("To Max"),
            ])
            self.outputs = _FakeSocketCollection([_FakeSocket("Result")])
        elif ntype == "ShaderNodeRGBToBW":
            self.inputs = _FakeSocketCollection([_FakeSocket("Color")])
            self.outputs = _FakeSocketCollection([_FakeSocket("Val")])
        elif ntype == "ShaderNodeMix":
            self.inputs = _FakeSocketCollection([_FakeSocket("Factor"), _FakeSocket("A"), _FakeSocket("B")])
            self.outputs = _FakeSocketCollection([_FakeSocket("Result")])
        else:
            self.inputs = _FakeSocketCollection([
                _FakeSocket("Surface"),
                _FakeSocket("Base Color"),
                _FakeSocket("Metallic"),
                _FakeSocket("Roughness"),
                _FakeSocket("Normal"),
                _FakeSocket("Color"),
                _FakeSocket("Alpha"),
                _FakeSocket("Thin Wall"),
                _FakeSocket("Transmission Weight"),
                _FakeSocket("Specular IOR Level"),
                _FakeSocket("Specular Tint"),
                _FakeSocket("Emission Color"),
                _FakeSocket("Emission Strength"),
            ])
            self.outputs = _FakeSocketCollection([
                _FakeSocket("BSDF"),
                _FakeSocket("Color"),
                _FakeSocket("Alpha"),
                _FakeSocket("Normal"),
            ])


class _FakeNodeTree:
    def __init__(self):
        self.nodes = _FakeNodeList()
        self.links = _FakeLinkList()


class _FakeNodeList(list):
    def new(self, ntype):
        n = _FakeNode(ntype)
        self.append(n)
        return n


class _FakeLinkList(list):
    def new(self, src, dst):
        self.append((src, dst))


class _FakeMaterial:
    def __init__(self, name):
        self.name = name
        self.use_nodes = False
        self.node_tree = _FakeNodeTree()
        self._meta = {}

    def __setitem__(self, k, v):
        self._meta[k] = v

    def get(self, k, default=None):
        return self._meta.get(k, default)


class _FakeUVLayer:
    def __init__(self, name):
        self.name = name
        self.data = _FakeCollectionProp()


class _FakeMesh:
    def __init__(self, name):
        self.name = name
        self.vertices = _FakeCollectionProp()
        self.loops = _FakeCollectionProp()
        self.polygons = _FakeCollectionProp()
        self.materials = _FakeCollectionProp(_FakeMaterial)
        self.uv_layers = _FakeCollectionProp(_FakeUVLayer)
        self.color_attributes = _FakeCollectionProp(lambda n: types.SimpleNamespace(name=n, data=_FakeCollectionProp()))
        self.custom_normals = None

    def update(self, **_kw):
        pass

    def validate(self, **_kw):
        pass

    def normals_split_custom_set_from_vertices(self, norms):
        self.custom_normals = np.array(norms, copy=True)


def test_blender_52_mocked_mesh_texture_material_pipeline(monkeypatch):
    fake_bpy = types.ModuleType("bpy")
    meshes_col = _FakeCollectionProp(_FakeMesh)
    images_col = _FakeCollectionProp(_FakeImage)
    mats_col = _FakeCollectionProp(_FakeMaterial)
    fake_bpy.data = types.SimpleNamespace(
        meshes=meshes_col,
        images=images_col,
        materials=mats_col,
    )

    # Mock Blender 5.2 imbuf.new + ImBuf.with_buffer
    class _FakeImBuf:
        def __init__(self, size):
            self._buf = np.zeros((size[1], size[0], 4), dtype=np.float32)

        def with_buffer(self, write=False):
            buf = self._buf
            class _Ctx:
                def __enter__(self_inner):
                    return memoryview(buf)
                def __exit__(self_inner, *_a):
                    pass
            return _Ctx()

    fake_imbuf = types.ModuleType("imbuf")
    fake_imbuf.new = lambda size: _FakeImBuf(size)
    fake_imbuf.types = types.SimpleNamespace(ImBuf=_FakeImBuf)

    monkeypatch.setitem(sys.modules, "bpy", fake_bpy)
    monkeypatch.setitem(sys.modules, "imbuf", fake_imbuf)

    from STO_Blender.blender_io.material_builder import _STO_MATERIAL_VERSION, build_blender_material
    from STO_Blender.blender_io.mesh_builder import build_blender_mesh
    from STO_Blender.blender_io.texture_loader import create_blender_image
    from STO_Blender.core.materials import MaterialTextureSet

    # 1. Mesh builder test
    lod = MsetLod(
        lod_index=0,
        vert_count=3,
        tri_count=1,
        tris=np.array([[0, 1, 2]], dtype=np.int32),
        verts=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
        norms=np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]], dtype=np.float32),
        uv0=np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32),
        colors=np.ones((3, 4), dtype=np.float32),
        subobjects=[SubObject(material_index=0, tri_count=1, tri_start=0)],
        materials=["Ship_Fed_Nacelle_Glass_26c"],
    )
    mesh = build_blender_mesh(lod, "TestSaucer", scale=1.0)
    assert len(mesh.vertices) == 3
    assert len(mesh.polygons) == 1
    assert mesh.custom_normals is not None

    # 2. Direct in-memory Blender 5.2 texture loader test (opaque -> CHANNEL_PACKED, PNG pack, colorspace before pixels)
    rgba = np.zeros((8, 8, 4), dtype=np.float32)
    rgba[:, :, 0] = 0.5
    rgba[:, :, 3] = 0.0
    tex = DecodedTexture(name="TestTex", width=8, height=8, rgba=rgba, dds_bytes=b"", format_name="CRN:DXT5")
    img = create_blender_image(tex, colorspace="sRGB", use_alpha=False, pack_into_blend=True)
    assert img.get("sto_image_version") == 4
    assert img.packed is True
    assert img.was_wiped is False
    assert img.file_format == "PNG"
    assert img.alpha_mode == "CHANNEL_PACKED"
    assert img.pixels.data is not None and img.pixels.data.shape == (8 * 8 * 4,)
    assert np.isclose(img.pixels.data.reshape(-1, 4)[:, 0].mean(), 0.5)

    # Non-Color packed image also preserves pixel buffer across colorspace + pack
    rgba_nc = np.zeros((4, 4, 4), dtype=np.float32)
    rgba_nc[:, :, 1] = 0.75
    rgba_nc[:, :, 3] = 0.25
    tex_nc = DecodedTexture(name="TestTexNC", width=4, height=4, rgba=rgba_nc, dds_bytes=b"", format_name="CRN:DXT5")
    img_nc = create_blender_image(tex_nc, colorspace="Non-Color", use_alpha=False, pack_into_blend=True)
    assert img_nc.get("sto_image_version") == 4
    assert img_nc.colorspace_settings.name == "Non-Color"
    assert img_nc.packed is True
    assert img_nc.was_wiped is False
    assert np.isclose(img_nc.pixels.data.reshape(-1, 4)[:, 1].mean(), 0.75)

    # DDS bytes without pixels: Blender's native loader is tried first. The fake Image cannot
    # pack bytes, like Blender with a DDS it cannot read, so the NumPy decoder + PNG path is used.
    from STO_Blender.core.wtex import decode_texture_bytes as _decode

    blk = struct.pack("<HHI", 0xF800, 0xF800, 0)  # one solid red DXT1 block
    hdr = bytearray(128)
    hdr[:4] = b"DDS "
    struct.pack_into("<2I", hdr, 12, 4, 4)
    struct.pack_into("<I", hdr, 80, 4)
    hdr[84:88] = b"DXT1"
    tex_dds = _decode(bytes(hdr) + blk, name="Red_D", source_path="Red_D.wtex", decode_pixels=False)
    assert tex_dds.rgba is None
    img_dds = create_blender_image(tex_dds, colorspace="sRGB")
    assert img_dds.packed is True and img_dds.file_format == "PNG"
    assert len(images_col) == len(set(map(id, images_col)))  # the failed native image was removed
    assert all(i.name != "Red_D" or i is img_dds for i in images_col)
    assert np.allclose(img_dds.pixels.data.reshape(-1, 4)[:, :3].mean(0), (1, 0, 0))

    # 3. Material builder test: Glass enables Thin Wall, Winpods does NOT
    mat_glass = build_blender_material("Ship_Fed_Nacelle_Glass_26c", None)
    bsdf_glass = next(n for n in mat_glass.node_tree.nodes if n.type == "ShaderNodeBsdfPrincipled")
    assert bsdf_glass.inputs["Thin Wall"].default_value is True
    assert bsdf_glass.inputs["Transmission Weight"].default_value == 0.25

    mat_winpod = build_blender_material("Ship_Fed_Winpods_Typeodyssey", None)
    bsdf_winpod = next(n for n in mat_winpod.node_tree.nodes if n.type == "ShaderNodeBsdfPrincipled")
    assert bsdf_winpod.inputs["Thin Wall"].default_value is None
    assert bsdf_winpod.inputs["Transmission Weight"].default_value is None

    # 4. Opaque material must never link Alpha even when extra _M mask exists
    class _FakeVfs:
        def read_bytes(self, _p):
            raise RuntimeError("unused")

    tset_opaque = MaterialTextureSet(
        material_name="Default",
        resolved_name="M_Tzenkethi_Chestgear_Mat_01",
        is_transparent=False,
    )
    mat_tzen = build_blender_material("Default", tset_opaque, _FakeVfs())
    assert mat_tzen.name == "M_Tzenkethi_Chestgear_Mat_01"
    bsdf_tzen = next(n for n in mat_tzen.node_tree.nodes if n.type == "ShaderNodeBsdfPrincipled")
    assert all(dst != bsdf_tzen.inputs["Alpha"] for _src, dst in mat_tzen.node_tree.links)

    # 5. Blinn-Phong hull material (like Ship_Mat_Bau_Baud1_Type1) keeps _D on Base Color, Metallic=0, _S on Specular Tint, and inverted ascending Roughness
    tset_bau = MaterialTextureSet(
        material_name="Ship_Mat_Bau_Baud1_Type1",
        resolved_name="Ship_Mat_Bau_Baud1_Type1",
        diffuse="Ship_Mat_Bau_Baud1_Type1_D.Htex",
        specular="Ship_Mat_Bau_Baud1_Type1_S.Htex",
    )
    img_d = create_blender_image(
        DecodedTexture(name="Bau_D", width=4, height=4, rgba=np.full((4, 4, 4), 0.04, dtype=np.float32), dds_bytes=b"", format_name="DDS:DXT5", source_path="Ship_Mat_Bau_Baud1_Type1_D.Htex"),
        colorspace="sRGB",
        pack_into_blend=False,
    )
    img_s = create_blender_image(
        DecodedTexture(name="Bau_S", width=4, height=4, rgba=np.full((4, 4, 4), 0.5, dtype=np.float32), dds_bytes=b"", format_name="DDS:DXT5", source_path="Ship_Mat_Bau_Baud1_Type1_S.Htex"),
        colorspace="Non-Color",
        pack_into_blend=False,
    )
    bau_cache = {
        ("ship_mat_bau_baud1_type1_d.htex", "sRGB", False): img_d,
        ("ship_mat_bau_baud1_type1_s.htex", "Non-Color", False): img_s,
    }
    mat_bau = build_blender_material("Ship_Mat_Bau_Baud1_Type1", tset_bau, _FakeVfs(), tex_cache=bau_cache)
    assert mat_bau.get("sto_material_version") == _STO_MATERIAL_VERSION
    bsdf_bau = next(n for n in mat_bau.node_tree.nodes if n.type == "ShaderNodeBsdfPrincipled")
    linked_dsts = {dst for _src, dst in mat_bau.node_tree.links}
    assert bsdf_bau.inputs["Base Color"] in linked_dsts
    assert bsdf_bau.inputs["Metallic"] not in linked_dsts
    assert bsdf_bau.inputs["Metallic"].default_value == 0.0
    assert bsdf_bau.inputs["Specular Tint"] in linked_dsts
    assert bsdf_bau.inputs["Specular IOR Level"] not in linked_dsts
    assert bsdf_bau.inputs["Specular IOR Level"].default_value == 0.65
    assert bsdf_bau.inputs["Roughness"] in linked_dsts
    assert not any(n.type == "ShaderNodeMix" for n in mat_bau.node_tree.nodes)
    assert img_s.get("sto_has_gloss_alpha") is True
    tex_d_node = next(n for n in mat_bau.node_tree.nodes if n.type == "ShaderNodeTexImage" and n.label == "Diffuse")
    tex_s_node = next(n for n in mat_bau.node_tree.nodes if n.type == "ShaderNodeTexImage" and n.label == "Specular")
    assert (tex_d_node.outputs["Color"], bsdf_bau.inputs["Base Color"]) in mat_bau.node_tree.links
    assert not any(n.type == "ShaderNodeMath" and n.operation == "MAXIMUM" for n in mat_bau.node_tree.nodes)
    sub_node = next(n for n in mat_bau.node_tree.nodes if n.type == "ShaderNodeMath" and n.operation == "SUBTRACT")
    assert (tex_s_node.outputs["Alpha"], sub_node.inputs[1]) in mat_bau.node_tree.links
    mr_node = next(n for n in mat_bau.node_tree.nodes if n.type == "ShaderNodeMapRange")
    assert mr_node.inputs["To Min"].default_value < mr_node.inputs["To Max"].default_value
    assert mr_node.inputs["To Min"].default_value == 0.22
    assert mr_node.inputs["To Max"].default_value == 0.85

    # 6. Opaque _S (sto_has_gloss_alpha == False) falls back to ShaderNodeRGBToBW -> SUBTRACT -> MapRange -> Roughness
    opaque_s_rgba = np.ones((4, 4, 4), dtype=np.float32)
    opaque_s_rgba[:, :, :3] = 0.25
    img_s_opaque = create_blender_image(
        DecodedTexture(name="Opaque_S", width=4, height=4, rgba=opaque_s_rgba, dds_bytes=b"", format_name="DDS:DXT1", source_path="Ship_Opaque_S.Htex"),
        colorspace="Non-Color",
        pack_into_blend=False,
    )
    assert img_s_opaque.get("sto_has_gloss_alpha") is False
    tset_opaque_s = MaterialTextureSet(
        material_name="Ship_Opaque_Mat",
        resolved_name="Ship_Opaque_Mat",
        diffuse="Ship_Mat_Bau_Baud1_Type1_D.Htex",
        specular="Ship_Opaque_S.Htex",
    )
    opaque_cache = {
        ("ship_mat_bau_baud1_type1_d.htex", "sRGB", False): img_d,
        ("ship_opaque_s.htex", "Non-Color", False): img_s_opaque,
    }
    mat_op = build_blender_material("Ship_Opaque_Mat", tset_opaque_s, _FakeVfs(), tex_cache=opaque_cache)
    rgb2bw = next(n for n in mat_op.node_tree.nodes if n.type == "ShaderNodeRGBToBW")
    sub_op = next(n for n in mat_op.node_tree.nodes if n.type == "ShaderNodeMath" and n.operation == "SUBTRACT")
    assert (rgb2bw.outputs["Val"], sub_op.inputs[1]) in mat_op.node_tree.links

    # 7. Winpod/decal material with cutout alpha wires Diffuse.Alpha -> BSDF.Alpha with STRAIGHT alpha_mode
    win_rgba = np.zeros((4, 4, 4), dtype=np.float32)
    win_rgba[0, 0, :] = (1.0, 0.9, 0.7, 1.0)
    img_win_d = create_blender_image(
        DecodedTexture(
            name="Win_D",
            width=4,
            height=4,
            rgba=win_rgba,
            dds_bytes=b"",
            format_name="DDS:DXT5",
            source_path="Ship_Rmn_Rb1_WinPods_Type1.wtex",
        ),
        colorspace="sRGB",
        use_alpha=True,
        pack_into_blend=False,
    )
    assert img_win_d.alpha_mode == "STRAIGHT"
    assert img_d.alpha_mode == "CHANNEL_PACKED"

    tset_win = MaterialTextureSet(
        material_name="Ship_Rmn_Winpods_Type1",
        resolved_name="Ship_Rmn_Winpods_Type1",
        diffuse="Ship_Rmn_Rb1_WinPods_Type1.wtex",
        is_transparent=True,
    )
    win_cache = {("ship_rmn_rb1_winpods_type1.wtex", "sRGB", True): img_win_d}
    mat_win = build_blender_material("Ship_Rmn_Winpods_Type1", tset_win, _FakeVfs(), tex_cache=win_cache)
    bsdf_win = next(n for n in mat_win.node_tree.nodes if n.type == "ShaderNodeBsdfPrincipled")
    tex_win_d = next(n for n in mat_win.node_tree.nodes if n.type == "ShaderNodeTexImage" and n.label == "Diffuse")
    assert (tex_win_d.outputs["Alpha"], bsdf_win.inputs["Alpha"]) in mat_win.node_tree.links
    assert all(dst != bsdf_bau.inputs["Alpha"] for _src, dst in mat_bau.node_tree.links)


def test_addon_ui_register_unregister_mocked(monkeypatch):
    registered = []

    class _DummyBase:
        pass

    class _DummyImportHelper:
        pass

    fake_bpy = types.ModuleType("bpy")
    fake_bpy.__path__ = []
    fake_bpy_props = types.ModuleType("bpy.props")
    for pname in (
        "BoolProperty",
        "CollectionProperty",
        "EnumProperty",
        "FloatProperty",
        "IntProperty",
        "PointerProperty",
        "StringProperty",
    ):
        setattr(fake_bpy_props, pname, lambda **_k: (pname, _k))
    fake_bpy.props = fake_bpy_props

    class _FakeMenu:
        def __init__(self):
            self.funcs = []
        def append(self, fn):
            self.funcs.append(fn)
        def remove(self, fn):
            self.funcs.remove(fn)

    class _FakeScene:
        pass

    fake_bpy_types = types.ModuleType("bpy.types")
    fake_bpy_types.AddonPreferences = _DummyBase
    fake_bpy_types.Operator = _DummyBase
    fake_bpy_types.Panel = _DummyBase
    fake_bpy_types.PropertyGroup = _DummyBase
    fake_bpy_types.UIList = _DummyBase
    fake_bpy_types.TOPBAR_MT_file_import = _FakeMenu()
    fake_bpy_types.Scene = _FakeScene
    fake_bpy.types = fake_bpy_types
    fake_bpy.utils = types.SimpleNamespace(
        register_class=lambda cls: registered.append(cls),
        unregister_class=lambda cls: registered.remove(cls),
    )

    fake_extras = types.ModuleType("bpy_extras")
    fake_extras.__path__ = []
    fake_io_utils = types.ModuleType("bpy_extras.io_utils")
    fake_io_utils.ImportHelper = _DummyImportHelper
    fake_io_utils.ExportHelper = _DummyImportHelper
    fake_extras.io_utils = fake_io_utils
    fake_mathutils = types.ModuleType("mathutils")

    monkeypatch.setitem(sys.modules, "bpy", fake_bpy)
    monkeypatch.setitem(sys.modules, "bpy.props", fake_bpy_props)
    monkeypatch.setitem(sys.modules, "bpy.types", fake_bpy_types)
    monkeypatch.setitem(sys.modules, "bpy_extras", fake_extras)
    monkeypatch.setitem(sys.modules, "bpy_extras.io_utils", fake_io_utils)
    monkeypatch.setitem(sys.modules, "mathutils", fake_mathutils)

    import STO_Blender
    STO_Blender.register()
    assert len(registered) == 28
    assert STO_Blender.ui.operators.STO_OT_import_zone in registered
    assert STO_Blender.ui.operators.STO_OT_set_ship_skin in registered
    assert STO_Blender.ui.operators.STO_OT_cycle_ship_skin in registered
    assert STO_Blender.ui.panels.STO_PT_ship_skin in registered
    assert STO_Blender.ui.operators.STO_OT_set_vanity_shield in registered
    assert STO_Blender.ui.operators.STO_OT_cycle_vanity_shield in registered
    assert STO_Blender.ui.operators.STO_OT_export_vanity_preview in registered
    assert STO_Blender.ui.operators.STO_OT_verify_archives in registered
    assert STO_Blender.ui.operators.STO_OT_clear_index_cache in registered
    assert "use_index_cache" in STO_Blender.ui.preferences.StoImporterPreferences.__annotations__
    assert "zone_layers" in STO_Blender.ui.panels.StoImporterSceneProps.__annotations__
    assert hasattr(fake_bpy.types.Scene, "sto_importer")
    assert "anim_count" in STO_Blender.ui.panels.StoBrowserItem.__annotations__
    assert "only_animated_ships" in STO_Blender.ui.panels.StoImporterSceneProps.__annotations__
    assert "character_category" in STO_Blender.ui.panels.StoImporterSceneProps.__annotations__
    assert "prop_category" in STO_Blender.ui.panels.StoImporterSceneProps.__annotations__
    assert "skip_collision_meshes" in STO_Blender.ui.panels.StoImporterSceneProps.__annotations__
    assert "max_character_anims" in STO_Blender.ui.panels.StoImporterSceneProps.__annotations__
    assert STO_Blender.ui.preferences.StoImporterPreferences.bl_idname == "STO_Blender"
    STO_Blender.unregister()
    assert len(registered) == 0
