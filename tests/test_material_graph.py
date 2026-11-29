"""Shader-template graphs: synthetic parser tests plus live checks against Materials.Bin."""

from __future__ import annotations

import pytest

from STO_Blender.core.hogg import StoVfs, autodetect_piggs_dir
from STO_Blender.core.material_db import (
    GFX_DECAL,
    GFX_NO_TINT,
    GFX_TRANSPARENT,
    GRAPH_HANDLES_COLOR_TINT,
    GRAPH_NO_ALPHA_CUTOUT,
    GraphOp,
    MaterialDatabase,
    MaterialGraph,
    parse_op_def,
)

PIGGS_DIR = autodetect_piggs_dir()

_OP_TEXT = """
OperationDef
	Name "TexScrollScale" // Name of the operation
	Input: A, "First parameter"
	Input
		Name ScrollRate
		Description "Rate of scrolling, in texture tiles per tick"
		Float 2
		Default
			Floats 0.1 0.1
		EndDefault
	EndInput
	Input
		Name TexCoord
		Float 2
		Type TexCoord
		Default
			Type TexCoord0
		EndDefault
	EndInput
	Input
		Name NormalMap
		Type TextureNormal
		Default
			Strings "default_dxt5nm_N"
		EndDefault
	EndInput
	Output
		Name Result
		Float 2
	EndOutput
EndOperationDef
"""


def test_parse_op_def():
    od = parse_op_def(_OP_TEXT)
    assert od is not None and od.name == "TexScrollScale"
    assert od.inputs["a"].count == 4 and od.inputs["a"].default == ()
    assert od.inputs["scrollrate"].count == 2 and od.inputs["scrollrate"].default == (0.1, 0.1)
    assert od.inputs["texcoord"].kind == "TexCoord" and od.inputs["texcoord"].default_type == "TexCoord0"
    assert od.inputs["normalmap"].default_strings == ("default_dxt5nm_N",)
    assert od.outputs["result"] == ("Result", 2)


def test_graph_op_value_precedence():
    od = parse_op_def(_OP_TEXT)
    op = GraphOp(name="Scroll", op_type="texscrollscale", defn=od)
    assert op.value("ScrollRate", 2) == (0.1, 0.1)  # .op default
    op.values["scrollrate"] = (0.0, -0.02)  # material (or fixed input) value
    assert op.value("ScrollRate", 4) == (0.0, -0.02, 0.0, 0.0)
    assert op.texture("NormalMap") == "default_dxt5nm_N"
    op.textures["normalmap"] = "Rock_N"
    assert op.texture("normalmap") == "Rock_N"


def test_time_gradient_matches_client_logic():
    from STO_Blender.blender_io.shader_graph_builder import evaluate_time_gradient as ev

    night = (18.0, 19.0, 5.0, 6.0, 0.0, 1.0)  # the common gradient: on from 18-19 h to 5-6 h
    assert ev(0.0, *night) == 1.0 and ev(12.0, *night) == 0.0
    assert ev(18.5, *night) == 0.5 and ev(5.25, *night) == 0.75
    day = (6.0, 7.0, 17.0, 18.0, 2.0, 4.0)
    assert ev(12.0, *day) == 4.0 and ev(0.0, *day) == 2.0 and ev(6.5, *day) == 3.0
    wrap = (23.0, 1.0, 4.0, 6.0, 0.0, 1.0)  # StartFade before Start wraps past midnight
    assert ev(0.0, *wrap) == 0.5 and ev(23.5, *wrap) == 0.25


def test_time_gradient_driver_expression():
    from STO_Blender.blender_io.shader_graph_builder import evaluate_time_gradient as ev
    from STO_Blender.blender_io.shader_graph_builder import time_gradient_expression as ex

    for params in [
        (18.0, 19.0, 5.0, 6.0, 0.0, 1.0),
        (6.0, 7.0, 17.0, 18.0, 2.0, 4.0),
        (23.0, 1.0, 4.0, 6.0, 0.0, 1.0),
        (19.7015, 19.3433, 8.0597, 11.8209, 3.92537, 0.47761),
        (0.0, 0.0, 24.0, 24.0, 0.0, 1.0),
        (0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
    ]:
        expr = ex(*params)
        assert len(expr) <= 255 and " and " not in expr and " or " not in expr
        for i in range(0, 193):
            tod = i / 8.0
            assert abs(float(eval(expr, {"t": tod})) - ev(tod, *params)) < 1e-3, (params, tod)


def test_material_graph_alpha_modes():
    g = MaterialGraph(material="m", template="t", ops={}, output="")
    assert g.alpha_cutout and not g.alpha_blended
    g.graph_flags = GRAPH_NO_ALPHA_CUTOUT
    assert not g.alpha_cutout and not g.alpha_blended  # opaque
    g.gfx_flags = GFX_DECAL  # e.g. ship window pods: soft alpha despite NoAlphaCutout
    assert g.alpha_blended and g.decal
    g.gfx_flags = GFX_TRANSPARENT
    assert g.alpha_blended and not g.decal


def test_material_graph_engine_tint():
    # applyVertexColorTint: templates that do not tint themselves are tinted by Color0
    g = MaterialGraph(material="m", template="t", ops={}, output="")
    assert g.engine_tint
    g.graph_flags = GRAPH_HANDLES_COLOR_TINT
    assert not g.engine_tint
    g.graph_flags = 0
    g.gfx_flags = GFX_NO_TINT
    assert not g.engine_tint


# ---------------------------------------------------------------------------------------------
# Live install
# ---------------------------------------------------------------------------------------------

live = pytest.mark.skipif(PIGGS_DIR is None, reason="STO install not found")


@pytest.fixture(scope="module")
def db():
    return MaterialDatabase(StoVfs(PIGGS_DIR))


@live
def test_all_templates_decode(db):
    names = db.template_names()
    assert len(names) > 500
    assert all(db.template(n) is not None for n in names)
    assert db.decode_errors == 0


@live
def test_material_records_decode(db):
    mb = db.materials_bin
    names = mb.all_names()
    bad = sum(1 for n in names if db.material_record(n) is None)
    assert bad <= max(5, len(names) // 1000)  # 19,869 of 19,871 at the time of writing


@live
def test_op_defs_cover_templates(db):
    defs = db.op_defs
    missing = set()
    for n in db.template_names():
        for o in db.template(n)["ShaderGraph"].get("Operation") or ():
            if o and (o.get("OperationType") or "").lower() not in defs:
                missing.add(o.get("OperationType"))
    assert not missing


@live
def test_material_graph_values(db):
    g = db.resolve_graph("Ship_633_Type1")
    assert g is not None and g.template == "Ship_Master_Template_Nx_Gloss_01"
    out = g.output_op
    assert out is not None and "litcolor" in out.edges
    assert g.ops["diffusemap"].textures["texture"] == "Ship_633_Type1_D"
    assert g.ops["lumi_multiply"].value("B", 3) == (6.0, 6.0, 6.0)
    assert g.ops["normallmap"].value("IsDXT5nm", 1) == (1.0,)


@live
def test_costume_material_wins_over_same_named_material(db):
    # The CMAT names the material the game draws; a Materials.Bin record of the same name exists too.
    g = db.resolve_graph("Ship_Fed_Gc_Type1a")
    assert g is not None and g.template == "Ship_Master_Template_Nx_01"


@live
def test_costume_texture_swaps(db):
    swaps = db.texture_swaps(["Xxx_Male_Base_02_Test_Xxx"])
    assert swaps == {
        "default_basenormal_01_n": "M_Head_Basic_Asian_02_N",
        "default_basediffuse_01_d": "M_Head_Basic_Asian_02_D",
    }


@live
def test_decal_flags(db):
    g = db.resolve_graph("Ship_Fed_Winpods_Type1")
    assert g is not None and g.decal and g.alpha_blended and "alpha" in g.output_op.edges
