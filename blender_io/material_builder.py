"""Blender 5.2 Principled BSDF material builder for Star Trek Online materials."""

from __future__ import annotations

import hashlib
import logging
from typing import Dict, Optional, Sequence, Tuple

from ..core.hogg import StoVfs
from ..core.material_db import MaterialGraph, MaterialOverrides
from ..core.materials import MaterialTextureSet, StoMaterialResolver
from .shader_graph_builder import NORMAL_FLIP_GREEN, build_graph_material
from .texture_loader import load_vfs_environment, load_vfs_texture

_LOG = logging.getLogger(__name__)


_STO_MATERIAL_VERSION = 15


def _srgb_u8_to_linear_rgba(rgba_u8: Tuple[int, int, int, int]) -> Tuple[float, float, float, float]:
    def _lin(u: int) -> float:
        c = max(0.0, min(1.0, float(u) / 255.0))
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return (_lin(rgba_u8[0]), _lin(rgba_u8[1]), _lin(rgba_u8[2]), max(0.0, min(1.0, float(rgba_u8[3]) / 255.0)))


def _find_mix_rgba_socket(sockets, name: str, fallback_idx: int):
    for s in sockets:
        if getattr(s, "name", "") == name and getattr(s, "type", "RGBA") == "RGBA":
            return s
    if fallback_idx < len(sockets):
        return sockets[fallback_idx]
    return sockets[name]


def _mix_rgba(
    nodes,
    links,
    blend_type: str,
    loc: tuple[int, int],
    fac,
    a,
    b,
    *,
    clamp_result: bool = False,
):
    mix = nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = blend_type
    mix.clamp_factor = True
    mix.clamp_result = clamp_result
    mix.location = loc

    s_fac = mix.inputs[0]
    s_a = _find_mix_rgba_socket(mix.inputs, "A", 6)
    s_b = _find_mix_rgba_socket(mix.inputs, "B", 7)

    if isinstance(fac, (int, float)):
        s_fac.default_value = float(fac)
    else:
        links.new(fac, s_fac)

    if isinstance(a, tuple):
        s_a.default_value = a
    else:
        links.new(a, s_a)

    if isinstance(b, tuple):
        s_b.default_value = b
    else:
        links.new(b, s_b)

    return mix


def _mix_result_socket(mix_node):
    return _find_mix_rgba_socket(mix_node.outputs, "Result", 2)


def _wire_lifted_rgb(nodes, links, color_out, scale_factor: float, clamp_max: float, loc: tuple[int, int]):
    lift = nodes.new("ShaderNodeVectorMath")
    lift.operation = "SCALE"
    lift.location = loc
    links.new(color_out, lift.inputs[0])
    if "Scale" in lift.inputs:
        lift.inputs["Scale"].default_value = float(scale_factor)
    else:
        lift.inputs[3].default_value = float(scale_factor)

    clamp_hi = nodes.new("ShaderNodeVectorMath")
    clamp_hi.operation = "MINIMUM"
    clamp_hi.location = (loc[0] + 180, loc[1])
    links.new(lift.outputs[0], clamp_hi.inputs[0])
    clamp_hi.inputs[1].default_value = (float(clamp_max), float(clamp_max), float(clamp_max))
    return clamp_hi.outputs[0]


def _set_input_if_present(node, socket_name: str, value) -> None:
    if socket_name in node.inputs:
        node.inputs[socket_name].default_value = value


def _new_math(nodes, links, op: str, loc: tuple[int, int], *, clamp: bool = False, in0=None, in1=None):
    m = nodes.new("ShaderNodeMath")
    m.operation = op
    m.use_clamp = clamp
    m.location = loc
    if in0 is not None:
        if isinstance(in0, (int, float)):
            m.inputs[0].default_value = float(in0)
        else:
            links.new(in0, m.inputs[0])
    if in1 is not None:
        if isinstance(in1, (int, float)):
            m.inputs[1].default_value = float(in1)
        else:
            links.new(in1, m.inputs[1])
    return m


def _new_map_range(
    nodes,
    links,
    loc: tuple[int, int],
    *,
    from_min: float,
    from_max: float,
    to_min: float,
    to_max: float,
    interpolation: str = "LINEAR",
    clamp: bool = True,
    value_out=None,
):
    mr = nodes.new("ShaderNodeMapRange")
    mr.interpolation_type = interpolation
    mr.clamp = clamp
    mr.location = loc
    mr.inputs["From Min"].default_value = from_min
    mr.inputs["From Max"].default_value = from_max
    mr.inputs["To Min"].default_value = to_min
    mr.inputs["To Max"].default_value = to_max
    if value_out is not None:
        links.new(value_out, mr.inputs["Value"])
    return mr


def _wire_roughness_from_spec(nodes, links, bsdf, tex_s) -> None:
    has_gloss_alpha = bool(tex_s.image is not None and tex_s.image.get("sto_has_gloss_alpha", False))
    if has_gloss_alpha:
        gloss_out = tex_s.outputs["Alpha"]
    else:
        s_bw = nodes.new("ShaderNodeRGBToBW")
        s_bw.location = (-520, -480)
        links.new(tex_s.outputs["Color"], s_bw.inputs["Color"])
        gloss_out = s_bw.outputs["Val"]

    inv_gloss = _new_math(nodes, links, "SUBTRACT", (-240, -480), clamp=True, in0=1.0, in1=gloss_out)
    rough_map = _new_map_range(
        nodes,
        links,
        (-40, -480),
        from_min=0.0,
        from_max=1.0,
        to_min=0.22,
        to_max=0.85,
        clamp=True,
        value_out=inv_gloss.outputs[0],
    )
    links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])


def _wire_roughness_from_scalar(nodes, links, bsdf, gloss_out, loc_y: int = -480) -> None:
    inv_gloss = _new_math(nodes, links, "SUBTRACT", (-240, loc_y), clamp=True, in0=1.0, in1=gloss_out)
    rough_map = _new_map_range(
        nodes,
        links,
        (-40, loc_y),
        from_min=0.0,
        from_max=1.0,
        to_min=0.22,
        to_max=0.88,
        clamp=True,
        value_out=inv_gloss.outputs[0],
    )
    links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])


def _wire_translucent_fresnel_alpha(nodes, links, bsdf) -> None:
    """Approximate STO Standard_Translucent: near-clear facing the camera, denser crystal at grazing angles."""
    _set_input_if_present(bsdf, "Roughness", 0.15)
    _set_input_if_present(bsdf, "Specular IOR Level", 0.8)
    if "Alpha" not in bsdf.inputs:
        return
    lw = nodes.new("ShaderNodeLayerWeight")
    lw.location = (-420, -940)
    lw.inputs["Blend"].default_value = 0.35
    rng = _new_map_range(
        nodes,
        links,
        (-200, -940),
        from_min=0.0,
        from_max=1.0,
        to_min=0.25,
        to_max=0.9,
        value_out=lw.outputs["Facing"],
    )
    links.new(rng.outputs[0], bsdf.inputs["Alpha"])


def build_blender_material(
    mat_name: str,
    tex_set: Optional[MaterialTextureSet],
    vfs: Optional[StoVfs] = None,
    *,
    pack_textures: bool = True,
    crunch_exe: Optional[str] = None,
    tex_cache: Optional[Dict[object, object]] = None,
    reuse_existing: bool = True,
    preferred_ctexs: Sequence[str] = (),
    tint_colors: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    skin_color: Optional[Tuple[int, int, int, int]] = None,
    graph: Optional[MaterialGraph] = None,
    prefer_htex: bool = True,
    refraction: bool = False,
    overrides: Optional[MaterialOverrides] = None,
    variant: str = "",
):
    """Create a Blender 5.2 material for an STO material.

    With ``graph`` (the game's shader template, see ``core/material_db.py``) the node tree follows
    the template's ops and the material's own values. Otherwise a Principled BSDF is wired from the
    resolved texture channels. ``refraction`` (graph only): see-through surfaces that read the
    screen colour use a Refraction BSDF, dithered, instead of blended transparency. ``overrides``
    (already applied to ``graph``) and ``variant`` only tell materials of one base name apart.
    """
    import bpy

    base_name = (
        tex_set.resolved_name.strip()
        if (tex_set is not None and getattr(tex_set, "resolved_name", "").strip())
        else mat_name
    )

    if tint_colors or skin_color or preferred_ctexs or overrides or variant:
        sig = (base_name, tuple(preferred_ctexs), tuple(tint_colors or ()), skin_color)
        sig_str = repr((*sig, *(x for x in (overrides, variant) if x)))
        digest = hashlib.md5(sig_str.encode("utf-8")).hexdigest()[:6]
        effective_name = f"{base_name[:56]}_{digest}"
    else:
        effective_name = base_name

    mode = "graph" if graph is not None else "channels"
    refraction = bool(refraction and graph is not None)
    if reuse_existing:
        existing = bpy.data.materials.get(effective_name)
        if (
            existing is not None
            and existing.get("sto_material_built")
            and existing.get("sto_material_version") == _STO_MATERIAL_VERSION
            and existing.get("sto_material_mode", "channels") == mode
            and bool(existing.get("sto_refraction_option", False)) == refraction
        ):
            return existing

    mat = bpy.data.materials.get(effective_name) or bpy.data.materials.new(name=effective_name)
    mat.use_nodes = True
    mat["sto_material_built"] = True
    mat["sto_material_version"] = _STO_MATERIAL_VERSION
    mat["sto_raw_mat_name"] = mat_name
    mat["sto_material_mode"] = mode
    mat["sto_refraction_option"] = refraction

    if graph is not None and vfs is not None:
        if _build_from_graph(
            bpy, mat, graph, vfs,
            pack_textures=pack_textures, crunch_exe=crunch_exe, tex_cache=tex_cache,
            tint_colors=tint_colors, skin_color=skin_color, prefer_htex=prefer_htex,
            refraction=refraction,
        ):
            return mat
        mat["sto_material_mode"] = "channels"
        for key in ("sto_template", "sto_graph_flags", "sto_gfx_flags", "sto_approximated_ops"):
            if key in mat:
                del mat[key]

    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out_node = nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (560, 0)

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (220, 0)
    links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    # Clean neutral fallback for untextured / metallic baseline
    _set_input_if_present(bsdf, "Base Color", (0.55, 0.55, 0.58, 1.0))
    _set_input_if_present(bsdf, "Metallic", 0.0)
    _set_input_if_present(bsdf, "Roughness", 0.45)
    _set_input_if_present(bsdf, "Alpha", 1.0)

    low_name = base_name.lower()
    is_glass = "glass" in low_name and "winpod" not in low_name and "hull" not in low_name
    if is_glass:
        _set_input_if_present(bsdf, "Thin Wall", True)
        _set_input_if_present(bsdf, "Transmission Weight", 0.25)

    if tex_set is None or vfs is None:
        return mat

    shader_kind = getattr(tex_set, "shader_kind", "")
    allow_alpha = bool(getattr(tex_set, "is_transparent", False)) or any(
        tag in low_name
        for tag in (
            "decal",
            "winpod",
            "window",
            "holo",
            "idname",
            "idnumber",
            "fleetlogo",
            "emblem",
            "alpha",
            "transparent",
            "cutout",
        )
    )

    def _add_tex_node(
        vfs_path: Optional[str],
        label: str,
        colorspace: str,
        loc: tuple[int, int],
        *,
        use_alpha: bool = False,
    ):
        if not vfs_path:
            return None
        try:
            img = load_vfs_texture(
                vfs,
                vfs_path,
                colorspace=colorspace,
                use_alpha=use_alpha,
                pack_into_blend=pack_textures,
                crunch_exe=crunch_exe,
                session_cache=tex_cache,
            )
        except Exception as exc:
            _LOG.warning("Failed to load STO texture %s: %s", vfs_path, exc)
            return None
        tnode = nodes.new("ShaderNodeTexImage")
        tnode.label = label
        tnode.image = img
        tnode.location = loc
        return tnode

    # 1. Load _E (Specex_Lumi_Alpha_Texture: R=SpecEx/Gloss, G=Lumi, B=Alpha) if present
    specex_path = getattr(tex_set, "specex_lumi_alpha", None)
    tex_e = _add_tex_node(specex_path, "SpecEx/Lumi/Alpha", "Non-Color", (-920, -680), use_alpha=False)
    sep_e = None
    if tex_e is not None:
        sep_e = nodes.new("ShaderNodeSeparateColor")
        sep_e.mode = "RGB"
        sep_e.location = (-660, -680)
        links.new(tex_e.outputs["Color"], sep_e.inputs["Color"])

    use_specex_alpha_b = bool(
        sep_e is not None
        and allow_alpha
        and tex_set.alpha is None
        and tex_e.image is not None
        and tex_e.image.get("sto_has_alpha_b", False)
    )

    # 2. Diffuse (_D) & Specular (_S)
    diffuse_uses_alpha = bool(allow_alpha and tex_set.alpha is None and not use_specex_alpha_b)
    tex_d = _add_tex_node(
        tex_set.diffuse,
        "Diffuse",
        "sRGB",
        (-920, 320),
        use_alpha=diffuse_uses_alpha,
    )
    tex_s = _add_tex_node(
        tex_set.specular,
        "Specular",
        "Non-Color",
        (-920, -280),
        use_alpha=False,
    )

    if use_specex_alpha_b and "Alpha" in bsdf.inputs:
        links.new(sep_e.outputs["Blue"], bsdf.inputs["Alpha"])
    elif tex_d is not None and diffuse_uses_alpha and "Alpha" in bsdf.inputs:
        links.new(tex_d.outputs["Alpha"], bsdf.inputs["Alpha"])

    # 3. Base Color (with optional STO character tinting / skin shading)
    base_color_out = tex_d.outputs["Color"] if tex_d is not None else (tex_s.outputs["Color"] if tex_s is not None else None)
    final_base_color_out = base_color_out

    if shader_kind == "character_skin" and skin_color is not None:
        skin_lin = _srgb_u8_to_linear_rgba(skin_color)
        if tex_d is not None:
            d_bw = nodes.new("ShaderNodeRGBToBW")
            d_bw.location = (-640, 340)
            links.new(tex_d.outputs["Color"], d_bw.inputs["Color"])
            lift = _new_math(nodes, links, "MULTIPLY", (-460, 340), clamp=False, in0=d_bw.outputs["Val"], in1=2.6)
            shade_map = _new_map_range(
                nodes,
                links,
                (-280, 340),
                from_min=0.0,
                from_max=1.35,
                to_min=0.25,
                to_max=1.35,
                clamp=True,
                value_out=lift.outputs[0],
            )
            mul_skin = _mix_rgba(
                nodes,
                links,
                "MULTIPLY",
                (-60, 340),
                1.0,
                skin_lin,
                shade_map.outputs["Result"],
                clamp_result=True,
            )
            final_base_color_out = _mix_result_socket(mul_skin)
        else:
            _set_input_if_present(bsdf, "Base Color", skin_lin)
        if tex_s is None and tex_e is None:
            _set_input_if_present(bsdf, "Roughness", 0.52)
            _set_input_if_present(bsdf, "Specular IOR Level", 0.35)
    elif shader_kind == "character_hair" and tint_colors:
        c0_lin = _srgb_u8_to_linear_rgba(tint_colors[0])
        if tex_d is not None:
            lifted_d = _wire_lifted_rgb(nodes, links, tex_d.outputs["Color"], 2.2, 1.5, (-640, 340))
            mul_hair = _mix_rgba(nodes, links, "MULTIPLY", (-140, 340), 1.0, lifted_d, c0_lin, clamp_result=True)
            final_base_color_out = _mix_result_socket(mul_hair)
        else:
            _set_input_if_present(bsdf, "Base Color", c0_lin)
    elif shader_kind == "character_master" and tint_colors:
        padded_colors = list(tint_colors)
        while len(padded_colors) < 4:
            padded_colors.append(padded_colors[-1])
        c0_lin, c1_lin, c2_lin, c3_lin = (_srgb_u8_to_linear_rgba(c) for c in padded_colors[:4])

        color_tint_path = getattr(tex_set, "color_tint", None)
        tex_c = _add_tex_node(color_tint_path, "ColorTint", "Non-Color", (-920, 620), use_alpha=False)
        if tex_c is not None:
            sep_c = nodes.new("ShaderNodeSeparateColor")
            sep_c.mode = "RGB"
            sep_c.location = (-660, 620)
            links.new(tex_c.outputs["Color"], sep_c.inputs["Color"])
            t1 = _mix_rgba(nodes, links, "MIX", (-460, 620), sep_c.outputs["Red"], c0_lin, c1_lin)
            t2 = _mix_rgba(nodes, links, "MIX", (-280, 620), sep_c.outputs["Green"], _mix_result_socket(t1), c2_lin)
            t3 = _mix_rgba(nodes, links, "MIX", (-100, 620), sep_c.outputs["Blue"], _mix_result_socket(t2), c3_lin)
            tint_out = _mix_result_socket(t3)
        else:
            tint_out = c0_lin

        if tex_d is not None:
            lifted_d = _wire_lifted_rgb(nodes, links, tex_d.outputs["Color"], 3.0, 1.6, (-640, 340))
            mul_tint = _mix_rgba(nodes, links, "MULTIPLY", (-120, 340), 1.0, lifted_d, tint_out, clamp_result=True)
            tinted_out = _mix_result_socket(mul_tint)
            if tex_c is not None and tex_c.image is not None and tex_c.image.get("sto_has_gloss_alpha", False):
                blend_a = _mix_rgba(
                    nodes,
                    links,
                    "MIX",
                    (40, 340),
                    tex_c.outputs["Alpha"],
                    tex_d.outputs["Color"],
                    tinted_out,
                    clamp_result=True,
                )
                final_base_color_out = _mix_result_socket(blend_a)
            else:
                final_base_color_out = tinted_out
        else:
            _set_input_if_present(bsdf, "Base Color", tint_out)

    if final_base_color_out is not None:
        links.new(final_base_color_out, bsdf.inputs["Base Color"])

    # 4. Roughness & Specular from _S and/or _E.R
    if tex_s is not None and "Specular Tint" in bsdf.inputs:
        links.new(tex_s.outputs["Color"], bsdf.inputs["Specular Tint"])
        _set_input_if_present(bsdf, "Specular IOR Level", 0.65)

    spec_has_gloss = bool(tex_s is not None and tex_s.image is not None and tex_s.image.get("sto_has_gloss_alpha", False))
    if sep_e is not None and not spec_has_gloss:
        _wire_roughness_from_scalar(nodes, links, bsdf, sep_e.outputs["Red"], loc_y=-480)
    elif tex_s is not None:
        _wire_roughness_from_spec(nodes, links, bsdf, tex_s)

    # 5. Normal (_N / _Nx / _Ns) -> Normal Map -> Normal
    tex_n = _add_tex_node(tex_set.normal, "Normal", "Non-Color", (-620, -40), use_alpha=False)
    if tex_n is not None:
        nmap = nodes.new("ShaderNodeNormalMap")
        nmap.space = "TANGENT"
        nmap.location = (-220, -40)
        n_col = tex_n.outputs["Color"]
        if NORMAL_FLIP_GREEN:  # game normal maps are DirectX style (see shader_graph_builder)
            flip = nodes.new("ShaderNodeVectorMath")
            flip.operation = "MULTIPLY_ADD"
            flip.label = "flip green"
            flip.location = (-400, -40)
            flip.inputs[1].default_value = (1.0, -1.0, 1.0)
            flip.inputs[2].default_value = (0.0, 1.0, 0.0)
            links.new(n_col, flip.inputs[0])
            n_col = flip.outputs[0]
        links.new(n_col, nmap.inputs["Color"])
        links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    # 6. Glow / Luminescence (_L / _G / _I, or authored non-zero _E.Green) -> Emission
    tex_g = _add_tex_node(tex_set.glow, "Glow/Emission", "sRGB", (-420, -680), use_alpha=False)
    if tex_g is not None:
        if "Emission Color" in bsdf.inputs:
            links.new(tex_g.outputs["Color"], bsdf.inputs["Emission Color"])
            _set_input_if_present(bsdf, "Emission Strength", 2.0)
        elif "Emission" in bsdf.inputs:
            links.new(tex_g.outputs["Color"], bsdf.inputs["Emission"])
    elif sep_e is not None and tex_e.image is not None and tex_e.image.get("sto_has_lumi_g", False):
        if "Emission Color" in bsdf.inputs:
            if final_base_color_out is not None:
                links.new(final_base_color_out, bsdf.inputs["Emission Color"])
            elif tint_colors:
                _set_input_if_present(bsdf, "Emission Color", _srgb_u8_to_linear_rgba(tint_colors[0]))
            lumi_str = _new_math(nodes, links, "MULTIPLY", (-180, -760), clamp=False, in0=sep_e.outputs["Green"], in1=2.0)
            if "Emission Strength" in bsdf.inputs:
                links.new(lumi_str.outputs[0], bsdf.inputs["Emission Strength"])

    # 7. STO translucent crystal shells (Standard_Translucent_*): fresnel-weighted see-through surface
    if shader_kind == "translucent":
        _wire_translucent_fresnel_alpha(nodes, links, bsdf)
        return mat

    # 7b. Multi_Scroll inner bodies (Tholian energy cores): partly unlit, so glow softly through translucent shells
    if shader_kind == "multi_scroll" and "Emission Color" in bsdf.inputs:
        if final_base_color_out is not None:
            links.new(final_base_color_out, bsdf.inputs["Emission Color"])
        _set_input_if_present(bsdf, "Emission Strength", 0.6)

    # 8. Explicit opacity/alpha mask (_A / _Alpha / _Opacity)
    if tex_set.alpha:
        tex_a = _add_tex_node(tex_set.alpha, "Alpha Mask", "Non-Color", (-420, -940), use_alpha=False)
        if tex_a is not None and "Alpha" in bsdf.inputs:
            links.new(tex_a.outputs["Color"], bsdf.inputs["Alpha"])

    return mat


def _build_from_graph(
    bpy,
    mat,
    graph: MaterialGraph,
    vfs: StoVfs,
    *,
    pack_textures: bool,
    crunch_exe: Optional[str],
    tex_cache: Optional[Dict[object, object]],
    tint_colors: Optional[Sequence[Tuple[int, int, int, int]]],
    skin_color: Optional[Tuple[int, int, int, int]],
    prefer_htex: bool,
    refraction: bool = False,
) -> bool:
    """Fill ``mat`` from the game's shader graph. False (material left empty) if that fails."""

    def load_image(tex_name: str):
        low = tex_name.strip().lower()
        if not low or low in ("0_from_sky_file", "use_pn_tris"):
            return None
        vpath = vfs.resolve_texture_path(low, prefer_htex=prefer_htex)
        if vpath is None:
            return None
        try:
            return load_vfs_texture(
                vfs,
                vpath,
                colorspace="Non-Color",
                use_alpha=False,
                pack_into_blend=pack_textures,
                crunch_exe=crunch_exe,
                session_cache=tex_cache,
                raw=True,
            )
        except Exception as exc:  # noqa: BLE001 - a broken texture becomes the op's neutral value
            _LOG.warning("Failed to load STO texture %s: %s", vpath, exc)
            return None

    def load_env(tex_name: str):
        vpath = vfs.resolve_texture_path(tex_name.strip().lower(), prefer_htex=prefer_htex)
        if vpath is None:
            return None
        try:
            return load_vfs_environment(
                vfs, vpath, pack_into_blend=pack_textures, crunch_exe=crunch_exe, session_cache=tex_cache
            )
        except Exception as exc:  # noqa: BLE001 - a broken map falls back to Blender's world
            _LOG.warning("Failed to load STO reflection map %s: %s", vpath, exc)
            return None

    # Costume colours are 8-bit; the graph works on raw (gamma-space) values, so no linearisation.
    colors = [tuple(c / 255.0 for c in q) for q in (tint_colors or ())]
    if skin_color is not None and "skin" in graph.template.lower():
        # Skin templates: Color0 is the skin colour; Color1..3 keep the material's own values.
        colors = [tuple(c / 255.0 for c in skin_color)]
    try:
        fps = bpy.context.scene.render.fps / (bpy.context.scene.render.fps_base or 1.0)
    except Exception:  # noqa: BLE001
        fps = 30.0
    try:
        approx = build_graph_material(
            mat, graph, load_image=load_image, tint_colors=colors, fps=fps, load_env=load_env, refraction=refraction
        )
    except Exception as exc:  # noqa: BLE001 - fall back to the channel builder
        _LOG.warning("Shader graph of %s (%s) could not be built: %s", graph.material, graph.template, exc)
        mat.node_tree.nodes.clear()
        return False
    if approx:
        _LOG.debug("%s (%s): approximated ops %s", graph.material, graph.template, approx)
    return True


def resolve_and_build_materials(
    material_names: list[str],
    resolver: StoMaterialResolver,
    vfs: StoVfs,
    *,
    model_stem: str = "",
    model_name: str = "",
    material_override: str = "",
    prefer_htex: bool = True,
    pack_textures: bool = True,
    crunch_exe: Optional[str] = None,
    tex_cache: Optional[Dict[object, object]] = None,
    preferred_ctexs: Sequence[str] = (),
    tint_colors: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    skin_color: Optional[Tuple[int, int, int, int]] = None,
    overrides: Optional[MaterialOverrides] = None,
    as_costume: bool = True,
) -> Dict[str, object]:
    """Resolve and build all materials referenced by a model LOD.

    ``overrides`` (texture swaps and constants, see ``core/material_db.py``) need the shader graphs.
    ``as_costume=False`` for props and maps, which never mean a costume material.
    """
    out: Dict[str, object] = {}
    for mname in material_names:
        if mname in out:
            continue
        tset = resolver.resolve_material(
            mname,
            model_stem=model_stem,
            model_name=model_name,
            material_override=material_override,
            prefer_htex=prefer_htex,
            preferred_ctexs=preferred_ctexs,
        )
        graph = None
        variant = ""
        if getattr(resolver, "use_shader_graphs", False):
            name = tset.resolved_name or mname
            graph = resolver.material_graph(name, preferred_ctexs, overrides, as_costume=as_costume)
            if graph is not None and not as_costume and resolver.material_db.differs_as_costume(name):
                variant = "world"  # not the material a ship or character of that name gets
        out[mname] = build_blender_material(
            mname,
            tset,
            vfs,
            pack_textures=pack_textures,
            crunch_exe=crunch_exe,
            tex_cache=tex_cache,
            preferred_ctexs=preferred_ctexs,
            tint_colors=tint_colors,
            skin_color=skin_color,
            graph=graph,
            prefer_htex=prefer_htex,
            refraction=bool(getattr(resolver, "use_refraction", False)),
            overrides=overrides if graph is not None else None,
            variant=variant,
        )
    return out
