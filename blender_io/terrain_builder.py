"""Blender builder for STO zone terrain: decoded tiles -> one welded mesh per terrain block.

Each block (one per zone layer that has terrain) becomes a single mesh object:

* Tiles are concatenated and their duplicated triangle-soup vertices welded, so the surface is
  one connected heightfield with the tiles' own normals as custom split normals.
* The tiles' baked ``.Color`` maps are pasted into one mosaic image (``ColorMap`` UV layer). It is
  the game's low-frequency **tint** (4 ft per texel at LOD 0).
* **Layered** shading (default, needs the material resolver): each terrain material of the block
  gets a ``TerrainLayer_<i>`` corner weight and its detail colour / normal textures, sampled on the
  ``TerrainDetail`` UV layer (UV 1) times the material's ``Scale``. The material combines them
  like the game's ``Terrain_<n>Detail`` shader (see ``_layered_material``). Without layers, a
  Principled BSDF shows the tint mosaic alone.
* The raw per-vertex blend weights also go into a ``TerrainWeights`` colour attribute, and each
  face's material set (index into the object's ``sto_terrain_sets`` custom property) into a
  ``terrain_set`` face attribute.
"""

from __future__ import annotations

import json
import math
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from ..core.mset import cryptic_to_blender_vec3
from ..core.terrain import TerrainLoadResult, TerrainMaterialDef, TerrainMosaic, build_color_mosaic
from .shader_graph_builder import NORMAL_FLIP_GREEN

# Welding grid: tile UVs are quantized to ~1/16 ft, so 1/32 ft keeps distinct vertices apart.
_WELD_XZ = 32.0
_WELD_Y = 8.0


def merge_terrain_tiles(result: TerrainLoadResult, weld: bool = True) -> Dict[str, np.ndarray]:
    """Concatenate (and weld) all tiles of a load result. Arrays stay in Cryptic world feet.

    Returns ``positions (V,3)``, ``tris (T,3)``, ``corner_src (T*3,)`` (index into the unwelded
    per-tile vertex arrays, for per-corner attributes), ``normals``/``weights`` (unwelded),
    ``face_set (T,)`` (global material-set id) and ``sets`` (list of (materials, channels)).
    """
    pos_l, tri_l, nrm_l, w_l, fs_l, duv_l = [], [], [], [], [], []
    set_ids: Dict[Tuple[Tuple[str, ...], Tuple[int, ...]], int] = {}
    base = 0
    for t in result.tiles:
        pos_l.append(t.positions)
        tri_l.append(t.tris + base)
        nrm_l.append(t.normals if t.normals is not None else np.tile([[0.0, 1.0, 0.0]], (len(t.positions), 1)))
        w_l.append(t.weights if t.weights is not None else np.tile([[1.0, 0.0, 0.0, 0.0]], (len(t.positions), 1)))
        # No UV 1: fall back to the flat-ground projection (-x, z) / 256 in tile-local feet.
        duv_l.append(
            t.detail_uv
            if t.detail_uv is not None
            else np.c_[-t.tile_uv[:, 0], t.tile_uv[:, 1]].astype(np.float32) * float(1 << t.lod)
        )
        local_ids = []
        sets = t.atlas.sets if t.atlas is not None else []
        for s in sets:
            key = (s.materials, s.channels)
            local_ids.append(set_ids.setdefault(key, len(set_ids)))
        lut = np.array(local_ids or [-1], dtype=np.int32)
        fs = np.where(t.face_set < len(lut), lut[np.clip(t.face_set, 0, len(lut) - 1)], -1)
        fs_l.append(fs.astype(np.int32))
        base += len(t.positions)

    if not pos_l:
        empty = np.zeros((0, 3), dtype=np.float32)
        return {
            "positions": empty,
            "tris": np.zeros((0, 3), dtype=np.int32),
            "corner_src": np.zeros(0, dtype=np.int32),
            "normals": empty,
            "weights": np.zeros((0, 4), dtype=np.float32),
            "face_set": np.zeros(0, dtype=np.int32),
            "detail_uv": np.zeros((0, 2), dtype=np.float32),
            "sets": [],
        }

    positions = np.concatenate(pos_l).astype(np.float32)
    tris = np.concatenate(tri_l).astype(np.int64)
    normals = np.concatenate(nrm_l).astype(np.float32)
    weights = np.concatenate(w_l).astype(np.float32)
    face_set = np.concatenate(fs_l)
    detail_uv = np.concatenate(duv_l).astype(np.float32)
    corner_src = tris.ravel().astype(np.int32)

    if weld:
        keys = np.stack(
            [
                np.round(positions[:, 0] * _WELD_XZ),
                np.round(positions[:, 2] * _WELD_XZ),
                np.round(positions[:, 1] * _WELD_Y),
            ],
            axis=1,
        ).astype(np.int64)
        _uniq, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
        inverse = inverse.reshape(-1)
        positions = positions[first]
        tris = inverse[tris]
        good = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])
        if not good.all():
            tris = tris[good]
            face_set = face_set[good]
            corner_src = corner_src.reshape(-1, 3)[good].ravel()

    sets = [(list(m), list(c)) for (m, c), _i in sorted(set_ids.items(), key=lambda kv: kv[1])]
    return {
        "positions": positions,
        "tris": tris.astype(np.int32),
        "corner_src": corner_src,
        "normals": normals,
        "weights": weights,
        "face_set": face_set,
        "detail_uv": detail_uv,
        "sets": sets,
    }


def compute_layer_weights(merged: Dict[str, np.ndarray]) -> Tuple[List[str], np.ndarray]:
    """Per-corner weight of every terrain material of a merged block.

    Returns ``(materials, weights)`` with ``weights`` of shape ``(corners, len(materials))``. For a
    face of material set *g*, slot *s* adds ``W[channel_s]`` to material *s* (W = the corner's RGBA
    blend weights), and, as in the game's ``Terrain_<n>Detail`` shader, slot 0 also gets
    ``1 - saturate(sum)``. Corners of faces without a set get all-zero weights.
    """
    sets = merged["sets"]
    names: List[str] = []
    index: Dict[str, int] = {}
    for mats, _chans in sets:
        for m in mats:
            if m not in index:
                index[m] = len(names)
                names.append(m)
    corner_w = merged["weights"][merged["corner_src"]]
    n_corners = len(corner_w)
    out = np.zeros((n_corners, len(names)), dtype=np.float32)
    if not names or n_corners == 0:
        return names, out

    n_sets = len(sets)
    mat = np.full((n_sets + 1, 3), -1, dtype=np.int64)  # last row: faces without a set
    chan = np.zeros((n_sets + 1, 3), dtype=np.int64)
    for g, (mats, chans) in enumerate(sets):
        for s, (m, c) in enumerate(list(zip(mats, chans))[:3]):
            mat[g, s] = index[m]
            chan[g, s] = int(c) & 3
    fs = np.repeat(merged["face_set"].astype(np.int64), 3)
    fs[(fs < 0) | (fs >= n_sets)] = n_sets
    rows = np.arange(n_corners)
    total = np.zeros(n_corners, dtype=np.float32)
    for s in range(3):
        m = mat[fs, s]
        ok = m >= 0
        v = corner_w[rows, chan[fs, s]]
        np.add.at(out, (rows[ok], m[ok]), v[ok])
        total += np.where(ok, v, 0.0)
    m0 = mat[fs, 0]
    ok = m0 >= 0
    np.add.at(out, (rows[ok], m0[ok]), (1.0 - np.clip(total, 0.0, 1.0))[ok])
    return names, out


def _mosaic_image(bpy, mosaic: TerrainMosaic, name: str, pack: bool, colorspace: str = "sRGB"):
    h, w = mosaic.rgba.shape[:2]
    img = bpy.data.images.new(name=name[:63], width=w, height=h, alpha=True, float_buffer=False)
    try:
        img.colorspace_settings.name = colorspace
    except Exception:  # noqa: BLE001
        pass
    if pack:
        try:
            img.file_format = "PNG"
        except AttributeError:
            pass
    img.pixels.foreach_set(np.ascontiguousarray(mosaic.rgba[::-1], dtype=np.float32).ravel())
    img.update()
    if pack:
        img.pack()
    img["sto_terrain_mosaic"] = True
    return img


_TINT_ROUGHNESS = 0.92
_LAYER_GROUP_NAME = "STO Terrain Layer"
_LAYER_GROUP_VERSION = 1
_FLAT_NORMAL = (0.5, 0.5, 1.0, 1.0)


def _new_material(bpy, name: str):
    mat = bpy.data.materials.new(name=name[:63])
    if mat.node_tree is None:  # Blender < 5 creates materials without nodes
        mat.use_nodes = True
    return mat


def roughness_from_exponent(exponent: float) -> float:
    """Principled roughness for a terrain ``SpecularExponent`` (x128 = Blinn-Phong power).

    Blinn-Phong power *n* matches a GGX alpha of ``sqrt(2 / (n + 2))``; Blender's roughness is
    ``sqrt(alpha)``. The default exponent 0.0625 (power 8) gives 0.67.
    """
    power = max(float(exponent), 1e-4) * 128.0
    return float(min(1.0, max(0.3, (2.0 / (power + 2.0)) ** 0.25)))


def uses_multiply_blend(alpha_mean: float) -> bool:
    """True when a detail texture's alpha is constant 1 (unused), so it must multiply the tint.

    The game has two terrain shaders: ``Terrain_<n>Detail`` (``detail.rgb + 2 * detail.a * tint``)
    and ``TerrainNX_<n>Detail`` (``2 * tint * detail.rgb``). Which one a tile uses is not stored.
    Of the 179 detail textures the terrains use, 130 keep a small colour offset in RGB and their
    brightness in alpha (classic), 45 hold full albedo in RGB with alpha 0 (the classic formula
    then shows the albedo as-is; multiplying would turn New Romulus, whose tint averages 0.07,
    black), and 4 have alpha 1, where only the multiply form gives sane values.
    """
    return alpha_mean > 0.98


def _factor(attr_node):
    return attr_node.outputs["Factor"] if "Factor" in attr_node.outputs else attr_node.outputs["Fac"]


def _layer_group(bpy):
    """Node group computing one weighted terrain layer, as in the game's terrain pixel shader."""
    ng = bpy.data.node_groups.get(_LAYER_GROUP_NAME)
    if ng is not None and ng.get("sto_version") == _LAYER_GROUP_VERSION:
        return ng
    ng = bpy.data.node_groups.new(_LAYER_GROUP_NAME, "ShaderNodeTree")
    ng["sto_version"] = _LAYER_GROUP_VERSION
    iface = ng.interface
    sockets = (
        ("Weight", "NodeSocketFloat", 0.0),
        ("Tint", "NodeSocketColor", (0.5, 0.5, 0.5, 1.0)),
        ("Detail", "NodeSocketColor", (0.0, 0.0, 0.0, 1.0)),
        ("Detail Alpha", "NodeSocketFloat", 0.5),
        ("Normal", "NodeSocketColor", _FLAT_NORMAL),
        ("Normal Alpha", "NodeSocketFloat", 0.0),
        ("Multiply", "NodeSocketFloat", 0.0),
        ("Specular", "NodeSocketFloat", 1.0),
        ("Roughness", "NodeSocketFloat", _TINT_ROUGHNESS),
    )
    for sname, stype, default in sockets:
        sock = iface.new_socket(sname, in_out="INPUT", socket_type=stype)
        sock.default_value = default
    for sname, stype in (
        ("Color", "NodeSocketColor"),
        ("Normal", "NodeSocketColor"),
        ("Specular", "NodeSocketFloat"),
        ("Roughness", "NodeSocketFloat"),
    ):
        iface.new_socket(sname, in_out="OUTPUT", socket_type=stype)

    nodes, links = ng.nodes, ng.links
    gi = nodes.new("NodeGroupInput")
    gi.location = (-900, 0)
    go = nodes.new("NodeGroupOutput")
    go.location = (700, 0)

    def vmath(op, a, b=None, scale=None, loc=(0, 0), label=""):
        n = nodes.new("ShaderNodeVectorMath")
        n.operation = op
        n.location = loc
        n.label = label
        links.new(a, n.inputs[0])
        if b is not None:
            links.new(b, n.inputs[1])
        if isinstance(scale, (int, float)):
            n.inputs[3].default_value = scale
        elif scale is not None:
            links.new(scale, n.inputs[3])
        return n.outputs[0]

    def fmath(op, a, b, loc=(0, 0)):
        n = nodes.new("ShaderNodeMath")
        n.operation = op
        n.location = loc
        for i, v in enumerate((a, b)):
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                links.new(v, n.inputs[i])
        return n.outputs[0]

    o = gi.outputs
    two_a = fmath("MULTIPLY", o["Detail Alpha"], 2.0, (-650, 150))
    classic = vmath(
        "ADD", o["Detail"], vmath("SCALE", o["Tint"], scale=two_a, loc=(-450, 150)), loc=(-250, 150), label="detail + 2a*tint"
    )
    nx = vmath("SCALE", vmath("MULTIPLY", o["Tint"], o["Detail"], loc=(-450, 0)), scale=2.0, loc=(-250, 0), label="2*tint*detail")
    blend = vmath("SCALE", vmath("SUBTRACT", nx, classic, loc=(-50, 50)), scale=o["Multiply"], loc=(100, 50))
    mixed = vmath("ADD", classic, blend, loc=(250, 100))
    links.new(vmath("SCALE", mixed, scale=o["Weight"], loc=(450, 150)), go.inputs["Color"])
    links.new(vmath("SCALE", o["Normal"], scale=o["Weight"], loc=(450, -50)), go.inputs["Normal"])
    spec = fmath("MULTIPLY", fmath("MULTIPLY", o["Specular"], o["Normal Alpha"], (250, -200)), o["Weight"], (450, -200))
    links.new(spec, go.inputs["Specular"])
    links.new(fmath("MULTIPLY", o["Roughness"], o["Weight"], (450, -350)), go.inputs["Roughness"])
    return ng


def _layered_material(bpy, name: str, tint_image, layers: List[dict]):
    """One material blending every terrain layer of a block.

    ``layers``: dicts with ``attribute``, ``label``, ``detail`` (image), ``normal`` (image or None),
    ``scale`` (sx, sy), ``multiply`` (bool), ``specular`` and ``roughness``. The colour maths runs on
    the raw (Non-Color) texture values like the game's shader, and the sum is converted to linear
    with a Gamma 2.2 node at the end.
    """
    mat = _new_material(bpy, name)
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None) or nodes.new("ShaderNodeBsdfPrincipled")
    out = next((n for n in nodes if n.type == "OUTPUT_MATERIAL"), None) or nodes.new("ShaderNodeOutputMaterial")
    bsdf.location = (900, 0)
    out.location = (1250, 0)
    if not out.inputs["Surface"].is_linked:
        links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    group = _layer_group(bpy)

    if tint_image is not None:
        uv_t = nodes.new("ShaderNodeUVMap")
        uv_t.uv_map = "ColorMap"
        uv_t.location = (-1500, 400)
        tint_tex = nodes.new("ShaderNodeTexImage")
        tint_tex.image = tint_image
        tint_tex.extension = "EXTEND"
        tint_tex.label = "Tint (colour map)"
        tint_tex.location = (-1300, 400)
        links.new(uv_t.outputs["UV"], tint_tex.inputs["Vector"])
        tint = tint_tex.outputs["Color"]
    else:
        rgb = nodes.new("ShaderNodeRGB")
        rgb.outputs[0].default_value = (0.5, 0.5, 0.5, 1.0)
        rgb.label = "Tint (neutral)"
        rgb.location = (-1300, 400)
        tint = rgb.outputs[0]

    uv_d = nodes.new("ShaderNodeUVMap")
    uv_d.uv_map = "TerrainDetail"
    uv_d.location = (-1700, 0)

    def add(node_type, a, b, loc):
        n = nodes.new(node_type)
        n.operation = "ADD"
        n.location = loc
        links.new(a, n.inputs[0])
        links.new(b, n.inputs[1])
        return n.outputs[0]

    acc = {"Color": None, "Normal": None, "Specular": None, "Roughness": None, "Weight": None}
    for i, layer in enumerate(layers):
        y = -i * 420
        frame = nodes.new("NodeFrame")
        frame.label = layer["label"][:63]
        attr = nodes.new("ShaderNodeAttribute")
        attr.attribute_type = "GEOMETRY"
        attr.attribute_name = layer["attribute"]
        attr.location = (-1100, y + 100)
        mapping = nodes.new("ShaderNodeMapping")
        mapping.inputs["Scale"].default_value = (layer["scale"][0], layer["scale"][1], 1.0)
        mapping.location = (-1400, y)
        links.new(uv_d.outputs["UV"], mapping.inputs["Vector"])
        for n in (attr, mapping):
            n.parent = frame
        g = nodes.new("ShaderNodeGroup")
        g.node_tree = group
        g.label = layer["label"][:63]
        g.location = (-400, y)
        g.inputs["Multiply"].default_value = 1.0 if layer["multiply"] else 0.0
        g.inputs["Specular"].default_value = layer["specular"]
        g.inputs["Roughness"].default_value = layer["roughness"]
        links.new(_factor(attr), g.inputs["Weight"])
        links.new(tint, g.inputs["Tint"])
        for key, img, loc in (("Detail", layer["detail"], (-1050, y - 40)), ("Normal", layer["normal"], (-750, y - 160))):
            if img is None:
                continue
            tex = nodes.new("ShaderNodeTexImage")
            tex.image = img
            tex.label = f"{key} {layer['scale'][0]:g}x"
            tex.location = loc
            tex.parent = frame
            links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
            col = tex.outputs["Color"]
            if key == "Normal" and NORMAL_FLIP_GREEN:
                # Tile binormals run along +t of UV 1, the layer's -V: same green flip as models.
                flip = nodes.new("ShaderNodeVectorMath")
                flip.operation = "MULTIPLY_ADD"
                flip.label = "flip green"
                flip.location = (loc[0] + 150, loc[1] - 200)
                flip.inputs[1].default_value = (1.0, -1.0, 1.0)
                flip.inputs[2].default_value = (0.0, 1.0, 0.0)
                flip.parent = frame
                links.new(col, flip.inputs[0])
                col = flip.outputs[0]
            links.new(col, g.inputs[key])
            links.new(tex.outputs["Alpha"], g.inputs[f"{key} Alpha"])
        sums = (
            ("Color", "ShaderNodeVectorMath", g.outputs["Color"]),
            ("Normal", "ShaderNodeVectorMath", g.outputs["Normal"]),
            ("Specular", "ShaderNodeMath", g.outputs["Specular"]),
            ("Roughness", "ShaderNodeMath", g.outputs["Roughness"]),
            ("Weight", "ShaderNodeMath", _factor(attr)),
        )
        for j, (key, node_type, sock) in enumerate(sums):
            acc[key] = sock if acc[key] is None else add(node_type, acc[key], sock, (-150 + j * 40, y - j * 60))

    # Faces without layers (or weights summing below 1) show the tint with default shading.
    rem = nodes.new("ShaderNodeMath")
    rem.operation = "SUBTRACT"
    rem.use_clamp = True
    rem.label = "1 - layer weights"
    rem.location = (200, 300)
    rem.inputs[0].default_value = 1.0
    if acc["Weight"] is not None:
        links.new(acc["Weight"], rem.inputs[1])
    else:
        rem.inputs[1].default_value = 0.0

    def scaled(vec_in, default_vec, loc):
        n = nodes.new("ShaderNodeVectorMath")
        n.operation = "SCALE"
        n.location = loc
        if vec_in is not None:
            links.new(vec_in, n.inputs[0])
        else:
            n.inputs[0].default_value = default_vec[:3]
        links.new(rem.outputs[0], n.inputs[3])
        return n.outputs[0]

    color = scaled(tint, None, (400, 300))
    normal = scaled(None, _FLAT_NORMAL, (400, 100))
    if acc["Color"] is not None:
        color = add("ShaderNodeVectorMath", acc["Color"], color, (550, 300))
        normal = add("ShaderNodeVectorMath", acc["Normal"], normal, (550, 100))
    gamma = nodes.new("ShaderNodeGamma")
    gamma.label = "to linear"
    gamma.inputs["Gamma"].default_value = 2.2
    gamma.location = (700, 300)
    links.new(color, gamma.inputs["Color"])
    links.new(gamma.outputs["Color"], bsdf.inputs["Base Color"])

    nmap = nodes.new("ShaderNodeNormalMap")
    nmap.uv_map = "TerrainDetail"
    nmap.location = (700, -100)
    links.new(normal, nmap.inputs["Color"])
    links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    rough = nodes.new("ShaderNodeMath")
    rough.operation = "MULTIPLY_ADD"
    rough.location = (700, -300)
    links.new(rem.outputs[0], rough.inputs[0])
    rough.inputs[1].default_value = _TINT_ROUGHNESS
    if acc["Roughness"] is not None:
        links.new(acc["Roughness"], rough.inputs[2])
    else:
        rough.inputs[2].default_value = 0.0
    links.new(rough.outputs[0], bsdf.inputs["Roughness"])
    if "Specular IOR Level" in bsdf.inputs:
        # Game specular (SpecularValue x normal-map alpha, 0..1) -> 0..0.5 IOR level; 0.5 = plain dielectric.
        spec = nodes.new("ShaderNodeMath")
        spec.operation = "MULTIPLY_ADD"
        spec.use_clamp = True
        spec.location = (700, -450)
        if acc["Specular"] is not None:
            links.new(acc["Specular"], spec.inputs[0])
        else:
            spec.inputs[0].default_value = 0.0
        spec.inputs[1].default_value = 0.5
        spec.inputs[2].default_value = 0.0
        links.new(spec.outputs[0], bsdf.inputs["Specular IOR Level"])
    mat["sto_terrain_layers"] = json.dumps([layer["label"] for layer in layers])
    return mat


def _load_terrain_layers(
    material_names: List[str],
    material_lookup: Callable[[str], TerrainMaterialDef],
    texture_loader: Callable[[str], object],
) -> List[dict]:
    """Resolve each terrain material and load its textures (Non-Color). Layers without a detail texture are skipped."""
    layers = []
    for i, mname in enumerate(material_names):
        mdef = material_lookup(mname)
        detail = texture_loader(mdef.detail_texture) if mdef.detail_texture else None
        if detail is None:
            continue
        normal = texture_loader(mdef.normal_texture) if mdef.normal_texture else None
        layers.append(
            {
                "index": i,
                "attribute": f"TerrainLayer_{i}",
                "label": mname,
                "detail": detail,
                "normal": normal,
                "scale": tuple(mdef.scale),
                "multiply": uses_multiply_blend(float(detail.get("sto_alpha_mean", 0.5))),
                "specular": float(mdef.specular_value),
                "roughness": roughness_from_exponent(mdef.specular_exponent),
            }
        )
    return layers


def _color_map_material(bpy, name: str, image):
    mat = _new_material(bpy, name)
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = _TINT_ROUGHNESS
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.2
    if image is not None:
        uv = nt.nodes.new("ShaderNodeUVMap")
        uv.uv_map = "ColorMap"
        uv.location = (-700, 200)
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = image
        tex.interpolation = "Linear"
        tex.extension = "EXTEND"
        tex.location = (-450, 200)
        nt.links.new(uv.outputs["UV"], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (0.35, 0.32, 0.27, 1.0)
    return mat


def build_terrain_object(
    result: TerrainLoadResult,
    name: str,
    *,
    scale: float = 0.3048,
    import_materials: bool = True,
    import_normals: bool = True,
    import_weights: bool = True,
    pack_textures: bool = True,
    weld: bool = True,
    material_lookup: Optional[Callable[[str], TerrainMaterialDef]] = None,
    texture_loader: Optional[Callable[[str], object]] = None,
):
    """Build one Blender mesh object from a decoded terrain block. Returns the object, or None.

    With ``material_lookup`` (terrain material name -> :class:`TerrainMaterialDef`) and
    ``texture_loader`` (archive path -> Non-Color Blender image, or None) the block gets the layered
    material; otherwise it shows the colour map alone.
    """
    import bpy

    merged = merge_terrain_tiles(result, weld=weld)
    positions, tris = merged["positions"], merged["tris"]
    if len(positions) == 0 or len(tris) == 0:
        return None

    mesh = bpy.data.meshes.new(name=name[:63])
    verts = cryptic_to_blender_vec3(positions) * np.float32(scale)
    mesh.vertices.add(len(verts))
    mesh.vertices.foreach_set("co", np.ascontiguousarray(verts, dtype=np.float32).ravel())
    n_tri = len(tris)
    # The (x, y, z) -> (x, -z, y) basis change keeps handedness, so the file winding already
    # faces up in Blender.
    tris_b = np.ascontiguousarray(tris, dtype=np.int32)
    corner_src = np.ascontiguousarray(merged["corner_src"])
    mesh.loops.add(n_tri * 3)
    mesh.loops.foreach_set("vertex_index", tris_b.ravel())
    mesh.polygons.add(n_tri)
    mesh.polygons.foreach_set("loop_start", np.arange(0, n_tri * 3, 3, dtype=np.int32))
    mesh.polygons.foreach_set("loop_total", np.full(n_tri, 3, dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(n_tri, dtype=bool))

    mosaic = build_color_mosaic(result.tiles) if import_materials else None
    if mosaic is not None:
        corner_pos = positions[tris_b.ravel()]
        uv = mosaic.uv_for(corner_pos[:, 0].astype(np.float64), corner_pos[:, 2].astype(np.float64))
        layer = mesh.uv_layers.new(name="ColorMap")
        layer.data.foreach_set("uv", np.ascontiguousarray(uv, dtype=np.float32).ravel())

    layers: List[dict] = []
    if import_materials and material_lookup is not None and texture_loader is not None:
        names, layer_w = compute_layer_weights(merged)
        layers = _load_terrain_layers(names, material_lookup, texture_loader)
        for layer in layers:
            a = mesh.attributes.new(name=layer["attribute"], type="FLOAT", domain="CORNER")
            a.data.foreach_set("value", np.ascontiguousarray(layer_w[:, layer["index"]], dtype=np.float32))
        if layers:
            # UV 1 is (s, t) with t running down the image (D3D); Blender's v runs up, so t -> -t.
            duv = merged["detail_uv"][corner_src]
            duv_layer = mesh.uv_layers.new(name="TerrainDetail")
            duv_layer.data.foreach_set("uv", np.ascontiguousarray(np.c_[duv[:, 0], -duv[:, 1]], dtype=np.float32).ravel())

    if import_weights:
        w = merged["weights"][corner_src]
        attr = mesh.color_attributes.new(name="TerrainWeights", type="BYTE_COLOR", domain="CORNER")
        attr.data.foreach_set("color", np.ascontiguousarray(w, dtype=np.float32).ravel())
        fs = mesh.attributes.new(name="terrain_set", type="INT", domain="FACE")
        fs.data.foreach_set("value", np.ascontiguousarray(merged["face_set"], dtype=np.int32))

    mesh.update(calc_edges=True)

    if import_normals:
        n = cryptic_to_blender_vec3(merged["normals"][corner_src])
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        ok = ln[:, 0] > 1e-6
        n[ok] /= ln[ok]
        n[~ok] = (0.0, 0.0, 1.0)
        mesh.normals_split_custom_set(np.ascontiguousarray(n, dtype=np.float32))

    mesh.validate(verbose=False)

    if import_materials:
        if layers:
            # The layered shader does the game's tint maths on raw values, so the mosaic is Non-Color.
            img = _mosaic_image(bpy, mosaic, f"{name}_Tint", pack_textures, "Non-Color") if mosaic is not None else None
            mesh.materials.append(_layered_material(bpy, f"{name}_Mat", img, layers))
        else:
            img = _mosaic_image(bpy, mosaic, f"{name}_Color", pack_textures) if mosaic is not None else None
            mesh.materials.append(_color_map_material(bpy, f"{name}_Mat", img))

    ob = bpy.data.objects.new(name[:63], mesh)
    ob["sto_terrain_block"] = result.block
    ob["sto_terrain_lod"] = result.lod
    ob["sto_terrain_tiles"] = len(result.tiles)
    ob["sto_terrain_sets"] = json.dumps(merged["sets"])
    ob["sto_terrain_layers"] = json.dumps([[ly["attribute"], ly["label"], list(ly["scale"])] for ly in layers])
    return ob
