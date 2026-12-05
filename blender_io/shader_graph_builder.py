"""Build Blender node trees from STO shader-template graphs.

A :class:`core.material_db.MaterialGraph` is the game's own material description: a graph of
shader ops ending in an ``Output`` op. This module translates each op into Blender nodes following
its HLSL in ``shaders/d3d/ops/<op>.phl`` (shipped with the client), then maps the ``Output`` op's
inputs onto a Principled BSDF the way ``output.phl`` and ``standard.lightingmodel`` combine them.

Values are float4, as in the shaders. Each value is held as an ``xyz`` part (a 3-tuple or a vector
socket) and a ``w`` part (a float or a float socket), built lazily, so a channel nobody reads
creates no nodes, and constant sub-expressions are folded in Python.

The graph's maths runs on raw texel values (textures load as Non-Color), as in the game. The
colour outputs (LitColor, UnlitColor, SpecularColor) are converted to linear with a Gamma 2.2 node,
the same convention as the terrain shader (see ``docs/formats/terrain.md``).
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from ..core.material_db import (
    REFLECTION_NONE,
    GraphOp,
    MaterialGraph,
)

_LOG = logging.getLogger(__name__)

UV_LAYER_NAMES = ("UVMap", "UVMap_2")
VERTEX_COLOR_NAME = "Color"
# The meshes' stored binormals run along +V of the game's UVs (``dP/dv``, down the image; measured
# on retail .mset files), so along -V of Blender's flipped UVs: game binormal = -cross(N, T) on
# unmirrored UVs. The normal maps agree: their green is the slope down the image (DirectX style).
GAME_BINORMAL_SIGN = -1.0
# Blender's Normal Map node takes green along its bitangent (+V, up the image): flip it.
NORMAL_FLIP_GREEN = True
GAMMA = 2.2

_VEC_FOLD = {
    "ADD": lambda a, b: a + b,
    "SUBTRACT": lambda a, b: a - b,
    "MULTIPLY": lambda a, b: a * b,
    "DIVIDE": lambda a, b: a / b if b else 0.0,
    "MINIMUM": min,
    "MAXIMUM": max,
    "POWER": lambda a, b: (a**b) if (a > 0 or float(b).is_integer()) and not (a == 0 and b < 0) else 0.0,
}
# Blender Math node operation name for each VectorMath one, where they differ.
_FLOAT_OP = {"FRACTION": "FRACT"}


def _fold1(op: str, a: float) -> float:
    if op == "FLOOR":
        return float(math.floor(a))
    if op in ("FRACTION", "FRACT"):
        return a - math.floor(a)
    if op == "ABSOLUTE":
        return abs(a)
    if op == "SQRT":
        return math.sqrt(a) if a > 0 else 0.0
    if op == "SINE":
        return math.sin(a)
    if op == "COSINE":
        return math.cos(a)
    raise KeyError(op)


def _is_const(x) -> bool:
    return isinstance(x, (tuple, float, int))


class Val:
    """A float4 value: ``xyz`` (3-tuple or vector socket) and ``w`` (float or socket), built on demand."""

    __slots__ = ("_xyz", "_w", "native_uv")

    def __init__(self, xyz, w, native_uv=None) -> None:
        self._xyz = xyz
        self._w = w
        self.native_uv = native_uv  # a Blender UV socket when this value is an untouched texcoord

    def xyz(self):
        if callable(self._xyz):
            self._xyz = self._xyz()
        return self._xyz

    def w(self):
        if callable(self._w):
            self._w = self._w()
        return self._w

    @staticmethod
    def const(v: Sequence[float]) -> "Val":
        v = tuple(float(x) for x in v) + (0.0,) * 4
        return Val((v[0], v[1], v[2]), v[3])

    @staticmethod
    def splat(s: float) -> "Val":
        s = float(s)
        return Val((s, s, s), s)


ZERO = (0.0, 0.0, 0.0)

# TimeGradient ops follow the game's time of day, held in this scene custom property (hours, 0..24).
TIME_OF_DAY_PROP = "sto_time_of_day"
DEFAULT_TIME_OF_DAY = 0.0  # midnight: night-time glows (the common 18:00 -> 05:00 gradient) are on


def ensure_time_of_day_property(scene) -> None:
    if TIME_OF_DAY_PROP in scene:
        return
    scene[TIME_OF_DAY_PROP] = DEFAULT_TIME_OF_DAY
    try:
        scene.id_properties_ui(TIME_OF_DAY_PROP).update(
            min=0.0, max=24.0, soft_min=0.0, soft_max=24.0,
            description="STO time of day in hours, for materials with TimeGradient ops (night-time glows)",
        )
    except Exception:  # noqa: BLE001
        pass


def _time_gradient_params(start, start_fade, end, end_fade):
    # The client adds a day to a fade end that comes before its start (``gfxmaterials.cpp``).
    sf = start_fade + 24.0 if start_fade < start else start_fade
    ef = end_fade + 24.0 if end_fade < end else end_fade
    return sf, ef


def evaluate_time_gradient(tod, start, start_fade, end, end_fade, minimum, maximum) -> float:
    """``FadeValue`` of a TimeGradient op at ``tod`` hours (``setupDynamicConstants``)."""
    sf, ef = _time_gradient_params(start, start_fade, end, end_fade)
    t, t24 = tod, tod + 24.0
    if start < t < sf:
        g = (t - start) / (sf - start)
    elif t24 < sf:
        g = (t24 - start) / (sf - start)
    elif end < t < ef:
        g = 1.0 - (t - end) / (ef - end)
    elif t24 < ef:
        g = 1.0 - (t24 - end) / (ef - end)
    elif start < end:
        g = 1.0 if start <= t <= end else 0.0
    else:
        g = 1.0 if (t < end or t > start) else 0.0
    return minimum + (maximum - minimum) * g


def time_gradient_expression(start, start_fade, end, end_fade, minimum, maximum) -> str:
    """:func:`evaluate_time_gradient` as a Blender simple driver expression of ``t`` (0..24 hours).

    A driver expression holds at most 255 characters, so branches that cannot occur for ``t`` in
    0..24 are left out, ramps are written as ``a*t+b`` and numbers keep 6 significant digits. Blender's
    simple-expression evaluator also rejects ``and`` / ``or`` in a long conditional chain, so
    conditions are products (and) and sums (or) of comparisons.
    """
    if minimum == maximum:
        return f"{float(minimum):.6g}"
    sf, ef = _time_gradient_params(start, start_fade, end, end_fade)
    f = lambda v: f"{float(v):.6g}"  # noqa: E731

    def ramp(lo, hi, offset, falling):
        a = 1.0 / (hi - lo)
        b = (offset - lo) * a
        if falling:
            a, b = -a, 1.0 - b
        return f"{f(a)}*t+{f(b)}".replace("+-", "-")

    branches = []
    if start < 24.0 and start < sf:  # start < t < sf
        cond = f"t>{f(start)}" if sf > 24.0 else f"(t>{f(start)})*(t<{f(sf)})"
        branches.append((cond, ramp(start, sf, 0.0, False)))
    if sf > 24.0:  # t + 24 < sf
        branches.append((f"t<{f(sf - 24.0)}", ramp(start, sf, 24.0, False)))
    if end < 24.0 and end < ef:  # end < t < ef
        cond = f"t>{f(end)}" if ef > 24.0 else f"(t>{f(end)})*(t<{f(ef)})"
        branches.append((cond, ramp(end, ef, 0.0, True)))
    if ef > 24.0:  # t + 24 < ef
        branches.append((f"t<{f(ef - 24.0)}", ramp(end, ef, 24.0, True)))
    inner = f"(t>={f(start)})*(t<={f(end)})" if start < end else f"((t<{f(end)})+(t>{f(start)})>0.5)"
    g = "".join(f"{v} if {c} else " for c, v in branches) + inner
    return f"{f(minimum)}+{f(maximum - minimum)}*({g})".replace("+-", "-")


class GraphTranslator:
    """Translate one :class:`MaterialGraph` into the nodes of a Blender material."""

    def __init__(
        self,
        mat,
        graph: MaterialGraph,
        *,
        load_image: Callable[[str], object],
        tint_colors: Optional[Sequence[Tuple[float, float, float, float]]] = None,
        fps: float = 30.0,
        load_env: Optional[Callable[[str], Optional[Tuple[object, str]]]] = None,
        screen_value: float = 0.0,
    ) -> None:
        self.mat = mat
        self.load_env = load_env
        self.screen_value = float(screen_value)  # what the SCREEN_COLOR_OPS return
        self._colours = None
        self.graph = graph
        self.nodes = mat.node_tree.nodes
        self.links = mat.node_tree.links
        self.load_image = load_image
        self.tint_colors = list(tint_colors or ())
        self.fps = float(fps) or 30.0
        self.unsupported: Counter = Counter()
        self._cache: Dict[Tuple[str, str], Val] = {}
        self._busy: set = set()
        self._sep: Dict[int, object] = {}
        self._uv: Dict[int, Val] = {}
        self._time: Optional[Val] = None
        self._color0: Optional[Val] = None
        self._screen_uv: Optional[Val] = None
        self._uv_projection = None
        self._img_nodes: Dict[Tuple[int, int], object] = {}

    # -- node primitives -------------------------------------------------------------------------

    def _new(self, kind: str, label: str = ""):
        n = self.nodes.new(kind)
        if label:
            n.label = label
        return n

    def _link(self, src, dst) -> None:
        self.links.new(src, dst)

    def _set(self, sock, value) -> None:
        if _is_const(value):
            if isinstance(value, tuple):
                if len(sock.default_value) == 4:
                    sock.default_value = (*value[:3], 1.0)
                else:
                    sock.default_value = value[:3]
            else:
                sock.default_value = float(value)
        else:
            self._link(value, sock)

    def vec(self, op: str, *args):
        """VectorMath ``op`` on 3-tuples/sockets, folded when every argument is constant."""
        if all(_is_const(a) for a in args):
            if len(args) == 1:
                return tuple(_fold1(op, a) for a in args[0])
            if op == "MULTIPLY_ADD":
                a, b, c = args
                return tuple(x * y + z for x, y, z in zip(a, b, c))
            f = _VEC_FOLD[op]
            return tuple(f(x, y) for x, y in zip(args[0], args[1]))
        # Cheap identities
        if len(args) == 2:
            a, b = args
            if op == "MULTIPLY" and b == (1.0, 1.0, 1.0):
                return a
            if op == "MULTIPLY" and a == (1.0, 1.0, 1.0):
                return b
            if op in ("ADD", "SUBTRACT") and b == ZERO:
                return a
            if op == "ADD" and a == ZERO:
                return b
        n = self._new("ShaderNodeVectorMath")
        n.operation = op
        for i, a in enumerate(args):
            self._set(n.inputs[i], a)
        return n.outputs[0]

    def flt(self, op: str, *args, clamp: bool = False):
        """Math ``op`` on floats/sockets, folded when every argument is constant."""
        op = _FLOAT_OP.get(op, op)
        if all(_is_const(a) for a in args):
            if len(args) == 1:
                r = _fold1(op, float(args[0]))
            elif op == "MULTIPLY_ADD":
                r = float(args[0]) * float(args[1]) + float(args[2])
            elif op == "GREATER_THAN":
                r = 1.0 if float(args[0]) > float(args[1]) else 0.0
            elif op == "LESS_THAN":
                r = 1.0 if float(args[0]) < float(args[1]) else 0.0
            else:
                r = float(_VEC_FOLD[op](float(args[0]), float(args[1])))
            return min(1.0, max(0.0, r)) if clamp else r
        if len(args) == 2 and not clamp:
            a, b = args
            if op == "MULTIPLY" and b == 1.0:
                return a
            if op == "MULTIPLY" and a == 1.0:
                return b
            if op in ("ADD", "SUBTRACT") and b == 0.0:
                return a
        n = self._new("ShaderNodeMath")
        n.operation = op
        n.use_clamp = clamp
        for i, a in enumerate(args):
            self._set(n.inputs[i], a)
        return n.outputs[0]

    def comp(self, v: Val, i: int):
        """Scalar channel ``i`` (0..3) of ``v``."""
        if i == 3:
            return v.w()
        xyz = v.xyz()
        if _is_const(xyz):
            return float(xyz[i])
        key = xyz.as_pointer()
        sep = self._sep.get(key)
        if sep is None:
            sep = self._new("ShaderNodeSeparateXYZ")
            self._link(xyz, sep.inputs[0])
            self._sep[key] = sep
        return sep.outputs[i]

    def combine(self, x, y, z):
        if _is_const(x) and _is_const(y) and _is_const(z):
            return (float(x), float(y), float(z))
        n = self._new("ShaderNodeCombineXYZ")
        for i, c in enumerate((x, y, z)):
            self._set(n.inputs[i], c)
        return n.outputs[0]

    def dot3(self, a, b):
        """3-component dot product of 3-tuples/sockets (a float or a float socket)."""
        if _is_const(a) and _is_const(b):
            return float(sum(x * y for x, y in zip(a, b)))
        return self.vec("DOT_PRODUCT", a, b).node.outputs["Value"]

    def splat3(self, s):
        return (float(s),) * 3 if _is_const(s) else self.combine(s, s, s)

    # -- value-level helpers ---------------------------------------------------------------------

    def v_bin(self, op: str, a: Val, b: Val) -> Val:
        return Val(lambda: self.vec(op, a.xyz(), b.xyz()), lambda: self.flt(op, a.w(), b.w()))

    def v_un(self, op: str, a: Val) -> Val:
        return Val(lambda: self.vec(op, a.xyz()), lambda: self.flt(op, a.w()))

    def v_madd(self, a: Val, b: Val, c: Val) -> Val:
        return Val(
            lambda: self.vec("MULTIPLY_ADD", a.xyz(), b.xyz(), c.xyz()),
            lambda: self.flt("MULTIPLY_ADD", a.w(), b.w(), c.w()),
        )

    def v_lerp(self, b: Val, a: Val, wgt: Val) -> Val:
        """HLSL ``lerp(b, a, wgt)`` = ``b + (a - b) * wgt``."""
        return self.v_madd(self.v_bin("SUBTRACT", a, b), wgt, b)

    def v_clamp01(self, a: Val) -> Val:
        return self.v_bin("MINIMUM", self.v_bin("MAXIMUM", a, Val.splat(0.0)), Val.splat(1.0))

    def v_scalar(self, s) -> Val:
        return Val(lambda: self.splat3(s), s)

    def swizzle(self, v: Val, sw: Tuple[int, int, int, int]) -> Val:
        if tuple(sw) == (0, 1, 2, 3):
            return v
        if sw[0] == sw[1] == sw[2]:
            return Val(lambda: self.splat3(self.comp(v, sw[0])), lambda: self.comp(v, sw[3]))
        return Val(
            lambda: self.combine(self.comp(v, sw[0]), self.comp(v, sw[1]), self.comp(v, sw[2])),
            lambda: self.comp(v, sw[3]),
        )

    # -- engine-provided inputs ------------------------------------------------------------------

    def uv(self, index: int) -> Val:
        index = 1 if index == 1 else 0
        v = self._uv.get(index)
        if v is None:
            node = self._new("ShaderNodeUVMap", f"TexCoord{index}")
            node.uv_map = UV_LAYER_NAMES[index]
            native = node.outputs["UV"]
            # Game UV = (u, 1 - v) of Blender's UV (the importer flips V)
            v = Val(lambda: self.vec("MULTIPLY_ADD", native, (1.0, -1.0, 0.0), (0.0, 1.0, 0.0)), 0.0, native)
            self._uv[index] = v
        return v

    def screen_uv(self) -> Val:
        """``getVPosNormalized``: the pixel's 0..1 screen position, origin at the top left.

        Blender's Window coordinates have their origin at the bottom left: game = ``(x, 1 - y)``.
        A texture sampled there reads Window itself (``sample`` flips V back), so it rides along as
        ``native_uv``.
        """
        if self._screen_uv is None:
            window = self._new("ShaderNodeTexCoord", "ScreenTexCoord").outputs["Window"]
            self._screen_uv = Val(
                lambda: self.vec("MULTIPLY_ADD", window, (1.0, -1.0, 0.0), (0.0, 1.0, 1.0)), 1.0, window
            )
        return self._screen_uv

    def uv_projection(self):
        """``calcUVProjection(tangent, binormal, view)`` = ``(-T·V, -B·V)``; V points at the camera.

        T is the UV map's tangent and B the game binormal (``GAME_BINORMAL_SIGN · cross(N, T)``).
        Blender gives no bitangent sign, so on mirrored UV islands the V offset comes out reversed.
        """
        if self._uv_projection is None:
            geo = self._new("ShaderNodeNewGeometry")
            tan = self._new("ShaderNodeTangent", "Tangent (TexCoord0)")
            tan.direction_type = "UV_MAP"
            tan.uv_map = UV_LAYER_NAMES[0]
            n, view, tg = geo.outputs["Normal"], geo.outputs["Incoming"], tan.outputs["Tangent"]
            bitangent = self.vec("CROSS_PRODUCT", n, tg)
            self._uv_projection = (
                self.flt("MULTIPLY", self.dot3(tg, view), -1.0),
                self.flt("MULTIPLY", self.dot3(bitangent, view), -GAME_BINORMAL_SIGN),
            )
        return self._uv_projection

    def time(self) -> Val:
        """Seconds, driven by the scene frame (the game's looping global timer)."""
        if self._time is None:
            node = self._new("ShaderNodeValue", "Time (s)")
            sock = node.outputs[0]
            try:
                fcurve = sock.driver_add("default_value")
                fcurve.driver.type = "SCRIPTED"
                fcurve.driver.expression = f"frame / {self.fps:g}"
            except Exception:  # noqa: BLE001 - drivers unavailable: static time 0
                sock.default_value = 0.0
            self._time = self.v_scalar(sock)
        return self._time

    def time_gradient(self, start, start_fade, end, end_fade, minimum, maximum):
        """A Value node driven by the scene's time of day (``TIME_OF_DAY_PROP``, hours)."""
        expr = time_gradient_expression(start, start_fade, end, end_fade, minimum, maximum)
        node = self._new("ShaderNodeValue", "Time Gradient")
        sock = node.outputs[0]
        sock.default_value = evaluate_time_gradient(DEFAULT_TIME_OF_DAY, start, start_fade, end, end_fade, minimum, maximum)
        try:
            import bpy

            scene = bpy.context.scene
            ensure_time_of_day_property(scene)
            fcurve = sock.driver_add("default_value")
            drv = fcurve.driver
            drv.type = "SCRIPTED"
            var = drv.variables.new()
            var.name = "t"
            var.type = "SINGLE_PROP"
            var.targets[0].id_type = "SCENE"
            var.targets[0].id = scene
            var.targets[0].data_path = f'["{TIME_OF_DAY_PROP}"]'
            drv.expression = expr
        except Exception:  # noqa: BLE001 - no scene / drivers: keep the default time of day
            pass
        return sock

    def color0(self) -> Val:
        """``Color0`` (``getColor0`` in ``vs_inc.hlsl``): the object colour times the vertex colour.

        The object colour is costume colour 0 when the costume supplies colours, else white.
        """
        if self._color0 is None:
            node = self._new("ShaderNodeAttribute", "Color0 (vertex colour)")
            node.attribute_type = "GEOMETRY"
            node.attribute_name = VERTEX_COLOR_NAME
            vcol = Val(node.outputs["Vector"], node.outputs["Alpha"])
            if self.tint_colors and tuple(self.tint_colors[0]) != (1.0, 1.0, 1.0, 1.0):
                vcol = self.v_bin("MULTIPLY", vcol, Val.const(self.tint_colors[0]))
            self._color0 = vcol
        return self._color0

    # -- graph walking ---------------------------------------------------------------------------

    def inp(self, op: GraphOp, name: str, count: int = 4) -> Val:
        """Value of ``op``'s input ``name``: its edge, else its engine default, else its constant."""
        edge = op.edges.get(name.lower())
        if edge is not None:
            return self.swizzle(self.out(edge.source, edge.output), edge.swizzle)
        dt = op.default_type(name)
        if dt.startswith("texcoord"):
            return self.uv(1 if dt == "texcoord1" else 0)
        if dt == "time":
            return self.time()
        if dt == "color0":
            return self.color0()
        idef = op.defn.inputs.get(name.lower()) if op.defn is not None else None
        n = idef.count if idef is not None else count
        vals = op.value(name, max(n, 1))
        if n == 1:
            return Val.splat(vals[0])  # HLSL promotes a float1 to all four components
        return Val.const(vals)

    def connected(self, op: GraphOp, name: str) -> bool:
        return name.lower() in op.edges

    def out(self, op_name: str, output: str) -> Val:
        key = (op_name, output)
        v = self._cache.get(key)
        if v is not None:
            return v
        op = self.graph.ops.get(op_name)
        if op is None or key in self._busy:
            return Val.splat(0.0)
        self._busy.add(key)
        try:
            handler = _HANDLERS.get(op.op_type)
            v = handler(self, op, output) if handler is not None else None
            if v is None:
                v = self._unsupported(op)
            if op.defn is not None:
                odef = op.defn.outputs.get(output)
                if odef is not None and odef[1] == 1:
                    s = self.comp(v, 0)
                    v = self.v_scalar(s)
        finally:
            self._busy.discard(key)
        self._cache[key] = v
        return v

    def _unsupported(self, op: GraphOp) -> Val:
        """Pass the op's main input through (or 0) for op types without a translation."""
        self.unsupported[op.op_type] += 1
        for name in ("a", "input", "diffuse", "value", "texturein", "color", "normal"):
            if name in op.edges:
                return self.inp(op, name)
        if op.edges:
            return self.inp(op, next(iter(op.edges)))
        return Val((0.0, 0.0, 0.0), 1.0)

    # -- textures --------------------------------------------------------------------------------

    def _texture_input_name(self, op: GraphOp) -> str:
        if op.defn is not None:
            for key, idef in op.defn.inputs.items():
                kind = idef.kind.lower()
                if kind.startswith("texture") and "sampler" not in kind and "isdxt5nm" not in kind:
                    return key
        return "texture"

    def texture_dxt5nm(self, op: GraphOp) -> Optional[bool]:
        """The DXT5nm mark of the op's texture (``sto_dxt5nm`` on its image), None if unknown."""
        tex_name = op.texture(self._texture_input_name(op))
        img = self.load_image(tex_name) if tex_name else None
        if img is None or "sto_dxt5nm" not in img:
            return None
        return bool(img["sto_dxt5nm"])

    def sample(self, op: GraphOp, tc: Val, *, normal: bool = False) -> Val:
        """``sampleTex`` of the op's texture at game UV ``tc``: ``Val(rgb, a)`` of raw texels."""
        tex_name = op.texture(self._texture_input_name(op))
        img = self.load_image(tex_name) if tex_name else None
        if img is None:
            low = tex_name.lower()
            if normal or low.endswith(("_n", "_nx", "_ns")):
                return Val((0.5, 0.5, 1.0), 0.5)  # flat normal, also as DXT5nm (A = G = 0.5)
            if "black" in low:
                return Val(ZERO, 0.0)
            return Val((1.0, 1.0, 1.0), 1.0)
        uv_sock = tc.native_uv if tc.native_uv is not None else self.vec(
            "MULTIPLY_ADD", tc.xyz(), (1.0, -1.0, 0.0), (0.0, 1.0, 0.0)
        )
        key = (img.as_pointer(), uv_sock if _is_const(uv_sock) else uv_sock.as_pointer())
        node = self._img_nodes.get(key)
        if node is None:
            node = self._new("ShaderNodeTexImage", op.name)
            node.image = img
            node.extension = "REPEAT"
            self._set(node.inputs["Vector"], uv_sock)
            self._img_nodes[key] = node
        return Val(node.outputs["Color"], node.outputs["Alpha"])

    def range_expand(self, v: Val) -> Val:
        return Val(lambda: self.vec("MULTIPLY_ADD", v.xyz(), (2.0, 2.0, 2.0), (-1.0, -1.0, -1.0)), v.w)

    def reconstruct_z(self, x, y):
        """``(x, y, sqrt(saturate(1 - x² - y²)))``."""
        xx = self.flt("MULTIPLY", x, x)
        yy = self.flt("MULTIPLY", y, y)
        zz = self.flt("SUBTRACT", self.flt("SUBTRACT", 1.0, xx), yy, clamp=True)
        return self.combine(x, y, self.flt("SQRT", zz))

    # -- Output ----------------------------------------------------------------------------------

    def colour_outputs(self):
        """``(LitColor, UnlitColor, refl_weight, refl_add_weight, env)`` of the Output op, raw values.

        The material's own reflection map (``env``) is already applied to the two colours, as
        ``output.phl`` does. ``refl_weight`` / ``refl_add_weight`` are None without reflection.
        Built once and cached.
        """
        if self._colours is not None:
            return self._colours
        g = self.graph
        op = g.output_op
        lit = self.inp(op, "LitColor", 3).xyz()
        unlit = self.inp(op, "UnlitColor", 3).xyz() if self.connected(op, "UnlitColor") else ZERO
        if g.engine_tint:
            # applyVertexColorTint: templates that do not tint themselves are tinted by Color0
            # (object colour x vertex colour), e.g. a helmet visor takes its costume colour 0.
            c0 = self.color0().xyz()
            if not (_is_const(lit) and lit == ZERO):
                lit = self.vec("MULTIPLY", lit, c0)
            if not (_is_const(unlit) and unlit == ZERO):
                unlit = self.vec("MULTIPLY", unlit, c0)

        # Reflection weights (output.phl): reflection_weight = RW * (1 - RAP) blends the albedo towards
        # albedo * env; reflection_add_weight = RW * RAP adds env * weight on top.
        rw = radd = None
        env = None
        if g.reflection != REFLECTION_NONE and self.connected(op, "ReflectionWeight"):
            rw_in = self.comp(self.inp(op, "ReflectionWeight", 1), 0)
            rap = self.flt("MINIMUM", self.flt("MAXIMUM", self.comp(self.inp(op, "ReflectionAddPercent", 1), 0), 0.0), 1.0)
            rw = self.flt("MULTIPLY", rw_in, self.flt("SUBTRACT", 1.0, rap), clamp=True)
            radd = self.flt("MULTIPLY", rw_in, rap, clamp=True)
            env = self.reflection_env(op)
        if env is not None:
            # The material's own cube map / sphere map, applied as the game does.
            if not (_is_const(rw) and rw == 0.0):
                lit = self.vec("MULTIPLY", lit, self.vec("MULTIPLY_ADD", self.vec("SUBTRACT", env, (1.0, 1.0, 1.0)), self.splat3(rw), (1.0, 1.0, 1.0)))
            if not (_is_const(radd) and radd == 0.0):
                unlit = self.vec("MULTIPLY_ADD", env, self.splat3(radd), unlit)
        self._colours = (lit, unlit, rw, radd, env)
        return self._colours

    def build_output(self, bsdf, out_node) -> None:
        g = self.graph
        op = g.output_op
        if op is None:
            return

        def gamma(xyz):
            if _is_const(xyz):
                return tuple(max(0.0, c) ** GAMMA for c in xyz)
            n = self._new("ShaderNodeGamma", "to linear")
            self._link(xyz, n.inputs["Color"])
            n.inputs["Gamma"].default_value = GAMMA
            return n.outputs["Color"]

        lit, unlit, rw, radd, env = self.colour_outputs()

        # Alpha: blended, cut out at AlphaRef (step), or opaque (OPAQUE when Alpha is a constant).
        alpha = None
        if self.connected(op, "Alpha"):
            a = self.comp(self.inp(op, "Alpha"), 3)
            ref = self.comp(self.inp(op, "AlphaRef", 1), 0)
            if g.alpha_blended:
                alpha = self.flt("MINIMUM", self.flt("MAXIMUM", a, 0.0), 1.0)
            elif g.alpha_cutout:
                alpha = self.flt("GREATER_THAN", a, self.flt("SUBTRACT", ref, 1e-4))
            if _is_const(alpha) and float(alpha) >= 1.0:
                alpha = None

        if g.additive or g.unlit:
            # Unlit / additive: the colour is emitted as-is (additive adds onto what is behind).
            emit = self.vec("ADD", lit, unlit)
            if g.additive:
                if alpha is not None:
                    emit = self.vec("MULTIPLY", emit, self.splat3(alpha))
                em = self._new("ShaderNodeEmission")
                self._set(em.inputs["Color"], gamma(emit))
                tr = self._new("ShaderNodeBsdfTransparent")
                add = self._new("ShaderNodeAddShader")
                self._link(tr.outputs[0], add.inputs[0])
                self._link(em.outputs[0], add.inputs[1])
                self._link(add.outputs[0], out_node.inputs["Surface"])
                self._set_render_method(blended=True)
                return
            self._set(bsdf.inputs["Base Color"], (0.0, 0.0, 0.0))
            self._set(bsdf.inputs["Emission Color"], gamma(emit))
            bsdf.inputs["Emission Strength"].default_value = 1.0
        else:
            self._set(bsdf.inputs["Base Color"], gamma(lit))
            if not (_is_const(unlit) and unlit == ZERO):
                self._set(bsdf.inputs["Emission Color"], gamma(unlit))
                bsdf.inputs["Emission Strength"].default_value = 1.0

        if alpha is not None:
            self._set(bsdf.inputs["Alpha"], alpha)
            # Soft alpha (window pods and other decals included) is blended: dithered turns the glow
            # gradients into per-pixel noise in EEVEE. Blended surfaces are drawn after, and depth-tested
            # against, the opaque hull they sit on, so they need no sorting against it.
            self._set_render_method(blended=g.alpha_blended)

        # Normal (tangent space, -1..1)
        if self.connected(op, "Normal"):
            n_ts = self.inp(op, "Normal", 3).xyz()
            if NORMAL_FLIP_GREEN:
                n_ts = self.vec("MULTIPLY", n_ts, (1.0, -1.0, 1.0))
            col = self.vec("MULTIPLY_ADD", n_ts, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            if not _is_const(col):
                nm = self._new("ShaderNodeNormalMap")
                nm.space = "TANGENT"
                nm.uv_map = UV_LAYER_NAMES[0]
                self._link(col, nm.inputs["Color"])
                self._link(nm.outputs["Normal"], bsdf.inputs["Normal"])

        # Specular: Blinn-Phong spec_color = SpecularValue * SpecularColor, power = clamp(exp * 128, 0.25, 128).
        # IOR Level 1 doubles the dielectric F0 (0.08): full game specular maps to level 1.
        spec_val = self.comp(self.inp(op, "SpecularValue", 1), 0)
        spec_col = self.inp(op, "SpecularColor", 3).xyz()
        spec_col_lin = gamma(spec_col)
        peak = self._max3(spec_col_lin)
        level = self.flt("MULTIPLY", spec_val, peak, clamp=True)
        self._set(bsdf.inputs["Specular IOR Level"], level)
        if not (_is_const(spec_col_lin) and spec_col_lin == (1.0, 1.0, 1.0)):
            tint = self.vec("DIVIDE", spec_col_lin, self.splat3(self.flt("MAXIMUM", peak, 1e-4)))
            self._set(bsdf.inputs["Specular Tint"], tint)
        exp = self.comp(self.inp(op, "SpecularExponent", 1), 0)
        power = self.flt("MINIMUM", self.flt("MAXIMUM", self.flt("MULTIPLY", exp, 128.0), 0.25), 128.0)
        # Beckmann/GGX alpha ~ sqrt(2 / (n + 2)); Blender roughness = sqrt(alpha)
        rough = self.flt("POWER", self.flt("DIVIDE", 2.0, self.flt("ADD", power, 2.0)), 0.25)
        self._set(bsdf.inputs["Roughness"], self.flt("MAXIMUM", rough, 0.3) if not _is_const(rough) else max(0.3, rough))

        # Reflection of Blender's world (``0_from_sky_file``, the sky): reflection_weight tints the
        # reflection by the albedo, like a metal -> Metallic. reflection_add_weight adds it untinted and
        # without Fresnel -> a clear coat whose F0 equals that weight.
        if rw is not None and env is None:
            if not (_is_const(rw) and rw == 0.0):
                self._set(bsdf.inputs["Metallic"], rw)
            if not (_is_const(radd) and radd == 0.0):
                # F0 = ((n - 1) / (n + 1))^2  =>  n = (1 + sqrt(F0)) / (1 - sqrt(F0)); F0 capped at 0.81
                root = self.flt("SQRT", self.flt("MINIMUM", radd, 0.81))
                ior = self.flt("DIVIDE", self.flt("ADD", 1.0, root), self.flt("SUBTRACT", 1.0, root))
                bsdf.inputs["Coat Weight"].default_value = 1.0
                self._set(bsdf.inputs["Coat IOR"], ior)
                bias = self.comp(self.inp(op, "ReflectionMIPBias", 1), 0)
                # mip bias 0 = sharp mirror; ~10 = fully blurred
                self._set(bsdf.inputs["Coat Roughness"], self.flt("MULTIPLY", bias, 0.08, clamp=True))

    def reflection_env(self, op: GraphOp):
        """The material's own reflection map times ``ReflectionColorMask`` (raw texels), or None.

        ``GetSkyReflectionSample`` (``ps_inc.hlsl``): a cube map is looked up with the world-space
        reflection vector; a sphere map at ``R_view.xy * (0.5, -0.5) + (0.5, -0.5)`` (with the V flip,
        Blender UV ``0.5 + 0.5 * R_view.xy``). ``0_from_sky_file`` (the sky) gives None.
        """
        name = op.texture("ReflectionTexture")
        low = (name or "").strip().lower()
        if self.load_env is None or not low or low == "0_from_sky_file":
            return None
        res = self.load_env(name)
        if not res:
            return None
        img, kind = res
        refl = self._new("ShaderNodeTexCoord").outputs["Reflection"]
        if kind == "cube":
            node = self._new("ShaderNodeTexEnvironment", f"{name} (cube map)")
            node.image = img
            self._link(refl, node.inputs["Vector"])
        else:
            vt = self._new("ShaderNodeVectorTransform", "reflection (camera space)")
            vt.vector_type = "VECTOR"
            vt.convert_from = "WORLD"
            vt.convert_to = "CAMERA"
            self._link(refl, vt.inputs["Vector"])
            uv = self.vec("MULTIPLY_ADD", vt.outputs["Vector"], (0.5, 0.5, 0.0), (0.5, 0.5, 0.0))
            node = self._new("ShaderNodeTexImage", f"{name} (sphere map)")
            node.image = img
            node.extension = "REPEAT"
            self._link(uv, node.inputs["Vector"])
        mask = self.inp(op, "ReflectionColorMask", 3).xyz()
        return self.vec("MULTIPLY", node.outputs["Color"], mask)

    def _max3(self, xyz):
        if _is_const(xyz):
            return max(xyz)
        return self.flt("MAXIMUM", self.flt("MAXIMUM", self.comp(Val(xyz, 0.0), 0), self.comp(Val(xyz, 0.0), 1)), self.comp(Val(xyz, 0.0), 2))

    def _set_render_method(self, *, blended: bool) -> None:
        mat = self.mat
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED" if blended else "DITHERED"
        elif hasattr(mat, "blend_method"):
            mat.blend_method = "BLEND" if blended else "CLIP"


# ---------------------------------------------------------------------------------------------
# Op translations (shaders/d3d/ops/<op>.phl)
# ---------------------------------------------------------------------------------------------

_HANDLERS: Dict[str, Callable[[GraphTranslator, GraphOp, str], Optional[Val]]] = {}


def _op(*names: str):
    def deco(fn):
        for n in names:
            _HANDLERS[n] = fn
        return fn

    return deco


@_op("multiply")
def _multiply(t: GraphTranslator, op: GraphOp, out: str):
    return t.v_bin("MULTIPLY", t.inp(op, "A"), t.inp(op, "B"))


@_op("add")
def _add(t, op, out):
    return t.v_bin("ADD", t.inp(op, "A"), t.inp(op, "B"))


@_op("subtract", "subtract_ignorealpha")
def _subtract(t, op, out):
    v = t.v_bin("SUBTRACT", t.inp(op, "A"), t.inp(op, "B"))
    return Val(v.xyz, 1.0) if op.op_type.endswith("ignorealpha") else v


@_op("divide")
def _divide(t, op, out):
    return t.v_bin("DIVIDE", t.inp(op, "A"), t.v_bin("MAXIMUM", t.inp(op, "B"), Val.splat(0.01)))


@_op("min")
def _min(t, op, out):
    return t.v_bin("MINIMUM", t.inp(op, "A"), t.inp(op, "B"))


@_op("max")
def _max(t, op, out):
    return t.v_bin("MAXIMUM", t.inp(op, "A"), t.inp(op, "B"))


@_op("invert")
def _invert(t, op, out):
    return t.v_bin("SUBTRACT", Val.splat(1.0), t.inp(op, "A"))


@_op("negate")
def _negate(t, op, out):
    return t.v_bin("SUBTRACT", Val.splat(0.0), t.inp(op, "A"))


@_op("multiplyadd")
def _multiplyadd(t, op, out):
    return t.v_madd(t.inp(op, "Input"), t.inp(op, "Scale"), t.inp(op, "Offset"))


@_op("lerp", "lerp_ignorealpha")
def _lerp(t, op, out):
    v = t.v_lerp(t.inp(op, "B"), t.inp(op, "A"), t.inp(op, "Weight"))
    return Val(v.xyz, 1.0) if op.op_type.endswith("ignorealpha") else v


@_op("lerp4")
def _lerp4(t, op, out):
    w = t.inp(op, "Weight")
    acc = None
    for i, name in enumerate("ABCD"):
        term = t.v_bin("MULTIPLY", t.v_scalar(t.comp(w, i)), t.inp(op, name))
        acc = term if acc is None else t.v_bin("ADD", acc, term)
    return acc


@_op("clamp", "saturate", "clamp_dynamic")
def _clamp(t, op, out):
    return t.v_clamp01(t.inp(op, "A"))


@_op("power", "exponent")
def _power(t, op, out):
    """``pow(Base, Exponent)``; Exponent has the same inputs and a float1 result."""
    b, e = t.inp(op, "Base"), t.inp(op, "Exponent")
    return Val(
        lambda: t.combine(*(t.flt("POWER", t.comp(b, i), t.comp(e, i)) for i in range(3))),
        lambda: t.flt("POWER", b.w(), e.w()),
    )


@_op("frac")
def _frac(t, op, out):
    return t.v_un("FRACTION", t.inp(op, "Value"))


@_op("floor")
def _floor(t, op, out):
    v, fv = t.inp(op, "Value"), t.inp(op, "FloorValues")
    x = t.flt("MULTIPLY", t.flt("FLOOR", t.flt("MULTIPLY", t.comp(v, 0), t.comp(fv, 1))), t.comp(fv, 0))
    y = t.flt("MULTIPLY", t.flt("FLOOR", t.flt("MULTIPLY", t.comp(v, 1), t.comp(fv, 3))), t.comp(fv, 2))
    return Val(lambda: t.combine(x, y, 0.0), 0.0)


@_op("step")
def _step(t, op, out):
    v, s = t.inp(op, "Value"), t.inp(op, "Step")  # step(Step, Value) = Value >= Step
    ge = [t.flt("SUBTRACT", 1.0, t.flt("LESS_THAN", t.comp(v, i), t.comp(s, i))) for i in range(4)]
    return Val(lambda: t.combine(*ge[:3]), ge[3])


@_op("comparison")
def _comparison(t, op, out):
    a, b = t.inp(op, "A"), t.inp(op, "B")
    gt = [t.flt("GREATER_THAN", t.comp(a, i), t.comp(b, i)) for i in range(4)]
    return Val(lambda: t.combine(*gt[:3]), gt[3])


@_op("dotproduct")
def _dot(t, op, out):
    a, b = t.inp(op, "A"), t.inp(op, "B")
    return t.v_scalar(t.flt("MULTIPLY_ADD", a.w(), b.w(), t.dot3(a.xyz(), b.xyz())))


@_op("distance")
def _distance(t, op, out):
    """HLSL ``distance(A, B)`` over all four channels: ``sqrt(dot(A - B, A - B))``."""
    d = t.v_bin("SUBTRACT", t.inp(op, "A"), t.inp(op, "B"))
    return t.v_scalar(t.flt("SQRT", t.flt("MULTIPLY_ADD", d.w(), d.w(), t.dot3(d.xyz(), d.xyz()))))


@_op("normalize")
def _normalize(t, op, out):
    n = t.inp(op, "Normal")
    return Val(lambda: t.vec("NORMALIZE", n.xyz()) if not _is_const(n.xyz()) else _norm3(n.xyz()), n.w)


def _norm3(v):
    ln = math.sqrt(sum(c * c for c in v)) or 1.0
    return tuple(c / ln for c in v)


@_op("contrast")
def _contrast(t, op, out):
    tex, c = t.inp(op, "TextureIn"), t.comp(t.inp(op, "Contrast"), 0)
    e = t.flt("ADD", 1.0, t.flt("POWER", t.flt("MULTIPLY", c, 0.06), 3.0))
    return Val(
        lambda: t.combine(*(t.flt("POWER", t.comp(tex, i), e) for i in range(3))),
        lambda: t.flt("POWER", tex.w(), e),
    )


@_op("levels")
def _levels(t, op, out):
    tex, c, r = t.inp(op, "TextureIn"), t.inp(op, "Contrast"), t.inp(op, "Range")
    return t.v_madd(t.v_bin("SUBTRACT", tex, r), t.v_bin("MAXIMUM", c, Val.splat(0.0)), r)


@_op("brightnesscontrast")
def _brightness_contrast(t, op, out):
    i = t.inp(op, "Input")
    cf = t.flt("ADD", t.comp(t.inp(op, "Contrast"), 0), 1.0)
    bf = t.flt("ADD", t.comp(t.inp(op, "Brightness"), 0), 0.5)
    v = t.v_madd(t.v_bin("SUBTRACT", i, Val.splat(0.5)), t.v_scalar(cf), t.v_scalar(bf))
    return Val(t.v_clamp01(v).xyz, i.w)


@_op("overlay")
def _overlay(t, op, out):
    a, b = t.inp(op, "A"), t.inp(op, "B")

    def ch(i):
        av, bv = t.comp(a, i), t.comp(b, i)
        mult = t.flt("MULTIPLY", t.flt("MULTIPLY", av, bv), 2.0)
        screen = t.flt("SUBTRACT", 1.0, t.flt("MULTIPLY", t.flt("MULTIPLY", t.flt("SUBTRACT", 1.0, av), t.flt("SUBTRACT", 1.0, bv)), 2.0))
        comp = t.flt("LESS_THAN", bv, 0.49999)
        return t.flt("MULTIPLY_ADD", t.flt("SUBTRACT", mult, screen), comp, screen)

    return Val(lambda: t.combine(ch(0), ch(1), ch(2)), 1.0)


@_op("colorvalue", "vector4", "vector4_positive")
def _colorvalue(t, op, out):
    name = op.name.lower()
    if op.op_type == "colorvalue" and t.tint_colors and name in ("color0", "color1", "color2", "color3"):
        idx = int(name[-1])
        if idx < len(t.tint_colors):
            return Val.const(t.tint_colors[idx])
    return t.inp(op, "Color" if op.op_type == "colorvalue" else "Vector")


@_op("vector2", "vector3")
def _vector(t, op, out):
    v = t.inp(op, "Vector")
    if op.op_type == "vector2":
        return Val(lambda: t.combine(t.comp(v, 0), t.comp(v, 1), 0.0), 0.0)
    return Val(v.xyz, 0.0)


@_op("slider", "slider255", "slider-1")
def _slider(t, op, out):
    return t.inp(op, "A", 1)


@_op("boolean", "staticboolean")
def _boolean(t, op, out):
    return t.inp(op, "Value", 1)


@_op("switch", "staticswitch")
def _switch(t, op, out):
    sel = t.comp(t.inp(op, "Value"), 0)
    if _is_const(sel):
        return t.inp(op, "True" if float(sel) else "False")
    nz = t.flt("GREATER_THAN", t.flt("ABSOLUTE", sel), 0.0)
    return t.v_lerp(t.inp(op, "False"), t.inp(op, "True"), t.v_scalar(nz))


@_op("texcoord0", "texcoord2", "texcoord3")
def _texcoord0(t, op, out):
    return t.uv(0)


@_op("texcoord1")
def _texcoord1(t, op, out):
    return t.uv(1)


@_op("texcoord")
def _texcoord(t, op, out):
    u, v = t.comp(t.inp(op, "U"), 0), t.comp(t.inp(op, "V"), 0)
    return Val(lambda: t.combine(u, v, 0.0), 0.0)


def _scrolled(t: GraphTranslator, op: GraphOp, tc: Val) -> Val:
    """``tc + frac(Time.x * ScrollRate.xy)``; returns ``tc`` itself when the rate is zero."""
    rate = t.inp(op, "ScrollRate")
    rate_xy = (t.comp(rate, 0), t.comp(rate, 1))
    if all(_is_const(r) and float(r) == 0.0 for r in rate_xy):
        return tc
    time = t.comp(t.inp(op, "Time"), 0)
    off = t.vec("FRACTION", t.vec("MULTIPLY", t.splat3(time), t.combine(rate_xy[0], rate_xy[1], 0.0)))
    return Val(lambda: t.vec("ADD", tc.xyz(), off), 0.0)


@_op("texscrollscale")
def _texscrollscale(t, op, out):
    tc = t.inp(op, "TexCoord")
    sc = t.inp(op, "Scale")
    scale_xy = (t.comp(sc, 0), t.comp(sc, 1))
    if not (all(_is_const(s) and float(s) == 1.0 for s in scale_xy)):
        tc = Val(lambda tc=tc: t.vec("MULTIPLY", tc.xyz(), t.combine(scale_xy[0], scale_xy[1], 1.0)), 0.0)
    return _scrolled(t, op, tc)


@_op("scroll", "offsetscroll")
def _scroll(t, op, out):
    return _scrolled(t, op, t.inp(op, "TexCoord"))


@_op("textureoffset")
def _textureoffset(t, op, out):
    tc = t.inp(op, "TexCoord")
    x, y = t.comp(t.inp(op, "X"), 0), t.comp(t.inp(op, "Y"), 0)
    if _is_const(x) and _is_const(y) and float(x) == 0.0 and float(y) == 0.0:
        return tc
    return Val(lambda: t.vec("ADD", tc.xyz(), t.combine(x, y, 0.0)), 0.0)


@_op("texuniformscale")
def _texuniformscale(t, op, out):
    """``Result.xy = TexCoord.xy * Scale``, ``Result.zw = 0``."""
    tc = t.inp(op, "TexCoord")
    s = t.comp(t.inp(op, "Scale", 1), 0)
    if _is_const(s) and float(s) == 1.0:
        return tc
    return Val(lambda: t.vec("MULTIPLY", tc.xyz(), t.combine(s, s, 0.0)), 0.0)


@_op("textureprojection")
def _textureprojection(t, op, out):
    """``TexCoord + (calcUVProjection(T, B, view) * Depth, 0, 0)``: UVs pushed back behind the surface.

    The Normal input is not read by the game's code (it projects on the vertex tangent basis).
    """
    tc = t.inp(op, "TexCoord")
    depth = t.comp(t.inp(op, "Depth", 1), 0)
    if _is_const(depth) and float(depth) == 0.0:
        return tc
    pu, pv = t.uv_projection()
    off = t.combine(t.flt("MULTIPLY", pu, depth), t.flt("MULTIPLY", pv, depth), 0.0)
    return Val(lambda: t.vec("ADD", tc.xyz(), off), tc.w)


@_op("screentexcoord")
def _screentexcoord(t, op, out):
    return t.screen_uv()


@_op("texscaleoffset")
def _texscaleoffset(t, op, out):
    return Val(t.v_madd(t.inp(op, "TexCoord"), t.inp(op, "Scale"), t.inp(op, "Offset")).xyz, 0.0)


@_op("texxfrm")
def _texxfrm(t, op, out):
    tc, m = t.inp(op, "TexCoord"), t.inp(op, "Transform")
    scale = t.combine(t.comp(m, 0), t.comp(m, 1), 0.0)
    offs = t.combine(t.comp(m, 2), t.comp(m, 3), 0.0)
    if scale == (1.0, 1.0, 0.0) and offs == ZERO:
        return tc
    return Val(lambda: t.vec("MULTIPLY_ADD", tc.xyz(), scale, offs), 0.0)


@_op("texrotate")
def _texrotate(t, op, out):
    """Rotation about the UV origin, scaled by ``Scale``.

    The client (``gfxmaterialsopt.cpp``) computes ``RotationMatrix = (c·sx, −s·sx, s·sy, c·sy)`` of
    the angle ``RotationRate · time`` when the rate is non-zero, else of ``Rotation · 2π``.
    """
    tc = t.inp(op, "TexCoord")
    sc = op.value("Scale", 2)
    sx, sy = (sc if sc != (0.0, 0.0) else (1.0, 1.0))
    rate = op.value("RotationRate", 1)[0]
    if abs(rate) > 1e-4:
        ang = t.flt("MULTIPLY", t.comp(t.time(), 0), rate)
    else:
        ang = op.value("Rotation", 1)[0] * 2.0 * math.pi
        if ang == 0.0 and (sx, sy) == (1.0, 1.0):
            return tc
    c, s = t.flt("COSINE", ang), t.flt("SINE", ang)
    r0 = t.combine(t.flt("MULTIPLY", c, sx), t.flt("MULTIPLY", s, -sx), 0.0)
    r1 = t.combine(t.flt("MULTIPLY", s, sy), t.flt("MULTIPLY", c, sy), 0.0)
    return Val(lambda: t.combine(t.dot3(tc.xyz(), r0), t.dot3(tc.xyz(), r1), 0.0), 0.0)


@_op("time")
def _time(t, op, out):
    return t.time()


@_op("oscillator")
def _oscillator(t, op, out):
    """``Amplitude · sin(time · Frequency + Phase)``, as the client computes ``OscillatorValue``."""
    freq = op.value("Frequency", 1)[0]
    phase = op.value("Phase", 1)[0]
    amp = op.value("Amplitude", 1)[0]
    if amp == 0.0:
        return Val.splat(0.0)
    arg = t.flt("MULTIPLY_ADD", t.comp(t.time(), 0), freq, phase) if freq else phase
    return t.v_scalar(t.flt("MULTIPLY", t.flt("SINE", arg), amp))


@_op("timegradient")
def _timegradient(t, op, out):
    """``Minimum + (Maximum − Minimum) · g(time of day)``, as the client computes ``FadeValue``."""
    vals = [op.value(k, 1)[0] for k in ("Start", "StartFade", "End", "EndFade", "Minimum", "Maximum")]
    if vals[4] == vals[5]:
        return Val.splat(vals[4])
    return t.v_scalar(t.time_gradient(*vals))


@_op("color0")
def _color0(t, op, out):
    return t.color0()


@_op("lightbleed")
def _lightbleed(t, op, out):
    return t.inp(op, "LightBleed")


@_op("specular", "specular_withvalue")
def _specular(t, op, out):
    if out == "specexponent":
        return t.v_scalar(t.comp(t.inp(op, "SpecularExponent", 1), 0))
    if out == "specvalue":
        return t.v_scalar(t.comp(t.inp(op, "SpecularValue", 1), 0))
    return t.inp(op, "SpecularColor")


@_op(
    "texture", "texture_2", "texture_3", "texture_4", "texture_5", "texture_6", "texture_7", "texture_8",
    "texturewithkill", "texturemiplevel", "texturesamplegradient", "textureobject",
)
def _texture(t, op, out):
    suffix = out[len("result"):] if out.startswith("result") else ""
    return t.sample(op, t.inp(op, "TexCoord" + suffix, 2))


@_op(
    "texturenormal", "texturenormal_2", "texturenormal_3", "texturenormal_4", "texturenormalmirrored",
    "texturenormaldxt5nm", "texturenormaldxt5nm_2", "texturenormaldxt5nm_3", "texturenormaldxt5nm_4",
    "texturenormaldxt5nm_samplegradient", "texturenormalbc5", "texturenormalbc5_samplegradient",
)
def _texturenormal(t, op, out):
    suffix = out[len("result"):] if out.startswith("result") else ""
    s = t.sample(op, t.inp(op, "TexCoord" + suffix, 2), normal=True)
    if op.op_type.startswith("texturenormalbc5"):
        x = t.flt("MULTIPLY_ADD", t.comp(s, 0), 2.0, -1.0)
        y = t.flt("MULTIPLY_ADD", t.comp(s, 1), 2.0, -1.0)
        return Val(lambda: t.reconstruct_z(x, y), 1.0)
    if op.op_type.startswith("texturenormaldxt5nm"):
        # The engine fills IsDXT5nm from the texture; materials store 1 even for RGB normal maps.
        marked = t.texture_dxt5nm(op)
        is_nm = (1.0 if marked else 0.0) if marked is not None else t.comp(t.inp(op, "IsDXT5nm", 1), 0)
        expanded = t.range_expand(s)
        x = t.flt("MULTIPLY_ADD", s.w(), 2.0, -1.0)  # dxt5nmExpand: xy = rangeExpand2(v.wy)
        y = t.flt("MULTIPLY_ADD", t.comp(s, 1), 2.0, -1.0)
        dxt5nm = Val(lambda: t.reconstruct_z(x, y), lambda: t.comp(t.inp(op, "AlphaIfDXT5nm", 1), 0))
        if _is_const(is_nm):
            return dxt5nm if float(is_nm) else expanded
        return t.v_lerp(expanded, dxt5nm, t.v_scalar(is_nm))
    return t.range_expand(s)


@_op("normalcombine_2", "normalcombine_3", "normalcombine_4")
def _normalcombine(t, op, out):
    k = int(op.op_type[-1])
    ns = [t.inp(op, f"Normal{i + 1}") for i in range(k)]
    a = ns[0].w()
    sx = t.comp(ns[0], 0)
    sy = t.comp(ns[0], 1)
    for n in ns[1:]:
        sx = t.flt("ADD", sx, t.comp(n, 0))
        sy = t.flt("ADD", sy, t.comp(n, 1))
        a = t.flt("ADD", a, n.w())
    sx = t.flt("MINIMUM", t.flt("MAXIMUM", sx, -1.0), 1.0)
    sy = t.flt("MINIMUM", t.flt("MAXIMUM", sy, -1.0), 1.0)
    scale = {2: 0.5, 3: 0.33333, 4: 0.25}[k]
    return Val(lambda: t.reconstruct_z(sx, sy), lambda: t.flt("MULTIPLY", a, scale))


@_op("normaladd")
def _normaladd(t, op, out):
    # Detail normal rotated into the base normal's frame; approximated by a whiteout blend.
    base, det = t.inp(op, "TangentNormal"), t.inp(op, "DetailNormal")
    x = t.flt("ADD", t.comp(base, 0), t.comp(det, 0))
    y = t.flt("ADD", t.comp(base, 1), t.comp(det, 1))
    z = t.flt("MULTIPLY", t.comp(base, 2), t.comp(det, 2))
    return Val(lambda: t.vec("NORMALIZE", t.combine(x, y, z)) if not all(_is_const(c) for c in (x, y, z)) else _norm3((x, y, z)), det.w)


def _tint_weights(t: GraphTranslator, tcm: Val):
    """(w0, r, g, b): ``w0 = saturate(1 - (r + g + b))``."""
    r, g, b = t.comp(tcm, 0), t.comp(tcm, 1), t.comp(tcm, 2)
    w0 = t.flt("SUBTRACT", 1.0, t.flt("ADD", t.flt("ADD", r, g), b), clamp=True)
    return w0, r, g, b


@_op("colortint4b", "colortint4b_ignorealpha", "colortint4", "colortint4_ignorealpha")
def _colortint4(t, op, out):
    diffuse, mask, tcm = t.inp(op, "Diffuse"), t.inp(op, "TintMask"), t.inp(op, "TintColorMap")
    w0, r, g, b = _tint_weights(t, tcm)
    acc = t.v_bin("MULTIPLY", t.v_scalar(w0), t.inp(op, "Color0"))
    for wgt, cname in ((r, "Color1"), (g, "Color2"), (b, "Color3")):
        acc = t.v_madd(t.v_scalar(wgt), t.inp(op, cname), acc)
    tint = t.v_lerp(Val.splat(1.0), acc, mask)
    res = t.v_bin("MULTIPLY", diffuse, tint)
    return Val(res.xyz, 1.0 if op.op_type.endswith("ignorealpha") else diffuse.w)


@_op("colortint2b", "colortint2b_ignorealpha")
def _colortint2(t, op, out):
    diffuse, mask, tcm = t.inp(op, "Diffuse"), t.inp(op, "TintMask"), t.inp(op, "TintColorMap")
    tint = t.v_lerp(t.inp(op, "Color0"), t.inp(op, "Color1"), t.v_scalar(t.comp(tcm, 0)))
    tint = t.v_lerp(Val.splat(1.0), tint, mask)
    res = t.v_bin("MULTIPLY", diffuse, tint)
    return Val(res.xyz, 1.0 if op.op_type.endswith("ignorealpha") else diffuse.w)


@_op("dualcolor", "dualcolor_ignorealpha")
def _dualcolor(t, op, out):
    diffuse, mask = t.inp(op, "Diffuse"), t.inp(op, "TintMask")
    tint = t.v_lerp(t.inp(op, "Color1"), t.inp(op, "Color0"), t.inp(op, "TintColorMap"))
    tint = t.v_lerp(tint, Val.splat(1.0), mask)
    res = t.v_bin("MULTIPLY", diffuse, tint)
    return Val(res.xyz, 1.0 if op.op_type.endswith("ignorealpha") else diffuse.w)


@_op("colortint4hsl_replace", "colortint4hsl", "colortint4hsv")
def _colortint_hsl(t, op, out):
    # The HSL adjustment of colour 0 is not translated (Hue/Saturation/Luminance0 = identity).
    diffuse, mask, tcm = t.inp(op, "Diffuse"), t.inp(op, "TintMask"), t.inp(op, "TintColorMap")
    base = t.v_bin("MULTIPLY", diffuse, t.inp(op, "Color0"))
    w0, r, g, b = _tint_weights(t, tcm)
    acc = t.v_bin("MULTIPLY", t.v_scalar(w0), base)
    for wgt, cname in ((r, "Color1"), (g, "Color2"), (b, "Color3")):
        c = t.inp(op, cname)
        acc = t.v_madd(t.v_scalar(wgt), t.v_lerp(base, c, t.v_scalar(c.w())), acc)
    res = t.v_lerp(diffuse, acc, mask)
    return Val(res.xyz, diffuse.w)


@_op("maskcombine")
def _maskcombine(t, op, out):
    tcm, wgt = t.inp(op, "TintColorMap"), t.inp(op, "Weight")
    w0, r, g, b = _tint_weights(t, tcm)
    d = t.flt("MULTIPLY", w0, t.comp(wgt, 3))
    for i, c in enumerate((r, g, b)):
        d = t.flt("MULTIPLY_ADD", c, t.comp(wgt, i), d)
    return t.v_scalar(t.flt("MINIMUM", t.flt("MAXIMUM", d, 0.0), 1.0))


@_op("fresnelterm_advanced", "fresnelterm")
def _fresnel(t, op, out):
    # pow(max(1 - |N.V|, 1/512), Tightness); N is the geometry normal here.
    lw = t._new("ShaderNodeLayerWeight", op.name)
    lw.inputs["Blend"].default_value = 0.5
    facing = t.flt("MAXIMUM", lw.outputs["Facing"], 1.0 / 512.0)
    return t.v_scalar(t.flt("POWER", facing, t.comp(t.inp(op, "Tightness", 1), 0)))


@_op("heightmapblend")
def _heightmapblend(t, op, out):
    hard = t.flt("MULTIPLY_ADD", t.comp(t.inp(op, "Hardness"), 0), 12.0, 1.0)
    rcp = t.flt("DIVIDE", 1.0, hard)
    val = t.flt("MULTIPLY_ADD", t.comp(t.inp(op, "Heightmap"), 0), t.flt("SUBTRACT", 1.0, rcp), rcp)
    val = t.flt("SUBTRACT", val, t.comp(t.inp(op, "BlendAmount"), 0))
    return t.v_scalar(t.flt("MULTIPLY", val, hard, clamp=True))


@_op("texcellscroll")
def _texcellscroll(t, op, out):
    """Flip-book: the current frame of an H x V cell sheet (no blend into the next frame)."""
    tc = t.inp(op, "TexCoord")
    hf = max(1.0, op.value("HorizFrames", 1)[0] or 1.0)
    vf = max(1.0, op.value("VertFrames", 1)[0] or 1.0)
    rate = t.comp(t.inp(op, "ScrollRate"), 0)
    scroll = t.flt("FRACT", t.flt("MULTIPLY", t.comp(t.inp(op, "Time"), 0), rate))
    frame = t.flt("FLOOR", t.flt("MULTIPLY", scroll, hf * vf))
    u = t.flt("MULTIPLY", t.flt("ADD", frame, t.comp(tc, 0)), 1.0 / hf)
    v = t.flt("MULTIPLY", t.flt("ADD", t.flt("FLOOR", t.flt("MULTIPLY_ADD", frame, 1.0 / hf, 0.1)), t.comp(tc, 1)), 1.0 / vf)
    return t.sample(op, Val(lambda: t.combine(u, v, 0.0), 0.0))


@_op("assembler")
def _assembler(t, op, out):
    r, g, b, a = (t.comp(t.inp(op, c), 0) for c in "RGBA")
    return Val(lambda: t.combine(r, g, b), a)


@_op("sphericalcoordsvs")
def _sphericalcoordsvs(t, op, out):
    """Matcap coordinates: view-space geometry normal ``xy * (0.5, -0.5) + (0.5, -0.5)``."""
    geo = t._new("ShaderNodeNewGeometry")
    vt = t._new("ShaderNodeVectorTransform", op.name)
    vt.vector_type = "NORMAL"
    vt.convert_from = "WORLD"
    vt.convert_to = "CAMERA"
    t._link(geo.outputs["Normal"], vt.inputs["Vector"])
    tc = t.vec("MULTIPLY_ADD", vt.outputs["Vector"], (0.5, -0.5, 0.0), (0.5, -0.5, 0.0))
    return Val(tc, 0.0)


# Screen-space / depth / camera ops have no Blender equivalent: neutral values. Depth fades take
# the scene behind as far away (a full fade, weight 1), the usual case for ships and props in space.
@_op("depthfadeweight", "alphaplanefade")
def _depthfade_weight(t, op, out):
    return Val.splat(1.0)


@_op("depthfade", "depthfadelog", "waterdepthfade")
def _depthfade(t, op, out):
    """``lerp(ForegroundColor, BackgroundColor, weight)`` at full depth: BackgroundColor.

    DepthFadeLog's weight ``saturate((Bias + log(depth / FadeEnd)) / Bias)`` is also 1 there.
    """
    bg = t.inp(op, "BackgroundColor")
    if op.op_type in ("depthfade", "depthfadelog"):
        return bg
    return t.v_lerp(t.inp(op, "ForegroundColor"), bg, t.v_scalar(t.comp(t.inp(op, "Scale", 1), 0)))


# Ops that read the colour behind the surface. They return the translator's ``screen_value``; the
# material is built at 0 and the difference to 1 becomes transparency (``_add_screen_transparency``).
SCREEN_COLOR_OPS = ("refract", "refractandfade", "screencolor", "screencolor_texcoord", "screencolorblurred")

# Index of refraction of the Refraction BSDF used for screen-colour surfaces when refraction is on.
# Close to 1: the game shifts the screen lookup by a small normal-driven offset, not a real lens.
REFRACTION_IOR = 1.08
REFRACTION_ROUGHNESS = 0.03


@_op(*SCREEN_COLOR_OPS)
def _screencolor(t, op, out):
    if out == "depthfaderesult":  # RefractAndFade's depth fade
        return Val.splat(1.0)
    t.unsupported[op.op_type] += 1  # the refraction offset is not reproduced
    s = t.screen_value
    return Val((s, s, s), 1.0)


@_op("cameradist")
def _cameradist(t, op, out):
    return Val.splat(0.0)


# ---------------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------------


def _add_screen_transparency(
    mat, graph: MaterialGraph, tr: GraphTranslator, out_node, *, refraction: bool = False, **kwargs
) -> None:
    """See-through surfaces: the part of the output that is the colour behind the surface.

    Screen-colour ops (refraction, water) show what is behind the surface, mostly as unlit colour on
    an opaque surface. The outputs are in practice linear in that colour (``A + B * screen``): ``tr``
    built them with screen = 0 (``A``), and a second pass with screen = 1 gives ``A + B``. ``B``
    becomes a Transparent BSDF added to the surface, or with ``refraction`` a Refraction BSDF
    (``REFRACTION_IOR``) that shifts what is behind by the facets, like the game's screen offset.
    The Refraction BSDF needs a dithered material and EEVEE ray tracing on the scene.
    """
    if graph.additive or graph.output_op is None:
        return
    if not any(o.op_type in SCREEN_COLOR_OPS for o in graph.ops.values()):
        return
    lit0, unlit0 = tr.colour_outputs()[:2]
    tr1 = GraphTranslator(mat, graph, screen_value=1.0, **kwargs)
    # Engine inputs and texture samples do not depend on the screen colour: share those nodes.
    tr1._uv, tr1._img_nodes, tr1._sep = tr._uv, tr._img_nodes, tr._sep
    tr1._time, tr1._color0 = tr._time, tr._color0
    lit1, unlit1 = tr1.colour_outputs()[:2]
    diff = tr.vec("ADD", tr.vec("SUBTRACT", unlit1, unlit0), tr.vec("SUBTRACT", lit1, lit0))
    diff = tr.vec("MINIMUM", tr.vec("MAXIMUM", diff, ZERO), (1.0, 1.0, 1.0))
    if _is_const(diff):
        if max(diff) <= 0.0:
            return
        col = tuple(c**GAMMA for c in diff)
    else:
        gam = tr._new("ShaderNodeGamma", "to linear")
        tr._link(diff, gam.inputs["Color"])
        gam.inputs["Gamma"].default_value = GAMMA
        col = gam.outputs["Color"]
    links = out_node.inputs["Surface"].links
    if not links:
        return
    surface = links[0].from_socket
    if refraction:
        transp = tr._new("ShaderNodeBsdfRefraction", "colour behind the surface (refracted)")
        transp.inputs["IOR"].default_value = REFRACTION_IOR
        transp.inputs["Roughness"].default_value = REFRACTION_ROUGHNESS
    else:
        transp = tr._new("ShaderNodeBsdfTransparent", "colour behind the surface")
    tr._set(transp.inputs["Color"], col)
    add = tr._new("ShaderNodeAddShader")
    tr._link(surface, add.inputs[0])
    tr._link(transp.outputs[0], add.inputs[1])
    tr._link(add.outputs[0], out_node.inputs["Surface"])
    mat["sto_screen_transparency"] = True
    if refraction:
        # EEVEE's ray-traced refraction works only on dithered materials.
        mat["sto_screen_refraction"] = True
        tr._set_render_method(blended=False)
        if hasattr(mat, "use_raytrace_refraction"):
            mat.use_raytrace_refraction = True
        if hasattr(mat, "thickness_mode"):
            mat.thickness_mode = "SLAB"  # thin shells, not solid volumes
    else:
        # The game draws these after the opaque scene (they read the screen): blended, not dithered.
        tr._set_render_method(blended=True)


def _layout(nodes, out_node) -> None:
    """Place nodes in columns by their distance from the output node."""
    depth: Dict[str, int] = {out_node.name: 0}
    stack = [out_node]
    while stack:
        n = stack.pop()
        d = depth[n.name]
        for sock in n.inputs:
            for link in sock.links:
                src = link.from_node
                if depth.get(src.name, -1) < d + 1:
                    depth[src.name] = d + 1
                    stack.append(src)
    rows: Dict[int, int] = {}
    for n in nodes:
        d = depth.get(n.name, max(depth.values(), default=0) + 1)
        r = rows.get(d, 0)
        rows[d] = r + 1
        n.location = (300 - 260 * d, 300 - 190 * r)


def build_graph_material(
    mat,
    graph: MaterialGraph,
    *,
    load_image: Callable[[str], object],
    tint_colors: Optional[Sequence[Tuple[float, float, float, float]]] = None,
    fps: float = 30.0,
    load_env: Optional[Callable[[str], Optional[Tuple[object, str]]]] = None,
    refraction: bool = False,
) -> List[str]:
    """Fill ``mat`` (a fresh node material) from ``graph``. Returns op types that were approximated.

    ``refraction``: see-through (screen-colour) surfaces use a Refraction BSDF, not a Transparent one.
    """
    nt = mat.node_tree
    nodes = nt.nodes
    nodes.clear()
    # A rebuild must not keep the refraction state of an earlier build.
    for key in ("sto_screen_transparency", "sto_screen_refraction"):
        if key in mat:
            del mat[key]
    if hasattr(mat, "use_raytrace_refraction"):
        mat.use_raytrace_refraction = False
    if hasattr(mat, "thickness_mode"):
        mat.thickness_mode = "SPHERE"
    out_node = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])
    bsdf.inputs["Roughness"].default_value = 0.67  # default exponent 0.0625 (power 8)

    tr = GraphTranslator(mat, graph, load_image=load_image, tint_colors=tint_colors, fps=fps, load_env=load_env)
    tr.build_output(bsdf, out_node)
    _add_screen_transparency(
        mat, graph, tr, out_node, refraction=refraction,
        load_image=load_image, tint_colors=tint_colors, fps=fps, load_env=load_env,
    )

    # Drop nodes that ended up unused (e.g. a cached separate whose consumer was folded away).
    used = {out_node.name}
    stack = [out_node]
    while stack:
        n = stack.pop()
        for sock in n.inputs:
            for link in sock.links:
                if link.from_node.name not in used:
                    used.add(link.from_node.name)
                    stack.append(link.from_node)
    for n in list(nodes):
        if n.name not in used:
            nodes.remove(n)
    _layout(nodes, out_node)

    mat["sto_template"] = graph.template
    mat["sto_graph_flags"] = graph.graph_flags
    mat["sto_gfx_flags"] = graph.gfx_flags
    unsupported = sorted(tr.unsupported)
    if unsupported:
        mat["sto_approximated_ops"] = ", ".join(unsupported)
    return unsupported
