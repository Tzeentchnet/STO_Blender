"""STO material database: shader templates, material op values and costume texture swaps.

Every STO material is an instance of a **shader template**: a graph of shader operations
("ops") ending in an ``Output`` op. ``Materials.Bin`` holds both halves:

* the leading inline list: one plain-binary ``ShaderTemplate`` per template (607), with the graph's
  ops, their input edges (with swizzles) and fixed input values;
* the PackedStructStream: one bit-packed ``MaterialData`` per material (19,871), naming its
  template and supplying per-op input values (``OperationValue``: floats or texture names) and
  render flags (``GfxFlags``).

Each op type is defined by ``shaders/operations/<type>.op`` (inputs, defaults, outputs) and
implemented by ``shaders/d3d/ops/<type>.phl``; both ship with the client. An input's value is,
in order: the material's value, the template's fixed input, the ``.op`` default.

``Costumetexture.Bin`` (``PCTextureDef``) swaps texture names inside a material: a costume
texture replaces ``OrigTexture`` with ``NewTexture`` (plus ``ExtraTexture`` pairs).

The struct layouts come from the client's ParseTables (``core/material_schema.py``). See
``docs/formats/materials.md``.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .cryptic_bin import PackedStructBin
from .cryptic_struct import BinaryReader, StructDecodeError
from .hogg import StoVfs
from .material_schema import MATERIAL_SCHEMA

_LOG = logging.getLogger(__name__)

# ShaderGraph.Flags (StaticDefine "ShaderGraphFlags" in the client)
GRAPH_HANDLES_COLOR_TINT = 0x1
GRAPH_NO_ALPHA_CUTOUT = 0x2
GRAPH_SPECULAR_IGNORES_ALPHA = 0x4
GRAPH_ALLOW_ALPHA_REF = 0x100
GRAPH_ALPHA_TO_COVERAGE = 0x800
GRAPH_HAIR = 0x1000
GRAPH_DEFERRED_DECAL = 0x200000

# MaterialData.GfxFlags (StaticDefine "MaterialGfxFlags")
GFX_DOUBLE_SIDED = 0x1
GFX_NO_TINT = 0x20
GFX_DECAL = 0x200
GFX_TRANSPARENT = 0x4000
GFX_ADDITIVE = 0x8000
GFX_SUBTRACTIVE = 0xC000
GFX_BLEND_ADD = 0x10000
GFX_UNLIT = 0x8000000

# ShaderGraph.Reflection
REFLECTION_NONE, REFLECTION_SIMPLE, REFLECTION_CUBEMAP, REFLECTION_CUBEMAP_ARRAY = 0, 1, 2, 3

IDENTITY_SWIZZLE = (0, 1, 2, 3)


# ---------------------------------------------------------------------------------------------
# Operation definitions (shaders/operations/*.op)
# ---------------------------------------------------------------------------------------------


@dataclass(slots=True)
class OpInputDef:
    name: str
    count: int = 4  # "Float n"
    kind: str = ""  # "Type": Texture, TexCoord, Normal, ...
    default_type: str = ""  # Default "Type": Value, TexCoord0, Time, Color0, ...
    default: Tuple[float, ...] = ()
    default_strings: Tuple[str, ...] = ()


@dataclass(slots=True)
class OpDef:
    name: str
    inputs: Dict[str, OpInputDef] = field(default_factory=dict)  # lower name -> def
    outputs: Dict[str, Tuple[str, int]] = field(default_factory=dict)  # lower name -> (name, Float n)


_OP_TOKEN_RE = re.compile(r'"([^"]*)"|(\S+)')


def _op_lines(text: str) -> Iterable[List[str]]:
    for raw in text.splitlines():
        out: List[str] = []
        for m in _OP_TOKEN_RE.finditer(raw):
            tok = m.group(1) if m.group(1) is not None else m.group(2)
            if m.group(2) is not None and tok.startswith("//"):
                break
            out.append(tok)
        if out:
            yield out


def _floats(tokens: Sequence[str]) -> Tuple[float, ...]:
    vals: List[float] = []
    for t in tokens:
        for part in t.split(","):
            if part:
                try:
                    vals.append(float(part))
                except ValueError:
                    pass
    return tuple(vals)


def parse_op_def(text: str) -> Optional[OpDef]:
    """Parse one ``.op`` file (``OperationDef ... EndOperationDef``)."""
    op: Optional[OpDef] = None
    cur_in: Optional[OpInputDef] = None
    cur_out: Optional[List] = None
    in_default = False
    for toks in _op_lines(text):
        key = toks[0]
        args = toks[1:]
        if key == "OperationDef":
            op = OpDef(name="")
        elif op is None:
            continue
        elif key == "Input:" and args:
            name = args[0].rstrip(",")
            op.inputs[name.lower()] = OpInputDef(name=name)
        elif key == "Input":
            cur_in = OpInputDef(name="")
        elif key == "EndInput":
            if cur_in is not None and cur_in.name:
                op.inputs[cur_in.name.lower()] = cur_in
            cur_in = None
        elif key == "Output":
            cur_out = ["", 4]
        elif key == "EndOutput":
            if cur_out is not None and cur_out[0]:
                op.outputs[cur_out[0].lower()] = (cur_out[0], cur_out[1])
            cur_out = None
        elif key == "Default":
            in_default = True
        elif key == "EndDefault":
            in_default = False
        elif key == "Name" and args:
            if cur_in is not None:
                cur_in.name = args[0]
            elif cur_out is not None:
                cur_out[0] = args[0]
            elif not op.name:
                op.name = args[0]
        elif key == "Float" and args:
            try:
                n = int(args[0])
            except ValueError:
                continue
            if cur_in is not None:
                cur_in.count = n
            elif cur_out is not None:
                cur_out[1] = n
        elif key == "Type" and args and cur_in is not None:
            if in_default:
                cur_in.default_type = args[0]
            else:
                cur_in.kind = args[0]
        elif key == "Floats" and cur_in is not None and in_default:
            cur_in.default = _floats(args)
        elif key == "Strings" and cur_in is not None and in_default:
            cur_in.default_strings = tuple(args)
    return op if op is not None and op.name else None


# ---------------------------------------------------------------------------------------------
# Resolved material graphs
# ---------------------------------------------------------------------------------------------


@dataclass(slots=True)
class GraphEdge:
    source: str  # lower name of the source op
    output: str  # lower name of the source op's output
    swizzle: Tuple[int, int, int, int] = IDENTITY_SWIZZLE


@dataclass(slots=True)
class GraphOp:
    name: str
    op_type: str  # lower op type, e.g. "texture", "multiply"
    edges: Dict[str, GraphEdge] = field(default_factory=dict)  # lower input name -> edge
    values: Dict[str, Tuple[float, ...]] = field(default_factory=dict)  # material value, else fixed input
    textures: Dict[str, str] = field(default_factory=dict)  # lower input name -> texture name
    defn: Optional[OpDef] = None

    def value(self, input_name: str, count: int = 4) -> Tuple[float, ...]:
        """Float value of an unconnected input, padded with zeros to ``count`` components."""
        key = input_name.lower()
        vals = self.values.get(key)
        if vals is None and self.defn is not None:
            idef = self.defn.inputs.get(key)
            if idef is not None:
                vals = idef.default
        vals = tuple(vals or ())
        return (vals + (0.0,) * count)[:count]

    def has_value(self, input_name: str) -> bool:
        key = input_name.lower()
        if key in self.values:
            return True
        idef = self.defn.inputs.get(key) if self.defn is not None else None
        return bool(idef is not None and idef.default)

    def default_type(self, input_name: str) -> str:
        idef = self.defn.inputs.get(input_name.lower()) if self.defn is not None else None
        return idef.default_type.lower() if idef is not None else ""

    def texture(self, input_name: str) -> str:
        key = input_name.lower()
        tex = self.textures.get(key)
        if tex is None and self.defn is not None:
            idef = self.defn.inputs.get(key)
            if idef is not None and idef.default_strings:
                tex = idef.default_strings[0]
        return tex or ""


@dataclass(slots=True)
class MaterialGraph:
    material: str
    template: str
    ops: Dict[str, GraphOp]  # lower op name -> op
    output: str  # lower name of the Output op ("" if the template has none)
    graph_flags: int = 0
    gfx_flags: int = 0
    reflection: int = REFLECTION_NONE

    @property
    def output_op(self) -> Optional[GraphOp]:
        return self.ops.get(self.output)

    @property
    def alpha_blended(self) -> bool:
        """Soft alpha: transparent / additive materials and decals (e.g. ship window pods)."""
        return bool(self.gfx_flags & (GFX_TRANSPARENT | GFX_ADDITIVE | GFX_BLEND_ADD | GFX_DECAL))

    @property
    def decal(self) -> bool:
        return bool(self.gfx_flags & GFX_DECAL)

    @property
    def additive(self) -> bool:
        return bool(self.gfx_flags & (GFX_ADDITIVE | GFX_BLEND_ADD)) and not (
            (self.gfx_flags & GFX_SUBTRACTIVE) == GFX_SUBTRACTIVE
        )

    @property
    def alpha_cutout(self) -> bool:
        return not self.alpha_blended and not (self.graph_flags & GRAPH_NO_ALPHA_CUTOUT)

    @property
    def double_sided(self) -> bool:
        return bool(self.gfx_flags & GFX_DOUBLE_SIDED)

    @property
    def unlit(self) -> bool:
        return bool(self.gfx_flags & GFX_UNLIT)

    @property
    def engine_tint(self) -> bool:
        """Whether the engine multiplies the lit and unlit colour by ``Color0``.

        ``applyVertexColorTint`` (``output_inc.hlsl``) does it for every template without
        ``HANDLES_COLOR_TINT``. ``NoTint`` materials are taken to be drawn untinted.
        """
        return not (self.graph_flags & GRAPH_HANDLES_COLOR_TINT) and not (self.gfx_flags & GFX_NO_TINT)

    def shader_textures(self) -> List[str]:
        """The textures the compiled shader binds, in the order a map lists a swapped material's textures.

        First the reflection texture (if the material reflects), then the texture inputs of every op the
        output uses, in template order. ``ScreenDepth`` inputs hold a slot too, named ``White``. This
        matches all 288 swapped draws with textures on the 177 installed maps.
        """
        used: set = set()
        todo = [self.output]
        while todo:
            key = todo.pop()
            if key in self.ops and key not in used:
                used.add(key)
                todo.extend(e.source for e in self.ops[key].edges.values())
        out: List[str] = []
        output = self.output_op
        if output is not None and self.reflection != REFLECTION_NONE:
            out.append(output.texture("reflectiontexture"))
        for key, op in self.ops.items():
            if key not in used or key == self.output:
                continue
            for name in op.defn.inputs if op.defn is not None else op.textures:
                if name in op.textures:
                    out.append(op.textures[name])
                elif name == "screendepth":
                    out.append("White")
        return out

    def default_texture_names(self) -> List[str]:
        """Textures of inputs the material leaves unset (the op's own default)."""
        out: List[str] = []
        for op in self.ops.values():
            for key, idef in (op.defn.inputs if op.defn is not None else {}).items():
                if key not in op.textures and idef.default_strings and idef.kind.lower().startswith("texture"):
                    out.append(idef.default_strings[0])
        return out

    def texture_names(self) -> List[str]:
        out: List[str] = []
        for op in self.ops.values():
            for tex in op.textures.values():
                if tex and tex not in out:
                    out.append(tex)
        return out


@dataclass(frozen=True, slots=True)
class MovablePlacement:
    """Where a costume puts a movable texture (a scar or tattoo): the UV centre, scale and turns."""

    texture: str  # lower name of the texture it replaces in the material
    offset: Tuple[float, float]
    scale: Tuple[float, float]
    rotation: float


@dataclass(frozen=True, slots=True)
class MaterialOverrides:
    """What one costume part, prefab or map placement changes in a material it uses.

    ``textures``: ``(old texture, new texture)`` pairs, applied to the material's own textures.
    ``values``: ``(op name, up to four floats)``, in the material's own units.
    """

    textures: Tuple[Tuple[str, str], ...] = ()
    values: Tuple[Tuple[str, Tuple[float, ...]], ...] = ()
    movable: Optional[MovablePlacement] = None

    def __bool__(self) -> bool:
        return bool(self.textures or self.values or self.movable)

    def to_json(self) -> list:
        """A JSON-ready form, stored with a ship's skins (:meth:`from_json` reads it back)."""
        mv = self.movable
        return [
            [list(t) for t in self.textures],
            [[name, list(vals)] for name, vals in self.values],
            [mv.texture, list(mv.offset), list(mv.scale), mv.rotation] if mv is not None else None,
        ]

    @classmethod
    def from_json(cls, row: Sequence) -> "MaterialOverrides":
        textures, values, mv = row
        return cls(
            tuple((str(a), str(b)) for a, b in textures),
            tuple((str(n), tuple(float(x) for x in v)) for n, v in values),
            MovablePlacement(str(mv[0]), tuple(mv[1]), tuple(mv[2]), float(mv[3])) if mv else None,
        )


# The costume textures a costume material (CMAT) puts on where the costume names none.
_CMAT_TEXTURES = ("DefaultPattern", "DefaultDetail", "DefaultSpecular", "DefaultDiffuse", "DefaultMovable")

# The input that carries an op's own constant, by preference (``GraphOp`` input names, lower case).
_CONSTANT_INPUTS = ("color", "vector", "b", "a", "value", "tightness", "lightbleed", "scale", "scrollrate", "depth")


def set_op_constant(op: GraphOp, values: Sequence[float], stored: Sequence[str] = ()) -> bool:
    """Give ``op`` the named constant ``values``. ``stored``: the inputs the material itself fills in.

    A named constant is the op's name plus up to four floats; a single float counts for all four.
    ``TexRotate`` takes a rotation (one float) or scale X, scale Y and rotation; any other op takes them
    in the input that holds its constant.
    """
    vals = tuple(float(v) for v in values)
    if not vals:
        return False
    if op.op_type == "texrotate":
        if len(vals) >= 2:
            op.values["scale"] = vals[:2]
        if len(vals) != 2:
            op.values["rotation"] = vals[2:3] or vals
        return True
    if len(vals) == 1:
        vals *= 4
    names = [n for n in _CONSTANT_INPUTS if n in stored] or [
        n for n in _CONSTANT_INPUTS if n in op.values or (op.defn is not None and n in op.defn.inputs)
    ]
    for name in names:
        if name not in op.edges and name not in op.textures:
            op.values[name] = vals
            return True
    return False


def _fvalues(vals: Optional[Sequence[Optional[float]]]) -> Tuple[float, ...]:
    # Sparse array elements that were not written keep their default, 0.
    return tuple(0.0 if v is None else float(v) for v in (vals or ()))


class MaterialDatabase:
    """Lazily decoded shader templates, material records, op definitions and costume textures."""

    def __init__(self, vfs: StoVfs, materials_bin: Optional[PackedStructBin] = None) -> None:
        self.vfs = vfs
        self._mb = materials_bin
        self._mb_loaded = materials_bin is not None
        self._template_index: Optional[Dict[str, Tuple[int, int]]] = None
        self._templates: Dict[str, Optional[dict]] = {}
        self._records: Dict[str, Optional[dict]] = {}
        self._op_defs: Optional[Dict[str, OpDef]] = None
        self._ctex: Optional[PackedStructBin] = None
        self._ctex_loaded = False
        self._ctex_cache: Dict[str, Optional[dict]] = {}
        self._cmat: Optional[PackedStructBin] = None
        self._cmat_loaded = False
        self._cmat_cache: Dict[str, Optional[dict]] = {}
        self.decode_errors = 0

    # -- loading -------------------------------------------------------------------------------

    @property
    def materials_bin(self) -> Optional[PackedStructBin]:
        if not self._mb_loaded:
            self._mb_loaded = True
            if self.vfs.exists("Bin/Materials.Bin"):
                try:
                    self._mb = PackedStructBin(self.vfs.read_bytes("Bin/Materials.Bin"), is_materials_bin=True)
                except Exception as exc:  # noqa: BLE001 - treat a broken database as empty
                    _LOG.warning("Materials.Bin could not be read: %s", exc)
        return self._mb

    def _ensure_template_index(self) -> Dict[str, Tuple[int, int]]:
        if self._template_index is None:
            idx: Dict[str, Tuple[int, int]] = {}
            mb = self.materials_bin
            if mb is not None:
                blob = mb.leading_blob
                for start, size in mb.leading_records:
                    # Body starts with ShaderTemplate.Name (pstr)
                    n = int.from_bytes(blob[start : start + 2], "little")
                    name = blob[start + 2 : start + 2 + n].rstrip(b"\x00").decode("utf-8", "replace")
                    idx.setdefault(name.lower(), (start, size))
            self._template_index = idx
        return self._template_index

    def template_names(self) -> List[str]:
        return list(self._ensure_template_index())

    def template(self, name: str) -> Optional[dict]:
        """Decoded ``ShaderTemplate`` (Name, ShaderGraph{Operation, Flags, Reflection, ...})."""
        key = (name or "").strip().lower()
        if key in self._templates:
            return self._templates[key]
        loc = self._ensure_template_index().get(key)
        out = None
        if loc is not None:
            start, size = loc
            try:
                out, end = BinaryReader(MATERIAL_SCHEMA, self.materials_bin.leading_blob).read_body(
                    "ShaderTemplate", start, start + size
                )
                if end != start + size:
                    raise StructDecodeError(f"read {end - start} of {size} bytes")
            except (StructDecodeError, ValueError, IndexError) as exc:
                _LOG.warning("Shader template %s does not decode: %s", name, exc)
                self.decode_errors += 1
                out = None
        self._templates[key] = out
        return out

    def material_record(self, name: str) -> Optional[dict]:
        """Decoded ``MaterialData`` (Template, OperationValue, GfxFlags, Fallback, ...)."""
        key = (name or "").strip().lower()
        if key in self._records:
            return self._records[key]
        out = None
        mb = self.materials_bin
        if mb is not None and mb.has(key):
            try:
                out = mb.decode_record(key, MATERIAL_SCHEMA, "MaterialData")
            except (StructDecodeError, ValueError, IndexError) as exc:
                _LOG.debug("Material %s does not decode: %s", name, exc)
                self.decode_errors += 1
                out = None
        self._records[key] = out
        return out

    def has_material(self, name: str) -> bool:
        mb = self.materials_bin
        return bool(mb is not None and name and mb.has(name))

    @property
    def op_defs(self) -> Dict[str, OpDef]:
        """``shaders/operations/*.op`` definitions by lower op name."""
        if self._op_defs is None:
            defs: Dict[str, OpDef] = {}
            files = self.vfs.files
            for path in list(files.keys() if isinstance(files, dict) else files):
                low = path.lower()
                if not (low.startswith("shaders/operations/") and low.endswith(".op")):
                    continue
                try:
                    od = parse_op_def(self.vfs.read_bytes(path).decode("utf-8", "replace"))
                except Exception:  # noqa: BLE001 - skip an unreadable op file
                    od = None
                if od is not None:
                    defs[od.name.lower()] = od
                    stem = low.rsplit("/", 1)[-1][:-3]
                    defs.setdefault(stem, od)
            self._op_defs = defs
        return self._op_defs

    # -- costume textures ----------------------------------------------------------------------

    def costume_texture(self, name: str) -> Optional[dict]:
        """Decoded ``PCTextureDef`` (OrigTexture, NewTexture, ExtraTexture, ValueOptions, ...)."""
        if not self._ctex_loaded:
            self._ctex_loaded = True
            if self.vfs.exists("Bin/Costumetexture.Bin"):
                try:
                    self._ctex = PackedStructBin(self.vfs.read_bytes("Bin/Costumetexture.Bin"))
                except Exception as exc:  # noqa: BLE001
                    _LOG.warning("Costumetexture.Bin could not be read: %s", exc)
        key = (name or "").strip().lower()
        if key in self._ctex_cache:
            return self._ctex_cache[key]
        out = None
        if self._ctex is not None and self._ctex.has(key):
            try:
                out = self._ctex.decode_record(key, MATERIAL_SCHEMA, "PCTextureDef")
            except (StructDecodeError, ValueError, IndexError) as exc:
                _LOG.debug("Costume texture %s does not decode: %s", name, exc)
        self._ctex_cache[key] = out
        return out

    def costume_material(self, name: str) -> Optional[dict]:
        """Decoded ``PCMaterialDef`` (Material, DefaultPattern/Detail/Specular/Diffuse/Movable, Texture)."""
        if not self._cmat_loaded:
            self._cmat_loaded = True
            if self.vfs.exists("Bin/Costumematerial.Bin"):
                try:
                    self._cmat = PackedStructBin(self.vfs.read_bytes("Bin/Costumematerial.Bin"))
                except Exception as exc:  # noqa: BLE001
                    _LOG.warning("Costumematerial.Bin could not be read: %s", exc)
        key = (name or "").strip().lower()
        if key in self._cmat_cache:
            return self._cmat_cache[key]
        out = None
        if self._cmat is not None and self._cmat.has(key):
            try:
                out = self._cmat.decode_record(key, MATERIAL_SCHEMA, "PCMaterialDef")
            except (StructDecodeError, ValueError, IndexError) as exc:
                _LOG.debug("Costume material %s does not decode: %s", name, exc)
        self._cmat_cache[key] = out
        return out

    def differs_as_costume(self, name: str) -> bool:
        """True if a costume material called ``name`` draws something else than the Materials.Bin record does."""
        cmat = self.costume_material(name)
        if not cmat or not self.has_material(cmat.get("Material", "")) or not self.has_material(name):
            return False
        return cmat["Material"].lower() != name.strip().lower() or any(cmat.get(key) for key in _CMAT_TEXTURES)

    def resolve_graph(
        self,
        name: str,
        ctex_names: Sequence[str] = (),
        overrides: Optional[MaterialOverrides] = None,
        *,
        as_costume: bool = True,
    ) -> Optional[MaterialGraph]:
        """Graph for a costume material (CMAT) or Materials.Bin material name.

        A CMAT names its Materials.Bin material in ``Material`` and its default costume textures in
        ``DefaultPattern`` / ``DefaultDetail`` / ``DefaultSpecular`` / ``DefaultDiffuse`` /
        ``DefaultMovable``. ``ctex_names`` (the costume's own choices) are applied before those.
        ``overrides`` go on top: its texture pairs replace whatever the CTEX list put there.

        Only costumes name costume materials. Prop costumes, prefabs and maps name Materials.Bin
        records, and their texture swaps name that record's textures: ``as_costume=False`` leaves a
        costume material of the same name out.
        """
        if not name:
            return None
        ctexs = list(ctex_names)
        mat_name = name
        # A costume material wins over a Materials.Bin record of the same name: the game draws the
        # CMAT's ``Material`` (e.g. CMAT Ship_Fed_Gc_Type1a -> material Ship_Fed_Gc_Type1a_Nx).
        cmat = self.costume_material(name) if as_costume else None
        if cmat and cmat.get("Material") and self.has_material(cmat["Material"]):
            mat_name = cmat["Material"]
            ctexs.extend(cmat[key] for key in _CMAT_TEXTURES if cmat.get(key))
        graph = self.graph(mat_name, self.texture_swaps(ctexs) if ctexs else None, overrides)
        if graph is not None and mat_name != name:
            graph.material = name
        return graph

    def texture_swaps(self, ctex_names: Sequence[str]) -> Dict[str, str]:
        """``{lower OrigTexture: NewTexture}`` for a costume's CTEX list (earlier entries win)."""
        swaps: Dict[str, str] = {}
        for cname in ctex_names:
            rec = self.costume_texture(cname)
            if not rec:
                continue
            pairs = [(rec.get("OrigTexture"), rec.get("NewTexture"))]
            for extra in rec.get("ExtraTexture") or ():
                if extra:
                    pairs.append((extra.get("OrigTexture"), extra.get("NewTexture")))
            for orig, new in pairs:
                if orig and new:
                    swaps.setdefault(orig.lower(), new)
        return swaps

    # -- graph resolution ----------------------------------------------------------------------

    @staticmethod
    def _apply_overrides(
        ops: Dict[str, GraphOp], overrides: MaterialOverrides, stored: Mapping[str, Sequence[str]]
    ) -> None:
        if overrides.movable is not None:
            mv = overrides.movable
            for name, op in list(ops.items()):
                if mv.texture not in (t.lower() for t in op.textures.values()):
                    continue
                for suffix, vals in (("translate", mv.offset), ("rotatescale", (*mv.scale, mv.rotation))):
                    target = ops.get(f"{name}_roving{suffix}")
                    if target is not None:
                        set_op_constant(target, vals, stored.get(f"{name}_roving{suffix}", ()))
        swaps = {old.lower(): new for old, new in overrides.textures if old and new}
        if swaps:
            for op in ops.values():
                for key, idef in (op.defn.inputs if op.defn is not None else {}).items():
                    if key not in op.textures and idef.default_strings and idef.kind.lower().startswith("texture"):
                        if idef.default_strings[0].lower() in swaps:
                            op.textures[key] = idef.default_strings[0]
                for key, tex in op.textures.items():
                    op.textures[key] = swaps.get(tex.lower(), tex)
        for name, vals in overrides.values:
            op = ops.get(name.lower())
            if op is not None:
                set_op_constant(op, vals, stored.get(name.lower(), ()))

    def graph(
        self,
        material_name: str,
        texture_swaps: Optional[Mapping[str, str]] = None,
        overrides: Optional[MaterialOverrides] = None,
    ) -> Optional[MaterialGraph]:
        """Resolve a material into its template graph with every op's values and textures."""
        rec = self.material_record(material_name)
        if not rec or not rec.get("Template"):
            return None
        tmpl = self.template(rec["Template"])
        if not tmpl or not tmpl.get("ShaderGraph"):
            return None
        sg = tmpl["ShaderGraph"]
        defs = self.op_defs
        swaps = {k.lower(): v for k, v in (texture_swaps or {}).items()}

        # Material values per (op, input). Op names in a material may differ in case only.
        mat_vals: Dict[str, Dict[str, dict]] = {}
        for ov in rec.get("OperationValue") or ():
            if not ov or not ov.get("OpName"):
                continue
            slot = mat_vals.setdefault(ov["OpName"].lower(), {})
            for sv in ov.get("SpecificValue") or ():
                if sv and sv.get("InputName"):
                    slot[sv["InputName"].lower()] = sv

        ops: Dict[str, GraphOp] = {}
        output = ""
        for o in sg.get("Operation") or ():
            if not o or not o.get("Name"):
                continue
            op_type = (o.get("OperationType") or "").lower()
            gop = GraphOp(name=o["Name"], op_type=op_type, defn=defs.get(op_type))
            for e in o.get("Input") or ():
                if e and e.get("InputName") and e.get("SourceName"):
                    sw = tuple(int(e.get(k) or 0) for k in ("SwizzleX", "SwizzleY", "SwizzleZ", "SwizzleW"))
                    gop.edges[e["InputName"].lower()] = GraphEdge(
                        source=e["SourceName"].lower(),
                        output=(e.get("SourceOutputName") or "").lower(),
                        swizzle=sw,  # type: ignore[arg-type]
                    )
            for fi in o.get("FixedInput") or ():
                if fi and fi.get("InputName"):
                    gop.values[fi["InputName"].lower()] = _fvalues(fi.get("FValue"))
            for in_name, sv in mat_vals.get(gop.name.lower(), {}).items():
                if sv.get("SValue"):
                    tex = next((s for s in sv["SValue"] if s), "")
                    if tex:
                        gop.textures[in_name] = swaps.get(tex.lower(), tex)
                elif sv.get("FValue") is not None:
                    gop.values[in_name] = _fvalues(sv["FValue"])
            if op_type == "output" and not output:
                output = gop.name.lower()
            ops[gop.name.lower()] = gop

        # Texture inputs left at their op default can be swapped too.
        if swaps:
            for gop in ops.values():
                if gop.defn is None:
                    continue
                for key, idef in gop.defn.inputs.items():
                    if key not in gop.textures and idef.default_strings and idef.kind.lower().startswith("texture"):
                        new = swaps.get(idef.default_strings[0].lower())
                        if new:
                            gop.textures[key] = new

        if overrides:
            self._apply_overrides(ops, overrides, {name: list(slot) for name, slot in mat_vals.items()})

        return MaterialGraph(
            material=rec.get("N") or material_name,
            template=tmpl.get("Name") or rec["Template"],
            ops=ops,
            output=output,
            graph_flags=int(sg.get("Flags") or 0),
            gfx_flags=int(rec.get("GfxFlags") or 0),
            reflection=int(sg.get("Reflection") or 0),
        )
