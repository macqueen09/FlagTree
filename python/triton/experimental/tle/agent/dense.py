"""Lower staged SSA expressions to the frozen Schedule, including reduction consumers.

Memory locations, parents and uses are IR values. A store must agree with
both its source's element type and its live lanes. We never inspect a source
function or use an operator name to select a predefined Schedule.
"""
from dataclasses import dataclass
import math
import re

from cake_ir import make
from cake_ir.expr import E

from .lower import Buffer, Importer, Index, Mask, Pointer, Scalar
from .reader import require
from .tiles import Slot


@dataclass(frozen=True)
class Condition:
    op: str
    lhs: object
    rhs: object


@dataclass(frozen=True)
class Uniform:
    value: object
    dtype: str


ARITH = {
    "arith.addf": "add",
    "arith.subf": "sub",
    "arith.mulf": "mul",
    "arith.divf": "div",
    "arith.minnumf": "min",
    "arith.maxnumf": "max",
    "arith.minimumf": "min",
    "arith.maximumf": "max",
    "arith.addi": "add",
    "arith.subi": "sub",
    "arith.muli": "mul",
    "arith.minsi": "min",
    "arith.maxsi": "max",
    "arith.andi": "bit_and",
    "arith.ori": "bit_or",
    "arith.xori": "bit_xor",
    "arith.shli": "shl",
    "arith.shrsi": "shr",
    "arith.negf": "neg",
    "math.exp": "exp",
    "math.log": "log",
    "math.sqrt": "sqrt",
    "math.rsqrt": "rsqrt",
    "math.absf": "abs",
    "math.absi": "abs",
    "math.log2": "log2",
    "math.exp2": "exp2",
}
CONVERT = {"arith.extf", "arith.truncf", "arith.fptosi", "arith.sitofp", "arith.extsi", "arith.trunci"}
CMP = {
    "ogt": "gt", "oge": "ge", "olt": "lt", "ole": "le", "oeq": "eq", "une": "ne", "sgt": "gt", "sge": "ge", "slt": "lt",
    "sle": "le", "eq": "eq", "ne": "ne"
}


def geometry(ty):
    m = re.fullmatch(r"tensor<(\d+)x(f32|f16|bf16|i32|i8|i16|i64|i1)>", ty)
    require(m, f"expected dense rank-one vector, got {ty}")
    return int(m[1]), m[2]


class DenseImporter(Importer):
    """A row per program, with explicit GM bounds and SSA-based scheduling."""

    vector_dtypes = ("f32", "f16", "bf16", "i32", "i8", "i16", "i64")
    max_rank = 16

    def __init__(self, graph, shapes, blocks, target):
        super().__init__(graph, shapes, blocks, target)
        self.stage = None
        self.seq = 0
        self.tail = None
        self.width = None

    def unique(self, prefix):
        self.seq += 1
        return prefix + str(self.seq)

    def advance(self, pipe):
        if self.stage is not None and self.stage != pipe:
            self.link(self.stage, pipe)
        elif pipe == self.stage == "V":
            self.b.barrier("pipe", "V")
        self.stage = pipe

    def temp(self, dtype="f32"):
        h = self.b.buffer(self.unique("v"), "UB", dtype, (self.width, ))
        return Buffer(h, (self.width, ), "UB", ready=True, computed=True, mask=self.tail)

    def valid(self):
        if self.tail is None or self.tail.length == self.width * self.grid:
            return None
        return (self.mask_length(self.tail, self.width), )

    def load(self, ptr, mask, other, ty):
        width, dtype = geometry(ty)
        require(isinstance(ptr, Pointer) and self.types_gm[ptr.arg] == dtype, "incorrect GM input type")
        if mask is not None:
            require(isinstance(mask, Mask) and other == 0, "masked load needs zero padding")
        if self.width is None:
            self.width, self.tail = width, mask
        require((self.width, self.tail) == (width, mask), "inputs have inconsistent widths or masks")
        view, valid = self.span(ptr, width, mask)
        buf = self.temp(dtype)
        buf.computed = False
        self.advance("MTE2")
        if valid is None:
            self.b.copy(buf.handle, view)
        else:
            self.b.copy(buf.handle, view, kind="pad", valid=(valid, ), pad=0)
        return buf

    def vector(self, op, dtype, *args, rounding=None):
        out = self.temp(dtype)
        self.advance("V")
        self.b.vec(op, out.handle, *(x.handle if isinstance(x, Buffer) else x for x in args), valid=self.valid(),
                   rounding=rounding)
        return out

    def scalar(self, obj):
        if isinstance(obj, Uniform):
            return obj.value
        if isinstance(obj, Index):
            return obj.constant()
        if isinstance(obj, Scalar):
            self.advance("S")
            return self.b.read(self.unique("s"), obj.value[0])
        return obj

    def operand(self, obj, dtype):
        obj = self.scalar(obj)
        if isinstance(obj, Buffer):
            require(obj.handle.dtype == dtype, "mismatched operand dtype")
            return obj
        require(isinstance(obj, (int, float, E)), "unknown broadcast value")
        return self.vector("fill", dtype, obj)

    def compute(self, op, dtype, args):
        self.computes += 1
        if dtype == "bf16":
            cast = [self.vector("cast", "f32", a, rounding="rint") if isinstance(a, Buffer) else a for a in args]
            return self.vector("cast", dtype, self.compute(op, "f32", cast), rounding="rint")
        if dtype.startswith("i"):
            return self.lane_math(op, dtype, args)
        if op == "rsqrt":
            # The 910B vector estimate loses ~1e-3 relative precision.
            # Division by sqrt also preserves zeros, infinities and NaNs.
            x = self.operand(args[0], dtype)
            return self.vector("div", dtype, self.operand(1.0, dtype), self.vector("sqrt", dtype, x))
        if op in ("exp2", "log2"):
            x = self.operand(args[0], dtype)
            if op == "exp2":
                return self.vector("exp", dtype, self.vector("mul", dtype, x, math.log(2)))
            return self.vector("mul", dtype, self.vector("log", dtype, x), math.log2(math.e))
        if len(args) == 1:
            return self.vector(op, dtype, self.operand(args[0], dtype))
        lhs, rhs = map(self.scalar, args)
        if op == "sub" and type(lhs) is float and lhs == 0.0 and isinstance(rhs, Buffer):
            return self.vector("neg", dtype, rhs)
        if op in ("add", "mul", "min", "max") and not isinstance(lhs, Buffer):
            lhs, rhs = rhs, lhs
        lhs = self.operand(lhs, dtype)
        if op in ("div", "sub"):
            rhs = self.operand(rhs, dtype)
        return self.vector(op, dtype, lhs, rhs)

    def lane_math(self, op, dtype, args):
        """Exact integer and predicate dataflow via bounded scalar UB accesses."""
        require(dtype in ("i32", "f32", "f16", "i16", "i8", "i64"), "unsupported scalar lane type")
        out = self.temp(dtype)
        self.advance("S")
        valid = self.valid()
        with self.b.for_(self.unique("i"), 0, self.width if valid is None else valid[0]) as lane:

            def term(t):
                if isinstance(t, Condition):
                    return make(t.op, term(t.lhs), term(t.rhs))
                if isinstance(t, Buffer):
                    return self.b.read(self.unique("lane"), t.handle[lane])
                if isinstance(t, Uniform):
                    return t.value
                if isinstance(t, Index):
                    return t.constant()
                require(type(t) in (int, float), "invalid lane value")
                return t

            values = [term(t) for t in args]
            if op == "abs":
                a = values[0]
                value = make("select", make("lt", a, 0), make("neg", a), a)
            else:
                value = make(op, *values, dtype=dtype)
            self.b.write(out.handle[lane], value)
        return out

    def reduction(self, op, x):
        require(
            isinstance(x, Buffer) and x.handle.dtype == "f32" and self.valid() is None,
            "expected one complete FP32 reduction row")
        require(op["attrs"]["axis"] == 0 and len(op["regions"]) == 1, "invalid reduction")
        rid = op["regions"][0]
        require(rid != self.g["entry"] and rid not in self.regions, "invalid reduction region")
        self.regions.add(rid)
        body = [i for i in self.g["ops"] if i["block"] == rid]
        args = self.g["blocks"][rid]
        require(
            len(body) == 2 and len(args) == 2 and body[0]["inputs"] == args and len(body[0]["outputs"]) == 1
            and body[1]["inputs"] == body[0]["outputs"] and body[1]["name"] == "tt.reduce.return"
            and all(self.types[a] == "f32" for a in args), "invalid reduction combiner")
        combiner = {
            "arith.addf": "sum", "arith.maxnumf": "max", "arith.minnumf": "min", "arith.maximumf": "max",
            "arith.minimumf": "min"
        }.get(body[0]["name"])
        require(combiner, "unsupported reduction combiner")
        if combiner == "min":
            x = self.vector("neg", "f32", x)
        self.advance("V")
        result = self.b.buffer(self.unique("red"), "UB", "f32", (8, ))
        scratch = self.b.buffer(self.unique("work"), "UB", "f32", (self.width, ))
        self.b.reduce("sum" if combiner == "sum" else "max", result[0], x.handle, 0, self.width, scratch)
        self.b.barrier("pipe", "V")
        self.computes += 1
        if combiner == "min":
            neg = self.b.buffer(self.unique("min"), "UB", "f32", (8, ))
            self.b.vec("neg", neg, result, valid=(1, ))
            self.b.barrier("pipe", "V")
            result = neg
        return Scalar(result)

    def project_scalar(self, op, args):
        require(op in ("add", "sub", "mul", "div", "min", "max", "neg"), "unknown scalar op")
        terms = [self.scalar(a) for a in args]
        self.advance("S")
        value = make(op, *terms, dtype="f32")
        dst = self.b.buffer(self.unique("reduced"), "UB", "f32", (8, ))
        self.b.write(dst[0], value)
        return Scalar(dst)

    def store_result(self, ptr, obj, mask=None):
        require(isinstance(ptr, Pointer) and ptr.arg == len(self.args) - 1, "only last argument writable")
        if isinstance(obj, Scalar):
            require(
                mask is None and self.types_gm[-1] == "f32" and ptr.offset == Index(0, 1, 0)
                and math.prod(self.shapes[-1]) == self.grid, "invalid reduction output layout")
            self.advance("MTE3")
            self.b.copy(self.gm[-1].rows(self.pid, 1), obj.value.rows(0, 1), kind="pad", valid=(1, ))
        else:
            require(isinstance(obj, Buffer) and obj.handle.dtype == self.types_gm[-1], "output dtype mismatch")
            require(self.tail == mask, "output mask mismatch")
            view, valid = self.span(ptr, self.width, mask, True)
            if not obj.computed:
                # Forward the source UB tile through an MTE2->MTE3 fence.
                # A local vector DataCopy truncates trailing partial 32-byte
                # groups (e.g. lane 64 when copying 65 FP32 elements).
                self.computes += 1
            self.advance("MTE3")
            if valid is None:
                self.b.copy(view, obj.handle)
            else:
                self.b.copy(view, obj.handle, kind="pad", valid=(valid, ))
        self.stores += 1

    def emit(self, op, a, key):
        name, attrs = op["name"], op["attrs"]
        ty = self.types[key] if key else None
        if name == "arith.constant":
            n = attrs["value"]
            if type(n) is int:
                return Index(n)
            require(type(n) is float and math.isfinite(n), "nonfinite constant")
            return n
        if name == "tt.load":
            require(len(a) in (1, 3), "load must be unmasked or have explicit other")
            p = self.types[op["inputs"][0]]
            width, dtype = geometry(ty)
            require(p == f"tensor<{width}x!tt.ptr<{dtype}>>", "wrong pointer lanes or type")
            if len(a) == 1:
                return self.load(a[0], None, None, ty)
            return self.load(a[0], a[1], self.scalar(a[2]), ty)
        if name == "tile.alloc":
            m = re.fullmatch(r"!tile\.buf<\[(\d+)\], (f32|f16|bf16|i32|i16|i8|i64), ub>", ty)
            require(m and int(m[1]) > 0, "expected a nonempty UB tile")
            return Slot(int(m[1]), m[2])
        if name == "tile.subview":
            slot, offset = a
            require(isinstance(slot, Slot) and isinstance(offset, Index), "invalid UB subview")
            n = attrs["width"]
            require(ty == f"!tile.buf<[{n}], {slot.dtype}, ub>", "UB subview type mismatch")
            return slot.subview(self.b, self.unique("arena"), offset.constant(), n, attrs["stride"])
        if name == "tile.copy":
            src, dst = a
            if isinstance(src, Pointer) and isinstance(dst, Slot):
                require(self.types[op["inputs"][0]] == f"tensor<{dst.width}x!tt.ptr<{dst.dtype}>>",
                        "pointer lanes and tile width disagree")
                return dst.write(self, self.load(src, None, None, f"tensor<{dst.width}x{dst.dtype}>"))
            if isinstance(src, Slot) and isinstance(dst, Pointer):
                require(self.types[op["inputs"][1]] == f"tensor<{src.width}x!tt.ptr<{src.dtype}>>",
                        "pointer lanes and tile width disagree")
                return self.store_result(dst, src.read(self))
            require(isinstance(src, Slot) and isinstance(dst, Slot), "unrecognized tile copy")
            return dst.write(self, src.read(self))
        if name == "tile.store_tensor":
            data, slot = a
            require(
                isinstance(slot, Slot) and slot.data is None and isinstance(data, Buffer),
                "expected a single initialization of a UB tile")
            require((slot.width, slot.dtype) == geometry(self.types[op["inputs"][0]]) ==
                    (data.shape[0], data.handle.dtype), "invalid UB binding")
            return slot.write(self, data)
        if name == "tile.to_tensor":
            slot, = a
            require(isinstance(slot, Slot), "expected tile")
            require(geometry(ty) == (slot.width, slot.dtype), "unsupported tile reshape")
            return slot.read(self)
        if name == "tt.splat" and isinstance(a[0], (float, Scalar)):
            width, dtype = geometry(ty)
            require(width == self.width, "bad broadcast extent")
            return Uniform(self.scalar(a[0]), dtype)
        if name in ("arith.cmpf", "arith.cmpi") and any(isinstance(x, Buffer) for x in a):
            pred = attrs["predicate"]
            require(pred in CMP and geometry(ty) == (self.width, "i1"), "invalid compare predicate")
            return Condition(CMP[pred], *a)
        if name == "arith.select":
            require(isinstance(a[0], Condition), "expected a data condition")
            width, dtype = geometry(ty)
            require(width == self.width, "bad select width")
            self.computes += 1
            return self.lane_math("select", dtype, a)
        if name in CONVERT and isinstance(a[0], Buffer):
            width, dtype = geometry(ty)
            require(width == self.width, "cast width mismatch")
            self.computes += 1
            return self.vector("cast", dtype, a[0], rounding="trunc" if name == "arith.fptosi" else "rint")
        if name in ARITH and any(isinstance(x, (Buffer, Uniform, Scalar)) for x in a):
            if ty == "f32":
                return self.project_scalar(ARITH[name], a)
            width, dtype = geometry(ty)
            require(width == self.width and all(x.handle.dtype == dtype for x in a if isinstance(x, Buffer)),
                    "arithmetic operands require one width and dtype")
            return self.compute(ARITH[name], dtype, a)
        if name == "tt.reduce":
            return self.reduction(op, *a)
        if name == "tt.store":
            return self.store_result(*a)
        return super().emit(op, a, key)
