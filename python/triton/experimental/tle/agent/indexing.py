"""A row-major index algebra for statically sized Triton tensors.

The same affine expressions emit typed SSA indices and check the actual GM
footprint for every program. No device payload is read during that check.
"""
from dataclasses import dataclass
from math import prod
import operator
import re
from typing import Callable

from cake_ir import make
from cake_ir.expr import E
from .reader import require
from .scalar import const, dtype, select


def shape_of(ty):
    if ty.startswith("!tt.ptr<tensor<"):
        ty = ty[8:-1]
    if not ty.startswith("tensor<"):
        return ()
    match = re.match(r"tensor<((?:[1-9]\d*x)+)", ty)
    require(match, f"expected statically ranked tensor {ty}")
    return tuple(int(n) for n in match[1][:-1].split("x"))


def coord(index, shape, axis):
    n = shape[axis]
    if n == 1:
        return 0
    step = prod(shape[axis + 1:])
    quotient = index // step if step != 1 else index
    return quotient % n if axis else quotient


def ravel(indices, shape):
    out = 0
    for size, index in zip(shape, indices, strict=True):
        out = out * size + index
    return out


def broadcast_index(index, target, source):
    if target == source:
        return index
    require(len(source) <= len(target), "broadcast rank mismatch")
    delta = len(target) - len(source)
    axes = []
    for j, n in enumerate(source):
        require(n in (1, target[j + delta]), "broadcast dimension mismatch")
        axes.append(0 if n == 1 else coord(index, target, j + delta))
    return ravel(axes, source)


@dataclass(frozen=True)
class Value:
    shape: tuple
    ty: str
    at: Callable
    pure: bool = False
    pointer: int | None = None

    def get(self, index):
        return self.at(index if self.shape else 0)

    def item(self, index):
        require(self.pointer is None, "pointer used as a data value")
        payload = self.get(index)
        if isinstance(payload, E):
            return payload if payload.dtype == self.ty else payload.cast(self.ty)
        return const(payload, self.ty)

    def view(self, shape, fn):
        return Value(shape, self.ty, lambda i: self.get(fn(i)), self.pure, self.pointer)


_INT = {
    "arith.addi": operator.add, "arith.subi": operator.sub, "arith.muli": operator.mul, "arith.minsi": min,
    "arith.maxsi": max, "arith.divsi": operator.floordiv, "arith.remsi": operator.mod
}
_PRED = {
    "slt": operator.lt, "sle": operator.le, "sgt": operator.gt, "sge": operator.ge, "eq": operator.eq, "ne": operator.ne
}


def pack(name, args, shape, ordinal=0):
    """Preserve pure index tensors through interleave, split and concatenation."""
    first = args[0]
    if name == "tt.split":
        require(len(args) == 1 and ordinal in (0, 1) and first.shape == shape + (2, ), "invalid split")
        return first.view(shape, lambda i: i * 2 + ordinal)
    a, b = args
    require(a.shape == b.shape and a.ty == b.ty and a.pointer == b.pointer, "incompatible join operands")
    require(prod(shape) == 2 * prod(a.shape) and ordinal == 0, "incorrect join size")
    if name == "tt.join":
        require(shape == a.shape + (2, ), "invalid join axis")
    else:
        require(name == "tt.cat" and len(shape) == len(a.shape) == 1, "cat needs flat operands")
    pure = a.pure and b.pure

    def at(i):
        if name == "tt.join":
            j, left = i // 2, i % 2 == 0
        else:
            j, left = i % prod(a.shape), i < prod(a.shape)
        if isinstance(left, E):
            if a.pointer is not None:
                return select(left, a.get(j), b.get(j))
            return select(left, a.item(j), b.item(j))
        value = a if left else b
        return value.get(j) if pure else value.item(j)

    return Value(shape, a.ty, at, pure, a.pointer)


def _width(ty):
    return 1 if ty == "bool" else int(ty[1:])


def _cast_index(kind, value, src, dst):
    """Reproduce MLIR extension and truncation without overflowing a typed SDK cast."""
    symbolic = isinstance(value, E)
    if dst == src:
        return value
    if dst == "bool":
        return value.bit_and(1) != 0 if symbolic else bool(value & 1)
    if src == "bool":
        one = -1 if kind == "arith.extsi" else 1
        return select(value, const(one, dst), const(0, dst)) if symbolic else one if value else 0
    if _width(dst) < _width(src):
        sign = 1 << (_width(dst) - 1)
        if symbolic:
            value = value.bit_and(2 * sign - 1).bit_xor(sign) - sign
        else:
            value = ((value & (2 * sign - 1)) ^ sign) - sign
    if symbolic:
        value = value.cast(dst)
    if kind in ("arith.extui", "arith.index_castui"):
        mask = (1 << _width(src)) - 1
        return value.bit_and(const(mask, dst)) if symbolic else value & mask
    return value


def _shift(kind, a, b, ty):
    width = _width(ty)
    if not isinstance(b, E):
        require(0 <= b < width, "invalid index shift")
    if not isinstance(a, E) and not isinstance(b, E):
        if kind == "arith.shrsi":
            return a >> b
        if kind == "arith.shrui":
            return (a & ((1 << width) - 1)) >> b if b else a
        sign = 1 << (width - 1)
        return (((a << b) & (2 * sign - 1)) ^ sign) - sign
    if not isinstance(a, E):
        a = const(a, ty)
    if kind == "arith.shli":
        return a << b
    if kind == "arith.shrsi":
        return a >> b
    # Drop the sign bit after the first arithmetic right shift. Subsequent
    # shifts are on non-negative integers, even for a negative operand.
    half = (a >> 1).bit_and(const((1 << (width - 1)) - 1, ty))
    if isinstance(b, E):
        return select(b == 0, a, half >> make("max", b - 1, 0))
    return half >> (b - 1) if b else a


def index_math(op, args, shape, ty):
    """Return a pure index map if no data-dependent operands are involved."""
    name = op["name"]
    if name == "tt.bitcast" and args[0].pointer is not None:
        # A pointer cast changes the word view, never the offset, owner
        # or purity. In particular it cannot turn a gather into a direct
        # access. The probe records pointer types, lowering records words.
        p, = args
        fmt = "tensor<" + "".join(f"{n}x" for n in shape) + r"!tt\.ptr<(\w+)>>" if shape else r"!tt\.ptr<(\w+)>"
        dst = re.fullmatch(fmt, ty)
        source = p.ty[8:-1] if p.ty.startswith("!tt.ptr<") else p.ty
        require(dst and p.shape == shape, "invalid pointer bitcast")
        target = dst[1]
        require(
            source == target or (source, target) == ("i1", "i8")
            or {source, target} in ({"f32", "i32"}, {"f16", "i16"}, {"bf16", "i16"}),
            "incompatible pointer reinterpretation")
        return Value(shape, target, p.at, p.pure, p.pointer)
    if name == "arith.select" and "!tt.ptr<" in ty:
        cond, left, right = args
        require(
            cond.ty == "bool" and left.pointer is not None and left.pointer == right.pointer and left.ty == right.ty
            and left.shape == right.shape == shape and cond.shape in (shape, ()),
            "pointer selection requires a common owner, word type and shape")

        def pick(i):
            test = cond.get(i)
            if isinstance(test, E):

                def offset(value):
                    raw = value.get(i)
                    if not isinstance(raw, E):
                        return const(raw, "i64")
                    return raw if raw.dtype == "i64" else raw.cast("i64")

                return select(test, offset(left), offset(right))
            return (left if test else right).get(i)

        return Value(shape, left.ty, pick, all(a.pure for a in args), left.pointer)
    if not all(a.pure for a in args):
        return None
    if name == "tt.addptr":
        p, off = args
        require(p.pointer is not None and off.pointer is None and off.ty in ("i32", "i64"),
                "invalid pointer arithmetic")
        return Value(shape, p.ty, lambda i: p.get(i) + off.get(i), True, p.pointer)
    if name == "arith.cmpi" and op["attrs"]["predicate"] in ("ult", "ule", "ugt", "uge"):
        pred = _PRED["s" + op["attrs"]["predicate"][1:]]
        src = args[0].ty

        def unsigned(i):
            a, b = (v.get(i) for v in args)
            if src == "bool":
                return pred(a, b)
            bits = _width(src)
            if isinstance(a, E) or isinstance(b, E):
                sign = const(-(1 << (bits - 1)), src)
                return pred(args[0].item(i).bit_xor(sign), args[1].item(i).bit_xor(sign))
            mask = (1 << bits) - 1
            return pred(a & mask, b & mask)

        return Value(shape, "bool", unsigned, True)
    if name == "arith.cmpi" and op["attrs"]["predicate"] in _PRED:
        pred = _PRED[op["attrs"]["predicate"]]
        return Value(shape, "bool", lambda i: pred(args[0].get(i), args[1].get(i)), True)
    if name in ("arith.extsi", "arith.extui", "arith.index_cast", "arith.index_castui", "arith.trunci"):
        src = args[0]
        dst = dtype(ty)
        return Value(shape, dst, lambda i: _cast_index(name, src.get(i), src.ty, dst), True)
    if name in ("arith.shli", "arith.shrsi", "arith.shrui"):
        dst = dtype(ty)
        return Value(shape, dst, lambda i: _shift(name, args[0].get(i), args[1].get(i), dst), True)
    if name == "math.absi" and dtype(ty) in ("i32", "i64"):
        dst = dtype(ty)

        def absolute(i):
            x = args[0].get(i)
            if isinstance(x, E):
                return select(x < 0, const(0, dst) - x, x)
            require(x != -(1 << (_width(dst) - 1)), "signed index overflow in abs")
            return abs(x)

        return Value(shape, dst, absolute, True)
    if name in _INT:

        def at(i):
            a, b = (v.get(i) for v in args)
            symbolic = isinstance(a, E) or isinstance(b, E)
            if name in ("arith.divsi", "arith.remsi"):
                if symbolic:
                    q = make("div", a, b, dtype=dtype(ty))
                else:
                    require(b != 0, "division by zero in index")
                    q = abs(a) // abs(b)
                    if (a < 0) != (b < 0):
                        q = -q
                return q if name == "arith.divsi" else a - q * b
            if symbolic and name in ("arith.minsi", "arith.maxsi"):
                return make("min" if name == "arith.minsi" else "max", a, b)
            value = _INT[name](a, b)
            if not symbolic:
                bits = int(dtype(ty)[1:])
                require(-(1 << (bits - 1)) <= value < 1 << (bits - 1), "signed index overflow")
            return value

        return Value(shape, dtype(ty), at, True)
    if name in ("arith.andi", "arith.ori", "arith.xori") and dtype(ty) in ("i32", "i64"):

        def bitwise(i):
            a, b = (v.get(i) for v in args)
            if isinstance(a, E) or isinstance(b, E):
                kind = {"arith.andi": "bit_and", "arith.ori": "bit_or", "arith.xori": "bit_xor"}[name]
                return make(kind, a, b, dtype=dtype(ty))
            return {"arith.andi": operator.and_, "arith.ori": operator.or_, "arith.xori": operator.xor}[name](a, b)

        return Value(shape, dtype(ty), bitwise, True)
    if name in ("arith.andi", "arith.ori", "arith.xori") and dtype(ty) == "bool":

        def boolean(i):
            a, b = (v.get(i) for v in args)
            if isinstance(a, E) or isinstance(b, E):
                return make({"arith.andi": "and", "arith.ori": "or", "arith.xori": "ne"}[name], a, b)
            return {"arith.andi": operator.and_, "arith.ori": operator.or_, "arith.xori": operator.xor}[name](a, b)

        return Value(shape, "bool", boolean, True)
    if name == "arith.select" and args[1].ty in ("i32", "i64", "bool"):

        def choose(i):
            c = args[0].get(i)
            if isinstance(c, E):
                return select(c, args[1].item(i), args[2].item(i))
            t, f = args[1].get(i), args[2].get(i)
            return t if c else f

        return Value(shape, args[1].ty, choose, True)
    return None


def transform(name, attrs, value, shape):
    src = value.shape
    if name == "tt.splat":
        require(not src, "expected scalar splat")
        return value.view(shape, lambda _: 0)
    if name == "tt.broadcast":
        return value.view(shape, lambda i: broadcast_index(i, shape, src))
    if name == "tt.expand_dims":
        axis = attrs["axis"]
        require(axis <= len(src) and shape == src[:axis] + (1, ) + src[axis:], "expand_dims shape mismatch")
        return value.view(shape, lambda i: i)
    if name == "tt.unsplat":
        require(bool(src) and prod(src) == 1 and not shape, "unsplat needs a single tensor element")
        return value.view((), lambda _: 0)
    if name == "tt.reshape":
        require(prod(src) == prod(shape), "element count changed in reshape")
        return value.view(shape, lambda i: i)
    if name == "tt.trans":
        order = attrs["order"]
        require(sorted(order) == list(range(len(src))) and shape == tuple(src[j] for j in order), "invalid permutation")
        inverse = [order.index(j) for j in range(len(order))]
        return value.view(shape, lambda i: ravel([coord(i, shape, j) for j in inverse], src))
    raise ValueError(f"unrecognized layout operation {name}")


def add_offset64(x, y):
    """Two's-complement addition without a signed overflow in C++ or the SDK."""
    mask = const(0xffffffff, "i64")
    bias = const(1 << 31, "i64")
    low = x.bit_and(mask) + y.bit_and(mask)
    high = (x >> 32) + (y >> 32) + (low >> 32)
    high = (high + bias).bit_and(mask) - bias
    return high * const(1 << 32, "i64") + low.bit_and(mask)


def indirect_address(ptr, index, shape):
    """Accumulate element offsets in the signed GM address width."""
    require(ptr.pointer is not None and index.ty in ("i32", "i64") and index.shape == shape,
            "unsupported indirect pointer expression")

    def at(lane):
        base = ptr.get(lane)
        value = index.item(lane)
        offset = value if value.dtype == "i64" else value.cast("i64")
        if not isinstance(base, E):
            if base == 0:
                return offset
            base = const(base, "i64")
        return add_offset64(base if base.dtype == "i64" else base.cast("i64"), offset)

    return Value(shape, ptr.ty, at, False, ptr.pointer)
