"""Static and per-program address maps for slices, views and block pointers."""
from dataclasses import dataclass
from math import prod

from cake_ir import make
from cake_ir.expr import E

from .indexing import Value, add_offset64, coord, ravel, shape_of
from .reader import require


def _and(x, y):
    if isinstance(x, E) or isinstance(y, E):
        return make("and", x, y)
    return x and y


def _expressions(items, count):
    require(
        len(items) == count and all(not item.shape and item.pure and item.ty in ("i32", "i64") and item.pointer is None
                                    for item in items), "expected statically bound integral coordinates")


def _delta(k, step):
    return k if step == 1 else k * step


def gm_offset(args):
    base, *params = args
    n = len(params) // 2
    require(n and base.pointer is not None and base.pure and not base.shape, "invalid GM base")
    _expressions(params, 2 * n)

    def address(_):
        off = base.get(0)
        for pos in range(n):
            off = off + params[pos].get(0) * params[pos + n].get(0)
        return off

    return Value((), base.ty, address, True, base.pointer)


@dataclass(frozen=True)
class Window:
    """A block descriptor, preserving the tensor shape separately from the physical span."""

    base: Value
    shape: tuple
    dimensions: tuple
    pitches: tuple
    offsets: tuple

    @classmethod
    def create(cls, args, ty, order):
        shape = shape_of(ty)
        n = len(shape)
        require(n and sorted(order) == list(range(n)), "invalid block order")
        base, *params = args
        require(base.pointer is not None and not base.shape, "invalid block base")
        require(len(params) == 3 * n, "invalid block parameters")
        _expressions(params[:2 * n], 2 * n)
        if all(item.pure for item in params[2 * n:]):
            _expressions(params[2 * n:], n)
        else:
            require(all(not x.shape and x.ty == "i32" and x.pointer is None for x in params[2 * n:]),
                    "dynamic block offsets require i32 scalars")
        return cls(base, shape, tuple(params[:n]), tuple(params[n:2 * n]), tuple(params[2 * n:]))

    @property
    def dynamic(self):
        return not self.base.pure or not all(v.pure for v in self.offsets)

    def prove_geometry(self):
        """Check the static portion while the caller binds a concrete PID."""
        # A data-dependent GM origin is checked on each live transfer.
        # Bound the relative span independently before combining it with
        # the origin using overflow-safe element arithmetic.
        base = self.base.get(0) if self.base.pure else 0
        require(type(base) is int and base >= 0, "invalid dynamic block base")
        maximum = base
        for dimension, pitch in zip(self.dimensions, self.pitches):
            n, step = dimension.get(0), pitch.get(0)
            require(
                type(n) is int and type(step) is int and 0 < n < (1 << 31) and 0 <= step < (1 << 31),
                "invalid dynamic block geometry")
            maximum += (n - 1) * step
        require(maximum < (1 << 63), "dynamic block offset overflow")

    def _dynamic_address(self, checked):
        from .scalar import cast, const, select

        require(set(checked) == set(range(len(self.shape))), "dynamic block needs all boundary axes checked")

        def wide(x):
            return cast(x, "i64") if isinstance(x, E) else const(x, "i64")

        def lookup(lane, mask):
            start = const(0, "i64")
            pred = const(True, "bool")
            for axis, origin in enumerate(self.offsets):
                pos = wide(origin.get(0)) + wide(coord(lane, self.shape, axis))
                valid = _and(pos >= const(0, "i64"), pos < wide(self.dimensions[axis].get(0)))
                if mask:
                    pred = _and(pred, valid)
                else:
                    # Form the product only for an in-bounds coordinate.
                    start = start + select(valid, pos, const(0, "i64")) * wide(self.pitches[axis].get(0))
            if mask:
                return pred
            base = wide(self.base.get(0))
            return base + start if self.base.pure else add_offset64(base, start)

        ptr = Value(self.shape, self.base.ty, lambda i: lookup(i, False), False, self.base.pointer)
        return ptr, Value(self.shape, "bool", lambda i: lookup(i, True))

    def advance(self, delta):
        require(not self.dynamic, "cannot advance a runtime block origin without an overflow proof")
        _expressions(delta, len(self.shape))

        def add(old, step):
            return Value((), old.ty, lambda _: old.get(0) + step.get(0), True)

        return Window(self.base, self.shape, self.dimensions, self.pitches,
                      tuple(add(a, b) for a, b in zip(self.offsets, delta)))

    def resolve(self, checked):
        require(
            len(set(checked)) == len(checked) and all(0 <= a < len(self.shape) for a in checked),
            "invalid boundary axes")

        if self.dynamic:
            return self._dynamic_address(checked)

        def inside(i):
            pred = True
            for axis in checked:
                pos = coord(i, self.shape, axis) + self.offsets[axis].get(0)
                pred = _and(pred, _and(pos >= 0, pos < self.dimensions[axis].get(0)))
            return pred

        def address(i):
            offset = self.base.get(0)
            for axis, stride in enumerate(self.pitches):
                pos = coord(i, self.shape, axis) + self.offsets[axis].get(0)
                if isinstance(pos, int):
                    require(0 <= pos < self.dimensions[axis].get(0), "unchecked block boundary")
                offset = offset + pos * stride.get(0)
            return offset

        ptr = Value(self.shape, self.base.ty, address, True, self.base.pointer)
        return ptr, Value(self.shape, "bool", inside, True) if checked else None


@dataclass(frozen=True)
class Slice:
    parent: tuple
    shape: tuple
    offsets: tuple
    strides: tuple

    @classmethod
    def create(cls, parent, attrs, operands):
        n = len(parent)
        sizes = tuple(attrs["sizes"])
        strides = tuple(attrs["strides"])
        offsets = attrs.get("offsets", (None, ) * n)
        _expressions(operands, offsets.count(None))
        require(
            len(sizes) == len(strides) == len(offsets) == n and all(type(v) is int and v > 0 for v in sizes + strides),
            "invalid slice extents")
        dynamic = iter(operands)
        offsets = tuple(next(dynamic) if v is None else Value((), "i32", lambda _, v=v: v, True) for v in offsets)
        return cls(parent, sizes, offsets, strides)

    def check(self):
        for n, width, step, offset in zip(self.parent, self.shape, self.strides, self.offsets):
            start = offset.get(0)
            require(type(start) is int and 0 <= start <= n - 1 - (width - 1) * step, "slice outside parent allocation")

    def index(self, i):
        indices = [
            off.get(0) + _delta(coord(i, self.shape, axis), step)
            for axis, (off, step) in enumerate(zip(self.offsets, self.strides))
        ]
        return ravel(indices, self.parent)

    def check_grid(self, state):
        active = state.active
        try:
            for pid in range(state.grid):
                state.active = pid
                self.check()
        finally:
            state.active = active

    def elements(self):
        return prod(self.shape)
