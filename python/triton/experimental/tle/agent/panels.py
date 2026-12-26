"""Recognize dense AIC panels after JIT scalar and control-flow specialization.

The JIT binds flat storage. Recover matrix extents from a verified dot chain,
then check the actual lane addresses against every view before emitting DMA.
This path never handles explicit Cube events or writable views.
"""
from math import prod
import re

from .indexing import Value, shape_of
from .lower import Acc, Buffer, Importer, Index, Pointer
from .probe import _visit
from .reader import require
from .views import Window


class DensePanels(Importer):

    def __init__(self, graph, shapes, blocks, target):
        dots = [o for o in graph["ops"] if o["name"] == "tt.dot"]
        require(dots and len(shapes) == 3 and blocks == 1 and graph.get("inouts") == 0,
                "a dense panel needs two independent inputs and one output")
        a, b, c = (shape_of(graph["types"][v]) for v in dots[0]["inputs"])
        require(
            len(a) == len(b) == len(c) == 2 and a[1] == b[0] and c == (a[0], b[1]),
            "expected compatible rank-two panels")
        dims = [(a[0], a[1] * len(dots)), (b[0] * len(dots), b[1]), c]
        require(all(prod(x) == prod(y) for x, y in zip(shapes, dims, strict=True)), "non-dense GM extents")
        super().__init__(graph, dims, blocks, target)
        self.types = dict(self.types)
        self.values = {arg: Value((), graph["types"][arg], lambda _: 0, True, j) for j, arg in enumerate(self.args)}
        self.slots = {}
        self.copies = 0

    def panel(self, ptr):
        if isinstance(ptr, Window):
            ptr, _ = ptr.resolve(())
        require(
            isinstance(ptr, Value) and ptr.pure and ptr.pointer is not None and len(ptr.shape) == 2,
            "expected a dense rectangular GM panel")
        height, width = ptr.shape
        m, n = self.shapes[ptr.pointer]
        i, j = divmod(ptr.get(0), n)
        require(0 <= i and i + height <= m and j + width <= n and height * width <= 65536,
                "panel outside the declared matrix")
        require(all(ptr.get(lane) == (i + lane // width) * n + j + lane % width for lane in range(height * width)),
                "non-contiguous or transposed panel")
        return Pointer(ptr.pointer, matrix=(i, j, height, width))

    def emit(self, op, args, key):
        name = op["name"]
        require("guard" not in op and not op["attrs"].get("async"), "conditional or asynchronous AIC effect")
        if name == "tt.assert":
            require(
                len(args) == 1 and isinstance(args[0], Value) and args[0].pure and args[0].ty == "bool"
                and prod(args[0].shape) <= 65536 and all(args[0].get(i) for i in range(prod(args[0].shape))),
                "unproven Cube assertion")
            return None
        if name == "tile.alloc":
            space = op["attrs"].get("space")
            require(not args and space in ("l1", "ub") and self.types[key].endswith(f", {space}>"),
                    "unexpected private allocation")
            self.slots[key] = None
            return key
        if name == "tile.copy":
            src, dest = args
            require(dest in self.slots and self.types[dest].endswith(", l1>"), "expected an L1 destination")
            # Each SSA snapshot has a distinct L1 lifetime, even if the
            # original loop reuses one logical buffer at every K iteration.
            token = f"stage{self.copies}"
            self.copies += 1
            self.types[token] = self.types[dest]
            buf = self.allocate(token)
            self.inbound(self.panel(src), buf)
            self.slots[dest] = buf
            return None
        if name == "tile.to_tensor":
            value = self.slots[args[0]]
            require(isinstance(value, (Buffer, Acc)), "uninitialized staged tensor")
            expected = value.result_type if isinstance(value, Acc) else value.handle.dtype
            dims = "x".join(map(str, value.handle.shape))
            require(self.types[key] == f"tensor<{dims}x{expected}>", "inconsistent staged tensor type")
            return value
        if name == "tile.store_tensor":
            value, dest = args
            require(
                isinstance(value, Acc) and self.slots[dest] is None and self.types[dest].endswith(", ub>"),
                "expected immutable accumulator staging")
            dims = ", ".join(str(x) for x in value.handle.shape)
            require(self.types[dest] == f"!tile.buf<[{dims}], {value.result_type}, ub>",
                    "accumulator view type mismatch")
            self.slots[dest] = value
            return None
        if name == "tt.dot":
            lhs, rhs, acc = args
            require(isinstance(lhs, Buffer) and isinstance(rhs, Buffer), "expected staged Cube inputs")
            shape = (lhs.shape[0], rhs.shape[1])
            tag = "i32" if lhs.handle.dtype == "i8" else "f32"
            require(self.types[op["inputs"][2]] == f"tensor<{shape[0]}x{shape[1]}x{tag}>",
                    "inconsistent accumulator type")
            if isinstance(acc, Value):
                require(acc.pure and acc.ty == "i32" and all(acc.get(i) == 0 for i in range(prod(acc.shape))),
                        "invalid integer accumulator")
                acc = Index(0)
            result = self.dot(lhs, rhs, acc)
            ty = self.types[key]
            require(
                shape_of(ty) == result.handle.shape and ty.endswith("x" + result.result_type + ">"),
                "Cube dot result type mismatch")
            return result
        if name == "tt.store":
            require(len(args) == 2 and not op["attrs"].get("boundary"), "masked matrix output")
            require(isinstance(args[1], Acc), "expected a full accumulator store")
            return self.store(self.panel(args[0]), args[1])
        if name == "arith.truncf":
            require(
                len(args) == 1 and isinstance(args[0], Acc) and shape_of(self.types[key]) == args[0].handle.shape,
                "invalid accumulator cast shape")
        if name in ("arith.truncf", "tt.return"):
            return super().emit(op, args, key)
        if name == "arith.constant" and type(op["attrs"]["value"]) is float:
            return super().emit(op, args, key)
        require(key is not None and all(isinstance(x, (Value, Window)) for x in args), "unknown panel producer")
        ty = self.types[key]
        result = _visit(op, args, ty, shape_of(ty), 0)
        require(isinstance(result, (Value, Window)), "unproven Cube address expression")
        return result


def restage(graph):
    """Legalize private staging for mixed dot/elementwise programs on AIV.

    An L1 hint can be realized with a typed UB snapshot when its only
    effects are synchronous copies in and immutable tensors out. Explicit
    events, Cube launches, L0 views and asynchronous transfers are excluded.
    """
    slots = {v for v, ty in graph["types"].items() if ty.startswith("!tile.buf<") and ty.endswith(", l1>")}
    require(slots and "inouts" in graph, "expected private JIT L1 staging")
    forbidden = {
        "tile.cube_launch", "tile.cube_wait", "tile.set_flag", "tile.wait_flag", "tile.pipe_barrier", "scope.scope"
    }
    for op in graph["ops"]:
        require(op["name"] not in forbidden and not op["attrs"].get("async"), "explicit memory protocol")
        if slots.intersection(op["inputs"]):
            require((op["name"] == "tile.copy" and len(op["inputs"]) == 2 and op["inputs"][1] in slots
                     and "!tt.ptr<" in graph["types"][op["inputs"][0]])
                    or (op["name"] == "tile.to_tensor" and len(op["inputs"]) == 1), "non-private L1 use")
        if slots.intersection(op["outputs"]):
            require(op["name"] == "tile.alloc" and op["attrs"].get("space") == "l1" and not op["inputs"],
                    "L1 view escapes")
    types = {v: re.sub(", l1>$", ", ub>", ty) if v in slots else ty for v, ty in graph["types"].items()}
    ops = [
        dict(op, attrs=dict(op["attrs"], space="ub")) if slots.intersection(op["outputs"]) else op
        for op in graph["ops"]
    ]
    return dict(graph, types=types, ops=ops, restaged_l1=sorted(slots))
