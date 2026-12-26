"""Fallback for unrolled FP16 windows with an exclusively owned dot accumulator."""
from collections import Counter
from math import prod

from .reader import require
from .scalar import cast


def candidate(graph, programs):
    """Check linear use of every intermediate before allowing any in-place update."""
    ops = graph["ops"]
    if programs < 1 or graph.get("inouts") or graph.get("bounded_loops"):
        return False
    if any(op["block"] != graph["entry"] or op["regions"] or "guard" in op or op["attrs"].get("volatile")
           or op["name"] in ("tt.atomic_cas", "tt.atomic_rmw", "tile.copy", "tt.assert", "agent.trap_if")
           for op in ops):
        return False
    stores = [op for op in ops if op["name"] == "tt.store"]
    dots = [op for op in ops if op["name"] == "tt.dot"]
    if len(stores) != 1 or len(stores[0]["inputs"]) != 2 or not 2 <= len(dots) <= 32:
        return False
    uses = Counter(x for op in ops for x in op["inputs"])
    for i, op in enumerate(dots):
        if len(op["inputs"]) != 3 or len(op["outputs"]) != 1 or uses[op["outputs"][0]] != 1:
            return False
        if i and op["inputs"][2] != dots[i - 1]["outputs"][0]:
            return False
    return True


def translation(first, current, capacity):
    """All lanes of every program must be the same translation, with no clamp."""
    require(first and len(first) == len(current), "different dot windows")
    require(all(type(x) is int and 0 <= x < (1 << 24) for x in first), "inexact base coordinate")
    require(all(type(x) is int and 0 <= x < capacity and x < (1 << 24) for x in current),
            "unproven dot window coordinate")
    delta = current[0] - first[0]
    require(all(x == y + delta for x, y in zip(current, first)), "nonuniform dot window translation")
    return delta


class WindowChain:
    """Reuse FP32 scratch after the previous dot's V to S event."""

    def __init__(self):
        self.loads = {}
        self.previous = None
        self.count = 0
        self.output = None

    def remember(self, value, pointer, buffer):
        # Keep the object alive across lookups. Only an unchanged tile
        # round-trip or a proven transpose can supply this operand.
        self.loads[id(value)] = (value, pointer, buffer)

    def transpose(self, source, result, attrs):
        """Permute coordinates alongside a view of an unmodified input."""
        from .indexing import transform
        if id(source) in self.loads:
            value, address, buffer = self.loads[id(source)]
            require(value is source, "lost dot operand")
            transposed = transform("tt.trans", attrs, address, result.shape)
            self.remember(result, transposed, buffer)

    def prepare(self, ctx, key, rhs, acc):
        require(id(rhs) in self.loads and rhs.ty == "f16" and acc.ty == "f32", "expected an unmasked FP16 RHS")
        value, pointer, buffer = self.loads[id(rhs)]
        require(value is rhs and len(rhs.shape) == len(acc.shape) == 2, "invalid dot window")
        k, n = rhs.shape
        extent = k * n
        require(extent <= 4096 and extent % 128 == 0 and ctx.grid * extent <= 65536, "large dot window")
        coordinates = []
        previous = ctx.active
        try:
            for block in range(ctx.grid):
                ctx.active = block
                coordinates.extend(pointer.get(i) for i in range(extent))
        finally:
            ctx.active = previous
        reuse = self.previous is not None
        if reuse:
            require(self.previous is acc and self.shape == (k, n, acc.shape), "different dot accumulator")
        else:
            self.first = coordinates
            self.shape = (k, n, acc.shape)
        step = translation(self.first, coordinates, prod(ctx.shapes[pointer.pointer]))
        if reuse:
            ctx.values[key] = acc
        else:
            self.result = ctx.buffer(key)
            self.matrix = ctx.reserve(extent, "f32")
            m = acc.shape[0]
            terms = sum(op["name"] == "tt.dot" for op in ctx.main)
            self.group = 8 if m % 8 == 0 and m * k * terms >= 16000 else 1
            self.product = ctx.reserve(n * self.group, "f32")
            self.initial = ctx.reserve(extent, "f32")
            self.offset = ctx.reserve(extent, "i32")
            self.window = ctx.reserve(extent, "f16")
            with ctx.loop(extent, "addresses") as i:
                ctx.b.write(self.initial[i], cast(pointer.get(i), "f32"))
        self.previous = ctx.values[key]
        self.count += 1
        return self.result, self.matrix, self.product, buffer, step

    def gather(self, builder, buffer, step):
        # dav-2201 has no standalone i32 vector-scalar add recipe. All
        # coordinates, their difference and their sum are exact in FP32.
        builder.vec("add", self.matrix, self.initial, float(step))
        builder.barrier("pipe", "V")
        builder.vec("cast", self.offset, self.matrix, rounding="rint")
        builder.barrier("pipe", "V")
        builder.vec("gather", self.window, buffer, builder.view(self.offset, dtype="u32"))
        builder.barrier("pipe", "V")
        builder.vec("cast", self.matrix, self.window, rounding="rint")
        builder.barrier("pipe", "V")

    def narrow(self, ctx, key, value):
        require(value is self.previous and value.ty == "f32" and prod(value.shape) % 16 == 0,
                "invalid dot chain output")
        self.output = ctx.buffer(key)
        self.narrowed = ctx.values[key]
        ctx.b.vec("cast", self.output, self.result, rounding="rint")
        ctx.b.barrier("pipe", "V")
        ctx.link("V", "S")
