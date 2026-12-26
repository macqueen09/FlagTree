"""Recognize a bounded planar-to-interleaved copy with a zero halo.

Recover the source of each written element from the specialized SSA. Only an
exact mapping (including padding and unwritten tail) permits transfer tiling.
"""
from array import array
from dataclasses import dataclass
from math import copysign, prod

from .indexing import Value, shape_of
from .lower import Importer
from .reader import require
from .rectangles import coordinate, stage
from .scalar import cast

# Nonnegative words refer to the element in the read-only GM input.
_ZERO = -1
_UNTOUCHED = -2


@dataclass(frozen=True)
class Words:
    shape: tuple
    sources: object

    def get(self, i):
        return _ZERO if self.sources is None else self.sources[i]


def active(op, env):
    if "guard" not in op:
        return True
    pred = env[op["guard"]]
    require(
        isinstance(pred, Value) and pred.ty == "bool" and pred.pure and not pred.shape,
        "requires a scalar program predicate")
    return bool(pred.get(0))


def transfer(op, args, shape, enabled, extent, mapping):
    writing = op["name"] == "tt.store"
    p = args[0]
    require(
        isinstance(p, Value) and p.pure and p.pointer == int(writing) and prod(p.shape) <= 65536,
        "expected a static GM copy")
    slot = 2 if writing else 1
    mask = args[slot] if len(args) > slot else None
    if mask is not None:
        require(
            isinstance(mask, Value) and mask.pure and mask.ty == "bool" and mask.shape == p.shape,
            "requires a static per-element predicate")
    if writing:
        require(len(args) in (2, 3) and isinstance(args[1], Words) and args[1].shape == p.shape, "invalid storage view")
        if not enabled:
            return None
        for i in range(prod(p.shape)):
            if mask is not None and not mask.get(i):
                continue
            dst = p.get(i)
            require(
                type(dst) is int and 0 <= dst < len(mapping) and mapping[dst] == _UNTOUCHED,
                "overlapping or out-of-range layout write")
            word = args[1].get(i)
            require(word != _UNTOUCHED, "uninitialized layout word")
            mapping[dst] = word
        return None
    require(
        len(args) in (1, 2, 3) and p.shape == shape
        and (len(args) < 3 or isinstance(args[2], Words) and args[2].shape == shape and args[2].sources is None),
        "requires unmasked or zero-filled input")
    data = array("i", [_UNTOUCHED]) * prod(shape)
    if enabled:
        for i in range(len(data)):
            if mask is not None and not mask.get(i):
                if len(args) == 3:
                    data[i] = _ZERO
                continue
            src = p.get(i)
            require(type(src) is int and 0 <= src < extent, "out-of-range input read")
            data[i] = src
    return Words(shape, data)


def mapping_for(graph, blocks, extent, total):
    types = graph["types"]
    args = graph["args"]
    ops = graph["ops"]
    require(
        len(args) == 2 and all(types[a] == "!tt.ptr<f16>" for a in args) and graph.get("inouts") == 0
        and not graph.get("checked_addresses") and not graph.get("bounded_loops") and len(graph["blocks"]) == 1
        and 1 <= blocks <= 64 and 0 < extent < total <= 1 << 21 and 0 < len(ops) <= 750
        and ops[-1]["name"] == "tt.return", "not a bounded FP16 layout")
    mapping = array("i", [_UNTOUCHED]) * total
    visited = 0
    for pid in range(blocks):
        env = {k: Value((), types[k], lambda _: 0, True, j) for j, k in enumerate(args)}
        slots = {}
        for index, op in enumerate(ops):
            name, attr = op["name"], op["attrs"]
            require(
                op["block"] == graph["entry"] and not op["regions"]
                and not any(attr.get(k) for k in ("async", "volatile", "boundary", "writable"))
                and ("guard" not in op or name in ("tt.store", "tt.load")), "nonlocal storage effect")
            vals = [env[k] for k in op["inputs"]]
            outs = op["outputs"]
            require(len(outs) <= 1 and all(v not in env for v in outs), "bad staging SSA")
            ty = types[outs[0]] if outs else ""
            value = None
            if name == "arith.constant" and type(attr["value"]) is float:
                require(attr["value"] == 0.0 and copysign(1, attr["value"]) > 0 and ty.endswith("xf16>"),
                        "nonzero layout constant")
                value = Words(shape_of(ty), None)
            elif name.startswith("tile."):
                if name == "tile.store_tensor":
                    require(isinstance(vals[0], Words), "invalid staging source")
                value = stage(slots, op, vals, ty, types)
            elif name in ("tt.load", "tt.store"):
                enabled = active(op, env)
                if enabled:
                    visited += prod(vals[0].shape)
                    require(visited <= 1 << 24, "layout proof exceeds budget")
                require(not ty or ty.endswith("xf16>"), "retyped layout")
                value = transfer(op, vals, shape_of(ty) if ty else None, enabled, extent, mapping)
            elif name == "tt.trans":
                src, = vals
                require(
                    isinstance(src, Words) and len(src.shape) == 2 and src.shape[::-1] == shape_of(ty)
                    and attr.get("order") == [1, 0] and ty.endswith("xf16>"), "unsupported layout transpose")
                m, n = src.shape
                require(m * n <= 65536, "large transpose")
                value = Words((n, m), array("i", (src.get(i * n + j) for j in range(n) for i in range(m))))
            elif name == "tt.return":
                require(not vals and index == len(ops) - 1, "early layout return")
            else:
                value = coordinate(op, vals, ty, blocks, pid)
            require(bool(outs) == (value is not None), "unexpected layout results")
            if outs:
                env[outs[0]] = value
    return mapping


def geometry(mapping, extent):
    """Use the leading halo to propose a shape, then prove it on every word."""
    require(0 in mapping and 1 in mapping and _UNTOUCHED in mapping, "missing halo, pitch or data")
    first = mapping.index(0)
    channels = mapping.index(1) - first
    pitch = first - channels
    live = mapping.index(_UNTOUCHED)
    require(channels in (16, 32, 64, 128) and 0 < live < pitch and not live % channels and not pitch % channels,
            "invalid interleaved geometry")
    width = live // channels - 1
    require(width > 1 and not extent % (channels * width), "invalid planar geometry")
    height = extent // (channels * width)
    plane = height * width
    require(1 <= height <= 384 and (height + 1) * pitch <= len(mapping), "invalid extent")
    for index, word in enumerate(mapping):
        row, offset = divmod(index, pitch)
        x, c = divmod(offset, channels)
        if row > height or x > width:
            expected = _UNTOUCHED
        elif not row or not x:
            expected = _ZERO
        else:
            expected = c * plane + (row - 1) * width + x - 1
        require(word == expected, "not a padded transpose")
    return height, width, channels, pitch


class Interleave(Importer):
    vector_dtypes = ("f16", )

    def __init__(self, graph, shapes, blocks, target):
        require(
            len(shapes) == 2 and all(s and all(type(n) is int and n > 0 for n in s) for s in shapes),
            "requires two buffers")
        extent, total = map(prod, shapes)
        self.dims = geometry(mapping_for(graph, blocks, extent, total), extent)
        h, w, c, _ = self.dims
        workers = next((n for n in range(min(48, h), 0, -1) if h % n == 0), 1)
        self.stride = (w + 15) // 16 * 16
        self.width = (w * c + 127) // 128 * 128
        require(h // workers <= 16 and self.width <= 16384 and self.width <= self.stride * c,
                "unsupported transpose partition")
        super().__init__(dict(graph, source_programs=blocks), shapes, workers, target, inouts=1)

    def run(self):
        h, w, c, pitch = self.dims
        live = (w + 1) * c
        src, dst = self.gm
        b = self.b
        with b.role("AIV") as role:
            offsets = b.buffer("indices", "UB", "i32", (self.width, ))
            buf = b.buffer("input_row", "UB", "f16", (self.stride * c, ))
            row = b.buffer("output_row", "UB", "f16", (c + self.width, ))
            step = b.buffer("first", "UB", "f32", (128, ))
            tmp = b.buffer("tile", "UB", "f32", (128, ))
            # Only 128 scalar writes are needed. Repeat the offset pattern
            # by a translation of 128 / channels elements in each plane.
            with b.for_("lane", 0, 128) as lane:
                b.write(step[lane], cast((lane % c) * self.stride + lane // c, "f32"))
            self.link("S", "V")
            with b.for_("strip", 0, self.width // 128) as part:
                b.vec("add", tmp, step, cast(part * (128 // c), "f32"))
                b.barrier("pipe", "V")
                b.vec("cast", offsets.rows(part * 128, 128), tmp, rounding="rint")
                b.barrier("pipe", "V")
            # Keep one leading vector of zeros through all row updates.
            b.vec("fill", row, 0.0)
            b.barrier("pipe", "V")
            with b.if_(role.block < 1):
                self.link("V", "MTE3")
                b.copy(dst.rows(0, live), row.rows(0, live))
                self.link("MTE3", "V")
            count = h // self.grid
            for j in range(count):
                y = role.block * count + j
                if j:
                    self.link("V", "MTE2")
                with b.for_(f"channel{j}", 0, c) as plane:
                    b.copy(buf.rows(plane * self.stride, self.stride), src.rows(plane * h * w + y * w, w), kind="pad",
                           valid=(w, ), pad=0)
                self.link("MTE2", "V")
                if j:
                    self.link("MTE3", "V")
                b.vec("gather", row.rows(c, self.width), buf, b.view(offsets, dtype="u32"))
                self.link("V", "MTE3")
                b.copy(dst.rows((y + 1) * pitch, live), row.rows(0, live))
            sites = list(range(len(b.body)))
        self.events.check()
        self.trace = [
            dict(op=o["name"], line=o["line"], inputs=o["inputs"], values=o["outputs"], layout=self.dims,
                 preserve_unwritten=True,
                 schedule_sites=sites if o["name"] in ("tt.load", "tt.store", "tt.trans") else []) for o in self.main
        ]
        return b.finish()
