"""Stream independent A @ B.T accumulators from statically proven GM rectangles.

Each dot retains its K order. A load may have several consumers: its read-only
panel can be loaded again after the MTE1 and matrix consumers have retired.
The initial version accepts a static 1D grid and a fully covered output.
"""
from dataclasses import dataclass, replace
from math import copysign, prod

from .indexing import Value, shape_of
from .lower import Importer
from .rectangles import coordinate, stage
from .reader import require


@dataclass(frozen=True)
class Panel:
    site: int
    slot: int
    base: int
    pitch: int
    rows: int
    width: int
    transpose: bool = False


@dataclass(frozen=True)
class Sum:
    shape: tuple
    terms: tuple = ()
    cast: bool = False


def rectangle(site, p, mask, extent):
    require(
        isinstance(p, Value) and p.pure and p.pointer is not None and len(p.shape) == 2,
        "expected a static matrix address")
    h, w = p.shape
    require(16 <= h and 16 <= w and not h % 16 and not w % 16 and h * w <= 32768, "unsupported matrix rectangle")
    width = w
    if mask is not None:
        require(
            isinstance(mask, Value) and mask.pure and mask.shape == p.shape and mask.ty == "bool",
            "expected a pure store mask")
        width = sum(bool(mask.get(i)) for i in range(w))
        require(0 < width and all(bool(mask.get(i)) == (i % w < width) for i in range(h * w)),
                "all rows must have the same live prefix")
    base = p.get(0)
    pitch = p.get(w) - base
    require(
        type(pitch) is int and type(base) is int and pitch >= width and base >= 0 and base % pitch + width <= pitch
        and base + (h - 1) * pitch + width <= extent, "invalid GM strip")
    require(all(p.get(r * w + c) == base + r * pitch + c for r in range(h) for c in range(width)),
            "non-affine matrix rectangle")
    return Panel(site, p.pointer, base, pitch, h, width)


def recover(graph, sizes, pid=0, blocks=1):
    """Prove address geometry, SSA dependencies, mask coverage and element types."""
    args = graph["args"]
    types = graph["types"]
    require(3 <= len(args) == len(sizes) <= 6 and all(types[v] == "!tt.ptr<f16>" for v in args),
            "expected separate FP16 operands and result")
    env = {v: Value((), types[v], lambda _: 0, True, j) for j, v in enumerate(args)}
    pitch = {}
    slots = {}
    paths = []
    loads, dots = set(), set()
    last = len(args) - 1
    ops = graph["ops"]
    require(
        ops and ops[-1]["name"] == "tt.return" and len(ops) <= 1500 and graph.get("inouts") == 0
        and not graph.get("bounded_loops") and not graph.get("checked_addresses") and len(graph["blocks"]) == 1,
        "expected straight-line JIT matrix operations")
    for site, op in enumerate(ops):
        name, attr = op["name"], op["attrs"]
        require(
            op["block"] == graph["entry"] and not op["regions"] and "guard" not in op
            and not any(attr.get(k) for k in ("volatile", "async", "boundary", "atomic", "writable")),
            "unsupported matrix effect")
        vals = [env[k] for k in op["inputs"]]
        outs = op["outputs"]
        require(len(outs) <= 1 and all(k not in env for k in outs), "expected unique SSA results")
        value = None
        ty = types[outs[0]] if outs else ""
        if name in ("tt.load", "tt.store"):
            ptr = vals[0]
            require(
                isinstance(ptr, Value) and ptr.pointer is not None and 0 <= ptr.pointer <= last, "invalid matrix base")
            mask = vals[2] if len(vals) == 3 and name == "tt.store" else None
            panel = rectangle(site, ptr, mask, sizes[ptr.pointer])
            require(pitch.setdefault(panel.slot, panel.pitch) == panel.pitch, "inconsistent matrix pitch")
            if name == "tt.load":
                require(
                    len(vals) == 1 and panel.slot < last and ty == f"tensor<{panel.rows}x{panel.width}xf16>",
                    "expected unmasked FP16 read")
                loads.add(site)
                value = panel
            else:
                total = vals[1]
                require(
                    len(vals) in (2, 3) and panel.slot == last and isinstance(total, Sum) and total.terms and total.cast
                    and total.shape == ptr.shape, "expected narrowed dot store")
                paths.append((panel, total))
        elif name.startswith("tile."):
            if name == "tile.store_tensor":
                require(isinstance(vals[0], (Panel, Sum)), "invalid staging source")
            value = stage(slots, op, vals, ty, types)
        elif name == "tt.trans":
            a, = vals
            require(
                isinstance(a, Panel) and not a.transpose and attr.get("order") == [1, 0]
                and ty == f"tensor<{a.width}x{a.rows}xf16>", "invalid RHS transpose")
            value = replace(a, transpose=True)
        elif name == "arith.constant" and type(attr["value"]) is float:
            require(attr["value"] == 0.0 and copysign(1, attr["value"]) > 0 and ty.endswith("xf32>"),
                    "nonzero dot seed")
            value = Sum(shape_of(ty))
        elif name == "tt.dot":
            a, b, c = vals
            require(
                isinstance(a, Panel) and isinstance(b, Panel) and a.width == b.width and b.transpose and not a.transpose
                and isinstance(c, Sum) and not c.cast and c.shape == (a.rows, b.rows)
                and ty == f"tensor<{a.rows}x{b.rows}xf32>" and not attr,
                "expected FP16 @ FP16.T with FP32 accumulation")
            dots.add(site)
            value = Sum(c.shape, c.terms + ((site, a, b), ))
        elif name == "arith.truncf":
            c, = vals
            require(
                isinstance(c, Sum) and len(c.shape) == 2 and c.terms and not c.cast and not attr
                and ty == f"tensor<{c.shape[0]}x{c.shape[1]}xf16>", "expected final FP16 cast")
            value = replace(c, cast=True)
        elif name == "tt.return":
            require(not vals and site == len(ops) - 1, "unexpected return")
        else:
            value = coordinate(op, vals, ty, blocks, pid)
        require(bool(outs) == (value is not None), "invalid matrix result count")
        if outs:
            env[outs[0]] = value
    require(
        2 <= len(paths) <= 8 and set(pitch) == set(range(len(sizes)))
        and all(n % pitch[j] == 0 for j, n in enumerate(sizes)), "incomplete rectangular bindings")
    terms = [t for _, c in paths for t in c.terms]
    require(
        len(terms) == len(dots) <= 64 and {t[0]
                                           for t in terms} == dots and {p.site
                                                                        for _, a, b in terms
                                                                        for p in (a, b)} == loads,
        "unused input or shared accumulator")
    return paths, [(n // pitch[j], pitch[j]) for j, n in enumerate(sizes)]


def plan(graph, sizes, blocks):
    """Prove both GM axes for each program. Validate disjoint writes globally."""
    require(1 <= blocks <= 32, "too many programs")
    observed = {}
    coverage = []
    origin = None
    for pid in range(blocks):
        rows, layout = recover(graph, sizes, pid, blocks)
        if origin is None:
            origin = rows
            shapes = layout
        require(shapes == layout, "inconsistent GM layout")
        views = {}
        for out, total in rows:
            views[out.site] = out
            coverage.extend((out.base + i * out.pitch, out.width) for i in range(out.rows))
            for _, a, b in total.terms:
                views[a.site] = a
                views[b.site] = b
        if pid:
            require(observed.keys() == views.keys(), "inconsistent panel sites")
        for key, view in views.items():
            seq = observed.setdefault(key, [])
            require(not seq or replace(view, base=seq[0].base) == seq[0], "inconsistent panel shape")
            seq.append(view)
    cursor = 0
    for base, width in sorted(coverage):
        require(base == cursor, "overlapping or partial matrix output")
        cursor += width
    require(cursor == sizes[-1], "incomplete matrix output")
    steps = {}
    for key, seq in observed.items():
        coords = [divmod(v.base, v.pitch) for v in seq]
        (r0, c0) = coords[0]
        (r1, c1) = coords[min(1, len(seq) - 1)]
        dr, dc = r1 - r0, c1 - c0
        require(all((r0 + j * dr, c0 + j * dc) == pair for j, pair in enumerate(coords)), "non-affine panel grid")
        steps[key] = (dr, dc)
    return origin, shapes, steps


class Strips(Importer):
    cube_grid = True

    def __init__(self, graph, shapes, blocks, target):
        require(all(shape and all(type(x) is int and x > 0 for x in shape) for shape in shapes),
                "nonempty strip bindings required")
        require(blocks <= 24 or blocks <= 32 and blocks % 2 == 0, "unsupported strip launch")
        self.paths, dims, self.steps = plan(graph, list(map(prod, shapes)), blocks)
        self.rounds = 2 if blocks > 24 else 1
        super().__init__(graph if blocks == 1 else dict(graph, strip_grid=blocks), dims, blocks // self.rounds, target)

    def window(self, p, program):
        row, col = divmod(p.base, p.pitch)
        dr, dc = self.steps[p.site]
        if dr:
            row = row + program * dr
        if dc:
            col = col + program * dc
        return self.gm[p.slot].rows(row, p.rows).cols(col, p.width)

    def run(self):
        self.trace = [
            dict(line=op["line"], op=op["name"], inputs=op["inputs"], values=op["outputs"], schedule_sites=[],
                 matrix_strips=len(self.paths)) for op in self.main
        ]
        with self.b.role("AIC") as role:
            buffers = {}
            m, n = self.paths[0][1].shape
            acc = self.b.buffer("acc", "L0C", "f32", (m, n), "NZ")
            first = True
            for index, (out, total) in enumerate(self.paths * self.rounds):
                program = role.block + (index // len(self.paths)) * self.grid
                require(total.shape == (m, n), "different matrix output shapes")
                for j, (site, lhs, rhs) in enumerate(total.terms):
                    k = lhs.width
                    if k not in buffers:
                        buffers[k] = (self.b.buffer(f"lw{k}", "L1", "f16", (m, k),
                                                    "NZ"), self.b.buffer(f"lx{k}", "L1", "f16", (n, k), "NZ"),
                                      self.b.buffer(f"a{k}", "L0A", "f16", (m, k),
                                                    "zZ"), self.b.buffer(f"b{k}", "L0B", "f16", (k, n), "nZ"))
                    lw, lx, a, b = buffers[k]
                    if not first:
                        self.link("MTE1", "MTE2")
                    for p, dst in ((lhs, lw), (rhs, lx)):
                        self.trace[p.site]["schedule_sites"].append(len(self.b.body))
                        self.b.copy(dst, self.window(p, program), kind="pack")
                    start = len(self.b.body)
                    self.link("MTE2", "MTE1")
                    if not first:
                        self.link("M", "MTE1")
                    self.b.copy(a, lw, kind="load")
                    # Source B is [N,K]. The SDK's non-transposing L0B
                    # load consumes this physical order for logical [K,N].
                    self.b.copy(b, lx, kind="load", transpose=False)
                    self.link("MTE1", "M")
                    if j:
                        self.b.barrier("pipe", "M")
                    elif not first:
                        self.link("FIX", "M")
                    self.b.mmad(acc, a, b, (m, n, k), init=j == 0)
                    first = False
                    self.trace[site]["schedule_sites"] += list(range(start, len(self.b.body)))
                start = len(self.b.body)
                self.link("M", "FIX")
                dst = self.window(out, program)
                self.b.copy(dst, acc, kind="fix", valid=(m, out.width) if out.width < n else None, convert="F322F16")
                self.trace[out.site]["schedule_sites"] += list(range(start, len(self.b.body)))
        self.events.check()
        return self.b.finish()
