"""Typed SSA import of static, dense Common IR to FlagEvoCompiler Schedule.

Specialize launch extents at the caller. No access to the source kernel, op
selector, flags or test-case label. All offsets and masks come from SSA.
"""

from dataclasses import dataclass, replace
from math import prod
import re
import json
import hashlib

from cake_ir import schedule, make
from .reader import Unsupported, require, capture
from .synchronization import Events


@dataclass(frozen=True)
class Index:
    """Element index = c + step * program_id + lane * arange."""

    c: int = 0
    step: int = 0
    lane: int = 0

    def constant(self):
        require(self.step == self.lane == 0, "expected a compile-time integer")
        return self.c

    def plus(self, other):
        return Index(self.c + other.c, self.step + other.step, self.lane + other.lane)

    def mul(self, other):
        if self.lane or self.step:
            self, other = other, self
        f = self.constant()
        return Index(f * other.c, f * other.step, f * other.lane)

    def origin(self, block):
        base = block * self.step if self.step else 0
        return base + self.c if self.c else base


@dataclass(frozen=True)
class Mask:
    subscript: Index
    length: int


@dataclass(frozen=True)
class Pointer:
    arg: int
    offset: Index = Index()
    matrix: tuple = ()  # (row, col, height, width)


@dataclass
class Buffer:
    handle: object
    shape: tuple
    space: str
    ready: bool = False
    mask: Mask | None = None
    parent: bool = False
    slice: bool = False
    computed: bool = False


@dataclass(frozen=True)
class PendingLoad:
    src: Pointer
    mask: Mask


@dataclass(frozen=True)
class Vector:
    opcode: str
    lhs: Buffer
    rhs: Buffer


@dataclass(frozen=True)
class Acc:
    handle: object
    result_type: str = "f32"


@dataclass(frozen=True)
class Scalar:
    value: object


class Importer:
    """Single-use conversion. The last GM parameter is a distinct output."""

    vector_dtypes: tuple[str, ...] = ("f32", )
    max_rank = 2
    tensor_dot = False
    cube_grid = False

    def __init__(self, graph, shapes, blocks, target, *, outputs=1, allow_fill=False, inouts=0):
        require(graph["schema"] == 1, "bad graph schema")
        require(target in ("dav-2201", "dav-2201-bare"), "unsupported recipe target")
        self.g = graph
        self.types = graph["types"]
        self.shapes = tuple(tuple(t) for t in shapes)
        self.grid = blocks
        self.args = graph["args"]
        self.first_output = len(self.args) - outputs
        require(0 <= inouts <= outputs, "invalid read-write count")
        self.inouts = inouts
        status_only = graph.get("checked_addresses") and any(op["name"] in ("agent.trap_if", "tt.assert")
                                                             for op in graph["ops"])
        require(
            len(self.args) == len(shapes) == len(set(self.args)) and (outputs >= 1 or outputs == 0 and status_only)
            and self.first_output >= (0 if allow_fill else 1), "ABI arity mismatch")
        require(
            all(1 <= len(s) <= self.max_rank and all(type(n) is int and n > 0
                                                     for n in s) and prod(s) < 2**31
                for s in self.shapes),
            "invalid dense binding",
        )
        require(type(blocks) is int and 0 < blocks <= 48, "invalid static launch")
        self.types_gm = []
        for arg in self.args:
            t = re.fullmatch(r"!tt\.ptr<(f32|f16|bf16|i32|i16|i8|i64)>", self.types[arg])
            require(t is not None, "expected typed GM pointers")
            self.types_gm.append(t[1])
        self.main = [op for op in graph["ops"] if op["block"] == graph["entry"]]
        require(
            all(type(op["block"]) is int and 0 <= op["block"] < len(graph["blocks"]) for op in graph["ops"]),
            "invalid block membership",
        )
        self.cube = not self.tensor_dot and any(op["name"] in ("tt.dot", "tile.cube_launch") for op in self.main)
        self.cube_pending = None
        self.role = "AIC" if self.cube else "AIV"
        if self.cube:
            require((blocks == 1 or self.cube_grid) and all(len(s) == 2 for s in self.shapes),
                    "expect single AIC, 2D bindings")
        else:
            require(all(t in self.vector_dtypes for t in self.types_gm), "unsupported vector parameter dtype")
        key = json.dumps([graph, self.shapes, blocks, target], sort_keys=True).encode()
        self.name = "common_" + hashlib.sha256(key).hexdigest()[:16]
        self.b = schedule(self.name, target, aic=blocks if self.cube else 0, aiv=0 if self.cube else blocks)
        self.gm = [
            self.b.param(
                "p" + str(i),
                t,
                shape if self.cube else (prod(shape), ),
                access=("r" if i < self.first_output else "rw" if i < self.first_output + self.inouts else "w"),
            ) for i, (t, shape) in enumerate(zip(self.types_gm, self.shapes))
        ]
        self.values = {arg: Pointer(i) for i, arg in enumerate(self.args)}
        self.read, self.regions, self.events = set(), set(), Events(self.b, self.role)
        self.ranges = {}
        self.stores = self.dots = self.computes = 0
        self.latest = None
        self.trace = []
        self.used = set()

    def link(self, src, dst):
        self.events.link(src, dst)

    def run(self):
        require(self.main and self.main[-1]["name"] == "tt.return", "missing return")
        with self.b.role(self.role) as r:
            self.pid = r.block
            for op in self.main:
                start = len(self.b.body)
                try:
                    require(
                        not self.stores
                        or op["name"] in ("tt.return", "tile.set_flag", "tile.wait_flag", "tile.pipe_barrier"),
                        "operation after output write")
                    require(op["name"] == "tt.reduce" or not op["regions"], "unexpected region")
                    inputs = [self.values[k] for k in op["inputs"]]
                    self.used.update(op["inputs"])
                    out = op["outputs"]
                    require(len(out) <= 1, "multi-result operation")
                    result = self.emit(op, inputs, out[0] if out else None)
                    require(bool(out) == (result is not None), "result arity mismatch")
                    if out:
                        require(out[0] not in self.values, "duplicate SSA definition")
                        self.values[out[0]] = result
                except (Unsupported, KeyError, AttributeError, IndexError, TypeError, ValueError) as e:
                    raise Unsupported(f"line {op['line']} {op['name']}: {e}") from e
                self.trace.append(
                    dict(
                        line=op["line"],
                        op=op["name"],
                        inputs=op["inputs"],
                        values=out,
                        schedule_sites=list(range(start, len(self.b.body))),
                    ))
        self.events.check()
        require(self.cube_pending is None, "missing wait for explicit Cube launch")
        require(self.stores == 1 and self.read == set(range(len(self.args) - 1)), "incomplete ABI coverage")
        require(self.regions == set(range(len(self.g["blocks"]))) - {self.g["entry"]}, "unhandled region")
        require(self.computes > 0, "no computation in output")
        for key, value in self.values.items():
            if isinstance(value, (PendingLoad, Vector, Scalar, Acc)):
                require(key in self.used, f"unconsumed value {key}")
        return self.b.finish()

    def mask_length(self, mask, width):
        if mask is None:
            return None
        require(isinstance(mask, Mask) and mask.subscript == Index(0, width, 1), "noncanonical prefix mask")
        require((self.grid - 1) * width < mask.length <= self.grid * width, "inconsistent masked extent")
        return make("min", width, mask.length - self.pid * width)

    def span(self, ptr, width, mask, write=False):
        require(isinstance(ptr, Pointer) and not ptr.matrix and not self.cube, "expected flat pointer")
        require((ptr.arg >= self.first_output) == write, "violates read-only/no-alias argument contract")
        offset = ptr.offset
        require(
            (offset.step == width or (self.grid == 1 and offset.step == 0)) and offset.lane == 1 and offset.c >= 0,
            "expected program_id * B + lane + base",
        )
        atom = {"i8": 32, "i16": 16, "f16": 16, "bf16": 16, "i64": 4}.get(self.types_gm[ptr.arg], 8)
        require(offset.c % atom == 0 and width % atom == 0, "vector base must be 32-byte aligned")
        valid = self.mask_length(mask, width)
        live = self.grid * width if mask is None else mask.length
        size = prod(self.shapes[ptr.arg])
        require(offset.c + live <= size, "GM range exceeds supplied allocation")
        if write:
            require(offset.c == 0 and live == size, "output coverage mismatch")
        else:
            self.read.add(ptr.arg)
        view = self.gm[ptr.arg].rows(offset.origin(self.pid), width)
        return view, valid

    def inbound(self, ptr, buf, mask=None):
        require(isinstance(buf, Buffer) and not buf.ready and not buf.parent, "overwriting a live buffer")
        if buf.space == "L1":
            require(
                self.cube and mask is None and ptr.arg < len(self.args) - 1 and ptr.matrix[2:] == buf.shape,
                "invalid GM to L1 copy",
            )
            require(self.types_gm[ptr.arg] == buf.handle.dtype, "panel type mismatch")
            i, j, h, w = ptr.matrix
            view = self.gm[ptr.arg].rows(i, h).cols(j, w)
            self.b.copy(buf.handle, view, kind="pack")
            self.read.add(ptr.arg)
        else:
            view, valid = self.span(ptr, buf.shape[0], mask)
            if valid is None:
                self.b.copy(buf.handle, view)
            else:
                self.b.copy(buf.handle, view, kind="pad", valid=(valid, ), pad=0)
        buf.ready = True
        buf.mask = mask

    def outbound(self, buf, ptr, mask=None):
        require(
            isinstance(buf, Buffer) and buf.space == "UB" and buf.ready and buf.computed and buf.mask == mask,
            "missing or inconsistent output mask",
        )
        view, valid = self.span(ptr, buf.shape[0], mask, True)
        self.link("V", "MTE3")
        if valid is None:
            self.b.copy(view, buf.handle)
        else:
            self.b.copy(view, buf.handle, kind="pad", valid=(valid, ))
        self.stores += 1

    def allocate(self, key):
        t = re.fullmatch(r"!tile\.buf<\[([\d, ]+)\], (f32|f16|bf16|i8|i32), (ub|l1|l0a|l0b|l0c)>", self.types[key])
        require(t, "unsupported buffer type")
        shape = tuple(map(int, t[1].split(",")))
        space = t[3].upper()
        if space == "UB":
            require(
                not self.cube and t[2] == "f32" and len(shape) == 1 and shape[0] % 8 == 0,
                "unsupported UB layout",
            )
        else:
            allowed = ("i32", "f32") if space == "L0C" else ("f16", "bf16", "i8")
            require(self.cube and t[2] in allowed and len(shape) == 2 and all(n % 16 == 0 for n in shape),
                    "expected aligned Cube panel")
        require(all(n > 0 for n in shape), "invalid buffer extent")
        layout = {"UB": "ND", "L0A": "zZ", "L0B": "nZ", "L1": "NZ", "L0C": "NZ"}[space]
        return Buffer(self.b.buffer("buf" + key, space, t[2], shape, layout), shape, space)

    def subview(self, parent, offset, attrs, key):
        require(
            isinstance(parent, Buffer) and parent.space == "UB" and not parent.ready and not parent.slice,
            "only direct 1D views before initialization are supported",
        )
        start = offset.constant()
        width = attrs["width"]
        require(
            self.types[key] == f"!tile.buf<[{width}], f32, ub>" and attrs["stride"] == 1,
            "expected dense one-dimensional UB subview",
        )
        end = start + width
        require(
            start >= 0 and width > 0 and end <= parent.shape[0] and not (start % 8 or width % 8),
            "subview out of bounds or not 32-byte aligned",
        )
        spans = self.ranges.setdefault(parent.handle.ir.base, [])
        require(all(end <= lo or start >= hi for lo, hi in spans), "overlapping live UB views")
        spans.append((start, end))
        parent.parent = True
        return Buffer(parent.handle.rows(start, width), (width, ), "UB", slice=True)

    def matrix_pointer(self, a, key, attrs):
        require(self.cube and len(a) == 7 and attrs["order"] == [1, 0], "expected row-major 2D pointer")
        p = a[0]
        require(isinstance(p, Pointer) and p.offset == Index() and not p.matrix, "invalid block pointer base")
        m, n, sm, sn, i, j = [x.constant() for x in a[1:]]
        require((m, n) == self.shapes[p.arg] and (sm, sn) == (n, 1), "shape or physical stride mismatch")
        t = re.fullmatch(r"!tt\.ptr<tensor<(\d+)x(\d+)x(f16|bf16|f32|i8|i32)>>", self.types[key])
        require(t and t[3] == self.types_gm[p.arg], "incorrect panel pointer type")
        h, w = int(t[1]), int(t[2])
        require(i >= 0 and j >= 0 and i + h <= m and j + w <= n, "panel exceeds GM allocation")
        return replace(p, matrix=(i, j, h, w))

    def reduce(self, op, x):
        require(
            not self.cube and isinstance(x, Buffer) and x.ready and x.mask is None,
            "expected a fully initialized UB row",
        )
        require(op["attrs"]["axis"] == 0 and len(op["regions"]) == 1, "unsupported reduction rank")
        rid = op["regions"][0]
        require(rid != self.g["entry"] and rid not in self.regions, "bad reduction region")
        self.regions.add(rid)
        body = [r for r in self.g["ops"] if r["block"] == rid]
        args = self.g["blocks"][rid]
        require(
            [r["name"] for r in body] == ["arith.addf", "tt.reduce.return"] and len(args) == 2
            and body[0]["inputs"] == args and len(body[0]["outputs"]) == 1 and body[1]["inputs"] == body[0]["outputs"]
            and all(self.types[a] == "f32" for a in args),
            "only binary FP32 addition combiner is implemented",
        )
        require(self.computes == 0, "mixed reduction pipeline not supported")
        # Neighboring AIVs own 4-byte outputs in one cache line. Avoid a
        # cached scalar GM store per AIV; emit a 4-byte MTE3 transfer instead.
        dst = self.b.buffer("reduction", "UB", "f32", (8, ))
        tmp = self.b.buffer("scratch", "UB", "f32", x.shape)
        self.link("MTE2", "V")
        self.b.reduce("sum", dst[0], x.handle, 0, x.shape[0], tmp)
        self.b.barrier("pipe", "V")
        self.computes += 1
        return Scalar(dst)

    def dot(self, lhs, rhs, prev):
        require(
            self.cube and all(isinstance(t, Buffer) and t.space == "L1" and t.ready for t in (lhs, rhs)),
            "expected two initialized L1 operands",
        )
        m, k = lhs.shape
        k2, n = rhs.shape
        require(k2 == k, "incompatible dot contracting dimensions")
        ty = lhs.handle.dtype
        require(ty == rhs.handle.dtype and ty in ("f16", "bf16", "i8"), "incompatible Cube operands")
        accum = "i32" if ty == "i8" else "f32"
        require(ty != "i8" or k % 32 == 0, "INT8 Cube requires 32-element K alignment")
        init = self.dots == 0
        if init:
            if ty == "i8":
                require(isinstance(prev, Index) and prev.constant() == 0, "expected an INT32 zero accumulator")
            else:
                require(type(prev) is float and prev == 0.0, "first accumulator must be FP32 zero")
            acc = self.b.buffer("acc", "L0C", accum, (m, n), "NZ")
        else:
            require(
                isinstance(prev, Acc) and prev is self.latest and prev.result_type == accum
                and prev.handle.dtype == accum and prev.handle.shape == (m, n),
                "broken K accumulation chain",
            )
            acc = prev.handle
        tag = str(self.dots)
        left = self.b.buffer("lhs" + tag, "L0A", ty, (m, k), "zZ")
        right = self.b.buffer("rhs" + tag, "L0B", ty, (k, n), "nZ")
        self.link("MTE2", "MTE1")
        self.b.copy(left, lhs.handle, kind="load")
        self.b.copy(right, rhs.handle, kind="load", transpose=True)
        self.link("MTE1", "M")
        if not init:
            self.b.barrier("pipe", "M")
        self.b.mmad(acc, left, right, (m, n, k), init=init)
        self.dots += 1
        self.computes += 1
        self.latest = Acc(acc, accum)
        return self.latest

    def launch_cube(self, args, attrs):
        require(
            len(args) == 6 and self.cube_pending is None and not self.dots,
            "expected one explicit Cube launch before the matching wait")
        a, b, acc, left, right, dst = args
        require(
            attrs.get("init") and attrs.get("mma", "") in ("", "mmad"),
            "explicit launch requires initialized MMAD with known semantics")
        require(
            all(
                isinstance(buf, Buffer) and buf.space == space and buf.ready == inbound
                for buf, space, inbound in ((a, "L1", True), (b, "L1", True), (acc, "L0C", False), (left, "L0A", False),
                                            (right, "L0B", False))), "invalid or uninitialized explicit Cube operand")
        require(
            isinstance(dst, Pointer) and dst.arg == len(self.args) - 1 and dst.offset == Index() and not dst.matrix
            and acc.shape == self.shapes[-1] and self.types_gm[-1] == acc.handle.dtype,
            "invalid explicit Cube destination")
        ta, tb = attrs.get("transpose_a", False), attrs.get("transpose_b", False)
        m, k = a.shape[::-1] if ta else a.shape
        k2, n = b.shape[::-1] if tb else b.shape
        require(k == k2 and left.shape == (m, k) and right.shape == (k, n) and acc.shape == (m, n),
                "Cube panel shape disagreement")
        require(
            len({v.handle.dtype
                 for v in (a, b, left, right)}) == 1
            and acc.handle.dtype == ("i32" if a.handle.dtype == "i8" else "f32"),
            "Cube operand or accumulator type mismatch")
        self.link("MTE2", "MTE1")
        self.b.copy(left.handle, a.handle, kind="load", transpose=ta)
        self.b.copy(right.handle, b.handle, kind="load", transpose=not tb)
        self.link("MTE1", "M")
        self.b.mmad(acc.handle, left.handle, right.handle, (m, n, k), init=True)
        self.computes += 1
        self.dots += 1
        self.cube_pending = (dst, acc)

    def wait_cube(self):
        require(self.cube_pending is not None, "wait without pending Cube launch")
        dst, acc = self.cube_pending
        self.link("M", "FIX")
        self.b.copy(self.gm[dst.arg], acc.handle, kind="fix")
        self.cube_pending = None
        self.stores += 1

    def store(self, ptr, data, mask=None):
        require(isinstance(ptr, Pointer) and ptr.arg == len(self.args) - 1, "expected only last GM arg writable")
        if isinstance(data, Buffer):
            self.outbound(data, ptr, mask)
            return
        require(mask is None, "masked scalar or matrix store not supported")
        if isinstance(data, Scalar):
            require(
                not self.cube and ptr.offset == Index(0, 1, 0) and prod(self.shapes[-1]) == self.grid,
                "scalar row ownership mismatch",
            )
            self.link("V", "MTE3")
            self.b.copy(self.gm[-1].rows(self.pid, 1), data.value.rows(0, 1), kind="pad", valid=(1, ))
        elif isinstance(data, Acc):
            require(
                self.cube and data is self.latest and ptr.matrix == (0, 0, *self.shapes[-1])
                and data.handle.shape == self.shapes[-1],
                "incomplete or stale matrix store",
            )
            require(self.types_gm[-1] == data.result_type, "missing or invalid output cast")
            self.link("M", "FIX")
            conversion = {"f16": "F322F16", "bf16": "F322BF16"}.get(data.result_type)
            self.b.copy(self.gm[-1], data.handle, kind="fix", convert=conversion)
        else:
            raise Unsupported("unknown tt.store source")
        self.stores += 1

    def write_tensor(self, value, buf):
        require(
            isinstance(buf, Buffer) and not buf.ready and not buf.parent and buf.space == "UB",
            "invalid store_tensor destination",
        )
        if isinstance(value, PendingLoad):
            self.inbound(value.src, buf, value.mask)
        elif isinstance(value, Vector):
            a, b = value.lhs, value.rhs
            require(a.mask == b.mask and a.shape == b.shape == buf.shape, "vector live lengths disagree")
            require(self.computes == 0, "multiple vector stages require explicit dependency analysis")
            self.link("MTE2", "V")
            live = self.mask_length(a.mask, buf.shape[0])
            self.b.vec(value.opcode, buf.handle, a.handle, b.handle, valid=None if live is None else (live, ))
            self.computes += 1
            buf.ready, buf.mask = True, a.mask
            buf.computed = True
        else:
            raise Unsupported("invalid store_tensor producer")

    def emit(self, op, a, key):
        name, attrs = op["name"], op["attrs"]
        if name in ("tile.set_flag", "tile.wait_flag", "tile.pipe_barrier"):
            require(not a and key is None, "invalid event operands")
            return self.events.emit(name, attrs)
        if name == "arith.constant":
            x = attrs["value"]
            if type(x) is int:
                return Index(x)
            require(x == 0.0, "only zero float splats supported")
            return x
        if name == "tt.get_program_id":
            return Index(step=1)
        if name == "tt.make_range":
            require(
                attrs["start"] == 0 and attrs["end"] > 0 and self.types[key] == f"tensor<{attrs['end']}xi32>",
                "bad lane extent",
            )
            return Index(lane=1)
        if name == "tt.splat":
            require(isinstance(a[0], (Index, Pointer)), "unsupported splat")
            return a[0]
        if name in ("arith.addi", "arith.muli"):
            x, y = a
            require(isinstance(x, Index) and isinstance(y, Index), "bad integer operands")
            idx = x.plus(y) if name == "arith.addi" else x.mul(y)
            require(
                min(idx.c, idx.step, idx.lane) >= 0 and idx.c + idx.step * (self.grid - 1) + idx.lane * 65535 < 2**31,
                "negative or overflowing i32 expression",
            )
            return idx
        if name == "arith.cmpi":
            require(attrs["predicate"] == "slt", "only signed less-than masks supported")
            return Mask(a[0], a[1].constant())
        if name == "tt.addptr":
            p, idx = a
            require(
                isinstance(p, Pointer) and isinstance(idx, Index) and not p.matrix,
                "invalid pointer arithmetic",
            )
            return replace(p, offset=p.offset.plus(idx))
        if name == "tt.make_tensor_ptr":
            return self.matrix_pointer(a, key, attrs)
        if name == "tt.load":
            require(
                len(a) == 3 and isinstance(a[1], Mask) and a[2] == 0.0,
                "masked load must have explicit zero fill",
            )
            return PendingLoad(a[0], a[1])
        if name == "tile.alloc":
            allocation = self.allocate(key)
            require(
                attrs.get("space", allocation.space.lower()) == allocation.space.lower(),
                "inconsistent tile allocation space")
            return allocation
        if name == "tile.cube_launch":
            return self.launch_cube(a, attrs)
        if name == "tile.cube_wait":
            require(not a, "Cube wait must have no operands")
            return self.wait_cube()
        if name == "tile.subview":
            return self.subview(*a, attrs, key)
        if name == "tile.copy":
            src, dst = a
            if not self.cube:
                buf = dst if isinstance(src, Pointer) else src
                ptr_key = op["inputs"][0 if isinstance(src, Pointer) else 1]
                require(
                    isinstance(buf, Buffer) and self.types[ptr_key] == f"tensor<{buf.shape[0]}x!tt.ptr<f32>>",
                    "pointer lanes and tile width disagree",
                )
            if isinstance(src, Pointer):
                return self.inbound(src, dst)
            if isinstance(dst, Pointer):
                return self.outbound(src, dst)
            raise Unsupported("unknown transfer direction")
        if name == "tile.to_tensor":
            require(isinstance(a[0], Buffer) and a[0].ready, "read before initialization")
            dims = "x".join(map(str, a[0].shape))
            dtype = a[0].handle.dtype
            require(self.types[key] == f"tensor<{dims}x{dtype}>", "unsupported tile tensor reshape")
            return a[0]
        binary = {"arith.addf": "add", "arith.subf": "sub", "arith.mulf": "mul"}
        if name in binary:
            require(all(isinstance(t, Buffer) and t.ready and t.space == "UB" for t in a), "expected UB operands")
            return Vector(binary[name], *a)
        if name == "tile.store_tensor":
            require(
                isinstance(a[1], Buffer) and self.types[op["inputs"][0]] == f"tensor<{a[1].shape[0]}xf32>",
                "expected full-width vector tensor",
            )
            return self.write_tensor(*a)
        if name == "tt.reduce":
            return self.reduce(op, *a)
        if name == "tt.dot":
            return self.dot(*a)
        if name == "arith.truncf":
            require(
                isinstance(a[0], Acc) and a[0] is self.latest and a[0].result_type == "f32"
                and self.types[key].endswith(("xf16>", "xbf16>")),
                "expected f32 to f16 or bf16 accumulator conversion",
            )
            self.latest = replace(a[0], result_type=self.types[key][:-1].split("x")[-1])
            return self.latest
        if name == "tt.store":
            return self.store(*a)
        if name == "tt.return":
            require(not a and self.stores == 1, "early return or unexpected return value")
            return None
        raise Unsupported("unmapped operation")


def lower(graph, shapes, blocks, target="dav-2201", *, checked_indices=False):
    from .dense import DenseImporter
    from .lanes import Lanes
    # Choose by the memory protocol in the verified IR, never by kernel name.
    if any("!tt.ptr<i1>" in t for t in graph["types"].values()):
        # The Ascend frontend emits tt.bitcast to byte pointers and compares
        # the loaded byte with zero. Preserve logical i1 in the original ABI.
        graph = dict(graph, types={k: t.replace("!tt.ptr<i1>", "!tt.ptr<i8>") for k, t in graph["types"].items()})
    names = {op["name"] for op in graph["ops"]}
    grid = tuple(blocks) if type(blocks) in (tuple, list) else (blocks, )
    require(1 <= len(grid) <= 3 and all(type(v) is int and v > 0 for v in grid), "invalid launch grid")
    blocks = prod(grid)
    grid = grid + (1, ) * (3 - len(grid))
    if "effect_grid" in graph:
        require(tuple(graph["effect_grid"]) == grid, "pointer proof grid mismatch")
    from .structured import expand, needs_specialization
    if not graph.get("expanded") and needs_specialization(graph):
        graph = expand(graph, grid)
        names = {op["name"] for op in graph["ops"]}
    from .prefix import compact
    graph = compact(graph, grid)
    from .fp8 import legalize as legalize_fp8
    graph = legalize_fp8(graph)
    extended = ({
        "tt.load", "tile.set_flag", "tile.wait_flag", "tile.pipe_barrier", "arith.divf", "arith.minnumf",
        "arith.maxnumf", "arith.minimumf", "arith.maximumf"
    } & names or any(s.startswith("math.") for s in names)
                or any(o["attrs"].get("stride", 1) != 1 for o in graph["ops"]))
    cls = DenseImporter if extended and not {"tt.dot", "tile.cube_launch"} & names else Importer
    if not names.intersection({
            "tt.dot", "tile.cube_launch", "tile.copy", "tile.subview", "tile.set_flag", "tile.wait_flag",
            "tile.pipe_barrier"
    }):
        lane_ops = {
            "arith.trunci", "arith.extsi", "tt.extern_elementwise", "scf.for", "scf.if", "tt.bitcast",
            "tt.precise_divf", "tt.scan", "tt.map_elementwise", "tt.mulhiui", "arith.remf", "arith.uitofp",
            "arith.extui", "arith.shrui", "arith.divsi", "arith.divui", "arith.ori", "arith.andi", "arith.xori",
            "math.fma", "math.ceil", "math.floor", "math.erf", "math.sin", "math.cos"
        }
        if (names & lane_ops or sum(o["name"] == "tt.store"
                                    for o in graph["ops"]) > 1 or "tt.load" not in names or len(graph["ops"]) > 65
                or "tt.reduce" in names and any(o["name"] == "tt.load" and len(o["inputs"]) > 1 for o in graph["ops"])
                or any(o["name"] == "tt.load" and len(o["inputs"]) == 2 for o in graph["ops"])
                or any(isinstance(o["attrs"].get("value"), (bool, dict)) for o in graph["ops"])):
            cls = Lanes
        constants = {v for op in graph["ops"] if op["name"] == "arith.constant" for v in op["outputs"]}
        if any((op["name"] == "tile.store_tensor" and op["inputs"][0] in constants) or (
                op["name"] == "tt.store" and op["inputs"][1] in constants) for op in graph["ops"]):
            cls = Lanes
    layouts = {
        "tt.fp_to_fp", "tt.trans", "tt.expand_dims", "tt.gather", "tt.histogram", "tt.atomic_rmw", "tt.atomic_cas",
        "tt.join", "tt.split", "tt.cat", "tt.make_tensor_ptr", "tt.advance", "tensor.extract_slice",
        "tensor.insert_slice", "tensor.extract", "tt.get_num_programs", "tile.gm_offset", "ascend.sort",
        "ttg.local_alloc", "tle.local_pointers", "agent.trap_if", "tt.assert", "gpu.barrier", "hivm.hir.sync_block",
        "scope.scope", "hivm.hir.custom"
    }
    ranked = any(re.match(r"tensor<\d+x\d+x", ty) for ty in graph["types"].values())
    # Validate the view itself before choosing a transfer schedule. An illegal
    # shape change must not turn an explicit copy into a ranked-tensor kernel.
    for op in graph["ops"]:
        if op["name"] == "tile.to_tensor":
            src = graph["types"][op["inputs"][0]]
            dst = graph["types"][op["outputs"][0]]
            match = re.fullmatch(r"!tile\.buf<\[([0-9, ]+)\], (\w+), \w+>", src)
            if match:
                dimensions = "x".join(d.strip() for d in match[1].split(","))
                require(dst == f"tensor<{dimensions}x{match[2]}>", "unsupported tile tensor reshape")
    multi = any(op["name"] == "tt.get_program_id" and op["attrs"].get("axis", 0) != 0 for op in graph["ops"])
    strided = any("strides" in op["attrs"] for op in graph["ops"] if op["name"] == "tile.subview")
    from .structured import pointer_roots
    repeated = sum(op["name"] == "tt.store" for op in graph["ops"]) > len(pointer_roots(graph))
    scalar_input = any(op["name"] == "tt.load" and not graph["types"][op["outputs"][0]].startswith("tensor<")
                       for op in graph["ops"])
    indirect = False
    payload = set()
    for op in graph["ops"]:
        if op["name"] == "tt.load" or any(x in payload for x in op["inputs"]):
            if op["name"] == "tt.addptr":
                indirect = True
            payload.update(op["outputs"])
        if op["name"] == "tile.store_tensor" and op["inputs"][0] in payload:
            payload.add(op["inputs"][1])
    explicit_cube = "tile.cube_launch" in names or "tt.dot" in names and any(
        re.search(r"!tile\.buf<.*?, (l1|l0a|l0b|l0c)>", t) for t in graph["types"].values())
    volatile = any(op["attrs"].get("volatile") for op in graph["ops"])
    require(not explicit_cube or not volatile, "volatile Cube memory requires a separate transfer protocol")
    if (explicit_cube and "inouts" in graph and "tt.dot" in names and not names.intersection(
        {"tile.cube_launch", "tile.cube_wait", "tile.set_flag", "tile.wait_flag", "tile.pipe_barrier", "scope.scope"})):
        from .panels import DensePanels, restage

        try:
            cube = DensePanels(graph, shapes, blocks, target)
            result = cube.run()
        except Unsupported:
            graph = restage(graph)
            explicit_cube = False
        else:
            for row in cube.trace:
                row["panel_shapes"] = cube.shapes
                if row["op"] == "tt.assert":
                    # DensePanels.emit checks the pure predicate on every
                    # lane of the one supported program before producing IR.
                    row["assertion"] = "all_lanes_proven"
            return result, cube.trace
    if not explicit_cube and (graph.get("inouts") or indirect or repeated or graph.get("expanded") or "tt.dot" in names
                              or volatile or scalar_input or multi or strided or grid[1:] != (1, 1) or names & layouts
                              or ranked or ("tt.get_program_id" not in names and "tile.copy" not in names)):
        from .tensor import StaticTensor
        cls = StaticTensor
    else:
        require(grid[1:] == (1, 1) and not multi, "expected a one-dimensional program grid")
    wide = any("f64" in t for t in graph["types"].values())
    if wide:
        require(not explicit_cube, "no double-precision Cube lowering")
        if cls in (DenseImporter, Importer):
            cls = Lanes
    from .bf16 import legalize
    from .tensor import PartialWrite, ScratchExhausted, StaticTensor

    def compile_with(backend, **kwargs):
        data = legalize(graph) if issubclass(backend, Lanes) else graph
        if wide:
            from .binary64 import legalize as software_binary64
            data = software_binary64(data)
        importer = backend(data, shapes, blocks, target, **kwargs)
        importer.logical_grid = grid
        try:
            return importer, importer.run()
        except (PartialWrite, ScratchExhausted) as exc:
            if backend is not StaticTensor or "tt.dot" not in names:
                raise
            if blocks == 1:
                if isinstance(exc, PartialWrite):
                    raise
                from .columns import compact_columns
                smaller = compact_columns(data)
                if smaller is not data:
                    retry = backend(smaller, shapes, blocks, target, **kwargs)
                    retry.logical_grid = grid
                    schedule = retry.run()
                    retry.trace[-1]["column_prefix"] = smaller["column_prefix"]
                    return retry, schedule
            from .dot_chain import WindowChain, candidate
            if kwargs.get("preserve") or kwargs.get("checked") or not candidate(data, blocks):
                raise
            retry = backend(data, shapes, blocks, target, **kwargs)
            retry.logical_grid = grid
            retry.chain = WindowChain()
            retry.stream_output = True
            try:
                return retry, retry.run()
            except Unsupported:
                # Keep the original partial-write handling if streaming
                # cannot prove independent windows and complete coverage.
                raise exc

    def static_general():
        try:
            return compile_with(StaticTensor)
        except PartialWrite:
            # A real JIT tensor has an existing backing store. A partial
            # store must preserve the other elements, including padding.
            if "inouts" not in graph:
                raise
            # Prefer a proven reordering over serializing large, interleaved
            # crops. A failed layout proof must keep the preserved output.
            if blocks > 1 and len(shapes) == 2 and prod(shapes[1]) >= 8192 and not graph["inouts"]:
                from .repartition import Repartition
                try:
                    return compile_with(Repartition)
                except Unsupported:
                    pass
            return compile_with(StaticTensor, preserve=True)

    def compile_general():
        from .checked import NeedsRuntimeCheck

        if names & {"agent.trap_if", "tt.assert"}:
            require(checked_indices and "inouts" in graph, "conditional trap requires a checked launcher")
            return compile_with(StaticTensor, preserve=True, checked=True)
        if graph.get("bounded_loops"):
            require(checked_indices and "inouts" in graph, "unverified dynamic loop")
            return compile_with(StaticTensor, preserve=True, checked=True)
        if ("tt.trans" in names and "tt.dot" not in names and repeated and grid[1:] == (1, 1) and len(shapes) == 2
                and prod(shapes[1]) >= 65536 and "inouts" in graph):
            from .interleave import Interleave
            try:
                importer = Interleave(graph, shapes, blocks, target)
                return importer, importer.run()
            except Unsupported:
                pass
        if ("tt.dot" in names and repeated and grid[1:] == (1, 1) and not explicit_cube
                and 2 <= sum(op["name"] == "tt.dot" for op in graph["ops"]) <= 64):
            # Prove a complete output layout before the generic scheduler
            # attempts to fit all interleaved stores in UB.
            from .strips import Strips
            try:
                importer = Strips(graph, shapes, blocks, target)
                return importer, importer.run()
            except Unsupported:
                pass
        try:
            return static_general()
        except NeedsRuntimeCheck:
            if not checked_indices or "inouts" not in graph:
                raise
            return compile_with(StaticTensor, preserve=True, checked=True)

    if cls is StaticTensor:
        obj, schedule = compile_general()
    else:
        try:
            obj, schedule = compile_with(cls)
        except Unsupported:
            # Reject unknown explicit DMA or pipe operations. For a bound
            # JIT kernel retry non-affine or independently masked layouts
            # only through the index-proving tensor scheduler.
            explicit = {"tile.cube_launch", "tile.set_flag", "tile.wait_flag", "tile.pipe_barrier"}
            if "inouts" not in graph or explicit & names or explicit_cube:
                raise
            obj, schedule = compile_general()
    for row, op in zip(obj.trace, obj.main):
        if op["name"] == "tile.alloc" and set(op["outputs"]) & set(graph.get("restaged_l1", ())):
            row["staging"] = {"source": "L1", "scheduled": "UB"}
        if "lane_prefix" in graph:
            row["lane_prefix"] = graph["lane_prefix"]
        for hint in ("hints", "annotations", "inter_no_alias", "tied_register", "async", "volatile", "all_pipes",
                     "trap_if", "writable"):
            if hint in op["attrs"]:
                row[hint] = op["attrs"][hint]
        if op.get("loops"):
            row["loops"] = op["loops"]
        if set(op["attrs"]) & {"cacheModifier", "evictionPolicy"}:
            row["cache_hints"] = {k: op["attrs"][k] for k in ("cacheModifier", "evictionPolicy") if k in op["attrs"]}
    return schedule, obj.trace


def convert(module, shapes, blocks, target="dav-2201"):
    """Consume the real, pre-HIVM FlagTree module. No fallback on failure."""
    return lower(capture(module), shapes, blocks, target)
