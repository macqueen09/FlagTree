"""Scalarize row SSA inside bounded AIV loops.

GM ranges are proven first. Reduction and scan combiners consume the actual
TTIR regions, including mixed value/index tuples. Pure maps only evaluate live
lanes. A reduction consumes the full logical row with its declared padding.
"""
from collections import defaultdict
from contextlib import contextmanager
from math import prod
import re
from cake_ir import make
from .dense import geometry
from .lower import Importer, Index, Pointer
from .reader import Unsupported, require
from .scalar import ScalarOps, const, dtype, select


class Lanes(Importer):
    vector_dtypes = ("i8", "i16", "i32", "i64", "f16", "bf16", "f32")
    max_rank = 64

    def __init__(self, graph, shapes, blocks, target):
        outputs = sum(op["name"] == "tt.store" for op in graph["ops"])
        super().__init__(graph, shapes, blocks, target, outputs=outputs, allow_fill=True)
        self.width = None
        self.mask = None
        self.inputs = {}
        self.outputs = {}
        self.serial = 0
        self.scalar = ScalarOps(self.b, self.unique)
        self.enabled = const(True, "bool")
        self.scalar_outputs = set()
        self.reduced = {}
        self.scans = {}
        self.defs = {}
        self.body = defaultdict(list)
        self.addresses = set()
        for op in graph["ops"]:
            self.body[op["block"]].append(op)
            for key in op["outputs"]:
                require(key not in self.defs and key not in self.args, "duplicate SSA definition")
                self.defs[key] = op

    def unique(self, prefix):
        self.serial += 1
        return f"{prefix}{self.serial}"

    @contextmanager
    def predicate(self, cond):
        old = self.enabled
        self.enabled = cond
        try:
            yield
        finally:
            self.enabled = old

    def address(self, key):
        if key in self.values:
            return self.values[key]
        op = self.defs[key]
        name = op["name"]
        require(op["block"] == self.g["entry"] and len(op["outputs"]) == 1 and not op["regions"],
                "non-uniform address producer")
        require(
            name in ("tt.splat", "tt.make_range", "tt.get_program_id", "tt.addptr", "arith.constant", "arith.muli",
                     "arith.addi", "arith.cmpi", "arith.extsi", "arith.extui", "arith.index_cast"),
            f"unsupported address op {name}")
        require(key not in self.addresses, "recursive address")
        self.addresses.add(key)
        args = [self.address(a) for a in op["inputs"]]
        if name in ("arith.extsi", "arith.extui", "arith.index_cast"):
            require(isinstance(args[0], Index), "unexpected address cast")
            result = args[0]
        else:
            result = super().emit(op, args, key)
        self.values[key] = result
        return result

    def memory(self, op):
        write = op["name"] == "tt.store"
        args = op["inputs"]
        require(len(args) in ((2, 3) if write else (1, 2, 3)), "invalid memory arity")
        key = args[1] if write else op["outputs"][0]
        if write and not self.types[key].startswith("tensor<"):
            ptr = self.address(args[0])
            require(
                len(args) == 2 and isinstance(ptr, Pointer) and ptr.arg >= self.first_output
                and ptr.offset == Index(step=1) and ptr.arg not in self.outputs
                and prod(self.shapes[ptr.arg]) == self.grid, "invalid row output")
            ty = self.types[key]
            require(ty == self.types_gm[ptr.arg], "scalar output type mismatch")
            buf = self.b.buffer(self.unique("row"), "UB", ty, (32, ))
            self.outputs[ptr.arg] = (key, self.gm[ptr.arg].rows(self.pid, 1), 1, buf, op)
            self.scalar_outputs.add(ptr.arg)
            return
        width, ty = geometry(self.types[key])
        require(self.types[args[0]] == f"tensor<{width}x!tt.ptr<{ty}>>", "pointer width/dtype mismatch")
        ptr = self.address(args[0])
        mask_pos = 2 if write else 1
        mask = self.address(args[mask_pos]) if len(args) > mask_pos else None
        if self.width is None:
            self.width, self.mask = width, mask
        require(self.width == width and self.mask == mask, "inconsistent per-lane masks")
        require(ty == self.types_gm[ptr.arg], "load/store dtype mismatch")
        view, valid = self.span(ptr, width, mask, write)
        buf = self.b.buffer(self.unique("tile"), "UB", ty, (width, ))
        if write:
            require(ptr.arg not in self.outputs, "multiple writes to one output")
            self.outputs[ptr.arg] = (key, view, valid, buf, op)
        else:
            if valid is None:
                self.b.copy(buf, view)
            else:
                self.b.copy(buf, view, kind="pad", valid=(valid, ), pad=0)
            self.inputs[key] = buf

    def row_mask(self, mask):
        return mask is not None and mask.subscript == Index(lane=1)

    def mask_length(self, mask, width):
        if self.row_mask(mask):
            require(0 < mask.length <= width, "invalid row prefix")
            return mask.length
        return super().mask_length(mask, width)

    def span(self, ptr, width, mask, write=False):
        if not self.row_mask(mask):
            return super().span(ptr, width, mask, write)
        valid = self.mask_length(mask, width)
        stride = ptr.offset.step
        require((ptr.arg >= self.first_output) == write and not ptr.matrix, "invalid GM access")
        require((stride >= valid or (not write and stride == 0)) and ptr.offset.lane == 1 and ptr.offset.c >= 0,
                "overlapping rows")
        size = prod(self.shapes[ptr.arg])
        require(ptr.offset.c + (self.grid - 1) * stride + valid <= size, "row exceeds supplied allocation")
        if write:
            require(stride == valid and ptr.offset.c == 0 and valid * self.grid == size, "incomplete row output")
        else:
            self.read.add(ptr.arg)
        return self.gm[ptr.arg].rows(ptr.offset.origin(self.pid), width), valid

    def accumulators(self, op):
        require(op["attrs"]["axis"] == 0 and len(op["regions"]) == 1, "expected one row combiner")
        acc = []
        for key in op["inputs"]:
            size, raw = geometry(self.types[key])
            require(size == self.width, "invalid reduction width")
            ty = dtype(raw)
            zero = False if ty == "bool" else 0.0 if ty in ("f32", "f16", "bf16") else 0
            acc.append(self.scalar.save(const(zero, ty)))
        return acc

    def combine(self, op, env, state, index):
        rid, = op["regions"]
        require(rid != self.g["entry"], "recursive combiner")
        self.regions.add(rid)
        params = self.g["blocks"][rid]
        current = [env[x] for x in op["inputs"]]
        require(len(params) == 2 * len(current) == 2 * len(state), "combiner parameter count mismatch")
        local = dict(env)
        local.update(zip(params, state + current))
        region = self.body[rid]
        require(region and region[-1]["name"] == op["name"] + ".return", "invalid combiner yield")
        # A single accumulator has no parallel-assignment dependency. Keep
        # the FP32 input boundary (including rounded products) and preserve
        # the first lane exactly, including negative zero and NaNs.
        if (len(current) == len(op["outputs"]) == 1 and len(region) == 2 and region[0]["name"] == "arith.addf"
                and region[0]["inputs"] == params and region[0]["outputs"] == region[1]["inputs"]
                and len(region[1]["inputs"]) == 1 and current[0].dtype == state[0].dtype == "f32"
                and dtype(self.types[region[0]["outputs"][0]]) == "f32"):
            value, = current
            self.b.assign(state[0], select(index == 0, value, state[0] + value))
            return state
        for stmt in region[:-1]:
            self.statement(stmt, local)
        out = region[-1]["inputs"]
        require(len(out) == len(state) == len(op["outputs"]), "combiner result count mismatch")
        new = [self.scalar.save(select(index == 0, value, local[key])) for key, value in zip(out, current)]
        for dst, update in zip(state, new):
            require(dst.dtype == update.dtype, "combiner changed type")
            self.b.assign(dst, update)
        return state

    def region(self, index, env, arguments):
        require(index is not None and index != self.g["entry"], "invalid scalar region")
        self.regions.add(index)
        params = self.g["blocks"][index]
        require(len(params) == len(arguments), "block argument mismatch")
        local = dict(env)
        local.update(zip(params, arguments))
        body = self.body[index]
        require(body and body[-1]["name"] == "scf.yield", "missing scalar yield")
        for op in body[:-1]:
            self.statement(op, local)
        return [local[x] for x in body[-1]["inputs"]]

    def control(self, op, env, args):
        regions = op["regions"]
        if op["name"] == "scf.for":
            require(len(regions) == 1 and len(args) >= 3, "invalid for loop")
            begin, end, step = args[:3]
            require(
                all(x.expr.op == "literal" and x.dtype == "i32" for x in (begin, end, step)) and step.expr.args[0] > 0,
                "loop requires static positive stride and i32 bounds")
            carried = [self.scalar.save(x) for x in args[3:]]
            with self.b.for_(self.unique("iter"), begin, end, step) as iv:
                updates = self.region(regions[0], env, [iv] + carried)
                require(len(updates) == len(carried), "loop yield mismatch")
                # Simultaneous assignments, including swaps and recurrences.
                # An immutable local cannot observe earlier assignments to
                # the carried registers. Direct references to the registers
                # still need snapshots (e.g. x, y = y, x).
                written = {v.expr.args[0] for v in carried}
                snapshots = [
                    t if t.expr.op == "ref" and t.expr.args[0] not in written else self.scalar.save(t) for t in updates
                ]
                for dst, value in zip(carried, snapshots):
                    require(dst.dtype == value.dtype, "loop-carried value type changed")
                    self.b.assign(dst, value)
            return carried
        require(op["name"] == "scf.if" and len(args) == 1 and len(regions) == 2, "invalid if")
        with self.predicate(self.scalar.save(make("and", self.enabled, args[0]))):
            yes = self.region(regions[0], env, [])
        with self.predicate(self.scalar.save(make("and", self.enabled, args[0] == const(False, "bool")))):
            no = self.region(regions[1], env, [])
        require(len(yes) == len(no) == len(op["outputs"]), "if yield mismatch")
        return [self.scalar.save(select(args[0], x, y)) for x, y in zip(yes, no)]

    def statement(self, op, env):
        name = op["name"]
        args = [env[key] for key in op["inputs"]]
        outputs = op["outputs"]
        if name in ("scf.for", "scf.if"):
            values = self.control(op, env, args)
        elif name == "tt.map_elementwise":
            from .control import map_values
            values = map_values(self, op, env, args)
        else:
            require(len(outputs) == 1 and not op["regions"], f"unsupported lane operation {name}")
            # Pure if-conversion can speculate integer operations. Guard
            # divisors, shift amounts and float-to-int casts on inactive paths.
            if name in ("arith.divsi", "arith.divui", "arith.remsi", "arith.remui", "arith.shli", "arith.shrsi",
                        "arith.shrui"):
                args[1] = select(self.enabled, args[1], const(1, args[1].dtype))
            if name in ("arith.fptosi", "arith.fptoui"):
                args[0] = select(self.enabled, args[0], const(0.0, args[0].dtype))
            ty = self.types[outputs[0]]
            if ty.startswith("tensor<"):
                require(geometry(ty)[0] == self.width, "non-lane-preserving tensor result")
            result = self.scalar.apply(name, op["attrs"], args, dtype(ty))
            require(result.dtype == dtype(ty), f"{name} result type mismatch")
            values = [result if result.expr.op in ("literal", "ref") else self.scalar.save(result)]
        require(len(outputs) == len(values), "unexpected result count")
        env.update(zip(outputs, values))

    def dependencies(self, stop):
        """Slice a pure row for a collective without executing unrelated math.

        In particular, the post-reduction division must not run on padded
        zero lanes while computing an earlier predicate reduction.
        """
        needed = set(stop["inputs"])
        keep = set()
        for op in reversed(self.main[:self.main.index(stop)]):
            if not needed.intersection(op["outputs"]) and not (op["name"] == "tile.store_tensor"
                                                               and op["inputs"][1] in needed):
                continue
            keep.add(id(op))
            if op["name"] != "tt.reduce":
                needed.update(op["inputs"])
                children = list(op["regions"]) + list(op.get("cfg", []))
                while children:
                    for stmt in self.body[children.pop()]:
                        needed.update(stmt["inputs"])
                        children.extend(stmt["regions"])
        return keep

    def compute(self, lane, stop=None, step=None):
        env, slots = {}, {}
        keep = self.dependencies(stop) if stop is not None else None
        for op in self.main:
            name, args, outputs = op["name"], op["inputs"], op["outputs"]
            key = outputs[0] if outputs else None
            try:
                if op is stop:
                    return env
                if keep is not None and id(op) not in keep:
                    continue
                if key in self.addresses:
                    obj = self.values[key]
                    if isinstance(obj, Index):
                        # An index can also appear as an arithmetic operand.
                        value = obj.origin(self.pid)
                        if obj.lane:
                            value = value + lane * obj.lane
                        env[key] = const(value, dtype(self.types[key]))
                    elif name == "arith.cmpi":
                        env[key] = make("lt", lane, self.live)
                elif name == "tt.load":
                    if self.mask is not None and self.full_row:
                        require(len(args) == 3, "reduction requires explicit padding")
                        pos = make("min", lane, self.live - 1)
                        data = self.b.read(self.unique("load"), self.inputs[key][pos])
                        env[key] = self.scalar.save(select(lane < self.live, data, env[args[2]]))
                    else:
                        env[key] = self.b.read(self.unique("load"), self.inputs[key][lane])
                elif name == "tt.reduce":
                    env.update((k, self.reduced[k]) for k in outputs)
                elif name == "tt.scan":
                    require(stop is None, "segmented scan followed by reduce requires a separate phase")
                    state = self.combine(op, env, self.scans[key], step)
                    env.update(zip(outputs, state))
                elif name in ("tt.store", "tt.return"):
                    require(not outputs and (name != "tt.return" or not args), "invalid terminator")
                elif name == "tile.alloc":
                    match = re.fullmatch(r"!tile\.buf<\[(\d+)\], (\w+), ub>", self.types[key])
                    require(match and int(match[1]) == self.width, "bad staging allocation")
                    slots[key] = (match[2], None)
                elif name == "tile.store_tensor":
                    source, dest = args
                    ty, old = slots[dest]
                    require(old is None and geometry(self.types[source]) == (self.width, ty),
                            "invalid or repeated store_tensor")
                    slots[dest] = (ty, env[source])
                elif name == "tile.to_tensor":
                    ty, value = slots[args[0]]
                    require(value is not None and geometry(self.types[key]) == (self.width, ty),
                            "uninitialized or reinterpreted UB slot")
                    env[key] = value
                elif name == "tt.get_program_id":
                    env[key] = self.pid
                elif name == "tt.make_range":
                    require(op["attrs"] == {"start": 0, "end": self.width}, "invalid data range")
                    env[key] = lane
                else:
                    self.statement(op, env)
                if stop is None:
                    self.trace.append(
                        dict(line=op["line"], op=name, inputs=args, values=outputs, schedule_sites=[self.loop_site]))
            except (KeyError, TypeError, ValueError, IndexError, AttributeError) as e:
                raise Unsupported(f"line {op['line']} {name}: {e}") from e
        for arg, (key, _, _, buf, _) in self.outputs.items():
            require(key in env and env[key].dtype == buf.dtype, "missing lane result or output type mismatch")
            if arg in self.scalar_outputs and len(self.scalar_outputs) != len(self.outputs):
                # Row statistics from a fused normalization are uniform.
                # Emit a single UB write even when the row has vector results.
                with self.b.if_(lane == 0):
                    self.b.write(buf[0], env[key])
            else:
                self.b.write(buf[0 if arg in self.scalar_outputs else lane], env[key])

    def run(self):
        require(self.main and self.main[-1]["name"] == "tt.return", "missing terminator")
        with self.b.role("AIV") as role:
            self.pid = role.block
            for op in self.main:
                if op["name"] in ("tt.load", "tt.store"):
                    self.memory(op)
            require(set(self.outputs) == set(range(self.first_output, len(self.args))), "incomplete outputs")
            require(self.read == set(range(self.first_output)), "incomplete inputs")
            if self.inputs:
                self.link("MTE2", "S")
            require(self.width is not None, "missing row extent")
            self.live = self.width if self.mask is None else self.mask_length(self.mask, self.width)
            self.full_row = True
            reverse = set()
            for op in self.main:
                if op["name"] == "tt.reduce":
                    state = self.accumulators(op)
                    with self.b.for_(self.unique("reduce"), 0, self.width) as lane:
                        env = self.compute(lane, stop=op)
                        self.combine(op, env, state, lane)
                    self.reduced.update(zip(op["outputs"], state))
                elif op["name"] == "tt.scan":
                    self.scans[op["outputs"][0]] = self.accumulators(op)
                    reverse.add(op["attrs"]["reverse"])
            require(len(reverse) <= 1, "conflicting scan directions")
            self.full_row = bool(reverse)
            scalar_row = len(self.scalar_outputs) == len(self.outputs)
            end = 1 if scalar_row else self.width if self.full_row else self.live
            self.loop_site = len(self.b.body)
            with self.b.for_(self.unique("lane"), 0, end) as iv:
                self.compute(self.width - 1 - iv if True in reverse else iv, step=iv)
            self.link("S", "MTE3")
            for arg, (_, target, valid, buffer, op) in self.outputs.items():
                if arg in self.scalar_outputs:
                    buffer = buffer.rows(0, 1)
                if valid is None:
                    self.b.copy(target, buffer)
                else:
                    self.b.copy(target, buffer, kind="pad", valid=(valid, ))
        require(self.regions == set(self.body) - {self.g["entry"]}, "unconsumed scalar region")
        return self.b.finish()
