"""General static tensor lowering for small tiles with nontrivial index maps.

One AIV owns each disjoint output partition. GM footprints, masks and parent
allocation bounds are checked for the complete specialized launch. Payload
addresses remain in UB. Data-dependent gather uses a bounded selection, not
an unchecked GM load. Read-modify-write kernels require exclusive ownership.
"""
from collections import defaultdict
from contextlib import contextmanager
from math import copysign, prod
import re

from cake_ir import make
from cake_ir.expr import E
from .indexing import Value, broadcast_index, index_math, shape_of, transform
from .lanes import Lanes
from .lower import Importer
from .reader import Unsupported, require
from .scalar import ScalarOps, cast, const, dtype, select
from .views import Slice, Window, gm_offset

_ELEMENT_BYTES = {"bool": 1, "i8": 1, "i16": 2, "i32": 4, "i64": 8, "f16": 2, "bf16": 2, "f32": 4}


def _zero(ty):
    return const(False if ty == "bool" else 0.0 if ty in ("f16", "bf16", "f32") else 0, ty)


class PartialWrite(Unsupported):
    """A verified store does not overwrite every element of its output."""


class ScratchExhausted(Unsupported):
    """The complete schedule would exceed physical UB even after reuse."""


def _stream_ranges(address, shape, width, allocated):
    """Prove each GM span before constructing any streamed DMA operation."""
    size = prod(shape)
    start = address(0)
    require(type(start) is int and 0 <= start < allocated and start * width % 32 == 0, "invalid streamed output origin")
    if all(address(i) == start + i for i in range(size)):
        require(start + size <= allocated, "invalid streamed output origin")
        return [range(start, start + size)]
    require(len(shape) == 2 and 1 <= shape[0] <= 64 and shape[1] * width % 32 == 0, "noncontiguous streamed store")
    spans = []
    for offset in range(0, size, shape[1]):
        first = address(offset)
        require(
            type(first) is int and 0 <= first and first + shape[1] <= allocated and first * width % 32 == 0,
            "invalid streamed row origin")
        require(all(address(offset + j) == first + j for j in range(shape[1])), "noncontiguous streamed row")
        spans.append(range(first, first + shape[1]))
    return spans


class StaticTensor(Lanes):
    """A direct, bounded tensor reference schedule for irregular AIV dataflow."""

    tensor_dot = True

    def __init__(self, graph, shapes, blocks, target, *, preserve=False, checked=False):
        atomic = any(op["name"] in ("tt.atomic_rmw", "tt.atomic_cas") for op in graph["ops"])
        from .structured import pointer_roots
        count = len(pointer_roots(graph))
        inouts = graph.get("inouts", int(atomic))
        require(not atomic or inouts > 0, "missing atomic destination")
        require(not preserve or "inouts" in graph, "partial output needs a bound JIT tensor")
        require(not checked or preserve, "runtime checks must preserve the original storage")
        if preserve:
            inouts = count
        # With shared read-write state the only owner is one physical AIV.
        # Logical program IDs still range over the caller's complete grid.
        self.serial_grid = bool((inouts or checked) and blocks > 1)
        self.preserve = preserve
        require(not self.serial_grid or 1 < blocks <= 4096, "serial grid budget exceeded")
        if self.serial_grid:
            graph = dict(graph, serial_programs=blocks)
        if preserve:
            graph = dict(graph, preserve_unwritten=True)
        if checked:
            graph = dict(graph, checked_addresses=True)
        Importer.__init__(self, graph, shapes, 1 if self.serial_grid else blocks, target, outputs=count,
                          allow_fill=True, inouts=inouts)
        self.grid = blocks
        self.body = defaultdict(list)
        for op in graph["ops"]:
            self.body[op["block"]].append(op)
        self.serial = 0
        self.scalar = ScalarOps(self.b, self.unique)
        self.enabled = const(True, "bool")
        self.slots = {}
        self.consumed = set()
        self.bindings = {}
        self.covered = set()
        self.values = {v: Value((), t, lambda i: 0, True, j) for j, (v, t) in enumerate(zip(self.args, self.types_gm))}
        self.active = None
        self.width = 0
        self.total_bytes = 0
        self.temporary = set()
        self.chain = None
        self.producers = {k: op for op in graph["ops"] for k in op["outputs"]}
        self.index_cost = {}
        for op in self.main:
            cost = 1 + sum(self.index_cost.get(k, 1) for k in op["inputs"])
            for k in op["outputs"]:
                self.index_cost[k] = min(cost, 512)
        # Only values participating in an address proof use unbounded
        # Python integer arithmetic. Payloads such as RNG words must wrap
        # at the original MLIR bit width, even when they have no GM input.
        self.coordinates = set()
        for node in reversed(self.main):
            uses = node["inputs"]
            tag = node["name"]
            if tag in ("tt.addptr", "tt.make_tensor_ptr", "tt.advance", "tile.gm_offset"):
                self.coordinates.update(uses)
            elif tag in ("tt.load", "tt.store", "tt.atomic_rmw", "tt.atomic_cas"):
                self.coordinates.add(uses[0])
                pos = 1 if tag == "tt.load" else 3 if tag == "tt.atomic_cas" else 2
                self.coordinates.update(uses[pos:pos + 1])
            elif tag in ("agent.local_load", "agent.local_store", "agent.local_add"):
                start = 1 if tag == "agent.local_load" else 2
                self.coordinates.update(uses[start:start + 1])
            elif tag == "hivm.hir.custom" and node["attrs"].get("kind") == "merge_exhaust_sort4":
                # ways, offsets and input lengths are coordinates. They
                # must remain provable even when formed by scalar additions.
                self.coordinates.update(uses[1:node["attrs"]["inputs"]])
            elif tag == "tensor.insert_slice":
                self.coordinates.update(uses[2:])
            elif tag in ("tt.gather", "tensor.extract", "tensor.extract_slice", "tile.subview", "tle.local_pointers"):
                self.coordinates.update(uses[1:])
            elif tag in ("tt.mulhiui", "arith.uitofp", "arith.sitofp", "arith.fptosi", "arith.fptoui"):
                # A floating payload or multiply-high result cannot be a
                # static address proof. Its producers must keep their own
                # bit widths even when the result determines a search index.
                continue
            elif tag not in ("tt.load", "tt.store") and not self.coordinates.isdisjoint(node["outputs"]):
                self.coordinates.update(uses)
        # A proposal unpack reads exactly the pairs in its typed results.
        # Do not require a producer to initialize the remainder of a larger
        # scratch buffer. For mixed consumers the entire buffer must be live.
        self.unpack_words = {}
        ordinary = set()
        for node in graph["ops"]:
            uses = node["inputs"]
            if node["name"] == "hivm.hir.custom" and node["attrs"].get("kind") == "unpack_sort":
                src, *uses = uses
                width, = shape_of(self.types[node["outputs"][0]])
                self.unpack_words[src] = max(2 * width, self.unpack_words.get(src, 0))
            ordinary.update(uses)
        for src in ordinary:
            self.unpack_words.pop(src, None)
        self.destinations = set()
        seen = set()
        for stmt in self.main:
            if stmt["name"] == "hivm.hir.custom":
                count = stmt["attrs"]["inputs"]
                self.destinations.update(set(stmt["inputs"][count:]) - seen - set(stmt["inputs"][:count]))
            seen.update(stmt["inputs"])
        self.direct_reads = {}
        self.products = {}
        self.write_targets = set()
        self.written = defaultdict(set)
        self.pitches = {}
        self.store_widths = defaultdict(int)
        self.streamed = set()
        self.staging = {}
        size_bytes = sum(prod(s) * _ELEMENT_BYTES[t] for s, t in zip(self.shapes, self.types_gm))
        # Handle interleaved grid-stride outputs even if no whole-output
        # shadow would fit. Aliased or transactional stores keep their shadow.
        self.stream_output = (size_bytes > 192 * 1024 and not inouts and not checked
                              and all(op["name"] not in ("tile.copy", "tt.atomic_cas", "tt.atomic_rmw") and
                                      (op["name"] != "tt.store" or len(op["inputs"]) == 2 and "guard" not in op)
                                      for op in self.main))
        # Origins are the same verified SSA arguments used by the ABI pass.
        from .structured import destinations
        for op, arg in destinations(graph):
            if op["name"] == "tt.store":
                self.store_widths[self.args.index(arg)] += prod(shape_of(self.types[op["inputs"][1]]))
        self.arenas = {}
        self.views = {}
        self.view_writers = {op["inputs"][1] for op in self.main if op["name"] in ("tile.store_tensor", "tile.copy")}
        self.last_reference = {k: i for i, op in enumerate(self.main) for k in op["inputs"]}
        self.claims = defaultdict(set)
        from .checked import CheckedAccess
        self.checked = CheckedAccess(self) if checked else None

    @contextmanager
    def loop(self, size, name="i"):
        require(type(size) is int and size > 0, "invalid static loop")
        if size == 1:
            yield const(0, "i32")
        else:
            with self.b.for_(self.unique(name), 0, size) as index:
                yield index

    def reserve(self, size, ty):
        elem = _ELEMENT_BYTES[ty]
        allocated = ((size * elem + 31) // 32) * 32
        self.total_bytes += allocated
        require(self.total_bytes <= 16 * 1024 * 1024, "excessive unallocated static scratch")
        return self.b.buffer(self.unique("data"), "UB", "i8" if ty == "bool" else ty, (allocated // elem, ))

    def buffer(self, key):
        shape = shape_of(self.types[key])
        ty = dtype(self.types[key])
        buf = self.reserve(prod(shape), ty)
        self.temporary.add(buf.ir.base)

        def get(i):
            return cast(self.b.read(self.unique("x"), buf[i]), ty)

        self.values[key] = Value(shape, ty, get)
        return buf

    def transfer(self, i, inbound):
        size = prod(self.shapes[i])
        if inbound:
            data = self.reserve(size, self.types_gm[i])
            self.bindings[i] = data
            src, dst = self.gm[i], data
        else:
            pitch = self.pitches.get(i, size)
            src = self.bindings[i]
            dst = self.gm[i].rows(self.pid * pitch, pitch)
            if size != (1 if self.serial_grid else self.grid) * pitch:
                valid = make("min", pitch, size - self.pid * pitch)
                self.b.copy(dst, src, valid=(valid, ), kind="pad")
                return
            size = pitch
        if size == self.bindings[i].shape[0]:
            self.b.copy(dst, src)
        else:
            self.b.copy(dst, src, valid=(size, ), kind="pad", pad=0 if inbound else None)

    def footprint(self, p, mask, size, writing=False, atomic=False):
        require(p.pointer is not None and p.pure, "indirect GM access needs an explicit index guard")
        # A payload mask cannot establish bounds. Check the complete address
        # set, then predicate values in UB. Reads of disabled lanes are thus
        # in bounds and stores preserve the caller's existing bytes.
        dynamic = mask is not None and not mask.pure
        if mask is not None:
            require(mask.ty == "bool", "non-boolean memory predicate")
        require(prod(p.shape) == size and (mask is None or prod(mask.shape) == size), "GM lane count mismatch")
        arg = p.pointer
        total = prod(self.shapes[arg])
        if atomic:
            require(self.first_output <= arg < self.first_output + self.inouts,
                    "atomic target must be a read-write parameter")
        elif writing:
            require(arg >= self.first_output, "invalid output partition")
        else:
            require(arg < self.first_output + self.inouts, "read of write-only output")
            self.read.add(arg)
        require(self.grid * size <= 1 << 20, "static GM proof too large")
        previous = self.active
        identity = not writing and not dynamic and size == total
        try:
            for block in range(self.grid):
                self.active = block
                addresses = set()
                for i in range(size):
                    if mask is not None and not dynamic and not mask.get(i):
                        identity = False
                        continue
                    offset = p.get(i)
                    identity = identity and offset == i
                    if dynamic and type(offset) is int and not 0 <= offset < total and not atomic:
                        from .checked import NeedsRuntimeCheck

                        raise NeedsRuntimeCheck(
                            "GM index outside input extent under a dynamic mask needs a runtime storage check")
                    require(type(offset) is int and 0 <= offset < total, "GM index outside input extent")
                    if writing and not atomic:
                        require(offset not in addresses, "duplicate GM writer")
                        addresses.add(offset)
                if writing and not atomic:
                    previous_writes = self.written[arg, block]
                    # Separate stores in one program execute in SSA order.
                    # Keep same-instruction and cross-program races illegal.
                    if self.serial_grid:
                        all_writes = self.claims["output", arg]
                        require(all_writes.isdisjoint(addresses - previous_writes),
                                "different programs write the same address")
                        all_writes.update(addresses)
                    previous_writes.update(addresses)
        finally:
            self.active = previous
        if not writing:
            return identity
        if writing:
            self.write_targets.add(arg)
            if arg < self.first_output + self.inouts:
                return
            if dynamic:
                raise PartialWrite("data-dependent mask needs an existing output")
            if self.serial_grid:
                if arg not in self.bindings:
                    self.bindings[arg] = self.reserve(total, self.types_gm[arg])
                return
            if arg not in self.pitches:
                # A dense block may write a shorter last tile. Derive the
                # physical pitch from the concrete GM index sets, including
                # unrolled loops with several stores to a single argument.
                choices = [total // self.grid, self.store_widths[arg], len(self.written[arg, 0])]
                legal = [
                    p for p in choices
                    if (self.grid - 1) * p < total <= p * self.grid and all(i * p <= addr < (i + 1) * p
                                                                            for i in range(self.grid)
                                                                            for addr in self.written[arg, i])
                ]
                if not legal:
                    raise PartialWrite("output GM writes cross partitions or leave a program empty")
                self.pitches[arg] = legal[0]
                self.bindings[arg] = self.reserve(legal[0], self.types_gm[arg])
            pitch = self.pitches[arg]
            if not all(i * pitch <= addr < (i + 1) * pitch for i in range(self.grid) for addr in self.written[arg, i]):
                raise PartialWrite("output GM writes cross partitions")

    def resolve_window(self, op, args, write=False):
        attrs = op["attrs"]
        if not isinstance(args[0], Window):
            require("boundary" not in attrs and "padding" not in attrs, "boundary checks need a block pointer")
            return args
        require(len(args) == (2 if write else 1), "explicit mask on a block pointer")
        if args[0].dynamic:
            if self.checked is None:
                from .checked import NeedsRuntimeCheck

                raise NeedsRuntimeCheck("dynamic block pointers need checked tensor memory operations")
            require(op["name"] in ("tt.load", "tt.store"), "invalid dynamic block operation")
            active = self.active
            try:
                for program in range(self.grid):
                    self.active = program
                    args[0].prove_geometry()
            finally:
                self.active = active
        ptr, mask = args[0].resolve(attrs.get("boundary", ()))
        if mask is None:
            return [ptr, *args[1:]]
        if write:
            return [ptr, args[1], mask]
        require(attrs.get("padding") in ("zero", "nan"), "boundary load requires defined padding")
        fill = _zero(ptr.ty)
        if attrs["padding"] == "nan":
            require(ptr.ty in ("bf16", "f32", "f16"), "NaN padding requires floating point")
            fill = cast(self.scalar.bits(const(0x7fc00000, "i32"), "f32"), ptr.ty)
        return [ptr, mask, Value(ptr.shape, ptr.ty, lambda _: fill)]

    def candidate_pages(self, key, count, size, mask=None):
        """Replace per-word selection with per-page selection when proven.

        This changes only the list of candidates. Bounds, equality, writer
        ownership and recovery still use the full runtime address.
        """
        from .bounds import Bounds
        from .checked import NeedsRuntimeCheck
        if count < 2 or count * size < 2048 or count * self.grid > 65536:
            return 1, 0, 0
        proof = Bounds(self.types, self.producers, self.values)
        saved = self.active
        try:
            page = min(size & -size, 65536)
            while page >= count:
                common = None
                for block in range(self.grid):
                    self.active = block
                    pattern = proof.pattern(key, count, page)
                    if pattern is None or block and common != pattern:
                        break
                    common = pattern
                else:
                    return page, *common
                page //= 2
            # Rows may wrap in the lane dimension and a final program may
            # be partial. Restrict the scan only after proving the same row
            # pitch and static column expression across the entire grid.
            first = None
            for block in range(self.grid):
                self.active = block
                row = proof.row_pattern(key, mask, count, size)
                if row is None or (first and (row[0] != first[0] or row[1] is not first[1])):
                    break
                first = row
            else:
                if first:
                    return first
            # For large matrix gathers or scatters the payload can
            # obscure one dimension while leaving the other static.
            if count * size >= 65536:
                common = None
                for block in range(self.grid):
                    self.active = block
                    choice = proof.matrix_axis_page(key, count, size)
                    if choice is None or (block and choice != common):
                        break
                    common = choice
                else:
                    page, axis = choice
                    shape = shape_of(self.types[key])
                    coordinate = Value(shape, "i32", lambda i: i // shape[1] if axis == 0 else i % shape[1], True)
                    return page, coordinate, None
        except NeedsRuntimeCheck:
            pass
        finally:
            self.active = saved
        return 1, 0, 0

    @staticmethod
    def candidate(pattern, lane, index):
        page, start, stride = pattern
        if isinstance(start, Value):
            return cast(start.item(lane), 'i32') + index * page
        return index if page == 1 else start + lane * stride + index * page

    def prove_indirect(self, op, ptr, mask_slot):
        from .bounds import Bounds
        size = prod(self.shapes[ptr.pointer])
        mask = op["inputs"][mask_slot] if len(op["inputs"]) > mask_slot else None
        pattern = self.candidate_pages(op["inputs"][0], prod(ptr.shape), size, mask)
        require(
            prod(ptr.shape) * (size // pattern[0]) * self.grid <= 1 << 20,
            "indirect selection needs a smaller index tile")
        if self.checked is not None:
            return size, pattern
        proof = Bounds(self.types, self.producers, self.values)
        active = self.active
        try:
            for block in range(self.grid):
                self.active = block
                proof.footprint(op["inputs"][0], mask, size)
        finally:
            self.active = active
        return size, pattern

    def program_mask(self, op, args, slot):
        """Fold program-dependent guards into the proven memory mask.

        In a prefix adjustment, program zero may form pointer - 1. The
        address is only valid for the other programs. Prove the same set
        of enabled lanes used by the emitted loads and stores.
        """
        if "guard" not in op:
            return args
        cond = self.values[op["guard"]]
        require(cond.ty == "bool" and not cond.shape, "invalid program predicate")
        mask = args[slot] if len(args) > slot else None
        if not cond.pure or mask is not None and not mask.pure:
            return args

        def at(index):
            enabled = cond.get(0)
            if mask is None:
                return enabled
            lane = mask.get(index)
            if isinstance(enabled, E) or isinstance(lane, E):
                return make("and", enabled, lane)
            return enabled and lane

        combined = Value(args[0].shape, "bool", at, True)
        return [*args[:slot], combined, *args[slot + 1:]]

    def runtime_address(self, op, args, slot):
        """A data-dependent branch does not make a proven GM offset indirect.

        Preserve the bounded path for lanes which are valid only behind a
        device predicate. For an already in-bounds tile a direct access in
        UB is safe, with a predicated store or a discarded load.
        """
        ptr = args[0]
        if not isinstance(ptr, Value):
            return False
        if not ptr.pure:
            return True
        mask = args[slot] if len(args) > slot else None
        if self.checked is None or ("guard" not in op and (mask is None or mask.pure)):
            return False
        count = prod(ptr.shape)
        require(self.grid * count <= 1 << 20, "static GM proof too large")
        bound = prod(self.shapes[ptr.pointer])
        saved = self.active
        try:
            for j in range(self.grid):
                self.active = j
                for i in range(count):
                    if mask is not None and mask.pure and not mask.get(i):
                        continue
                    index = ptr.get(i)
                    if type(index) is not int or not 0 <= index < bound:
                        return True
        finally:
            self.active = saved
        return False

    def guard(self, op, predicate=None):
        if "guard" not in op:
            return predicate
        condition = self.values[op["guard"]]
        require(condition.ty == "bool" and not condition.shape, "invalid scalar branch guard")
        term = condition.item(0)
        return term if predicate is None else make("and", predicate, term)

    def indirect_load(self, op, args, key):
        ptr = args[0]
        base = ptr.pointer
        require(
            len(args) in (1, 2, 3) and base < self.first_output + self.inouts and ptr.ty == dtype(self.types[key]),
            "indirect load needs a typed readable input")
        require(ptr.shape == shape_of(self.types[key]), "invalid indirect value shape")
        # One complete physical page, addressed by a runtime page ID.
        # After proving an aligned common origin and a dense lane order,
        # check the page once and use static offsets in the immutable UB
        # shadow. A failing predicate still rolls back every GM output.
        size = prod(self.shapes[base])
        if (len(args) == 1 and base < self.first_output and prod(ptr.shape) == size and self.grid == 1
                and self.checked is not None and not ptr.pure):
            from .bounds import Bounds
            proof = Bounds(self.types, self.producers, self.values)
            old = self.active
            try:
                self.active = 0
                dense = proof.aligned_page(op["inputs"][0], size)
            finally:
                self.active = old
            if dense:
                self.checked.check(ptr.get(0), self.guard(op, const(True, "bool")), size)
                self.read.add(base)
                buf = self.word_view(ptr)
                self.values[key] = Value(ptr.shape, ptr.ty, lambda i: self.b.read(self.unique("page"), buf[i]))
                return
        self.gather_to(op, args, self.buffer(key))

    def word_view(self, p):
        """Keep one UB shadow for all equal-width views of a GM argument."""
        buf = self.bindings[p.pointer]
        if buf.dtype == p.ty:
            return buf
        require({buf.dtype, p.ty} in ({"f32", "i32"}, {"f16", "i16"}), "invalid memory word view")
        return self.b.view(buf, dtype=p.ty)

    def select_word(self, items, key, ty):
        """Read a small static row using only the low bits of a runtime index.

        Entries are SSA loads with known local addresses. Keep the bounds
        check independent of the mux even for power of two lengths.
        """
        width = len(items)
        depth = (width - 1).bit_length()
        nodes = items + [_zero(ty)] * ((1 << depth) - width)
        for bit in range(depth):
            odd = self.scalar.save(key.bit_and(const(1 << bit, key.dtype)) != const(0, key.dtype))
            nodes = [select(odd, nodes[j + 1], nodes[j]) for j in range(0, len(nodes), 2)]
            if bit % 4 == 3 and len(nodes) > 1:
                nodes = [self.scalar.save(v) for v in nodes]
        valid = make("and", key >= const(0, key.dtype), key < const(width, key.dtype))
        return select(valid, nodes[0], _zero(ty))

    def gather_to(self, op, args, output):
        ptr = args[0]
        base = ptr.pointer
        mask = args[1] if len(args) > 1 else None
        size, pattern = self.prove_indirect(op, ptr, 1)
        self.read.add(base)
        src = self.word_view(ptr)
        # Snapshot before the loop. A gather never mutates its source, even
        # for an inout binding. Keep the linear scan for very large tables.
        words = None
        if pattern[0] == 1 and 2 <= size <= 128 and prod(ptr.shape) * size >= 1024:
            words = [self.b.read(self.unique("entry"), src[k]) for k in range(size)]
        with self.loop(prod(ptr.shape)) as i:
            raw = ptr.get(i)
            pos = self.scalar.save(raw if isinstance(raw, E) else const(raw, "i64"))
            if self.checked is not None:
                pred = mask.item(i) if mask is not None else const(True, "bool")
                self.checked.check(pos, self.guard(op, pred), size)
            if words is not None:
                val = self.select_word(words, pos, ptr.ty)
            else:
                val = self.scalar.save(_zero(ptr.ty))
                # No device payload is used as an unchecked GM/UB offset.
                with self.loop(size // pattern[0], "element") as page:
                    j = self.candidate(pattern, i, page)
                    data = self.b.read(self.unique("gather"), src[j])
                    self.b.assign(val, select(cast(j, pos.dtype) == pos, data, val))
            if mask is not None:
                fill = args[2].item(i) if len(args) > 2 else _zero(ptr.ty)
                val = select(mask.item(i), val, fill)
            self.b.write(output[i], val)

    def reload(self, op, args, key):
        """Issue a new GM read for a whole immutable argument.

        This covers a reduction that needs a fresh copy after consuming
        its first input. A polling loop over a mutable flag cannot use it.
        """
        ptr = args[0]
        mask = args[1] if len(args) > 1 else None
        require(
            self.grid == 1 and op["block"] == self.g["entry"] and "guard" not in op and ptr.pure
            and ptr.pointer is not None and ptr.pointer < self.first_output and ptr.pointer in self.read
            and (mask is None or mask.pure), "volatile load needs a previously read, immutable single-program input")
        lanes = prod(ptr.shape)
        size = prod(self.shapes[ptr.pointer])
        require(lanes <= 65536, "volatile footprint exceeds lane budget")
        active = self.active
        try:
            self.active = 0
            offsets = [ptr.get(i) for i in range(lanes) if mask is None or mask.get(i)]
        finally:
            self.active = active
        require(
            len(offsets) == size and sorted(offsets) == list(range(size)),
            "volatile load must access each input element exactly once")
        self.link("S", "MTE2")
        self.transfer(ptr.pointer, True)
        self.link("MTE2", "S")
        self.load_tile(args, key)

    def load_tile(self, args, key):
        p = args[0]
        mask = args[1] if len(args) > 1 else None
        require(len(args) in (1, 2, 3), "invalid masked load arity")
        shape = shape_of(self.types[key])
        require(dtype(self.types[key]) == p.ty, "input element type mismatch")
        identity = self.footprint(p, mask, prod(shape))
        buf = self.word_view(p)

        def get(i):
            index = p.get(i)
            if mask is None:
                return self.b.read(self.unique("read"), buf[index])
            pred = mask.get(i) if mask.pure else mask.item(i)
            src = select(pred, index, 0) if mask.pure else index
            value = self.b.read(self.unique("read"), buf[src])
            # Unspecified masked lanes may take any value. Choose zero.
            return select(pred, value, args[2].item(i) if len(args) == 3 else _zero(p.ty))

        self.values[key] = Value(shape, p.ty, get)
        if p.pointer >= self.first_output:
            # A later store can change this inout's shadow. Snapshot the load
            # at its SSA position so a deferred consumer sees the old value.
            data = self.buffer(key)
            with self.loop(prod(shape)) as lane:
                self.b.write(data[lane], get(lane))
        elif identity:
            self.direct_reads[id(self.values[key])] = buf
        if (self.chain and mask is None and p.pure and p.pointer < self.first_output
                and p.ty == "f16" == self.types_gm[p.pointer]):
            self.chain.remember(self.values[key], p, buf)

    def stream_store(self, p, value, size):
        """Drain an aligned output tile before reusing its UB storage.

        This is legal only for a write-only parameter. Prove contiguous
        spans for every program and reject overlapping intervals across
        all store instructions before any schedule can be launched.
        """
        target = p.pointer
        width = _ELEMENT_BYTES[p.ty]
        require(p.ty == self.types_gm[target], "streamed store needs its native word type")
        require(
            p.pure and p.shape == value.shape and target is not None and target >= self.first_output
            and size * width % 32 == 0, "invalid streamed store")
        require(self.grid * size <= 1 << 20, "streamed output proof too large")
        allocated = prod(self.shapes[target])
        old = self.active
        split = False
        try:
            for block in range(self.grid):
                self.active = block
                spans = _stream_ranges(p.get, value.shape, width, allocated)
                split |= len(spans) > 1
                taken = self.claims["stream", target]
                for positions in spans:
                    require(taken.isdisjoint(positions), "overlapping streamed outputs")
                    taken.update(positions)
                    self.written[target, block].update(positions)
        finally:
            self.active = old
        self.write_targets.add(target)
        self.streamed.add(target)
        token = (p.ty, size)
        if self.chain:
            require(self.chain.output is not None and self.chain.narrowed is value, "expected a direct dot chain store")
            scratch = self.chain.output
        else:
            if token not in self.staging:
                self.staging[token] = self.reserve(size, p.ty)
            scratch = self.staging[token]
            with self.loop(size, "drain") as i:
                self.b.write(scratch[i], value.item(i))
        self.link("S", "MTE3")
        if split:
            # Use the same row boundaries for every program. A contiguous
            # tile can also be split when every row starts at a DMA boundary.
            columns = value.shape[1]
            for offset in range(0, size, columns):
                self.b.copy(self.gm[target].rows(p.get(offset), columns), scratch.rows(offset, columns))
        else:
            self.b.copy(self.gm[target].rows(p.get(0), size), scratch)
        self.link("MTE3", "S")

    def store_tile(self, args, guard=None):
        p, value = args[:2]
        mask = args[2] if len(args) == 3 else None
        size = prod(value.shape)
        require(value.ty == p.ty, "stored value type mismatch")
        if self.stream_output:
            require(mask is None and guard is None, "predicated streamed store")
            return self.stream_store(p, value, size)
        if guard is not None and p.pointer >= self.first_output + self.inouts:
            raise PartialWrite("branch store needs a preserved output")
        self.footprint(p, mask, size, writing=True)
        if self.checked is not None:
            self.checked.regular.add(p.pointer)
        per = self.pitches.get(p.pointer, prod(self.shapes[p.pointer]))
        dest = self.word_view(p)
        with self.loop(size) as i:
            index = p.get(i) if self.serial_grid else p.get(i) - self.pid * per

            def write(predicate):
                data = value.item(i)
                if predicate is not None:
                    previous = self.b.read(self.unique("prior"), dest[index])
                    data = select(predicate, data, previous)
                self.b.write(dest[index], data)

            if mask is None:
                write(guard)
            elif mask.pure:
                with self.b.if_(mask.get(i)):
                    write(guard)
            else:
                pred = mask.item(i)
                write(pred if guard is None else make("and", pred, guard))

    def atomic(self, op, args, key):
        p, value = args[:2]
        attrs = op["attrs"]
        # One physical AIV owns the entire atomic destination. This
        # serial order also covers CTA-local atomics, never system scope.
        require(attrs["scope"] in ("gpu", "cta") and attrs["semantics"] in ("relaxed", "acquire", "release", "acq_rel"),
                "unsupported atomic scope")
        cas = op["name"] == "tt.atomic_cas"
        mask = args[2] if len(args) == 3 and not cas else None
        n = prod(p.shape)
        require(value.ty == p.ty and value.shape == p.shape, "atomic data shape or type mismatch")
        direct = p.pure and not (self.checked is not None and "guard" in op)
        if direct:
            self.footprint(p, mask, n, writing=True, atomic=True)
        else:
            require(self.first_output <= p.pointer < self.first_output + self.inouts,
                    "indirect atomic target must be an inout")
            extent, pattern = self.prove_indirect(op, p, 3 if cas else 2)
            self.write_targets.add(p.pointer)
        if self.checked is not None:
            self.checked.regular.add(p.pointer)
        target = self.word_view(p)
        result = self.buffer(key)

        def apply(old, val, lane):
            if cas:
                return select(old == val, args[2].item(lane), old)
            if attrs["kind"] in ("exch", "xchg"):
                return val
            kind = {
                "add": "arith.addi", "fadd": "arith.addf", "max": "arith.maxsi", "min": "arith.minsi", "or":
                "arith.ori", "xor": "arith.xori", "and": "arith.andi"
            }.get(attrs["kind"])
            require(kind is not None, "unknown atomic reduction")
            return self.scalar.apply(kind, {}, [old, val], p.ty)

        with self.loop(n) as i:
            pred = mask.item(i) if mask is not None else const(True, "bool")
            pred = self.guard(op, pred)
            val = value.item(i)
            if direct:
                index = p.get(i) if mask is None or not mask.pure else select(mask.item(i), p.get(i), 0)
                old = self.b.read(self.unique("old"), target[index])
                self.b.write(result[i], old)
                self.b.write(target[index], select(pred, apply(old, val, i), old))
            else:
                prior = self.scalar.save(_zero(p.ty))
                pos = self.scalar.save(p.get(i))
                if self.checked is not None:
                    self.checked.check(pos, pred, extent)
                with self.loop(extent // pattern[0], "element") as page:
                    j = self.candidate(pattern, i, page)
                    match = make("and", pred, pos == cast(j, pos.dtype))
                    old = self.b.read(self.unique("old"), target[j])
                    self.b.assign(prior, select(match, old, prior))
                    self.b.write(target[j], select(match, apply(old, val, i), old))
                self.b.write(result[i], prior)

    def dot_tile(self, args, key):
        """Evaluate an unstaged Triton dot with its original accumulator.

        Explicit L1/L0/Cube schedules are consumed by Importer instead. This
        AIV path also covers transposed and masked indices and mixed epilogues.
        """
        from .bf16 import decode

        a, b, acc = args
        require(2 <= len(a.shape) == len(b.shape) <= 3 and a.shape[:-2] == b.shape[:-2], "incompatible dot ranks")
        m, k = a.shape[-2:]
        other_k, n = b.shape[-2:]
        shape = a.shape[:-2] + (m, n)
        require(k == other_k and shape == acc.shape == shape_of(self.types[key]), "invalid dot dimensions")
        ty = dtype(self.types[key])
        if self.producers[key]["attrs"].get("f64_result"):
            from .binary64 import Binary64
            require(a.ty == b.ty == acc.ty == ty == "i64", "invalid binary64 dot storage")
            # AIV has no native double accumulator. Keep the original 64-bit
            # words through every K step and round each fused operation once.
            fp = Binary64(self.scalar)
            result = self.buffer(key)
            with self.loop(prod(shape), "output") as idx:
                total = self.scalar.save(acc.item(idx))
                with self.loop(k, "k") as step:
                    x = a.item((idx // n) * k + step)
                    y = b.item((idx // (m * n) * k + step) * n + idx % n)
                    self.b.assign(total, fp.fma(fp.parts(x), fp.parts(y), fp.parts(total)))
                self.b.write(result[idx], total)
            return
        require(
            a.ty == b.ty and acc.ty == ty and ((a.ty in ("f32", "f16", "i16") and ty == "f32") or
                                               (a.ty == "i8" and ty == "i32") or (a.ty == ty == "f16")),
            "unsupported dot argument types")
        # A half-result dot rounds on the dot boundary, not after every
        # scalar product. The incoming half accumulator is exact in FP32.
        accum_type = "f32" if ty == "f16" else ty

        def extend(value):
            return decode(self.scalar, value) if value.dtype == "i16" else cast(value, accum_type)

        # FP32 row accumulation follows the original K order. Preserve
        # masked inputs and arbitrary views by snapshotting the RHS once,
        # then use vector-scalar products instead of N scalar loads per K.
        if (len(shape) == 2 and ty == "f32" and a.ty in ("f16", "f32", "i16") and n % 8 == 0 and m * k * n >= 4096
                and k * n <= 8192):
            reuse = self.chain is not None and self.chain.count > 0
            if self.chain:
                result, matrix, product, source, delta = self.chain.prepare(self, key, b, acc)
            else:
                result = self.buffer(key)
                matrix = self.reserve(k * n, "f32")
                product = self.reserve(n, "f32")
                with self.loop(k * n, "rhs") as i:
                    self.b.write(matrix[i], extend(b.item(i)))
            seed = self.producers[key]["inputs"][2]
            initializer = self.producers.get(seed, {})
            zero = (initializer.get("name") == "arith.constant" and initializer["attrs"].get("value") == 0.0
                    and copysign(1.0, initializer["attrs"]["value"]) == 1.0)
            if not zero and not reuse:
                with self.loop(m * n, "init") as i:
                    self.b.write(result[i], acc.item(i))
            # A serial program repeats the same static pair of event
            # sites for each logical PID. Reserve one generation per dot
            # in the body so a channel can never reuse an earlier signal.
            offset = None
            if self.serial_grid:
                offset = self.pid * sum(op["name"] == "tt.dot" for op in self.main)
            self.events.link("S", "V", offset=offset)
            if self.chain:
                self.chain.gather(self.b, source, delta)
            if zero:
                self.b.vec("fill", result, 0.0)
                self.b.barrier("pipe", "V")
            group = self.chain.group if self.chain else 1
            # Different rows never share accumulator elements. For long
            # chains issue their independent multiplications together, then
            # their additions. Each row still consumes K in original order.
            with self.loop(m // group, "row") as row:
                with self.loop(k, "inner") as step:
                    for part in range(group):
                        i = row if group == 1 else row * group + part
                        tmp = product if group == 1 else product.rows(part * n, n)
                        multiplier = extend(a.item(i * k + step))
                        self.b.vec("mul", tmp, matrix.rows(step * n, n), multiplier)
                    self.b.barrier("pipe", "V")
                    for part in range(group):
                        i = row if group == 1 else row * group + part
                        dst = result.rows(i * n, n)
                        tmp = product if group == 1 else product.rows(part * n, n)
                        self.b.vec("add", dst, dst, tmp)
                    self.b.barrier("pipe", "V")
            self.events.link("V", "S", offset=offset)
            return

        require(self.chain is None, "expected a vector dot")
        result = self.buffer(key)
        with self.loop(prod(shape), "output") as idx:
            total = self.scalar.save(cast(acc.item(idx), accum_type))
            with self.loop(k, "k") as step:
                x = extend(a.item((idx // n) * k + step))
                y = extend(b.item((idx // (m * n) * k + step) * n + idx % n))
                update = self.scalar.apply("arith.addi" if ty == "i32" else "arith.addf", {}, [total, x * y],
                                           accum_type)
                self.b.assign(total, update)
            self.b.write(result[idx], cast(total, ty))

    def row_product(self, op, args, key):
        """Defer a broadcast vector times a contiguous matrix until its reduction."""
        shape = shape_of(self.types[key])
        if (self.serial_grid or len(shape) != 2 or shape[0] < 2 or shape[1] % 8
                or any(a.ty != "f32" or a.shape != shape for a in args)):
            return False
        users = [o for o in self.g["ops"] if key in o["inputs"]]
        if len(users) != 1 or users[0]["name"] != "tt.reduce" or users[0]["inputs"] != [key]:
            return False
        reduce = users[0]
        if len(reduce["regions"]) != 1:
            return False
        rid, = reduce["regions"]
        body = self.body[rid]
        if ([o["name"] for o in body] != ["arith.addf", "tt.reduce.return"]
                or body[0]["inputs"] != self.g["blocks"][rid] or body[1]["inputs"] != body[0]["outputs"]):
            return False
        if reduce["attrs"]["axis"] == 1:
            # The reduction reads the product exactly once in lane order.
            # Preserve the FP32 product at the scalar SSA boundary.
            def product(j):
                return self.scalar.save(args[0].item(j) * args[1].item(j))

            self.values[key] = Value(shape, "f32", product)
            return True
        if reduce["attrs"]["axis"] != 0:
            return False
        for i in (0, 1):
            broadcast = self.producers.get(op["inputs"][i])
            matrix = self.direct_reads.get(id(args[1 - i]))
            if matrix is None or not broadcast or broadcast["name"] != "tt.broadcast":
                continue
            column = self.values[broadcast["inputs"][0]]
            if column.shape != (shape[0], 1):
                continue
            self.values[key] = Value(shape, "f32", lambda j: args[0].item(j) * args[1].item(j))
            self.products[key] = column, matrix
            return True
        return False

    def sum_product(self, op, key, shape):
        """Reduce an FP32 product using vector multiply and add in K order.

        No conversion to HF32 or FP16. Every column vector equals a proven
        contiguous read from the original table. A scalar factor multiplies
        that row, then the next reduction step reuses the accumulator.
        """
        k, n = shape
        column, matrix = self.products[op["inputs"][0]]
        rid, = op["regions"]
        require(rid not in self.regions and dtype(self.types[key]) == "f32", "invalid FP32 reduction")
        self.regions.add(rid)
        acc = self.buffer(key)
        product = self.reserve(n, "f32")
        self.link("MTE2", "V")
        self.b.vec("mul", acc, matrix.rows(0, n), column.item(0))
        self.b.barrier("pipe", "V")
        with self.b.for_(self.unique("k"), 1, k) as row:
            self.b.vec("mul", product, matrix.rows(row * n, n), column.item(row))
            self.b.barrier("pipe", "V")
            self.b.vec("add", acc, acc, product)
            self.b.barrier("pipe", "V")
        self.link("V", "S")

    def collective(self, op, args, keys):
        shape = args[0].shape
        require(all(a.shape == shape for a in args), "combiner operand shape mismatch")
        axis = op["attrs"]["axis"]
        require(0 <= axis < len(shape), "collective axis outside rank")
        scan = op["name"] == "tt.scan"
        result_shape = shape[:axis] + shape[axis + 1:]
        require(all(shape_of(self.types[k]) == (shape if scan else result_shape) for k in keys),
                "combiner result shape mismatch")
        if len(keys) == 1 and op["inputs"][0] in self.products:
            return self.sum_product(op, keys[0], shape)
        # Combiners may close over scalar constants from the parent
        # function (e.g. +/-inf and NaN in logcumsumexp).
        region, = op["regions"]
        needed = {key for stmt in self.body[region] for key in stmt["inputs"]}
        captured = {
            key: self.values[key].item(0)
            for key in sorted(needed.intersection(self.values))
            if isinstance(self.values[key], Value) and not self.values[key].shape and self.values[key].pointer is None
        }
        buffers = [self.buffer(k) for k in keys]
        pitch = prod(shape[axis + 1:])
        width = shape[axis]
        with self.loop(prod(result_shape), "row") as row:
            state = [self.scalar.save(_zero(a.ty)) for a in args]
            with self.loop(width, "axis") as j:
                logical = width - 1 - j if op["attrs"].get("reverse") else j
                index = (row // pitch * width + logical) * pitch + row % pitch
                env = captured | {key: arg.item(index) for key, arg in zip(op["inputs"], args)}
                self.combine(op, env, state, j)
                if scan:
                    for buf, x in zip(buffers, state):
                        self.b.write(buf[index], cast(x, buf.dtype))
            if not scan:
                for buf, x in zip(buffers, state):
                    self.b.write(buf[row], cast(x, buf.dtype))

    def lookup(self, src, indices, axis, key):
        """Select a runtime lane from a small, statically addressed row.

        Hoist the row reads above the index loop. Each lookup is a binary
        mux on the index bits. Intermediate bindings bound expression size.
        There are no payload-dependent memory operands.
        """
        width, count = src.shape[axis], indices.shape[axis]
        pitch = prod(src.shape[axis + 1:])
        dst = self.buffer(key)
        with self.loop(prod(src.shape) // width, "row") as row:
            first = row // pitch * width * pitch + row % pitch
            out = row // pitch * count * pitch + row % pitch
            values = [self.scalar.save(src.item(first + k * pitch)) for k in range(width)]
            with self.loop(count, "column") as col:
                at = out + col * pitch
                index = self.scalar.save(indices.item(at))
                self.b.write(dst[at], cast(self.select_word(values, index, src.ty), dst.dtype))

    def gather(self, src, indices, axis, key):
        shape = indices.shape
        require(
            shape == shape_of(self.types[key]) and len(shape) == len(src.shape)
            and all(i == axis or n == src.shape[i] for i, n in enumerate(shape)), "invalid gather dimensions")
        require(0 <= axis < len(shape) and indices.ty in ("i32", "i64"), "invalid gather axis or index type")
        width = src.shape[axis]
        pitch = prod(shape[axis + 1:])
        # A static permutation (for example a bitonic sorting network) has a
        # known, checked UB footprint. Read the partner in O(1) per element.
        direct = indices.pure and self.grid * prod(shape) <= 1 << 20
        if direct:
            previous = self.active
            try:
                for block in range(self.grid):
                    self.active = block
                    if not all(0 <= indices.get(i) < width for i in range(prod(shape))):
                        direct = False
                        break
            finally:
                self.active = previous

        def location(i):
            return (i // (pitch * shape[axis])) * (width * pitch) + i % pitch

        if not direct and 16 <= width <= 256 and prod(shape) * width >= 4096:
            return self.lookup(src, indices, axis, key)
        if direct and not self.inouts:
            # Address composition needs no intermediate copy for an immutable
            # source. Never move a read across an atomic modification.
            self.values[key] = Value(shape, src.ty, lambda i: src.item(location(i) + indices.item(i) * pitch))
            return
        dst = self.buffer(key)
        with self.loop(prod(shape)) as i:
            index = indices.item(i)
            base = location(i)
            if direct:
                # Keep the verified partner address, but take a snapshot
                # before a later store can modify an inout source.
                self.b.write(dst[i], cast(src.item(base + index * pitch), dst.dtype))
                return
            value = self.scalar.save(_zero(src.ty))
            with self.loop(width, "column") as j:
                x = src.item(base + j * pitch)
                self.b.assign(value, select(j == index, x, value))
            self.b.write(dst[i], cast(value, dst.dtype))

    def sort_values(self, src, attrs, key):
        """Full-width bitonic stages. Partners are statically in-range within each row."""
        axis = attrs["axis"] % len(src.shape)
        n = src.shape[-1]
        require(axis == len(src.shape) - 1 and n & (n - 1) == 0, "expected power-of-two minor sort")
        dest = self.buffer(key)
        with self.loop(prod(src.shape)) as i:
            self.b.write(dest[i], src.item(i))
        descending = attrs["descending"]
        for depth in range(1, n.bit_length()):
            for shift in reversed(range(depth)):
                step = 1 << shift
                with self.loop(prod(src.shape) // 2, "pair") as j:
                    first = (j // step) * (2 * step) + j % step
                    second = first + step
                    a = self.b.read(self.unique("a"), dest[first])
                    b = self.b.read(self.unique("b"), dest[second])
                    left_first = first.bit_and(1 << depth) == 0 if (1 << depth) < n else const(True, "bool")
                    if descending:
                        left_first = make("not", left_first)
                    greater = a > b
                    less = a < b
                    if src.ty in ("f16", "bf16", "f32"):
                        gt_nan = make("and", self.scalar.is_nan(a), ~self.scalar.is_nan(b))
                        lt_nan = make("and", ~self.scalar.is_nan(a), self.scalar.is_nan(b))
                        greater = make("or", greater, gt_nan)
                        less = make("or", less, lt_nan)
                    swap = self.scalar.save(select(left_first, greater, less))
                    self.b.write(dest[first], select(swap, b, a))
                    self.b.write(dest[second], select(swap, a, b))

    def histogram(self, args, key):
        bins, = shape_of(self.types[key])
        values = args[0]
        require(len(args) in (1, 2) and values.ty in ("i32", "i16", "i8", "i64"), "invalid histogram")
        dst = self.buffer(key)
        # For very short input vectors, read each lane once and retain it
        # across the loop over bins. All accesses still use static indices.
        # This bounds the number of footprint checks for byte-radix passes.
        if bins >= 64 and prod(values.shape) <= 8:
            words = []
            for lane in range(prod(values.shape)):
                offset = const(lane, "i32")
                value = self.scalar.save(values.item(offset))
                enabled = self.scalar.save(args[1].item(offset)) if len(args) == 2 else None
                words.append((value, enabled))
            with self.loop(bins, "bin") as j:
                total = const(0, "i32")
                for value, enabled in words:
                    match = value == j
                    if enabled is not None:
                        match = make("and", match, enabled)
                    total = total + match.cast("i32")
                self.b.write(dst[j], total)
            return
        with self.loop(bins, "bin") as j:
            acc = self.scalar.save(const(0, "i32"))
            with self.loop(prod(values.shape)) as i:
                match = values.item(i) == j
                if len(args) == 2:
                    match = make("and", match, args[1].item(i))
                self.b.assign(acc, acc + match.cast("i32"))
            self.b.write(dst[j], acc)

    def tabulate(self, value):
        """Evaluate a shared, payload-free coordinate DAG once per lane.

        Long chains of selects (e.g. rank unranking) can have exponentially
        many paths even for an eight-lane result. Use a small exact lookup
        table for the symbolic loop. No address may depend on a runtime
        observation of input data.
        """
        width = prod(value.shape)
        entries = []

        def lookup(index):
            if not entries:
                old = self.active
                try:
                    for block in range(self.grid):
                        self.active = block
                        for j in range(width):
                            n = value.get(j)
                            require(type(n) in (int, bool), "expected concrete coordinate")
                            entries.append(n)
                finally:
                    self.active = old
            lane = self.active * width + index

            def interval(lo, hi):
                if hi == lo + 1 or all(entries[i] == entries[lo] for i in range(lo + 1, hi)):
                    return const(entries[lo], value.ty)
                mid = (lo + hi) // 2
                return select(lane < mid, interval(lo, mid), interval(mid, hi))

            if type(lane) is int:
                require(0 <= lane < len(entries), "constant table coordinate out of bounds")
                return entries[lane]
            return interval(0, len(entries))

        return Value(value.shape, value.ty, lookup, True)

    def index_value(self, op, args, key, shape):
        if key not in self.coordinates and op["name"] in ("arith.muli", "arith.addi", "arith.subi"):
            if dtype(self.types[key]) == "i32":
                return None
        # A device base plus static lane coordinates can feed a checked
        # full-page lookup. Defer the last addition rather than writing a
        # full tensor of offsets to UB just to check the origin once.
        if (key in self.coordinates and self.checked is not None and prod(shape) >= 256 and op["name"] == "arith.addi"
                and sum(v.pure for v in args) == 1 and dtype(self.types[key]) == "i32"
                and all(v.shape == shape for v in args) and all(v.ty == "i32" and v.pointer is None for v in args)):

            def at(i):
                return self.scalar.apply("arith.addi", {}, [a.item(i) for a in args], "i32")

            return Value(shape, "i32", at)
        value = index_math(op, args, shape, self.types[key])
        if value is None or not value.pure:
            return value
        if (value.pointer is None and value.ty in ("i64", "i32", "bool") and self.index_cost[key] >= 512
                and prod(shape) * self.grid <= 128):
            return self.tabulate(value)
        if shape:
            from functools import lru_cache

            @lru_cache(maxsize=min(128, prod(shape)))
            def concrete(program, index):
                # The caller already set this program on the tensor builder.
                return value.get(index)

            def element_at(index):
                if type(self.active) is int and type(index) is int:
                    return concrete(self.active, index)
                return value.get(index)

            return Value(shape, value.ty, element_at, True, value.pointer)
        # An SSA scalar has one coordinate per logical program. Proving
        # each lane of nested selects must not expand the same expression
        # exponentially. Never share a concrete result with another PID
        # or the symbolic program used by the emitted loop.
        previous, cached = object(), None

        def scalar_at(_):
            nonlocal previous, cached
            if previous is not self.active:
                cached = value.get(0)
                previous = self.active
            return cached

        return Value((), value.ty, scalar_at, True, value.pointer)

    def simple(self, op, args, key):
        name = op["name"]
        if (self.chain and name == "arith.truncf" and len(args) == 1 and dtype(self.types[key]) == "f16"
                and shape_of(self.types[key]) == args[0].shape):
            self.chain.narrow(self, key, args[0])
            return
        if (name == "arith.extf" and len(args) == 1 and args[0].ty == "f16" and len(args[0].shape) == 2
                and prod(args[0].shape) % 16 == 0 and self.types[key].endswith("xf32>")
                and shape_of(self.types[key]) == args[0].shape and id(args[0]) in self.direct_reads
                and not self.serial_grid):
            # Only full, proven row-major reads can be converted with one
            # vector instruction. A masked tail retains scalar semantics.
            src = self.direct_reads[id(args[0])]
            dst = self.buffer(key)
            self.link("MTE2", "V")
            self.b.vec("cast", dst, src, rounding="rint")
            self.b.barrier("pipe", "V")
            self.link("V", "S")
            self.direct_reads[id(self.values[key])] = dst
            return
        if (name == "arith.extf" and len(args) == 1 and args[0].ty == "f16" and dtype(self.types[key]) == "f32"
                and shape_of(self.types[key]) == args[0].shape and prod(args[0].shape) >= 256):
            # Widen immutable SSA values at the consuming lane. Inout loads
            # are already snapshotted, so this cannot move an input read
            # beyond a store. Avoid a second full-width temporary in UB.
            self.values[key] = Value(args[0].shape, "f32", lambda i: cast(args[0].item(i), "f32"))
            return
        if name == "arith.mulf" and self.row_product(op, args, key):
            return
        ty = self.types[key]
        shape = shape_of(ty)
        value = self.index_value(op, args, key, shape)
        if value is not None:
            self.values[key] = value
            return
        buf = self.buffer(key)
        with self.loop(prod(shape)) as i:
            items = [a.item(broadcast_index(i, shape, a.shape)) for a in args]
            result = self.scalar.apply(name, op["attrs"], items, dtype(ty))
            require(result.dtype == dtype(ty), "scalar result type mismatch")
            self.b.write(buf[i], cast(result, buf.dtype))

    def groups(self):
        """Partition at data movement, control flow or an iteration-space change."""
        chunk = []
        shape = None
        for op in self.main:
            pure_map = (op["name"].startswith(("arith.", "math.")) and op["name"] != "arith.constant"
                        and len(op["outputs"]) == 1 and not op["regions"])
            current = shape_of(self.types[op["outputs"][0]]) if pure_map else None
            if chunk and (not pure_map or shape != current):
                yield chunk
                chunk = []
            if not pure_map:
                yield [op]
            else:
                chunk.append(op)
                shape = current
        if chunk:
            yield chunk

    def fused_map(self, ops, live):
        """Keep same-index intermediates scalar, materializing only live-outs."""
        shape = shape_of(self.types[ops[0]["outputs"][0]])
        # Preserve maxnum(dot, dot * zero) including NaN and infinite
        # operands. A hardware ReLU would have different edge semantics.
        if (len(ops) == 2 and prod(shape) >= 256 and ops[0]["name"] == "arith.mulf"
                and ops[1]["name"] == "arith.maxnumf" and ops[0]["outputs"][0] not in live
                and ops[1]["inputs"] == [ops[0]["inputs"][0], ops[0]["outputs"][0]]):
            x, factor = ops[0]["inputs"]
            if (self.producers.get(x, {}).get("name") == "tt.dot"
                    and self.producers.get(factor, {}).get("name") == "arith.constant"
                    and all(self.values[k].ty == "f32" and self.values[k].shape == shape for k in (x, factor))):

                def maximum(i):
                    item = self.values[x].item(i)
                    other = item * self.values[factor].item(i)
                    return self.scalar.apply("arith.maxnumf", {}, [item, other], "f32")

                self.values[ops[1]["outputs"][0]] = Value(shape, "f32", maximum)
                return
        pending = []
        for op in ops:
            key, = op["outputs"]
            expr = None
            if all(k in self.values for k in op["inputs"]):
                args = [self.values[k] for k in op["inputs"]]
                expr = self.index_value(op, args, key, shape)
            if expr is None:
                pending.append(op)
            else:
                self.values[key] = expr
        if not pending:
            return
        dest = {k: self.buffer(k) for op in pending for k in op["outputs"] if k in live}
        with self.loop(prod(shape), "map") as i:
            env = {}
            for op in pending:
                key, = op["outputs"]
                for k in op["inputs"]:
                    if k not in env:
                        val = self.values[k]
                        env[k] = val.item(broadcast_index(i, shape, val.shape))
                items = [env[k] for k in op["inputs"]]
                ty = dtype(self.types[key])
                value = self.scalar.apply(op["name"], op["attrs"], items, ty)
                require(value.dtype == ty, "fused scalar result type mismatch")
                env[key] = self.scalar.save(value)
                if key in dest:
                    buf = dest[key]
                    self.b.write(buf[i], cast(env[key], buf.dtype))

    def slice(self, op, args, key):
        name = op["name"]
        shape = shape_of(self.types[key])
        if name in ("tensor.extract", "tensor.extract_slice"):
            src, *indices = args
            attrs = op["attrs"]
            if name == "tensor.extract":
                attrs = dict(sizes=(1, ) * len(src.shape), strides=(1, ) * len(src.shape))
            spec = Slice.create(src.shape, attrs, indices)
            require(prod(shape) == spec.elements(), "incorrect extracted shape")
            spec.check_grid(self)
            self.values[key] = src.view(shape, spec.index)
        else:
            part, base, *indices = args
            spec = Slice.create(base.shape, op["attrs"], indices)
            require(prod(part.shape) == spec.elements() and base.shape == shape, "invalid slice insert")
            spec.check_grid(self)
            buf = self.buffer(key)
            with self.loop(prod(shape)) as i:
                self.b.write(buf[i], cast(base.item(i), buf.dtype))
            with self.loop(prod(part.shape)) as i:
                self.b.write(buf[spec.index(i)], cast(part.item(i), buf.dtype))

    def retire_views(self, parent):
        """End an assembled UB version after the last use of its subviews.

        tensor values keep their original read closures. The next group of
        writes gets fresh storage and must independently prove coverage.
        """
        pending = [
            k for k, (base, _) in self.views.items()
            if base == parent and self.last_reference.get(k, -1) >= self.position
        ]
        require(not pending, "cannot overwrite an active UB view")
        self.arenas.pop(parent)
        for block in range(self.grid):
            self.claims.pop((parent, block), None)
        self.consumed.discard(parent)

    def subview(self, args, attrs, key):
        parent, *coords = args
        require(parent not in self.views and parent in self.slots, "expected an allocated UB parent")
        shape, ty, payload = self.slots[parent]
        if "width" in attrs:
            attrs = dict(sizes=(attrs["width"], ), strides=(attrs["stride"], ))
        spec = Slice.create(shape, attrs, coords)
        require(
            self.types[key].endswith(f", {ty}, ub>")
            and tuple(map(int, self.types[key].split("[")[1].split("]")[0].split(","))) == spec.shape,
            "tile type inconsistent with the physical subview")
        spec.check_grid(self)
        if parent in self.arenas and parent in self.consumed and key in self.view_writers and payload is None:
            self.retire_views(parent)
        if parent not in self.arenas:
            arena = self.reserve(prod(shape), ty)
            self.arenas[parent] = arena
            if payload is not None:
                with self.loop(prod(shape)) as i:
                    self.b.write(arena[i], payload.item(i))
        self.views[key] = (parent, spec)
        self.slots[key] = (spec.shape, ty, payload.view(spec.shape, spec.index) if payload is not None else None)
        self.values[key] = key

    def bind_slot(self, source, slot):
        axes, ty, old = self.slots[slot]
        require((old is None or slot in self.consumed and slot not in self.views) and axes == source.shape
                and ty == source.ty, "invalid staged tensor")
        self.consumed.discard(slot)
        if slot in self.views:
            parent, spec = self.views[slot]
            arena = self.arenas[parent]
            active = self.active
            try:
                for block in range(self.grid):
                    self.active = block
                    touched = {spec.index(i) for i in range(spec.elements())}
                    positions = self.claims[parent, block]
                    require(
                        len(touched) == spec.elements() and positions.isdisjoint(touched), "overlapping live UB views")
                    positions.update(touched)
            finally:
                self.active = active
            with self.loop(spec.elements()) as i:
                self.b.write(arena[spec.index(i)], source.item(i))

            def read(i):
                return self.b.read(self.unique("slot"), arena[spec.index(i)])

            source = Value(axes, ty, read)
        else:
            if slot in self.arenas:
                self.retire_views(slot)
        self.slots[slot] = (axes, ty, source)

    def slot_value(self, slot, words=None):
        """Materialize a parent or read-only slice assembled from UB writes.

        Coverage is per physical lane and logical program. The same arena is
        used by every view. A missing lane on any program is an error, even
        if a different program would happen to fill the hole.
        """
        shape, ty, value = self.slots[slot]
        if value is not None:
            return value
        parent, spec = self.views.get(slot, (slot, None))
        if parent not in self.arenas:
            return None
        arena = self.arenas[parent]
        if words is not None:
            require(ty == "f32" and len(shape) == 1 and 0 < words <= shape[0], "invalid packed input extent")
        previous = self.active
        try:
            for block in range(self.grid):
                self.active = block
                available = self.claims[parent, block]
                if spec is None and words is None:
                    complete = len(available) == prod(shape)
                else:
                    count = words if words is not None else spec.elements()
                    complete = all((spec.index(i) if spec is not None else i) in available for i in range(count))
                require(complete, "read of uninitialized UB lanes")
        finally:
            self.active = previous

        def read(i):
            index = spec.index(i) if spec is not None else i
            return cast(self.b.read(self.unique("slot"), arena[index]), ty)

        return Value(shape, ty, read)

    def copy_tile(self, op, src, dst):
        """Lower full, typed DMA to/from a ranked UB slot.

        An AIV stages GM once. A local snapshot is required at the copy for
        mutable operands. A second copy to the same slot cannot invalidate
        values already returned by tile.to_tensor.
        """
        require(not op["attrs"].get("async"), "asynchronous DMA needs a verified event")
        if isinstance(src, Window):
            require(not src.dynamic, "dynamic block pointers require checked loads")
            src, _ = src.resolve(())
        if isinstance(dst, Window):
            require(not dst.dynamic, "dynamic block pointers require checked stores")
            dst, _ = dst.resolve(())
        if "guard" in op:
            # Data-dependent DMA needs a runtime protocol. Only scalar
            # program predicates and a private UB operand are legal here.
            ptr = dst if isinstance(src, str) else src
            require(self.values[op["guard"]].pure and isinstance(ptr, Value) and ptr.pure and ptr.pointer is not None,
                    "conditional DMA needs a static address and program predicate")
        if isinstance(src, str):
            require(src in self.slots, "unknown DMA source")
            data = self.slot_value(src)
            require(data is not None, "DMA reads an uninitialized slot")
            self.consumed.add(src)
            if isinstance(dst, str):
                self.bind_slot(data, dst)
            else:
                require(dst.shape == data.shape, "DMA destination shape mismatch")
                if not dst.pure:
                    if self.checked is None:
                        from .checked import NeedsRuntimeCheck
                        raise NeedsRuntimeCheck("indirect DMA needs checked ownership")
                    transfer = dict(op, inputs=list(reversed(op["inputs"])))
                    self.checked.store(transfer, [dst, data])
                else:
                    self.store_tile(self.program_mask(op, [dst, data], 2), self.guard(op))
        else:
            require(isinstance(dst, str) and dst in self.slots and src.pointer is not None, "expected GM to UB copy")
            shape, ty, _ = self.slots[dst]
            require(src.shape == shape and src.ty == ty, "DMA source type or shape mismatch")
            snapshot = self.reserve(prod(shape), ty)
            if src.pure:
                masked = self.program_mask(op, [src], 1)
                mask = masked[1] if len(masked) == 2 else None
                self.footprint(src, mask, prod(shape))
                buf = self.word_view(src)
                with self.loop(prod(shape)) as lane:
                    index = src.get(lane)
                    if mask is not None:
                        index = select(mask.get(lane), index, 0)
                    value = self.b.read(self.unique("copy"), buf[index])
                    self.b.write(snapshot[lane], value if mask is None else select(mask.get(lane), value, _zero(ty)))
            else:
                require(src.pointer < self.first_output + self.inouts, "invalid indexed DMA source")
                self.gather_to(dict(op, inputs=op["inputs"][:1]), [src], snapshot)

            def read(i):
                return self.b.read(self.unique("slot"), snapshot[i])

            self.bind_slot(Value(shape, ty, read), dst)

    def pack(self, op, args, keys):
        from .indexing import pack

        require(len(keys) == (2 if op["name"] == "tt.split" else 1), "invalid packing arity")
        for ordinal, key in enumerate(keys):
            self.values[key] = pack(op["name"], args, shape_of(self.types[key]), ordinal)

    def check_mixed_region(self, op):
        """A scalar recurrence may feed every lane, never the reverse."""
        name = op["name"]
        types = self.types

        def signature(keys):
            return [types[k] for k in keys]

        if name in ("scf.for", "scf.if"):
            count = 3 if name == "scf.for" else 1
            require(all(not shape_of(types[k]) for k in op["inputs"][:count]),
                    "expected a scalar branch or induction variable")
            results = signature(op["outputs"])
            if name == "scf.for":
                require(signature(op["inputs"][3:]) == results, "loop seed type mismatch")
            for child in op["regions"]:
                require(child is not None and self.body[child], "missing structured control block")
                if name == "scf.for":
                    params = self.g["blocks"][child]
                    require(signature(params) == ["i32", *results], "loop carried type mismatch")
                last = self.body[child][-1]
                require(last["name"] == "scf.yield" and signature(last["inputs"]) == results,
                        "loop or branch yield type mismatch")
        elif any(not shape_of(types[k]) for k in op["outputs"]):
            require(all(not shape_of(types[k]) for k in op["inputs"]), "tensor-to-scalar control flow")

    def control_tile(self, op):
        """Evaluate a pure lane-wise if/for or map region with simultaneous SSA yields."""
        keys = op["outputs"]
        require(keys, "an effectful region requires an explicit schedule")
        shapes = {shape_of(self.types[k]) for k in keys}
        mixed = len(shapes) > 1
        tensors = shapes - {()}
        require(len(tensors) <= 1, "heterogeneous tensor shapes in region results")
        shape = next(iter(tensors), ())
        if mixed:
            require(op["name"] in ("scf.for", "scf.if"), "mixed results require structured control")
            self.check_mixed_region(op)
        needed = set(op["inputs"])
        seen = set()
        blocks = list(op["regions"]) + list(op.get("cfg", ()))
        while blocks:
            child = blocks.pop()
            if child is None or child in seen:
                continue
            seen.add(child)
            for stmt in self.body[child]:
                require(
                    stmt["name"].startswith(("arith.", "math.", "cf.", "scf.")) or stmt["name"]
                    in ("tt.extern_elementwise", "tt.bitcast", "tt.splat", "tt.broadcast", "tt.clampf", "tt.mulhiui",
                        "tt.map_elementwise", "tt.map_elementwise.return", "tt.precise_divf", "tt.precise_sqrt"),
                    "control region is not a pure scalar map")
                if mixed:
                    self.check_mixed_region(stmt)
                needed.update(stmt["inputs"])
                blocks.extend(stmt["regions"])
                blocks.extend(stmt.get("cfg", ()))
        captured = {k: v for k, v in self.values.items() if k in needed}
        require(all(isinstance(v, Value) and v.pointer is None and v.shape in (shape, ()) for v in captured.values()),
                "non-lane-preserving region capture")
        dest = [self.buffer(k) for k in keys]
        previous = self.width
        self.width = prod(shape)
        try:
            with self.loop(self.width, "control") as lane:
                env = {k: v.item(lane) for k, v in captured.items()}
                self.statement(op, env)
                for buf, key in zip(dest, keys):
                    if mixed and not shape_of(self.types[key]):
                        # The recurrence is uniform. Materialize exactly once
                        # so the scalar UB allocation never uses a lane offset.
                        with self.b.if_(lane == 0):
                            self.b.write(buf[0], cast(env[key], buf.dtype))
                    else:
                        self.b.write(buf[lane], cast(env[key], buf.dtype))
        finally:
            self.width = previous

    def handle(self, op):
        name, attrs = op["name"], op["attrs"]
        keys = op["outputs"]
        key = keys[0] if keys else None
        ty = self.types.get(key, "")
        shape = shape_of(ty)
        args = [self.values[k] for k in op["inputs"]]
        if name in ("ttg.local_alloc", "tle.local_pointers", "agent.local_load", "agent.local_store",
                    "agent.local_add"):
            from .private import emit
            return emit(self, op, args, key)
        if name in ("tt.reduce", "tt.scan"):
            return self.collective(op, args, keys)
        if name in ("scf.for", "scf.if", "tt.map_elementwise"):
            return self.control_tile(op)
        require(not op["regions"], f"unhandled tensor region {name}")
        if name == "arith.constant":
            raw = attrs["value"]
            if type(raw) in (int, bool):
                self.values[key] = Value(shape, dtype(ty), lambda i: raw, True)
            else:
                x = self.scalar.literal(attrs, dtype(ty))
                self.values[key] = Value(shape, dtype(ty), lambda i: x)
        elif name in ("tt.get_program_id", "tt.get_num_programs"):
            axis = attrs.get("axis", 0)
            stride = prod(self.logical_grid[:axis])
            extent = self.logical_grid[axis]

            def grid_value(i):
                if name == "tt.get_num_programs":
                    return extent
                if stride == 1 and extent == self.grid:
                    return self.active
                return (self.active // stride) % extent

            self.values[key] = Value((), "i32", grid_value, True)
        elif name == "tt.make_range":
            require(shape == (attrs["end"] - attrs["start"], ), "range size changed")
            self.values[key] = Value(shape, dtype(ty), lambda i: attrs["start"] + i, True)
        elif name in ("tt.splat", "tt.expand_dims", "tt.broadcast", "tt.reshape", "tt.unsplat", "tt.trans"):
            self.values[key] = transform(name, attrs, args[0], shape)
            if self.chain and name == "tt.trans":
                self.chain.transpose(args[0], self.values[key], attrs)
        elif name == "tt.make_tensor_ptr":
            self.values[key] = Window.create(args, ty, attrs["order"])
        elif name == "tt.advance":
            self.values[key] = args[0].advance(args[1:])
        elif name == "tile.gm_offset":
            self.values[key] = gm_offset(args)
        elif name in ("tensor.extract_slice", "tensor.insert_slice", "tensor.extract"):
            self.slice(op, args, key)
        elif name == "tt.addptr" and not all(x.pure for x in args):
            from .indexing import indirect_address
            self.values[key] = indirect_address(*args, shape)
        elif name == "tt.load":
            args = self.resolve_window(op, args)
            if attrs.get("volatile"):
                self.reload(op, args, key)
            elif self.runtime_address(op, args, 1):
                self.indirect_load(op, args, key)
            else:
                self.load_tile(self.program_mask(op, args, 1), key)
        elif name == "tt.store":
            args = self.resolve_window(op, args, write=True)
            if self.runtime_address(op, args, 2):
                if self.checked is None:
                    from .checked import NeedsRuntimeCheck
                    raise NeedsRuntimeCheck("indirect store requires checked ownership")
                self.checked.store(op, args)
            else:
                # A guard fully folded into the verified static mask is
                # redundant. No read of unwritten destination lanes is legal
                # while proving complete, disjoint coverage across programs.
                masked = self.program_mask(op, args, 2)
                guard = None if masked is not args else self.guard(op)
                self.store_tile(masked, guard)
        elif name == "tt.assert":
            require(self.checked is not None and len(args) == 1 and not keys and args[0].ty == "bool",
                    "device assertion requires a checked boolean predicate")
            with self.loop(prod(args[0].shape), "check") as i:
                self.checked.trap_if(self.guard(op, make("not", args[0].item(i))))
        elif name == "agent.trap_if":
            require(
                self.checked is not None and attrs == {"trap_if": True} and len(args) == 1 and len(keys) == 1
                and ty == "i32" and args[0].ty == "i32" and not args[0].shape, "invalid conditional trap")
            self.checked.trap_if(self.guard(op, args[0].item(0) != 0))
            self.values[key] = Value((), "i32", lambda _: 0, True)
        elif name == "agent.loop_limit":
            require(self.checked is not None and len(args) == 1 and args[0].ty == "bool" and not args[0].shape,
                    "invalid trip-count check")
            self.checked.trip_limit(args[0].item(0))
        elif name == "hivm.hir.sync_block":
            # Only one participating program and no asynchronous operations
            # can cross this point. Multi-program rendezvous needs a real
            # cross-core protocol and must not become a local fence.
            require(not args and not keys and attrs == {"all_pipes": True} and self.grid == 1,
                    "cross-program synchronization requires a phase boundary")
        elif name == "gpu.barrier":
            # Scalar lowering serializes the logical CTA on one AIV.
            require(not args and not keys, "invalid program barrier")
            # Each load is already fenced MTE2 -> S, and stores are fenced
            # S -> MTE3. All remaining operations execute in program order.
            # dav-2201 does not accept a PIPE_S barrier instruction.
        elif name in ("tt.atomic_rmw", "tt.atomic_cas"):
            self.atomic(op, args, key)
        elif name == "tile.alloc":
            alloc = re.fullmatch(r"!tile\.buf<\[([0-9, ]+)\], (\w+), ub>", ty)
            require(alloc, "only UB staging for irregular tiles")
            self.slots[key] = (tuple(map(int, alloc[1].split(","))), dtype(alloc[2]), None)
            self.values[key] = key
        elif name == "tile.subview":
            self.subview(args, attrs, key)
        elif name == "tile.copy":
            self.copy_tile(op, *args)
        elif name == "tile.store_tensor":
            self.bind_slot(*args)
        elif name == "tile.to_tensor":
            axes, tag, _ = self.slots[args[0]]
            value = self.slot_value(args[0], self.unpack_words.get(key))
            require((value is not None or key in self.destinations) and axes == shape and tag == dtype(ty),
                    "invalid tile value")
            self.values[key] = value
            self.consumed.add(args[0])
            if args[0] in self.views:
                # A read through a subview also consumes the parent version.
                # retire_views still checks liveness before the next DMA.
                self.consumed.add(self.views[args[0]][0])
        elif name == "tt.dot":
            self.dot_tile(args, key)
        elif name == "tt.gather":
            self.gather(*args, attrs["axis"], key)
        elif name == "hivm.hir.custom":
            from .packed import custom
            custom(self, op, args)
        elif name == "ascend.sort":
            self.sort_values(*args, attrs, key)
        elif name == "tt.histogram":
            self.histogram(args, key)
        elif name in ("tt.join", "tt.split", "tt.cat"):
            self.pack(op, args, keys)
        elif name == "tt.return":
            require(not args and op is self.main[-1], "unexpected return")
        else:
            require(len(keys) == 1, "unexpected operation arity")
            self.simple(op, args, key)

    def program(self):
        from .checked import NeedsRuntimeCheck
        groups = list(self.groups())
        remaining = {k for blk, ops in self.body.items() if blk != self.g["entry"] for op in ops for k in op["inputs"]}
        remaining.update(op["guard"] for op in self.main if "guard" in op)
        live_out = []
        for group in reversed(groups):
            live_out.append({k for op in group for k in op["outputs"] if k in remaining})
            remaining.update(k for op in group for k in op["inputs"])
        positions = {id(op): i for i, op in enumerate(self.main)}
        for group, live in zip(groups, reversed(live_out)):
            self.position = positions[id(group[0])]
            start = len(self.b.body)
            op = group[0]
            try:
                if len(group) == 1:
                    self.handle(op)
                else:
                    self.fused_map(group, live)
            except (PartialWrite, NeedsRuntimeCheck):
                raise
            except (KeyError, TypeError, ValueError, IndexError, AttributeError, ArithmeticError) as e:
                raise Unsupported(f"line {op['line']} {op['name']}: {e}") from e
            for op in group:
                self.trace.append(
                    dict(line=op["line"], op=op["name"], inputs=op["inputs"], values=op["outputs"],
                         schedule_sites=list(range(start, len(self.b.body)))))
                if "guard" in op:
                    self.trace[-1]["guard"] = op["guard"]

    def run(self):
        require(self.main and self.main[-1]["name"] == "tt.return", "missing return")
        with self.b.role("AIV") as role:
            self.pid = self.active = role.block
            for i in range(len(self.args)):
                if i < self.first_output + self.inouts:
                    self.transfer(i, True)
            if self.first_output + self.inouts:
                self.link("MTE2", "S")
            if self.checked is not None:
                self.checked.begin()
            if self.serial_grid:
                with self.b.for_(self.unique("program"), 0, self.grid) as logical:
                    self.pid = self.active = logical
                    self.program()
                self.pid = self.active = role.block
                for row in self.trace:
                    row["serial_programs"] = self.grid
            else:
                self.program()
            if self.preserve:
                for row in self.trace:
                    row["preserve_unwritten"] = True
            require(self.write_targets == set(range(self.first_output, len(self.args))), "unwritten output")
            require(set(range(self.first_output)) <= self.read, "unused input in tensor ABI")
            require(self.regions == set(self.body) - {self.g["entry"]}, "unhandled tensor region")
            if self.checked is not None:
                self.checked.finish()
                for row in self.trace:
                    row["checked_addresses"] = True
            if self.streamed:
                require(self.streamed == self.write_targets, "inconsistent streaming policy")
                self.trace[-1]["streamed_outputs"] = sorted(self.streamed)
            else:
                self.link("S", "MTE3")
            if self.checked is not None:
                self.checked.report()
            for i in sorted(self.write_targets):
                if i >= self.first_output + self.inouts:
                    if sum(len(self.written[i, block]) for block in range(self.grid)) != prod(self.shapes[i]):
                        raise PartialWrite("output GM coverage is incomplete")
                if i not in self.streamed:
                    self.transfer(i, False)
        from .liveness import coalesce, fold_slice_copies, footprint
        if self.chain:
            require(self.chain.count >= 2, "expected a dot chain")
            self.trace[-1]["reused_dot_buffers"] = self.chain.count - 1
        result = fold_slice_copies(self.b.finish(), self.temporary, self.trace)
        size = footprint(result.buffers)
        if size > 192 * 1024:
            result = coalesce(result, self.temporary)
            actual = footprint(result.buffers)
            if actual > 192 * 1024:
                raise ScratchExhausted("static tile does not fit UB; partition the program")
            self.trace[-1]["ub_bytes"] = dict(before=size, after=actual)
        return result
