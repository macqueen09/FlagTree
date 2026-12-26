"""Recoverable bounds checks for non-affine JIT stores and loads.

One AIV owns all logical programs. The scalar address derived from device
data is compared with a statically bounded loop index, never supplied to a
memory instruction. All original output bytes are restored on any failed
check. An extra device word reports errors at the launch boundary.
"""

from math import prod

from cake_ir import make

from .reader import Unsupported, require
from .scalar import cast, const, select


class NeedsRuntimeCheck(Unsupported):
    """A static proof cannot establish every enabled access."""


class CheckedAccess:

    def __init__(self, tile):
        self.tile = tile
        self.b = tile.b
        self.status = self.b.param("address_status", "i32", (1, ), access="w")
        self.old = {}
        self.owners = {}
        self.regular = set()
        self.indirect = set()
        self.statement = 0
        self.states = 1 + sum(op["name"] in ("tt.store", "tile.copy") for op in tile.main)
        require(self.states * tile.grid < 2**31, "writer identity overflow")

    def begin(self):
        t = self.tile
        self.error = self.b.bind(t.unique("error"), const(0, "i32"))
        self.flag = t.reserve(1, "i32")
        from .structured import destinations
        stores = {arg for op, arg in destinations(t.g) if op["name"] in ("tt.store", "tile.copy")}
        for j in range(t.first_output, len(t.args)):
            size = prod(t.shapes[j])
            if t.args[j] in stores:
                self.owners[j] = t.reserve(size, "i32")
                with t.loop(size, "clear") as lane:
                    self.b.write(self.owners[j][lane], 0)
            original = self.old[j] = t.reserve(size, t.types_gm[j])
            with t.loop(size, "snapshot") as i:
                before = self.b.read(t.unique("before"), t.bindings[j][i])
                self.b.write(original[i], before)

    def _error(self, predicate, code):
        self.b.assign(self.error, self.error.bit_or(select(predicate, code, 0)))

    def conflict(self, predicate):
        self._error(predicate, 2)

    def trap_if(self, predicate):
        self._error(predicate, 8)

    def trip_limit(self, predicate):
        self._error(predicate, 4)

    def check(self, pos, active, size):
        invalid = make("or", pos < 0, pos >= size)
        self._error(make("and", active, invalid), 1)

    def store(self, op, args):
        t = self.tile
        p, value = args[:2]
        mask = args[2] if len(args) == 3 else None
        arg = p.pointer
        require(arg is not None and t.first_output <= arg < len(t.args), "invalid indexed destination")
        require(value.ty == p.ty and value.shape == p.shape, "indexed store type or shape mismatch")
        # The ownership table survives across logical programs. Only stores
        # from separate SSA statements in the same program may overwrite.
        size, pattern = t.prove_indirect(op, p, 2)
        self.indirect.add(arg)
        owner = self.owners[arg]
        t.write_targets.add(arg)
        target = t.word_view(p)
        self.statement += 1
        base = t.pid * self.states
        code = base + self.statement
        with t.loop(prod(p.shape)) as i:
            pred = mask.item(i) if mask is not None else const(True, "bool")
            pred = t.guard(op, pred)
            raw = p.get(i)
            pos = t.scalar.save(const(raw, "i64") if type(raw) is int else raw)
            self.check(pos, pred, size)
            data = value.item(i)
            with t.loop(size // pattern[0], "element") as page:
                j = t.candidate(pattern, i, page)
                hit = t.scalar.save(make("and", pred, pos == cast(j, pos.dtype)))
                old = self.b.read(t.unique("old"), target[j])
                tag = self.b.read(t.unique("owner"), owner[j])
                conflict = make("or", tag == code, make("and", tag > 0, tag <= base))
                self.conflict(make("and", hit, conflict))
                self.b.write(target[j], select(hit, data, old))
                self.b.write(owner[j], select(hit, code, tag))

    def finish(self):
        t = self.tile
        require(t.grid == 1 or self.regular.isdisjoint(self.indirect),
                "mixed indirect and ordinary writes to the same argument")
        for j, before in self.old.items():
            buf = t.bindings[j]
            with t.loop(prod(t.shapes[j]), "commit") as i:
                old = self.b.read(t.unique("prior"), before[i])
                new = self.b.read(t.unique("final"), buf[i])
                self.b.write(buf[i], select(self.error == 0, new, old))
        self.b.write(self.flag[0], self.error)

    def report(self):
        self.b.copy(self.status, self.flag, valid=(1, ), kind="pad")
