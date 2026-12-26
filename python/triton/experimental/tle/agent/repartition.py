"""Repartition injective masked crops into disjoint, aligned output tiles.

This is a last resort for interleaved layouts. Derive and check the mapping
using every concrete program and lane before emitting a smaller schedule.
"""
from collections import Counter
from math import prod

from .indexing import Value, shape_of
from .reader import require
from .scalar import dtype
from .tensor import StaticTensor, _ELEMENT_BYTES

_LAYOUT = frozenset(
    ("tt.load", "tt.store", "tt.splat", "tt.expand_dims", "tt.broadcast", "tt.reshape", "tt.trans", "tt.addptr",
     "tt.make_range", "tt.get_program_id", "tt.get_num_programs", "tt.return", "tile.alloc", "tile.to_tensor",
     "tile.store_tensor", "arith.constant", "arith.addi", "arith.subi", "arith.muli", "arith.divsi", "arith.remsi",
     "arith.extsi", "arith.cmpi", "arith.andi", "arith.ori", "arith.xori"))


def row_formula(mapping):
    """Infer a packed width, source pitch and optional regular skip between panels."""
    require(len(mapping) > 1 and all(type(i) is int and 0 <= i < 1 << 23 for i in mapping), "unproven crop")
    first = mapping[0]
    width = next((i for i, p in enumerate(mapping) if p != first + i), len(mapping))
    require(width > 1 and len(mapping) % width == 0, "irregular crop")
    starts = mapping[::width]
    gaps = [y - x for x, y in zip(starts, starts[1:])]
    pitch = Counter(gaps).most_common(1)[0][0] if gaps else width
    require(pitch >= width, "overlapping rows")
    jumps = [i for i, gap in enumerate(gaps, 1) if gap != pitch]
    if jumps:
        period = jumps[1] - jumps[0] if len(jumps) > 1 else len(starts)
        shift = period - jumps[0]
        extra = gaps[jumps[0] - 1] - pitch
        require(shift >= 0 and extra > 0, "irregular skip")
    else:
        period, shift, extra = 1, 0, 0

    def address(i):
        row = i // width
        idx = first + pitch * row + i % width
        return idx + ((row + shift) // period) * extra if extra else idx

    # A guess only selects the formula. The proof includes the last lane
    # of each panel and requires each access to reference its exact source.
    require(all(p == address(i) for i, p in enumerate(mapping)), "irregular crop")
    return address


class Repartition(StaticTensor):
    """Record where each unmodified input word lands. Never inspect its value."""

    def load_tile(self, args, key):
        src = args[0]
        mask = args[1] if len(args) > 1 else None
        ty = self.types[key]
        require(src.pointer == 0 and src.ty == self.types_gm[0] == dtype(ty) and shape_of(ty) == src.shape,
                "retyped input")
        require(1 <= len(args) <= 3 and (mask is None or mask.pure), "dynamic crop")
        self.footprint(src, mask, prod(src.shape))

        def at(i):
            if mask is not None and not mask.get(i):
                return None
            return (src.get(i), )

        self.values[key] = Value(src.shape, src.ty, at)

    def store_tile(self, args, guard=None):
        ptr, data = args[:2]
        mask = args[2] if len(args) == 3 else None
        require(
            len(args) in (2, 3) and guard is None and ptr.pure and ptr.pointer == 1
            and ptr.ty == data.ty == self.types_gm[0] and data.shape == ptr.shape, "invalid crop destination")
        require(mask is None or mask.pure and mask.ty == "bool" and mask.shape == ptr.shape, "dynamic crop mask")
        size = prod(ptr.shape)
        self.visited += size * self.grid
        require(self.visited <= 1 << 20, "crop proof too large")
        previous = self.active
        try:
            for block in range(self.grid):
                self.active = block
                for i in range(size):
                    if mask is not None and not mask.get(i):
                        continue
                    dst, word = ptr.get(i), data.get(i)
                    require(
                        type(dst) is int and 0 <= dst < len(self.mapping) and self.mapping[dst] is None,
                        "invalid or repeated crop write")
                    require(type(word) is tuple and len(word) == 1, "not a direct copy")
                    self.mapping[dst] = word[0]
                    self.written[1, block].add(dst)
        finally:
            self.active = previous

    def program(self):
        total = prod(self.shapes[-1])
        require(
            len(self.args) == 2 and self.first_output == 1 and self.types_gm[0] == self.types_gm[1] and not self.inouts
            and not self.serial_grid and not self.checked, "requires independent tensors")
        require(1 < self.grid <= 128 and 0 < total <= 1 << 20 and prod(self.shapes[0]) <= 1 << 20,
                "unsupported crop extent")
        require(
            all(op["name"] in _LAYOUT and not op["attrs"].get("volatile") and not op["regions"] for op in self.main),
            "not a static crop")
        self.mapping = [None] * total
        self.visited = 0
        start = len(self.b.body)
        super().program()
        require(len(self.b.body) == start, "crop has other effects")
        location = row_formula(self.mapping)
        align = 32 // _ELEMENT_BYTES[self.types_gm[0]]
        pitch = ((total + self.grid * align - 1) // (self.grid * align)) * align
        require(pitch * (self.grid - 1) < total and pitch <= 16384, "unaligned crop partition")
        self.write_targets.add(1)
        self.pitches[1] = pitch
        self.bindings[1] = dest = self.reserve(pitch, self.types_gm[1])
        with self.loop(pitch, "lane") as lane:
            i = self.pid * pitch + lane
            with self.b.if_(i < total):
                value = self.b.read(self.unique("src"), self.bindings[0][location(i)])
                self.b.write(dest[lane], value)
        for row in self.trace:
            if row["op"] in ("tt.load", "tt.store"):
                row.update(repartitioned_words=total, schedule_sites=list(range(start, len(self.b.body))))
