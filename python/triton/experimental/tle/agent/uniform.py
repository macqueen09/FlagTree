"""Prove uniform control flow over a finite launch grid, never from samples."""

from itertools import product
from math import prod


class GridFacts:
    """Evaluate only pure integer expressions of coordinates and constants.

    A mixed result stays a per-program vector. Only exact agreement in
    every program can select an arm. Stop deriving facts if the analysis
    would consume too much space or an operation might overflow.
    """

    def __init__(self, grid, known, types, arithmetic, comparisons, budget=262144):
        self.n = prod(grid)
        self.grid = grid
        self.known = known
        self.types = types
        self.arithmetic = arithmetic
        self.comparisons = comparisons
        self.columns = {}
        self.remaining = budget

    def _eval(self, name, attrs, args):
        if name in self.arithmetic:
            return self.arithmetic[name](*args)
        if name == "arith.cmpi":
            compare = self.comparisons.get(attrs["predicate"])
            return compare(*args) if compare else None
        if name == "arith.select":
            return args[1] if args[0] else args[2]
        if name in ("arith.divsi", "arith.remsi"):
            a, b = args
            if a < 0 or b <= 0:
                return None
            return a // b if name == "arith.divsi" else a % b
        if name in ("arith.extsi", "arith.extui", "arith.index_cast"):
            a, = args
            if type(a) is bool:
                return -int(a) if name == "arith.extsi" else int(a)
            if name == "arith.extui" and a < 0:
                return None
            return a
        return None

    def observe(self, name, attrs, args, key):
        ty = self.types[key]
        if key in self.known or not 1 < self.n <= self.remaining or ty not in ("i1", "i32", "i64"):
            return
        if name == "tt.get_program_id":
            if any(extent >= 1 << 31 for extent in self.grid):
                return
            col = tuple(p[attrs["axis"]] for p in product(*(range(v) for v in self.grid)))
        else:
            if not args or not any(a in self.columns for a in args):
                return
            if not all(a in self.columns or type(self.known.get(a)) in (bool, int) for a in args):
                return
            if name == "arith.cmpi" and self.types[args[0]] == "i1" and attrs["predicate"] not in ("eq", "ne"):
                return
            result = []
            limit = 1 << (int(ty[1:]) - 1)
            for i in range(self.n):
                values = [self.columns[a][i] if a in self.columns else self.known[a] for a in args]
                val = self._eval(name, attrs, values)
                if val is None:
                    return
                if ty == "i1":
                    if type(val) is not bool:
                        return
                elif type(val) is not int or not -limit <= val < limit:
                    return
                result.append(val)
            col = tuple(result)
        self.remaining -= self.n
        if all(x == col[0] for x in col):
            self.known[key] = col[0]
        else:
            self.columns[key] = col
