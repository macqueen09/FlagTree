"""Prove loop progress from the contract of merge_exhaust_sort4.

Every step consumes exactly one element. The first exhaustion occurs no
earlier than the shortest active input length. The bound on the sum is
valid only if all active counters from the *same call* occur exactly once.
No order assumption on payload values or unique floating point keys.
"""


class MergeBounds:

    def __init__(self, known, types):
        self.known = known
        self.types = types
        self.lengths = {}
        self.terms = {}
        self.bounds = {}

    def interval(self, key):
        if type(self.known.get(key)) is int:
            return self.known[key], self.known[key]
        return self.bounds.get(key)

    def _limit(self, key, lo, hi):
        if -(1 << 31) <= lo <= hi < (1 << 31):
            self.bounds[key] = (lo, hi)

    def _sum(self, key, source, mask, shift):
        sizes = self.lengths[source]
        active = [i for i, n in enumerate(sizes) if n]
        lo = 0
        if active and all(mask & (1 << i) for i in active):
            lo = min(sizes[i] for i in active)
        hi = sum(n for i, n in enumerate(sizes) if mask & (1 << i))
        if -(1 << 31) <= shift and shift + hi < (1 << 31):
            self.terms[key] = (source, mask, shift)
            self._limit(key, shift + lo, shift + hi)

    def observe(self, name, attrs, args, outputs):
        if name == "hivm.hir.custom" and attrs.get("kind") == "merge_exhaust_sort4":
            if len(outputs) == 2 and len(args) == 12 and attrs.get("inputs") == 10:
                sizes = tuple(self.known.get(a) for a in args[6:10])
                if (all(type(n) is int and n >= 0 for n in sizes) and 0 < sum(sizes) < (1 << 31)
                        and self.known.get(args[1]) == sum(n > 0 for n in sizes)):
                    self.lengths[outputs[1]] = sizes
            return
        if len(outputs) != 1 or not self.lengths:
            return
        key, = outputs
        if self.types[key] == "i1" and name == "arith.cmpi" and all(self.types[a] == "i32" for a in args):
            x, y = map(self.interval, args)
            if x and y:
                a, b = x
                c, d = y
                disjoint = b < c or d < a
                equal = a == b == c == d
                tests = {
                    "slt": (b < c, a >= d), "sle": (b <= c, a > d), "sgt": (a > d, b <= c), "sge": (a >= d, b < c),
                    "eq": (equal, disjoint), "ne": (disjoint, equal)
                }
                yes, no = tests.get(attrs["predicate"], (False, False))
                if yes or no:
                    self.known[key] = yes
            return
        if self.types[key] != "i32" or key in self.known:
            return
        if name == "tensor.extract" and len(args) == 2 and args[0] in self.lengths:
            slot = self.known.get(args[1])
            if type(slot) is int and 0 <= slot < 4:
                self._sum(key, args[0], 1 << slot, 0)
        elif name == "arith.addi":
            a, b = args
            if a in self.terms and b in self.terms:
                origin, mask, offset = self.terms[a]
                other, bits, value = self.terms[b]
                if origin == other and not (mask & bits):
                    self._sum(key, origin, mask | bits, offset + value)
            else:
                if a not in self.terms:
                    a, b = b, a
                if a in self.terms and type(self.known.get(b)) is int:
                    origin, mask, offset = self.terms[a]
                    self._sum(key, origin, mask, offset + self.known[b])
            if key not in self.bounds:
                x, y = map(self.interval, args)
                if x and y:
                    self._limit(key, x[0] + y[0], x[1] + y[1])
        elif name == "arith.select":
            a, b = args[1:]
            if args[0] in self.known:
                source = a if self.known[args[0]] else b
                if source in self.terms:
                    self._sum(key, *self.terms[source])
                elif source in self.bounds:
                    self.bounds[key] = self.bounds[source]
            else:
                x, y = self.interval(a), self.interval(b)
                if x and y:
                    self._limit(key, min(x[0], y[0]), max(x[1], y[1]))
