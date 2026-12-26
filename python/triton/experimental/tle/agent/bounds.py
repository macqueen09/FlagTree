"""Conservative interval proof for guarded, payload-indexed GM operands.

A load or atomic can be lowered to a scan over a *known* UB allocation if
every enabled lane is in range. We evaluate exact program/lane coordinates,
track comparisons against static values, and never infer that an unconstrained
index is in bounds. Unknowns keep their entire integer domain.
"""

from math import prod

from .indexing import Value, shape_of, transform
from .reader import Unsupported, require
from .checked import NeedsRuntimeCheck
from .scalar import dtype


def _type_range(ty):
    element = dtype(ty)
    if element == "bool":
        return 0, 1
    require(element.startswith("i"), "non-integer offset")
    high = 1 << (int(element[1:]) - 1)
    return -high, high - 1


def _intersection(a, b):
    return max(a[0], b[0]), min(a[1], b[1])


def _hull(a, b):
    if a[0] > a[1]:
        return b
    if b[0] > b[1]:
        return a
    return min(a[0], b[0]), max(a[1], b[1])


def _arithmetic(name, x, y, domain):
    a, b = x
    c, d = y
    if a > b or c > d:
        return 1, 0
    if name == "arith.addi":
        result = a + c, b + d
    elif name == "arith.subi":
        result = a - d, b - c
    elif name == "arith.muli":
        values = (a * c, a * d, b * c, b * d)
        result = min(values), max(values)
    elif name == "arith.minsi":
        result = min(a, c), min(b, d)
    elif name == "arith.maxsi":
        result = max(a, c), max(b, d)
    elif name == "arith.andi" and (c >= 0 or a >= 0):
        result = 0, min(b if a >= 0 else domain[1], d if c >= 0 else domain[1])
    elif name == "arith.remsi" and c > 0:
        result = max(a, 1 - d) if a <= 0 else 0, min(b, d - 1) if b >= 0 else 0
    elif name == "arith.divsi" and c > 0 and a >= 0:
        result = a // d, b // c
    else:
        return domain
    if result[0] < domain[0] or result[1] > domain[1]:
        # A wrapping operation can invalidate the mathematical bound.
        return domain
    return result


_LAYOUT = {"tt.splat", "tt.expand_dims", "tt.broadcast", "tt.reshape", "tt.unsplat", "tt.trans"}
_REVERSE = {"lt": "gt", "gt": "lt", "le": "ge", "ge": "le", "eq": "eq", "ne": "ne"}
_NEGATE = {"lt": "ge", "gt": "le", "le": "gt", "ge": "lt", "eq": "ne", "ne": "eq"}


class Bounds:

    def __init__(self, types, producers, values):
        self.types = types
        self.producers = producers
        self.values = values

    def exact(self, key, lane):
        value = self.values.get(key)
        if isinstance(value, Value) and value.pure:
            n = value.get(lane)
            require(type(n) in (int, bool), "non-static launch coordinate")
            return int(n)
        producer = self.producers.get(key)
        if producer and producer["name"] == "arith.constant":
            n = producer["attrs"]["value"]
            if type(n) in (int, bool):
                return int(n)
        return None

    def page_origin(self, key, lane, page, memo):
        """Prove a shared aligned scalar plus a small static lane offset.

        A whole-page read can be checked once if every lane has the same
        scalar and all intermediate offsets fit the page. Restrict the
        scalar to a multiple of a power of two. Adding a nonnegative,
        within-page term cannot overflow its signed integer domain.
        """
        if (key, lane) in memo:
            return memo[key, lane]
        if len(memo) >= 1 << 18:
            return None
        value = self.exact(key, lane)
        if value is not None:
            return None, value
        op = self.producers.get(key, {})
        name, args = op.get("name"), op.get("inputs", ())
        result = None
        if name in _LAYOUT:
            parent, index = self._remap(op, key, lane)
            result = self.page_origin(parent, index, page, memo)
        elif name == "arith.muli" and self.types[key] in ("i32", "i64"):
            if any((n := self.exact(k, 0)) is not None and n % page == 0 for k in args):
                result = key, 0
        elif name == "tt.addptr" or name == "arith.addi" and dtype(self.types[key]) in ("i32", "i64"):
            left, right = (self.page_origin(k, lane, page, memo) for k in args)
            if left and right and (left[0] is None or right[0] is None):
                total = left[1] + right[1]
                if 0 <= total < page and min(left[1], right[1]) >= 0:
                    result = left[0] or right[0], total
        memo[key, lane] = result
        return result

    def aligned_page(self, key, size):
        if not 256 <= size <= 65536 or size & (size - 1):
            return False
        memo = {}
        origin = self.page_origin(key, 0, size, memo)
        if not origin or origin[0] is None or origin[1] != 0:
            return False
        return all(self.page_origin(key, i, size, memo) == (origin[0], i) for i in range(1, size))

    def residue(self, key, lane, modulus, memo):
        """Prove a low-bit pattern independently of the high device bits.

        The only accepted modulus is a power of two. Integer wrapping then
        preserves all observed bits through addition and multiplication.
        A multiplication by a page stride has a known residue even when its
        other operand was loaded from memory.
        """
        if (key, lane) in memo:
            return memo[key, lane]
        if len(memo) >= 1 << 18:
            return None
        value = self.exact(key, lane)
        if value is not None:
            return value % modulus
        op = self.producers.get(key, {})
        name, args = op.get("name"), op.get("inputs", ())
        result = None
        if name in _LAYOUT:
            parent, index = self._remap(op, key, lane)
            result = self.residue(parent, index, modulus, memo)
        elif name == "tt.bitcast" and "!tt.ptr<" in self.types[key]:
            # Only word-preserving pointer bitcasts reach address lowering.
            result = self.residue(args[0], lane, modulus, memo)
        elif name in ("arith.extsi", "arith.extui", "arith.trunci", "arith.index_cast"):
            if all(dtype(self.types[q]) in ("i32", "i64") for q in (key, args[0])):
                result = self.residue(args[0], lane, modulus, memo)
        elif name == "tt.addptr" or (name in ("arith.muli", "arith.addi", "arith.subi")
                                     and dtype(self.types[key]) in ("i32", "i64")):
            left, right = (self.residue(k, lane, modulus, memo) for k in args)
            if name == "arith.muli" and (left == 0 or right == 0):
                result = 0
            elif left is not None and right is not None:
                if name == "arith.muli":
                    result = left * right
                elif name == "arith.subi":
                    result = left - right
                else:
                    result = left + right
                result %= modulus
        memo[key, lane] = result
        return result

    def pattern(self, key, count, span):
        """Return the affine offset within one page, or decline the optimization."""
        require(1 < span <= 65536 and not span & (span - 1), "invalid page size")
        if count < 2 or count > span:
            return None
        memo = {}
        start = self.residue(key, 0, span, memo)
        second = self.residue(key, 1, span, memo)
        if start is None or second is None:
            return None
        stride = second - start
        if stride <= 0 or start + stride * (count - 1) >= span:
            return None
        for i in range(2, count):
            if self.residue(key, i, span, memo) != start + i * stride:
                return None
        return start, stride

    def matrix_axis_page(self, key, count, extent):
        """Find a static row or column coordinate inside a dynamic page.

        A guard can make one axis data-dependent while preserving all
        low bits on the other one. Prove the entire tile, including masked
        lanes. Never assume that the dynamic page index is in bounds.
        """
        shape = shape_of(self.types[key])
        if len(shape) != 2 or min(shape) <= 1 or prod(shape) != count:
            return None
        m, n = shape
        for page, axis in ((m, 0), (n, 1)):
            if page > 65536 or page & (page - 1) or extent % page:
                continue
            memo = {}
            if all(self.residue(key, i, page, memo) == (i // n if axis == 0 else i % n) for i in range(count)):
                return page, axis
        return None

    def row_pattern(self, key, mask, count, extent):
        """Recognize base + broadcast(row * pitch) + static_column.

        Columns can depend on both the logical program and lane. Validate
        even masked columns because the UB scan reads every candidate. A
        non-power-of-two pitch requires a separate no-wrap argument for each
        enabled row. The caller checks every logical program.
        """
        ptr = self.producers.get(key)
        if not ptr or ptr["name"] != "tt.addptr":
            return None
        base, offset = ptr["inputs"]
        add = self.producers.get(offset)
        if not add or add["name"] != "arith.addi" or dtype(self.types[offset]) not in ("i32", "i64"):
            return None
        a, b = add["inputs"]
        for product, col in ((a, b), (b, a)):
            column = self.values.get(col)
            if not isinstance(column, Value) or not column.pure or column.pointer is not None:
                continue
            src = product
            while self.producers.get(src, {}).get("name") in _LAYOUT:
                src = self.producers[src]["inputs"][0]
            multiply = self.producers.get(src)
            if not multiply or multiply["name"] != "arith.muli":
                continue
            left, right = multiply["inputs"]
            row, step = (left, right) if self.exact(right, 0) is not None else (right, left)
            pitch = self.exact(step, 0)
            if pitch is None or not 1 < pitch <= extent or extent % pitch:
                continue
            if extent - 1 > _type_range(self.types[offset])[1]:
                continue
            for lane in range(count):
                c = self.exact(col, lane)
                if c is None or not 0 <= c < pitch or self.exact(base, lane) != 0:
                    return None
                ref, index = product, lane
                while ref != src:
                    ref, index = self._remap(self.producers[ref], ref, index)
                if self.exact(step, index) != pitch:
                    return None
                if pitch & (pitch - 1):
                    facts = {}
                    self.steps = 0
                    if self._guard(mask, lane, facts):
                        low, high = self._value(row, index, facts, {})
                        if not 0 <= low <= high < extent // pitch:
                            return None
            return pitch, column, None
        return None

    def _guard(self, mask, lane, assumed, truth=True):
        """Intersect the ranges entailed by a predicate. False means unreachable."""
        if mask is None:
            return True
        flag = self.exact(mask, lane)
        if flag is not None:
            return bool(flag) == truth
        stmt = self.producers.get(mask)
        if not stmt:
            return True
        name, args = stmt["name"], stmt["inputs"]
        if name in _LAYOUT:
            parent, index = self._remap(stmt, mask, lane)
            return self._guard(parent, index, assumed, truth)
        if name == ("arith.andi" if truth else "arith.ori"):
            return all(self._guard(k, lane, assumed, truth) for k in args)
        if name != "arith.cmpi":
            return True
        a, b = args
        pred = stmt["attrs"]["predicate"]
        relation = pred[-2:]
        n = self.exact(b, lane)
        if n is None:
            n = self.exact(a, lane)
            if n is None or relation not in _REVERSE:
                return True
            a, relation = b, _REVERSE[relation]
        if relation not in _NEGATE:
            return True
        if not truth:
            relation = _NEGATE[relation]
        domain = _type_range(self.types[a])
        lo, hi = domain
        if pred.startswith("u"):
            # A small unsigned upper bound also excludes all negative values.
            # A high-bit constant or a lower-only bound yields no such fact.
            if n < 0 or relation not in ("lt", "le", "eq"):
                return True
            lo = 0
        if relation in ("lt", "le", "eq"):
            hi = n - int(relation == "lt")
        if relation in ("gt", "ge", "eq"):
            lo = n + int(relation == "gt")
        result = _intersection(assumed.get((a, lane), domain), (lo, hi))
        assumed[a, lane] = result
        return result[0] <= result[1]

    def _remap(self, op, key, lane):
        src = op["inputs"][0]
        marker = Value(shape_of(self.types[src]), "i32", lambda j: j, True)
        view = transform(op["name"], op["attrs"], marker, shape_of(self.types[key]))
        return src, view.get(lane)

    def _value(self, key, lane, context, memo):
        if (key, lane) in memo:
            return memo[key, lane]
        n = self.exact(key, lane)
        if n is not None:
            return n, n
        stmt = self.producers.get(key, {})
        name, args = stmt.get("name"), stmt.get("inputs", ())
        domain = _type_range(self.types[key])
        limit = context.get((key, lane), domain)
        result = domain
        self.steps += 1
        if self.steps > 8192:
            raise NeedsRuntimeCheck("index expression proof budget exceeded")
        if name in _LAYOUT:
            parent, index = self._remap(stmt, key, lane)
            result = self._value(parent, index, context, memo)
        elif name in ("arith.extsi", "arith.index_cast", "arith.trunci", "arith.extui"):
            lower, upper = self._value(args[0], lane, context, memo)
            if name == "arith.extui" and lower < 0:
                result = (0, 2 * _type_range(self.types[args[0]])[1] + 1)
            elif name == "arith.extsi" and dtype(self.types[args[0]]) == "bool":
                result = -1, 0
            elif lower >= domain[0] and upper <= domain[1]:
                result = lower, upper
        elif name == "arith.select":
            result = (1, 0)
            for cond, source in zip((True, False), args[1:]):
                extra = dict(context)
                if self._guard(args[0], lane, extra, cond):
                    # Reuse only results from exactly the same predicate facts.
                    # This bounds shared subexpressions in binary search trees.
                    cache = memo if extra == context else {}
                    result = _hull(result, self._value(source, lane, extra, cache))
        elif name in ("arith.addi", "arith.subi", "arith.muli", "arith.minsi", "arith.maxsi", "arith.andi",
                      "arith.remsi", "arith.divsi"):
            x, y = (self._value(k, lane, context, memo) for k in args)
            result = _arithmetic(name, x, y, domain)
        result = _intersection(result, limit)
        memo[key, lane] = result
        return result

    def _address(self, key, lane, context, memo):
        n = self.exact(key, lane)
        if n is not None:
            return n, n
        op = self.producers.get(key)
        require(op is not None, "unknown GM address base")
        if op["name"] in _LAYOUT:
            base, index = self._remap(op, key, lane)
            return self._address(base, index, context, memo)
        if op["name"] == "arith.select":
            raise NeedsRuntimeCheck("dynamic pointer choice needs a checked span")
        if op["name"] == "tt.bitcast":
            # index_math already proved the word width and shape.
            return self._address(op["inputs"][0], lane, context, memo)
        require(op["name"] == "tt.addptr", "unknown GM pointer arithmetic")
        base, offset = op["inputs"]
        left, right = self._address(base, lane, context, memo)
        lo, hi = self._value(offset, lane, context, memo)
        if lo > hi or left > right:
            return 1, 0
        if not -(1 << 63) <= left + lo <= right + hi < (1 << 63):
            # An interval touching INT64_MAX is not a proof that the
            # dynamic lane overflows. Require a checked, word-wise lookup.
            if left != right or lo != hi:
                raise NeedsRuntimeCheck("dynamic pointer offset needs runtime verification")
            raise Unsupported("pointer offset overflow")
        return left + lo, right + hi

    def footprint(self, pointer, mask, extent=None):
        lanes = prod(shape_of(self.types[pointer]))
        require(lanes <= 65536, "indirect pointer exceeds the lane budget")
        maximum = 0
        for lane in range(lanes):
            self.steps = 0
            facts = {}
            if self._guard(mask, lane, facts):
                lo, hi = self._address(pointer, lane, facts, {})
                if lo > hi:
                    continue
                if not 0 <= lo <= hi < (extent if extent is not None else 2**31 - 1):
                    raise NeedsRuntimeCheck("indirect index lacks a complete range guard")
                maximum = max(maximum, hi + 1)
        return maximum
