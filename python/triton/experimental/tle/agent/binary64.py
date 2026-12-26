"""Binary64 storage and software arithmetic on Ascend AIV.

The pinned SDK has no f64 data type. Each lane holds a signed 64-bit
word. Arithmetic uses normalized 53-bit significands and a sticky bit.
Round once at the destination precision, including gradual underflow.
"""

from dataclasses import dataclass
import struct

from cake_ir import make

from .reader import Unsupported, require
from .scalar import cast, const, select


def word(n):
    return const(n, "i64")


def bits(value):
    if isinstance(value, dict):
        require(value["width"] == 64, "expected a binary64 constant")
        n = value["bits"]
        return n if n < 1 << 63 else n - (1 << 64)
    return struct.unpack(">q", struct.pack(">d", value))[0]


def _or(a, b):
    return make("or", a, b)


def _and(a, b):
    return make("and", a, b)


def _min(a, b):
    return make("min", a, b)


def _max(a, b):
    return make("max", a, b)


SIGN = word(-(1 << 63))
MAG = word((1 << 63) - 1)
INF = word(0x7ff0000000000000)
NAN = word(0x7ff8000000000000)
UNIT = word(1 << 52)
MANTISSA = word((1 << 52) - 1)
ZERO = word(0)
ONE = word(1)
POS_ONE = word(bits(1.0))


@dataclass
class Parts:
    raw: object
    magnitude: object
    mantissa: object
    exponent: object

    @property
    def negative(self):
        return self.raw < ZERO

    @property
    def nan(self):
        return self.magnitude > INF

    @property
    def inf(self):
        return self.magnitude == INF

    @property
    def zero(self):
        return self.magnitude == ZERO


class Binary64:

    def __init__(self, scalar):
        self.scalar = scalar
        self.save = scalar.save

    def _leading(self, mag):
        # Never issue clz(0), which is undefined for some toolchains.
        return self.scalar.b.call("clz64", mag.bit_or(ONE).cast("u64"), dtype="i32")

    def parts(self, raw):
        save = self.save
        mag = save(raw.bit_and(MAG))
        exponent = save((mag >> 52).cast("i32"))
        frac = save(mag.bit_and(MANTISSA).bit_or(select(exponent == 0, ZERO, UNIT)))
        shift = save(self._leading(frac) - 11)
        mantissa = save(frac << shift)
        power = save(select(mag == ZERO, -4096, _max(exponent, 1) - 1023 - shift))
        return Parts(raw, mag, mantissa, power)

    def pack(self, negative, mag, power, width=52):
        """Encode (-1)^negative * mag * 2^power. 0 <= mag < 2^62."""
        save = self.save
        bias, infinity = {52: (1023, INF), 23: (127, word(0x7f800000)), 10: (15, word(0x7c00))}[width]
        shift = save(self._leading(mag) - 2)
        norm = save(mag << shift)
        exp = save(power + 61 - shift)
        drop = save(_max(1 - bias - exp, 0) + (61 - width))
        right = save(_min(drop, 62))
        integral = save(norm >> right)
        half = save(ONE << (right - 1))
        tail = save(norm - (integral << right))
        more = _or(tail > half, _and(tail == half, integral.bit_and(ONE) != ZERO))
        rounded = save(select(drop > 62, ZERO, integral + more.cast("i64")))
        field = save(_min(_max(exp + (bias - 1), 0), bias * 2 - 1).cast("i64") << width)
        value = save(select(mag == ZERO, ZERO, select(exp > bias, infinity, field + rounded)))
        mask = SIGN if width == 52 else word(-(1 << (31 if width == 23 else 15)))
        return value.bit_or(select(negative, mask, ZERO))

    def extend(self, x):
        raw = self.save(self.scalar.bits(cast(x, "f32"), "i32"))
        mag = self.save(raw.bit_and(0x7fffffff))
        exp = self.save(mag >> 23)
        frac = self.save(mag.bit_and(0x7fffff).bit_or(select(exp == 0, 0, 1 << 23)))
        rounded = self.pack(raw < 0, frac.cast("i64"), _max(exp, 1) - 150)
        special = INF.bit_or((mag.bit_and(0x7fffff).cast("i64") << 29))
        special = special.bit_or(select(raw < 0, SIGN, ZERO))
        return select(exp == 255, special, rounded)

    def narrow(self, a):
        value = self.pack(a.negative, a.mantissa, a.exponent - 52, width=23)
        special = select(a.nan, 0x7fc00000, 0x7f800000).bit_or(select(a.negative, -(1 << 31), 0))
        return self.scalar.bits(select(a.magnitude >= INF, special, value.cast("i32")), "f32")

    def half_bits(self, a):
        # Narrow directly. Rounding to f32 first can turn either side
        # of a half-precision midpoint into an exact tie.
        value = self.pack(a.negative, a.mantissa, a.exponent - 52, width=10)
        special = select(a.nan, 0x7e00, 0x7c00).bit_or(select(a.negative, -32768, 0))
        return select(a.magnitude >= INF, special, value.cast("i32")).cast("i16")

    def integer(self, x, unsigned):
        if unsigned and x.dtype != "bool":
            require(x.dtype in ("i8", "i16", "i32"), "unsupported unsigned to double width")
            x = x.cast("u" + x.dtype[1:])
        v = self.save(x.cast("i64"))
        neg = v < ZERO
        # Handle INT64_MIN separately, the only magnitude outside signed i64.
        safe = self.save(select(v == SIGN, ZERO, v))
        mag = self.save(select(neg, -safe, safe))
        big = mag >= word(1 << 62)
        shrunk = (mag >> 1).bit_or(mag.bit_and(ONE))
        return select(v == SIGN, word(bits(-(1 << 63))), self.pack(neg, select(big, shrunk, mag), big.cast("i32")))

    def convert(self, a, ty):
        require(ty in ("i8", "i16", "i32", "i64"), "unsupported double to integer width")
        x = self.trunc_abs(a)
        exact_min = _and(a.negative, a.magnitude == word(bits(1 << 63)))
        return select(exact_min, SIGN, select(a.negative, -x, x)).cast(ty)

    def trunc_abs(self, a):
        shift = self.save(_min(_max(52 - a.exponent, 0), 53))
        left = self.save(_min(_max(a.exponent - 52, 0), 10))
        return self.save((a.mantissa >> shift) << left)

    def integral(self, name, a):
        """Round in the original binary64 representation, preserving signed zero."""
        # For |x| >= 2**52 all represented finite values are integral. The
        # same path also preserves infinities and NaN payloads verbatim.
        save = self.save
        subunit = a.exponent < 0
        drop = save(_min(_max(52 - a.exponent, 0), 52))
        step = save(ONE << drop)
        tail = save(a.magnitude.bit_and(step - ONE))
        base = save(select(subunit, ZERO, a.magnitude - tail))
        if name == "math.trunc":
            return base.bit_or(a.raw.bit_and(SIGN))
        if name in ("math.floor", "math.ceil"):
            up = a.negative if name == "math.floor" else a.raw >= ZERO
        else:
            tie = word(bits(0.5))
            half = step >> 1
            if name == "math.roundeven":
                odd = a.mantissa.bit_and(step) != ZERO
                up = select(subunit, a.magnitude > tie, _or(tail > half, _and(tail == half, odd)))
            else:
                up = select(subunit, a.magnitude >= tie, tail >= half)
        up = _and(a.magnitude != base, up)
        delta = select(up, select(subunit, POS_ONE, step), ZERO)
        return (base + delta).bit_or(a.raw.bit_and(SIGN))

    def add(self, a, b):
        save = self.save
        power = save(_max(a.exponent, b.exponent))

        def aligned(x):
            distance = save(_min(power - x.exponent, 62))
            wide = save(x.mantissa << 7)
            whole = save(wide >> distance)
            value = save(whole.bit_or(((whole << distance) != wide).cast("i64")))
            return select(x.negative, -value, value)

        total = save(aligned(a) + aligned(b))
        neg = _or(total < ZERO, _and(a.negative, b.negative))
        value = self.pack(neg, select(total < ZERO, -total, total), power - 59)
        special = _and(_and(a.inf, b.inf), a.negative != b.negative)
        invalid = _or(_or(a.nan, b.nan), special)
        return select(invalid, NAN, select(a.inf, a.raw, select(b.inf, b.raw, value)))

    def product(self, a, b, divide=False):
        save = self.save
        x, y = a.mantissa, b.mantissa
        neg = a.negative != b.negative
        if divide:
            # Seven radix-256 steps give at least three extra result bits.
            denominator = save(_max(y, UNIT))
            quotient, remain = ZERO, x
            for _ in range(7):
                whole = save(remain << 8)
                digit = save(make("div", whole, denominator, dtype="i64"))
                remain = save(whole - digit * denominator)
                quotient = save((quotient << 8) + digit)
            mag = save(quotient.bit_or((remain != ZERO).cast("i64")))
            power = a.exponent - b.exponent - 56
            invalid = _or(_and(a.inf, b.inf), _and(a.zero, b.zero))
            infinite = _or(a.inf, b.zero)
            empty = _or(a.zero, b.inf)
        else:
            # 26:27 split. Reduce the exact 106-bit product to 61 bits
            # plus a jammed tail, without relying on 128-bit arithmetic.
            mask = word((1 << 27) - 1)
            ah, al = save(x >> 27), save(x.bit_and(mask))
            bh, bl = save(y >> 27), save(y.bit_and(mask))
            lo = save(al * bl)
            mid = save(ah * bl + bh * al + (lo >> 27))
            sticky = _or(mid.bit_and(word((1 << 18) - 1)) != ZERO, lo.bit_and(mask) != ZERO)
            mag = save(((ah * bh << 9) + (mid >> 18)).bit_or(sticky.cast("i64")))
            power = a.exponent + b.exponent - 59
            invalid = _or(_and(a.inf, b.zero), _and(a.zero, b.inf))
            infinite = _or(a.inf, b.inf)
            empty = _or(a.zero, b.zero)
        sign = select(neg, SIGN, ZERO)
        regular = self.pack(neg, mag, power)
        return select(_or(invalid, _or(a.nan, b.nan)), NAN,
                      select(infinite, sign.bit_or(INF), select(empty, sign, regular)))

    def fma(self, a, b, c):
        """Add a full 106-bit product to c before rounding to binary64.

        Two base-2^60 limbs hold the leading bit at position 114 or 115.
        Near cancellation the smaller operand can be shifted without loss.
        Farther away, jam the discarded bits into the low limb.
        """
        save = self.save
        base = word(1 << 60)
        mask = word((1 << 60) - 1)
        mask27 = word((1 << 27) - 1)
        ah, al = save(a.mantissa >> 27), save(a.mantissa.bit_and(mask27))
        bh, bl = save(b.mantissa >> 27), save(b.mantissa.bit_and(mask27))
        low = save(al * bl)
        mid = save(ah * bl + bh * al + (low >> 27))
        high = save(ah * bh + (mid >> 27))
        bottom = save((mid.bit_and(mask27) << 27) + low.bit_and(mask27))
        product_hi = save((high << 4) + (bottom >> 50))
        product_lo = save(bottom.bit_and(word((1 << 50) - 1)) << 10)
        exp = save(a.exponent + b.exponent)
        power = save(_max(exp, c.exponent))
        minus = save(a.negative != b.negative)

        def align(hi, lo, e, neg):
            distance = save(_min(power - e, 120))
            whole = distance >= 60
            x = save(select(whole, ZERO, hi))
            y = save(select(whole, hi, lo))
            shift = save(select(whole, distance - 60, distance))
            top, tail = save(x >> shift), save(y >> shift)
            carry = save((x - (top << shift)) << (60 - shift))
            sticky = _or(_and(whole, lo != ZERO), (tail << shift) != y)
            last = save((carry + tail).bit_or(sticky.cast("i64")))
            return select(neg, -top, top), select(neg, -last, last)

        ph, pl = align(product_hi, product_lo, exp, minus)
        ch, cl = align(save(c.mantissa << 2), ZERO, c.exponent, c.negative)
        h, l = save(ph + ch), save(pl + cl)
        negative = save(_or(h < ZERO, _and(h == ZERO, l < ZERO)))
        left = save(select(negative, -h, h))
        right = save(select(negative, -l, l))
        upper = save(left + select(right < ZERO, -ONE, select(right >= base, ONE, ZERO)))
        lower = save(right.bit_and(mask))

        shift = save(self._leading(upper) - 4)
        extra = save(lower >> (60 - shift))
        lost = save((extra << (60 - shift)) != lower)
        leading = save(((upper << shift) + extra).bit_or(lost.cast("i64")))
        mag = save(select(upper == ZERO, lower, leading))
        exponent = save(select(upper == ZERO, power - 114, power - 54 - shift))
        sign = _or(negative, _and(minus, c.negative))
        regular = self.pack(sign, mag, exponent)

        infinite = _or(a.inf, b.inf)
        undefined = _or(_and(a.inf, b.zero), _and(a.zero, b.inf))
        conflict = _and(infinite, _and(c.inf, minus != c.negative))
        invalid = _or(_or(_or(a.nan, b.nan), c.nan), _or(undefined, conflict))
        product_inf = select(minus, SIGN, ZERO).bit_or(INF)
        return select(invalid, NAN, select(infinite, product_inf, select(c.inf, c.raw, regular)))

    def sqrt(self, a):
        """Digit-by-digit root of the normalized 106-bit radicand.

        Each step consumes one base-four digit. The running remainder is
        bounded by twice the partial root. The exact remainder determines
        nearest rounding, since an integral radicand cannot tie at 1/4.
        """
        save = self.save
        top = save(a.mantissa << a.exponent.bit_and(1))
        root, remainder = ZERO, ZERO
        for i in reversed(range(53)):
            digit = (top >> (2 * (i - 26))).bit_and(word(3)) if i >= 26 else ZERO
            remainder = save((remainder << 2) + digit)
            trial = save((root << 2) + ONE)
            accept = save(remainder >= trial)
            remainder = save(select(accept, remainder - trial, remainder))
            root = save((root << 1) + accept.cast("i64"))
        rounded = save(root + (remainder > root).cast("i64"))
        result = self.pack(const(False, "bool"), rounded, (a.exponent >> 1) - 52)
        invalid = _or(a.negative, a.nan)
        return select(a.zero, a.raw, select(invalid, NAN, select(a.inf, INF, result)))

    def ldexp(self, a, amount):
        power = a.exponent - 52 + _max(_min(amount, 4096), -4096)
        return select(a.magnitude >= INF, a.raw, self.pack(a.negative, a.mantissa, power))

    def compare(self, pred, a, b):
        """Ordered comparisons, with signed zeros equal and unordered NaNs."""
        invalid = _or(a.nan, b.nan)
        if pred in ("ord", "uno"):
            return invalid if pred == "uno" else make("not", invalid)
        require(pred[0] in "ou" and pred[1:] in ("eq", "ne", "lt", "le", "gt", "ge"), "bad fp64 predicate")
        x = select(a.negative, -a.magnitude, a.magnitude)
        y = select(b.negative, -b.magnitude, b.magnitude)
        return select(invalid, pred[0] == "u", make(pred[1:], x, y))

    def apply(self, name, attrs, args, ty):
        if name in ("tt.bitcast", "arith.bitcast"):
            require(args[0].dtype == ty == "i64", "incompatible binary64 bitcast")
            return args[0]
        if name == "arith.extf":
            return self.extend(args[0])
        if name in ("arith.sitofp", "arith.uitofp"):
            return self.integer(args[0], name == "arith.uitofp")
        require(attrs["f64_operands"] and attrs["f64_operands"][0] == 0, "expected leading double operand")
        if name == "tt.extern_elementwise":
            name = attrs["symbol"]
        a = self.parts(args[0])
        if name == "arith.truncf":
            if ty == "f16":
                return self.scalar.bits(self.half_bits(a), "f16")
            require(ty == "f32", "expected binary64 to binary32 conversion")
            return self.narrow(a)
        if name == "arith.fptosi":
            return self.convert(a, ty)
        if name in ("math.floor", "math.ceil", "math.trunc", "math.round", "math.roundeven"):
            return self.integral(name, a)
        if name == "math.absf":
            return a.magnitude
        if name == "arith.negf":
            return a.raw.bit_xor(SIGN)
        if name == "__tle_ldexp_f64":
            require(args[1].dtype == "i32", "invalid ldexp exponent")
            return self.ldexp(a, args[1])
        if name in ("math.sqrt", "math.rsqrt", "tt.precise_sqrt"):
            root = self.sqrt(a)
            if name == "math.rsqrt":
                return self.product(self.parts(POS_ONE), self.parts(self.save(root)), divide=True)
            return root
        if name in ("math.exp", "math.exp2", "math.sin", "math.cos", "math.log", "math.log2", "__tle_pow_f64"):
            from .math64 import evaluate
            return evaluate(self, name, a, args)
        if name == "math.fma":
            require(attrs["f64_operands"] == [0, 1, 2], "expected three binary64 operands")
            return self.fma(a, self.parts(args[1]), self.parts(args[2]))
        require(attrs["f64_operands"] == [0, 1], f"unsupported double operation {name}")
        b = self.parts(args[1].bit_xor(SIGN) if name == "arith.subf" else args[1])
        if name in ("arith.addf", "arith.subf"):
            return self.add(a, b)
        if name in ("arith.mulf", "arith.divf", "tt.precise_divf"):
            return self.product(a, b, name != "arith.mulf")
        if name == "arith.cmpf":
            return self.compare(attrs["predicate"], a, b)
        if name in ("arith.minimumf", "arith.maximumf", "arith.minnumf", "arith.maxnumf"):
            want_min = name in ("arith.minimumf", "arith.minnumf")
            pred = self.compare("olt" if want_min else "ogt", a, b)
            zero = _and(a.zero, b.zero)
            both = a.raw.bit_or(b.raw) if want_min else a.raw.bit_and(b.raw)
            result = select(zero, both, select(pred, a.raw, b.raw))
            numeric = name in ("arith.minnumf", "arith.maxnumf")
            return select(a.nan, b.raw if numeric else a.raw, select(b.nan, a.raw if numeric else b.raw, result))
        raise Unsupported(f"no binary64 implementation for {name}")


def legalize(graph):
    """Retain the input graph for provenance, rewrite only the schedule view."""
    types = graph["types"]
    operations = []
    for op in graph["ops"]:
        name = op["name"]
        operands = [j for j, v in enumerate(op["inputs"]) if "f64" in types[v]]
        wide = any("f64" in types[v] for v in op["outputs"])
        if operands or wide:
            attrs = dict(op["attrs"])
            if name == "arith.constant":
                attrs["value"] = bits(attrs["value"])
            elif name == "arith.select":
                require(operands == [1, 2] and wide, "invalid binary64 select")
            elif name.startswith(("arith.", "math.")) or name in ("tt.bitcast", "tt.extern_elementwise",
                                                                  "tt.precise_divf", "tt.precise_sqrt"):
                require(not attrs.get("bf16_operands") and not attrs.get("bf16_result"),
                        "a bf16 <-> f64 conversion needs an explicit f32 stage")
                attrs.update(f64_operands=operands, f64_result=wide)
            elif name == "tt.dot":
                require(operands == [0, 1, 2] and wide and len(op["outputs"]) == 1, "mixed binary64 dot")
                attrs.update(f64_operands=operands, f64_result=True)
            elif name.startswith("tt.atomic") or name in ("ascend.sort", "tt.histogram", "tt.mulhiui"):
                raise Unsupported(f"no scalar binary64 lowering for {name}")
            op = dict(op, attrs=attrs)
        operations.append(op)
    return dict(graph, ops=operations, types={k: v.replace("f64", "i64") for k, v in types.items()})
