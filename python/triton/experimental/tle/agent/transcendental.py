"""Scalar math expansions in the frozen expression language.

The 2201 contract has no scalar exp, log, pow or sin intrinsics. Emit
range reduction and polynomials in typed expressions. No library name from
the input is passed to the emitter. Keep the precision tests with the
target-specific numerical qualification.
"""
import math
from cake_ir import make
from .reader import Unsupported, require
from .scalar import cast, const, select


def _poly(x, coeff):
    value = coeff[-1]
    for c in reversed(coeff[:-1]):
        value = value * x + c
    return value


class Math:

    def __init__(self, scalar):
        self.s = scalar
        self.save = scalar.save
        self.inf = self.s.bits(const(0x7f800000, "i32"), "f32")
        self.nan = self.s.bits(const(0x7fc00000, "i32"), "f32")

    def trunc(self, x):
        small = self.s.abs(x) < float(1 << 23)
        safe = select(small, x, 0.0).cast("i32").cast("f32")
        return self.save(select(small, safe, x))

    def floor(self, x):
        t = self.trunc(x)
        return self.save(select(t > x, t - 1.0, t))

    def exp(self, x):
        safe = self.save(select(self.s.is_nan(x), 0.0, make("max", -104.0, make("min", x, 89.0))))
        n = self.save((safe * math.log2(math.e) + select(safe < 0.0, -0.5, 0.5)).cast("i32"))
        nf = self.save(n.cast("f32"))
        high = 0.693145751953125
        t = self.save((safe - nf * high) - nf * (math.log(2) - high))
        p = self.save(_poly(t, [1.0 / math.factorial(k) for k in range(10)]))
        # Split 2**n into two normal values, covering the subnormal tail.
        half = self.save(n >> 1)
        a = self.s.bits((half + 127) << 23, "f32")
        b = self.s.bits((n - half + 127) << 23, "f32")
        return self.save(select(self.s.is_nan(x), x, (p * a) * b))

    def log(self, x):
        # Normalize to [1/sqrt(2), sqrt(2)] before the atanh expansion.
        positive = self.save(select(x > 0.0, x, 1.0))
        tiny = self.save(positive < 2.0**-126)
        scaled = select(tiny, positive * 2.0**24, positive)
        bits = self.save(self.s.bits(scaled, "i32"))
        mantissa = self.s.bits(bits.bit_and(0x7fffff).bit_or(0x3f800000), "f32")
        upper = self.save(mantissa > math.sqrt(2))
        m = self.save(select(upper, mantissa * 0.5, mantissa))
        e = self.save(((bits >> 23) - 127 + upper.cast("i32") - select(tiny, 24, 0)).cast("f32"))
        t = self.save((m - 1.0) / (m + 1.0))
        z = self.save(t * t)
        p = self.save(t * _poly(z, [2.0 / k for k in range(1, 16, 2)]))
        val = e * math.log(2) + p
        return self.save(
            select(x == 0.0, -self.inf,
                   select(x < 0.0, self.nan, select(self.s.is_inf(x), self.inf, select(self.s.is_nan(x), x, val)))))

    def sincos(self, x):
        # Reduce the absolute argument to the nearest multiple of pi / 2.
        a = self.save(self.s.abs(x))
        small = a <= 2048.0
        safe = select(small, a, 0.0)
        n = self.save((safe * (2 / math.pi) + 0.5).cast("i32"))
        nf = self.save(n.cast("f32"))
        hi = 1.57080078125
        r0 = self.save((safe - nf * hi) - nf * (math.pi / 2 - hi))
        # For large exponents multiply the 24-bit significand by 2/pi
        # with fixed-point digits. Use 64 fractional bits of the product.
        big_q, big_r = self.large_quadrant(a)
        q = self.save(select(small, n.bit_and(3), big_q))
        r = self.save(select(small, r0, big_r))
        z = self.save(r * r)
        s = self.save(r * _poly(z, [(-1.0)**k / math.factorial(2 * k + 1) for k in range(6)]))
        c = self.save(_poly(z, [(-1.0)**k / math.factorial(2 * k) for k in range(7)]))
        odd = q.bit_and(1) != 0
        u = self.save(select(odd, c, s))
        v = self.save(select(odd, s, c))
        sin = select((q >= 2) != (x < 0.0), -u, u)
        cos = select(make("or", q == 1, q == 2), -v, v)
        bad = make("or", self.s.is_nan(x), self.s.is_inf(x))
        return self.save(select(bad, self.nan, sin)), self.save(select(bad, self.nan, cos))

    def large_quadrant(self, x):
        # floor(2/pi * 2**192), generated with Machin's identity.
        digits = 0xa2f9836e4e441529fc2757d1f534ddc0db6295993c439041
        bits = self.save(self.s.bits(x, "i32"))
        sig = self.save((bits.bit_and(0x7fffff).bit_or(0x800000)).cast("u64"))
        # x = sig * 2**(e-23), e in [11,127] on this path.
        e = self.save(make("max", 11, make("min", 127, (bits >> 23) - 127)))
        cut = self.save(192 + 23 - e - 62)
        offset = self.save(cut >> 5)
        shift = self.save(cut.bit_and(31))
        words = []
        carry = const(0, "u64")
        for i in range(7):
            t = self.save(sig * const((digits >> (32 * i)) & 0xffffffff, "u64") + carry)
            words.append(self.save(t.bit_and(const(0xffffffff, "u64"))))
            carry = self.save(t >> 32)
        words.append(carry)

        def pick(index):
            word = words[-1]
            for k in range(len(words) - 2, -1, -1):
                word = select(index == k, words[k], word)
            return self.save(word)

        w0, w1, w2 = (pick(offset + i) for i in range(3))
        middle = self.save((w0 >> shift).bit_or(w1 << (32 - shift)))
        high = select(shift == 0, const(0, "u64"), w2 << ((64 - shift).bit_and(63)))
        window = self.save(middle.bit_or(high))
        # 2 integer bits followed by a 62-bit fraction, rounded to nearest.
        # Separate the carry into the quadrant from the signed remainder.
        # Adding half a unit to an almost-full 64-bit word would overflow
        # during SDK replay even though hardware would wrap that addition.
        high3 = self.save((window >> 61).cast("i32"))
        quadrant = self.save(((high3 + 1) >> 1).bit_and(3))
        fraction = window.bit_and(const((1 << 62) - 1, "u64")).cast("i64")
        centered = self.save(fraction - (high3.bit_and(1).cast("i64") << 62))
        return quadrant, centered.cast("f32") * (math.pi / 2**63)

    def atan(self, x):
        a = self.save(self.s.abs(x))
        inv = a > 1.0
        small = self.save(select(inv, 1.0 / a, a))
        shift = small > math.tan(math.pi / 8)
        t = self.save(select(shift, (small - 1.0) / (small + 1.0), small))
        z = self.save(t * t)
        u = self.save(t * _poly(z, [(-1.0)**k / (2 * k + 1) for k in range(12)]))
        v = self.save(select(shift, u + math.pi / 4, u))
        out = self.save(select(inv, math.pi / 2 - v, v))
        return select(x < 0.0, -out, out)

    def erf(self, x):
        a = self.save(self.s.abs(x))
        z = self.save(a * a)
        small = self.save(a * (2 / math.sqrt(math.pi)) * _poly(z, [(-1.0)**k / (math.factorial(k) * (2 * k + 1))
                                                                   for k in range(17)]))
        # Laplace continued fraction for erfc, used away from the origin.
        t = self.save(make("max", 1.25, a))
        tail = t
        for n in range(32, 0, -1):
            tail = self.save(t + (0.5 * n) / tail)
        large = self.save(1.0 - self.exp(-z) / (math.sqrt(math.pi) * tail))
        y = self.save(select(a < 1.25, small, large))
        return select(x < 0.0, -y, y)

    def pow(self, x, y):
        a = self.save(self.s.abs(x))
        integer = self.trunc(y) == y
        odd = self.save(make("and", integer, self.s.abs(y - self.trunc(y * 0.5) * 2.0) == 1.0))
        raw = self.exp(y * self.log(a))
        sign = self.s.bits(x, "i32") < 0
        result = self.save(select(make("and", sign, odd), -raw, raw))
        invalid = make("and", make("and", x < 0.0, ~integer), ~self.s.is_inf(x))
        result = select(make("and", invalid, ~self.s.is_inf(y)), self.nan, result)
        unit = make("or", make("or", x == 1.0, y == 0.0), make("and", a == 1.0, self.s.is_inf(y)))
        return select(unit, 1.0, result)


def evaluate_math(scalar, name, args, ty):
    math_ops = Math(scalar)
    require(ty in ("f32", "f16", "bf16"), f"unsupported result type for {name}")
    x, *rest = [cast(a, "f32") for a in args]
    if name == "math.floor":
        result = math_ops.floor(x)
    elif name == "math.ceil":
        result = -math_ops.floor(-x)
    elif name == "math.exp":
        result = math_ops.exp(x)
    elif name == "math.exp2":
        result = math_ops.exp(x * math.log(2))
    elif name == "math.log":
        result = math_ops.log(x)
    elif name == "math.log2":
        result = math_ops.log(x) * math.log2(math.e)
    elif name in ("__hmf_recipf", "__hmf_rcpf"):
        result = 1.0 / x
    elif name == "__hmf_log1pf":
        u = math_ops.save(1.0 + x)
        correction = (x - (u - 1.0)) / u
        result = math_ops.log(u) + select(make("or", u == 0.0, scalar.is_inf(u)), 0.0, correction)
    elif name in ("math.sin", "math.cos", "__hmf_tanf"):
        sin, cos = math_ops.sincos(x)
        result = {"math.sin": sin, "math.cos": cos, "__hmf_tanf": sin / cos}[name]
    elif name == "__hmf_tanhf":
        a = scalar.abs(x)
        e = math_ops.exp(-2.0 * a)
        pos = select(a < 0.00025, a, (1.0 - e) / (1.0 + e))
        result = select(x < 0.0, -pos, pos)
    elif name == "__hmf_atanf":
        result = math_ops.atan(x)
    elif name == "__hmf_powf":
        result = math_ops.pow(x, rest[0])
    elif name == "math.erf":
        result = math_ops.erf(x)
    elif name in ("__hmf_fmod_fp32", "arith.remf"):
        y = rest[0]
        result = select(scalar.is_inf(y), x, x - math_ops.trunc(x / y) * y)
    else:
        raise Unsupported(f"unmapped scalar operation {name}")
    return cast(result, ty)
