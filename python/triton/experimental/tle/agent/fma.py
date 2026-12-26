"""Single-rounding FP32 multiply-add for AIV scalar schedules.

The 2201 scalar target lacks an fmaf intrinsic. An unfused multiply can
overflow or round before cancellation. Work with the exact 48-bit product,
align at bit 60 with sticky bits and round once, ties to even.
"""
from cake_ir import make
from .scalar import const, select
from .reader import require


def fused_multiply_add(s, x, y, z):
    require(x.dtype == y.dtype == z.dtype == "f32", "expected FP32 fma")
    save = s.save
    zero = const(0, "i64")
    one = const(1, "i64")
    inf = 0x7f800000

    def parts(value):
        raw = save(s.bits(value, "i32"))
        mag = save(raw.bit_and(0x7fffffff))
        exponent = save(mag >> 23)
        frac = save(mag.bit_and(0x7fffff).bit_or(select(exponent == 0, 0, 1 << 23)))
        shift = save(s.b.call("clz32", frac.cast("u32"), dtype="i32") - 8)
        mantissa = save((frac << shift).cast("i64"))
        power = save(select(mag == 0, -1000, make("max", exponent, 1) - 127 - shift))
        return mag, raw < 0, mantissa, power

    ax, sx, mx, ex = parts(x)
    ay, sy, my, ey = parts(y)
    az, sz, mz, ez = parts(z)
    product = save(mx * my)
    carry = save((product >= const(1 << 47, "i64")).cast("i32"))
    ep = save(ex + ey + carry)
    high = save(make("max", ep, ez))

    def align(mantissa, exponent, negative):
        distance = save(make("min", high - exponent, 62))
        whole = save(mantissa >> distance)
        jammed = save(whole.bit_or(((whole << distance) != mantissa).cast("i64")))
        return select(negative, -jammed, jammed)

    sp = save(sx != sy)
    total = save(align(product << (14 - carry), ep, sp) + align(mz << 37, ez, sz))
    mag = save(select(total < zero, -total, total))
    index = save(63 - s.b.call("clz64", mag.cast("u64"), dtype="i32"))
    power = save(high + index - 60)
    shift = save(index - 23 + make("max", 0, -126 - power))
    right = save(make("min", 62, make("max", 0, shift)))
    left = save(make("max", 0, -shift))
    leading = save((mag >> right) << left)
    tail = save(mag - ((mag >> right) << right))
    half = save(one << make("max", right - 1, 0))
    odd = leading.bit_and(one) != zero
    up = make("or", tail > half, make("and", tail == half, odd))
    rounded = save(select(shift > 62, zero, leading + up.cast("i64")))
    raw = save((make("max", 0, power + 126).cast("i64") << 23) + rounded)
    positive = save(select(mag == zero, 0, make("min", raw, const(inf, "i64")).cast("i32")))
    negative_zero = make("and", mag == zero, make("and", sp, sz))
    sign = make("or", negative_zero, total < zero)
    result = s.bits(positive.bit_or(select(sign, -(1 << 31), 0)), "f32")
    nonfinite_mul = make("or", ax >= inf, ay >= inf)
    return select(nonfinite_mul, x * y + z, select(az >= inf, z, result))
