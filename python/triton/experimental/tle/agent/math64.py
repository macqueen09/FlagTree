"""Range reduction and scalar transcendental operations for binary64 SSA.

Use signed Q60 intermediates on the reduced interval. Two 30-bit limbs keep
all products within i64. Transcendental results are approximations. They do
not claim correctly rounded libm behavior for all inputs.
"""

from math import factorial

from cake_ir import make

from .binary64 import INF, NAN, ONE, POS_ONE, SIGN, UNIT, ZERO, _and, _max, _min, _or, word
from .scalar import const, select

Q = 1 << 60
LN2 = 799144290325165979
HALF_PI = 1811004864519280711
TWICE_LOG2E = 3326628274461080623
# floor(2/pi * 2**1260). The reduction needs the low two quotient bits,
# 60 fraction bits and three extra 28-bit limbs before multiplying by m.
TWO_OVER_PI = int(
    "a2f9836e4e441529fc2757d1f534ddc0db6295993c439041fe5163abdebbc561"
    "b7246e3a424dd2e006492eea09d1921cfe1deb1cb129a73ee88235f52ebb4484"
    "e99c7026b45f7e413991d639835339f49c845f8bbdf9283b1ff897ffde05980f"
    "ef2f118b5a0a6d1f6d367ecf27cb09b74f463f669e5fea2d7527bac7ebe5f17"
    "b3d0739f78a5292ea6bfb5fb11f8d5d0856033046fc7b6babf0cfbc209af", 16)


def _mul(save, x, y):
    base = word((1 << 30) - 1)
    xh, xl = save(x >> 30), save(x.bit_and(base))
    yh, yl = save(y >> 30), save(y.bit_and(base))
    cross = save(xh * yl + yh * xl + ((xl * yl) >> 30))
    return save(xh * yh + ((cross + (1 << 29)) >> 30))


def _horner(save, x, coefficients):
    state = word(coefficients[-1])
    for c in reversed(coefficients[:-1]):
        state = save(word(c) + _mul(save, x, state))
    return state


def _fraction(save, a):
    """Low 60 fraction bits of |x|, for |x| <= 2048."""
    power = save(a.exponent + 8)
    left = save(_min(_max(power, 0), 20))
    mask = save((ONE << (60 - left)) - ONE)
    right = save(_min(_max(-power, 0), 54))
    return save((a.mantissa.bit_and(mask) << left) >> right)


def _exp(core, a, natural):
    save = core.save
    whole = save(_min(core.trunc_abs(a), word(2048)))
    frac = _fraction(save, a)
    if natural:
        # Keeping 50 fraction bits in the high part avoids overflow in
        # k*ln(2). Subtract the remaining ten bits after range reduction.
        scale = 1 << 10
        hi, lo = divmod(LN2, scale)
        fixed = save((whole << 50) + (frac >> 10))
        k = save(make("div", fixed + word(hi // 2), word(hi), dtype="i64"))
        r = save((fixed - k * word(hi)) * scale + frac.bit_and(word(scale - 1)) - k * lo)
    else:
        carry = save((frac >= word(Q // 2)).cast("i64"))
        k = save(whole + carry)
        r = _mul(save, save(frac - (carry << 60)), word(LN2))
    k = save(select(a.negative, -k, k).cast("i32"))
    r = save(select(a.negative, -r, r))
    # exp(r), |r| <= ln(2)/2. The first omitted term is smaller than 2^-65.
    poly = _horner(save, r, [(Q + factorial(i) // 2) // factorial(i) for i in range(16)])
    result = core.pack(const(False, "bool"), poly, k - 60)
    extreme = select(a.negative, ZERO, INF)
    return select(a.nan, NAN, select(a.exponent > 10, extreme, result))


def _log2(core, a):
    """log2(|x|) via the odd series in z=(m-1)/(m+1), |z|<=0.172."""
    save = core.save
    above = save(a.mantissa > word(6369051672525773))
    center = save(UNIT << above.cast("i32"))
    delta = save(select(a.zero, ZERO, a.mantissa - center))
    denominator = save(a.mantissa + center)
    remainder = save(select(delta < ZERO, -delta, delta))
    value = ZERO
    for _ in range(10):
        dividend = save(remainder << 6)
        digit = save(make("div", dividend, denominator, dtype="i64"))
        remainder = save(dividend - digit * denominator)
        value = save((value << 6) + digit)
    z = save(select(delta < ZERO, -value, value))
    z2 = _mul(save, z, z)
    series = _horner(save, z2, [(TWICE_LOG2E + j // 2) // j for j in range(1, 26, 2)])
    log = _mul(save, z, series)
    residual = save(core.pack(log < ZERO, select(log < ZERO, -log, log), -60))
    integer = save(core.integer(a.exponent + above.cast("i32"), False))
    return save(core.add(core.parts(integer), core.parts(residual)))


def _pow(core, a, b):
    save = core.save
    one = a.magnitude == POS_ONE
    # The fractional bit count controls real-domain and parity decisions.
    shift = save(_min(_max(52 - b.exponent, 0), 53))
    integer = save(b.mantissa.bit_and((ONE << shift) - ONE) == ZERO)
    odd = _and(_and(integer, b.exponent <= 52), (b.mantissa >> shift).bit_and(ONE) != ZERO)
    sign = select(_and(a.negative, odd), SIGN, ZERO)
    log = _log2(core, a)
    argument = save(core.product(core.parts(log), b))
    normal = save(_exp(core, core.parts(argument), False))
    regular = select(_and(a.negative, make("not", integer)), NAN, normal.bit_or(sign))
    infinite = select(a.zero != b.negative, ZERO, INF).bit_or(sign)
    result = select(_or(a.zero, a.inf), infinite, regular)
    limit = select((a.magnitude < POS_ONE) != b.negative, ZERO, INF)
    result = select(b.inf, select(one, POS_ONE, limit), result)
    result = select(_or(a.nan, b.nan), NAN, result)
    return select(_or(b.zero, a.raw == POS_ONE), POS_ONE, result)


def _quadrant(core, a):
    """Payne-Hanek reduction of |x|, retaining the quadrant and signed remainder."""
    save = core.save
    bits = 28
    mask = word((1 << bits) - 1)
    shift = save(1260 - _max(a.exponent, -1) - 8)
    index = save(shift // bits)
    offset = save(shift - index * bits)

    def limb(j):
        # Pure mux, independent of memory. Zero extend the high end.
        result = ZERO
        for i in range(5, 45):
            value = (TWO_OVER_PI >> (bits * i)) & ((1 << bits) - 1)
            result = save(select(index == i - j, word(value), result))
        return result

    low, high = save(a.mantissa.bit_and(mask)), save(a.mantissa >> bits)
    digits = []
    carry = prev = ZERO
    for j in range(-3, 4):
        current = limb(j)
        acc = save(current * low + prev * high + carry)
        carry = save(acc >> bits)
        if j >= 0:
            digits.append(save(acc.bit_and(mask)))
        prev = current
    lo = save((digits[0] + (digits[1] << bits)) >> offset)
    hi_mask = save((ONE << (6 + offset)) - ONE)
    hi = save((digits[2] + (digits[3] << bits)).bit_and(hi_mask))
    scaled = save(lo + (hi << (56 - offset)))
    quarter = save((scaled + word(Q // 2)) >> 60)
    frac = save(scaled - (quarter << 60))
    r = _mul(save, frac, word(HALF_PI))
    small = a.exponent < -1
    return save(select(small, ZERO, quarter.bit_and(word(3)))), save(select(small, _fraction(save, a), r))


def _trig(core, a, cosine):
    save = core.save
    quadrant, r = _quadrant(core, a)
    squared = _mul(save, r, r)

    def coefficient(n):
        mag = (Q + factorial(n) // 2) // factorial(n)
        return -mag if (n // 2) % 2 else mag

    sine = _mul(save, r, _horner(save, squared, [coefficient(n) for n in range(1, 20, 2)]))
    cos = _horner(save, squared, [coefficient(n) for n in range(0, 21, 2)])
    phase = save((quadrant + int(cosine)).bit_and(word(3)))
    chosen = save(select(phase.bit_and(ONE) == ZERO, sine, cos))
    negative = (phase >= word(2)) != (chosen < ZERO)
    if not cosine:
        negative = negative != a.negative
    result = core.pack(negative, select(chosen < ZERO, -chosen, chosen), -60)
    tiny = POS_ONE if cosine else a.raw
    return select(a.magnitude >= INF, NAN, select(a.exponent < -27, tiny, result))


def evaluate(core, name, a, args):
    if name in ("math.log", "math.log2"):
        log = _log2(core, a)
        if name == "math.log":
            ln2 = word(0x3FE62E42FEFA39EF)
            log = core.product(core.parts(log), core.parts(ln2))
        valid = select(a.inf, INF, log)
        return select(a.zero, INF.bit_or(SIGN), select(_or(a.negative, a.nan), NAN, valid))
    if name == "__tle_pow_f64":
        return _pow(core, a, core.parts(args[1]))
    if name in ("math.exp", "math.exp2"):
        return _exp(core, a, name == "math.exp")
    return _trig(core, a, name == "math.cos")
