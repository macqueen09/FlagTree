"""Portable numerical operations for Ascend TLE kernels."""
import triton
import triton.language as tl


@tl.core.builtin
def _in_range_histogram(input, num_bins, _semantic=None):
    return _semantic.histogram(input, tl.core._unwrap_if_constexpr(num_bins), None)


@triton.jit
def checked_histogram(input, num_bins: tl.constexpr, mask=None):
    """Keep excluded samples out of bin zero on the native Ascend route."""
    valid = (input >= 0) & (input < num_bins)
    if mask is not None:
        enabled = tl.core.to_tensor(mask)
        tl.static_assert(enabled.dtype == tl.int1, "Mask must have boolean scalar type")
        valid = valid & enabled
    # Native kernels may count arbitrary out-of-range or masked lanes. Feed
    # only valid indices, then remove exactly the zeroes we introduced.
    clean = tl.where(valid, input, 0).to(input.dtype)
    counts = _in_range_histogram(clean, num_bins)
    excluded = tl.sum((~valid).to(tl.int32), axis=0)
    return counts - tl.where(tl.arange(0, num_bins) == 0, excluded, 0)


@triton.jit
def umulhi32(x, y):
    """Upper half of an unsigned 32x32 product, including high-bit operands."""
    a = tl.core.to_tensor(x).to(tl.uint32)
    b = tl.core.to_tensor(y).to(tl.uint32)
    lo_a = a & 0xffff
    lo_b = b & 0xffff
    # Explicit masking also works when a backend uses an arithmetic shift.
    hi_a = (a >> 16) & 0xffff
    hi_b = (b >> 16) & 0xffff
    carry = ((lo_a * lo_b) >> 16) & 0xffff
    mid = hi_a * lo_b + carry
    cross = ((mid & 0xffff) + lo_a * hi_b) >> 16
    return hi_a * hi_b + ((mid >> 16) & 0xffff) + (cross & 0xffff)


@triton.jit
def sort_pairs(x, valid: tl.constexpr, descending: tl.constexpr = False):
    """Stable rank-one order using full-width partner reads on Ascend.

    Padding follows all live keys, including infinities and NaNs. Compare
    original indices on equal keys so that the result is stable. Keep the
    entire vector aligned even in the final stages of the sorting network.
    """
    width: tl.constexpr = x.shape[0]
    levels: tl.constexpr = tl.standard._log2(width)
    tl.static_assert(len(x.shape) == 1 and width >= 32)
    tl.static_assert(0 < valid and valid <= width and width == (1 << levels))
    lane = tl.arange(0, width)
    # gather on 2201 accepts FP32, but not INT32, as its source.
    # All lane indices are exactly representable at this width.
    tl.static_assert(width <= (1 << 24))
    idx = lane.to(tl.float32)
    for level in tl.static_range(1, levels + 1):
        for step in tl.static_range(level):
            peer = lane ^ (1 << (level - step - 1))
            y = tl.gather(x, peer, axis=0)
            j = tl.gather(idx, peer, axis=0)
            if descending:
                before = (x > y) | ((x != x) & (y == y))
            else:
                before = (x < y) | ((x == x) & (y != y))
            equal = (x == y) | ((x != x) & (y != y))
            less = before | (equal & (idx < j))
            if valid < width:
                less = ((idx < valid) & ((j >= valid) | less)) | ((idx >= valid) & (j >= valid) & (idx < j))
            first = ((lane & (1 << level)) == 0) == (lane < peer)
            keep = less == first
            x = tl.where(keep, x, y)
            idx = tl.where(keep, idx, j)
    return x, idx.to(tl.int32)


@triton.jit
def _leading_bit(x):
    # Avoid clz and 64-bit floating point conversions on dav-2201.
    pos = (x & 0).to(tl.int32)
    for step in tl.static_range(6):
        upper = x >> (32 >> step)
        pos = tl.where(upper > 0, pos + (32 >> step), pos)
        x = tl.where(upper > 0, upper, x)
    return pos


@triton.jit
def _components(x):
    bits = tl.core.to_tensor(x).to(tl.float32).to(tl.int32, bitcast=True)
    mag = bits & 0x7fffffff
    exponent = mag >> 23
    frac = (mag & 0x7fffff) | tl.where(exponent == 0, 0, 0x800000)
    reduced = frac
    count = frac & 0
    for step in tl.static_range(5):
        upper = reduced >> (16 >> step)
        count = tl.where(upper > 0, count + (16 >> step), count)
        reduced = tl.where(upper > 0, upper, reduced)
    shift = 23 - count
    significand = (frac << shift).to(tl.int64)
    power = tl.where(mag == 0, -1000, tl.maximum(exponent, 1) - 127 - shift)
    return mag, bits < 0, significand, power


@triton.jit
def _aligned(mantissa, distance, negative):
    shift = tl.minimum(distance, 62).to(tl.int64)
    whole = mantissa >> shift
    jammed = whole | (((whole << shift) != mantissa).to(tl.int64))
    return tl.where(negative, -jammed, jammed)


@triton.jit
def fma32(x, y, z):
    """FP32 fused multiply-add via a wide integer product and one rounding.

    Ascend compiler configurations that expand math.fma to separate rounded
    operations lose cancellation bits. Keep a sticky bit when exponents differ
    and apply round-to-nearest-even, including subnormal results.
    """
    ax, sx, mx, ex = _components(x)
    ay, sy, my, ey = _components(y)
    az, sz, mz, ez = _components(z)
    product = mx * my
    carry = (product >= (1 << 47)).to(tl.int32)
    ep = ex + ey + carry
    high = tl.maximum(ep, ez)
    sp = sx != sy
    left = _aligned(product << (14 - carry).to(tl.int64), high - ep, sp)
    right = _aligned(mz << 37, high - ez, sz)
    total = left + right
    mag = tl.where(total < 0, -total, total)
    index = _leading_bit(mag)
    power = high + index - 60
    shift = index - 23 + tl.maximum(0, -126 - power)
    r = tl.minimum(62, tl.maximum(0, shift)).to(tl.int64)
    l = tl.maximum(0, -shift).to(tl.int64)
    leading = (mag >> r) << l
    tail = mag - ((mag >> r) << r)
    half = ((r & 0) + 1) << tl.where(r == 0, 0, r - 1)
    up = (tail > half) | ((tail == half) & ((leading & 1) != 0))
    rounded = tl.where(shift > 62, 0, leading + up.to(tl.int64))
    raw = (tl.maximum(0, power + 126).to(tl.int64) << 23) + rounded
    positive = tl.where(mag == 0, 0, tl.where(raw > 0x7f800000, 0x7f800000, raw).to(tl.int32))
    sign = ((mag == 0) & sp & sz) | (total < 0)
    result = (positive | tl.where(sign, -2147483648, 0)).to(tl.float32, bitcast=True)
    infinite = (ax >= 0x7f800000) | (ay >= 0x7f800000)
    return tl.where(infinite, x * y + z, tl.where(az >= 0x7f800000, z, result))


@triton.jit
def tan64(x):
    """Keep range reduction and division in binary64 on the Agent route."""
    return tl.sin(x) / tl.cos(x)


@tl.core.extern
def pow64(x, exponent, _semantic=None):
    """Pure Common IR marker consumed only by the binary64 Agent legalizer."""
    return tl.core.extern_elementwise("", "", [x, exponent], {(tl.float64, tl.float64): ("__tle_pow_f64", tl.float64)},
                                      is_pure=True, _semantic=_semantic)


@tl.core.extern
def ldexp64(x, exponent, _semantic=None):
    return tl.core.extern_elementwise("", "", [x, exponent], {(tl.float64, tl.int32): ("__tle_ldexp_f64", tl.float64)},
                                      is_pure=True, _semantic=_semantic)


@triton.jit
def rint32(x):
    """Round to integral, nearest even. Preserve signed zero and special values."""
    value = x.to(tl.float32)
    # A binary32 value with exponent >= 23 already has no fraction.
    active = tl.abs(value) < 8388608.0
    a = tl.where(active, tl.abs(value), 0.0)
    floor = tl.floor(a)
    frac = a - floor
    odd = (floor.to(tl.int32) & 1) != 0
    inc = (frac > 0.5) | ((frac == 0.5) & odd)
    result = floor + inc.to(tl.float32)
    sign = value.to(tl.int32, bitcast=True) & (-2147483647 - 1)
    signed = (result.to(tl.int32, bitcast=True) | sign).to(tl.float32, bitcast=True)
    return tl.where(active, signed, value).to(x.dtype)


@triton.jit
def powi32(x, exponent):
    """Preserve exponent parity past 2**24 and the magnitude of INT32_MIN."""
    wide = exponent.to(tl.int64)
    negative = wide < 0
    magnitude = tl.where(negative, -wide, wide).to(tl.uint32)
    base = tl.where(negative, 1.0 / x, x)
    result = 1.0
    for bit in tl.static_range(32):
        result = tl.where(((magnitude >> bit) & 1) != 0, result * base, result)
        base = base * base
    return result


def ascend_intrinsic(fn):
    """Resolve generic Triton libdevice declarations only for opt-in TLE."""
    from triton.language.extra import libdevice as declarations
    from triton.language.extra.cann import libdevice as cann

    name = getattr(fn, "__name__", None)
    if not name or getattr(declarations, name, None) is not fn:
        return fn
    if name in ("nearbyint", "rint"):
        return rint32
    if name in ("div_rn", "exp", "sin", "cos"):
        return getattr(tl.math, name)
    if name in ("pow", "atan", "tan", "tanh", "cyl_bessel_i0", "erfinv", "nextafter"):
        return getattr(cann, name)
    return fn


@triton.jit
def cumsum(x, axis: tl.constexpr, reverse: tl.constexpr = False, dtype: tl.constexpr = None):
    """Exclusive integral scan and its total, as used by TLE radix histograms."""
    if dtype is not None:
        x = x.to(dtype)
    tl.static_assert(x.dtype.is_int(), "TLE histogram scan expects an integral input")
    # Subtraction implements an exclusive scan exactly in modular arithmetic.
    prefix = tl.cumsum(x, axis=axis, reverse=reverse)
    return prefix - x, tl.sum(x, axis=axis)


@triton.jit
def nextafter32(x, y):
    """Step a binary32 encoding by one ULP, including subnormals and signed zeros."""
    ix = x.to(tl.int32, bitcast=True)
    iy = y.to(tl.int32, bitcast=True)
    ax = ix & 0x7FFFFFFF
    ay = iy & 0x7FFFFFFF
    is_nan = (ax > 0x7F800000) | (ay > 0x7F800000)
    away = ((ix < 0) == (iy < 0)) & (ax < ay)
    # Move only finite nonzero inputs or infinities that point inwards.
    # Avoid overflowing signed arithmetic even in unselected SSA lanes.
    active = (ax != 0) & ~is_nan
    safe = tl.where(active, ix, 1)
    moved = safe + tl.where(away, 1, -1)
    unit = tl.where(iy < 0, -2147483647, 1)
    stepped = tl.where(ax == 0, unit, moved)
    equal = (ix == iy) | ((ax == 0) & (ay == 0))
    result = tl.where(is_nan, 0x7FC00000, tl.where(equal, iy, stepped))
    return result.to(tl.float32, bitcast=True)
