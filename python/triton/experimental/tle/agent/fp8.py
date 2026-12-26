"""FP8 conversion on AIV through an explicit byte representation.

A dav-2201 scalar register does not have an FP8 type. Arithmetic remains
FP32. The map is limited to typed conversions, byte-preserving operations
and storage. Dot operands are decoded into FP32 before multiplication.
"""

import re
import struct

from cake_ir import make

from .reader import require
from .scalar import const, select

# Fraction bits, exponent bias, largest finite code.
FORMATS = {"f8E4M3FN": (3, 7, 126), "f8E5M2": (2, 15, 123)}
_PATTERN = re.compile("|".join(FORMATS))
_TRANSPARENT = {
    "tt.bitcast",
    "arith.bitcast",
    "arith.select",
    "tt.addptr",
    "tt.make_tensor_ptr",
    "tt.advance",
    "tt.splat",
    "tt.reshape",
    "tt.unsplat",
    "tt.broadcast",
    "tt.trans",
    "tt.expand_dims",
    "tt.load",
    "tt.store",
    "tt.return",
    "tt.join",
    "tt.split",
    "tt.cat",
    "tt.gather",
    "tile.alloc",
    "tile.copy",
    "tile.to_tensor",
    "tile.store_tensor",
    "tile.subview",
    "tile.gm_offset",
}


def _bits(x):
    return struct.unpack("<i", struct.pack("<f", x))[0]


def encode(scalar, x, fmt):
    """Round FP32 magnitude to nearest even once, including the normal boundary."""
    require(x.dtype == "f32", "expected FP32 input for FP8 narrowing")
    m, bias, last = FORMATS[fmt]
    drop = 23 - m
    delta = (127 - bias) << 23
    word = scalar.save(scalar.bits(x, "i32"))
    raw = scalar.save(word.bit_and(0x7fffffff))
    # Clamp the integer add *before* rounding. Exceptional values are
    # selected below, never passed through an overflowing signed add.
    capped = scalar.save(make("min", raw, delta + (last << drop)))
    base = scalar.save(capped >> drop)
    tail = capped.bit_and((1 << drop) - 1)
    rounded = ((tail + ((1 << (drop - 1)) - 1)) + base.bit_and(1)) >> drop
    normal = scalar.save(base - (delta >> drop) + rounded)

    # Halfway points between subnormals are exact powers-of-two multiples.
    # This does not depend on hardware subnormal or flush-to-zero behavior.
    step = 2.0**(1 - bias - m)
    tiny = const(0, "i32")
    for low in range(1 << m):
        threshold = _bits((low + 0.5) * step)
        gt = raw >= threshold if low & 1 else raw > threshold
        tiny = select(gt, low + 1, tiny)
    magnitude = scalar.save(select(raw < delta + (1 << 23), tiny, normal))
    if fmt == "f8E4M3FN":
        # 464 is halfway between 448 (even) and the reserved NaN code.
        finite = select(raw > _bits(464.0), 127, magnitude)
    else:
        overflow = select(raw >= _bits(61440.0), 124, magnitude)
        finite = select(raw > 0x7f800000, 127, overflow)
    code = scalar.save(finite)
    return select(word < 0, code - 128, code).cast("i8")


def decode(scalar, x, fmt):
    """Extend the FP8 payload exactly. Preserve signed zero and NaN sign."""
    require(x.dtype == "i8", "expected a signed byte of FP8 storage")
    m, bias, last = FORMATS[fmt]
    code = scalar.save(x.cast("i32").bit_and(127))
    bits = scalar.save((code << (23 - m)) + ((127 - bias) << 23))
    small = scalar.bits(code.cast("f32") * const(2.0**(1 - bias - m), "f32"), "i32")
    value = scalar.save(select(code < (1 << m), small, bits))
    if fmt == "f8E4M3FN":
        special = const(0x7fc00000, "i32")
    else:
        special = (code.bit_and(3) << 21).bit_or(0x7f800000)
    magnitude = scalar.save(select(code > last, special, value))
    negative = magnitude.bit_or(const(-(1 << 31), "i32"))
    return scalar.bits(select(x < 0, negative, magnitude), "f32")


def legalize(graph):
    types = dict(graph["types"])
    formats = {k: match[0] for k, ty in types.items() if (match := _PATTERN.search(ty))}
    if not formats:
        return graph
    ops = []
    for op in graph["ops"]:
        used = {formats[k] for k in op["inputs"] + op["outputs"] if k in formats}
        if used:
            key = op["name"]
            require(len(used) == 1, "mixed FP8 formats need an explicit FP32 intermediate")
            if key == "arith.constant":
                value = op["attrs"].get("value")
                require(type(value) in (float, int) and value == 0, "unsupported FP8 literal")
                # Keep the sign bit of a negative zero used for padding.
                op = dict(op, attrs=dict(op["attrs"], value=-128 if _bits(value) < 0 else 0))
            elif key == "tt.dot":
                require(
                    len(op["inputs"]) == 3 and len(op["outputs"]) == 1,
                    "expected two FP8 dot operands and an accumulator")
                lhs, rhs, acc = op["inputs"]
                dst, = op["outputs"]
                require(lhs in formats and rhs in formats and types[acc] == types[dst] and types[acc].endswith("xf32>"),
                        "expected FP8 dot with FP32 accumulator")
                expanded = []
                for index, src in enumerate((lhs, rhs)):
                    # Insert a regular typed conversion so the two dot paths
                    # (AIV scalar and AIV vector) share the bit-exact decoder.
                    name = f"{dst}_widen{index}"
                    require(
                        name not in types and re.fullmatch(r"tensor<(?:[0-9]+x){2,3}" + formats[src] + ">", types[src]),
                        "invalid FP8 dot tensor")
                    types[name] = _PATTERN.sub("f32", types[src])
                    ops.append(
                        dict(op, name="tt.fp_to_fp", inputs=[src], outputs=[name],
                             attrs=dict(fp8=formats[src], narrow=False)))
                    expanded.append(name)
                op = dict(op, inputs=expanded + [acc])
            elif key == "tt.fp_to_fp":
                src, = op["inputs"]
                dst, = op["outputs"]
                narrow = dst in formats
                other = types[src if narrow else dst]
                require(other == "f32" or other.endswith("xf32>"), "expected FP32 counterpart for FP8 cast")
                require(op["attrs"].get("rounding") == ("rtne" if narrow else None),
                        "unsupported or missing FP8 rounding mode")
                op = dict(op, attrs=dict(op["attrs"], fp8=next(iter(used)), narrow=narrow))
            else:
                require(key in _TRANSPARENT, f"unsupported FP8 operation {key}")
        ops.append(op)
    return dict(graph, ops=ops, types={k: _PATTERN.sub("i8", t) for k, t in types.items()})
