"""BF16 storage and scalar arithmetic for the dav-2201 AIV.

BiSheng 9 rejects scalar bfloat16_t conversions. Keep the 16 physical bits
in signed storage, extend by shifting in zeros, and round FP32 to nearest,
ties to even. Vector Cast and Cube paths retain their native BF16 types.
"""
import struct

from cake_ir import make

from .reader import require


def _narrow(value):
    if isinstance(value, dict):
        bits = value["bits"]
    else:
        bits, = struct.unpack("<I", struct.pack("<f", value))
    high = bits >> 16
    if bits & 0x7fffffff > 0x7f800000:
        high |= 0x40
    else:
        high += ((bits & 0xffff) + 0x7fff + (high & 1)) >> 16
    return high if high < 32768 else high - 65536


def encode(scalar, x):
    word = scalar.save(scalar.bits(x, "i32"))
    upper = scalar.save(word >> 16)
    bias = upper.bit_and(1) + 0x7fff
    increase = (word.bit_and(0xffff) + bias) >> 16
    nan = word.bit_and(0x7fffffff) > 0x7f800000
    return make("select", nan, make("bit_or", upper, 0x40), upper + increase).cast("i16")


def decode(scalar, x):
    require(x.dtype == "i16", "invalid scalar BF16 storage")
    return scalar.bits(x.cast("i32") * 65536, "f32")


def legalize(graph):
    types = graph["types"]
    if not any("bf16" in t for t in types.values()):
        return graph
    operations = []
    for op in graph["ops"]:
        key = op["name"]
        indices = [i for i, k in enumerate(op["inputs"]) if "bf16" in types[k]]
        result = any("bf16" in types[k] for k in op["outputs"])
        if indices or result:
            attrs = dict(op["attrs"])
            if key == "arith.constant":
                attrs["value"] = _narrow(attrs["value"])
            elif key in ("tt.bitcast", "arith.bitcast", "arith.select"):
                pass  # Preserve the storage bits.
            elif key.startswith(
                ("arith.", "math.")) or key in ("tt.precise_divf", "tt.precise_sqrt", "tt.extern_elementwise"):
                require(len(op["outputs"]) == 1, "expected single-result BF16 arithmetic")
                attrs["bf16_operands"] = indices
                attrs["bf16_result"] = result
            elif key.startswith("tt.atomic") or key in ("ascend.sort", "tt.histogram"):
                raise ValueError(f"no scalar BF16 legalization for {key}")
            op = dict(op, attrs=attrs)
        operations.append(op)
    return dict(graph, ops=operations, types={k: ty.replace("bf16", "i16") for k, ty in types.items()})
