"""Typed element semantics shared by the AIV lane, scan and indexing paths."""
from cake_ir import make
from cake_ir.expr import E, lift
from .dense import ARITH, CMP, CONVERT
from .reader import Unsupported, require


def dtype(ty):
    if ty.startswith("tensor<"):
        ty = ty[:-1].split("x")[-1]
    ty = {"i1": "bool", "index": "i32"}.get(ty, ty)
    require(ty in ("bool", "i8", "i16", "i32", "i64", "f16", "bf16", "f32"), f"unsupported scalar type {ty}")
    return ty


def const(value, ty):
    return E(lift(value, ty))


def select(c, x, y):
    # Typed SSA operands decide the width of an untyped scalar arm. This
    # matters for i64 pointer offsets whose masked alternate is literal 0.
    if isinstance(x, E) and type(y) in (int, float, bool):
        y = const(y, x.dtype)
    elif isinstance(y, E) and type(x) in (int, float, bool):
        x = const(x, y.dtype)
    return make("select", c, x, y)


def cast(x, dst):
    if x.dtype == dst:
        return x
    if dst == "bool":
        return x != 0
    if x.dtype == "bool" and dst in ("f32", "f16", "bf16"):
        # BiSheng rejects a direct unsigned scalar to float conversion.
        return select(x, const(1.0, dst), const(0.0, dst))
    if x.dtype in ("u8", "u16", "u32") and dst in ("f32", "f16", "bf16"):
        return x.cast("i64").cast(dst)
    return x.cast(dst)


def wrap_i32(value):
    # Keep all intermediate values representable even for the strict scalar
    # interpreter, which rejects an out-of-range integer cast.
    bias = const(1 << 31, "i64")
    mask = const((1 << 32) - 1, "i64")
    return ((value + bias).bit_and(mask) - bias).cast("i32")


class ScalarOps:

    def __init__(self, builder, unique):
        self.b = builder
        self.unique = unique
        self.cost = {}
        self.bit_workspace = None

    def save(self, x):
        # Keep common subexpressions shared. The frozen static proof expands
        # immutable declarations recursively, turning repeated squaring into
        # an exponential tree. Materialize large *payloads* as typed locals.
        # These locals never determine a pointer, transfer bound or loop trip.
        def size(expr):
            if expr.op == "ref":
                return self.cost.get(expr.args[0], 1)
            return 1 + sum(size(a) for a in expr.args if hasattr(a, "op"))

        key = self.unique("s")
        weight = size(lift(x))
        if weight > 48:
            ty = lift(x).dtype
            initial = False if ty == "bool" else 0.0 if ty in ("f32", "f16", "bf16") else 0
            tmp = self.b.bind(key, const(initial, ty))
            return self.b.assign(tmp, x)
        self.cost[key] = weight
        return self.b.bind(key, x)

    def bits(self, value, dst):
        src = value.dtype
        if src == dst:
            return value
        if (src, dst) in (("f32", "u32"), ("f32", "i32"), ("u32", "f32"), ("i32", "f32")):
            return self.b.call(f"bitcast_{src}_{dst}", value, dtype=dst)
        if {src, dst} == {"f16", "i16"}:
            # The SDK's __half_as_ushort is a SIMT intrinsic. AIV can
            # reinterpret a single UB word instead, including signed zeros,
            # denormals and the original NaN payloads. Each read binds a
            # fresh SSA value before the scratch word is reused.
            if self.bit_workspace is None:
                self.bit_workspace = self.b.buffer(self.unique("word"), "UB", "i16", (16, ))
            self.b.write(self.b.view(self.bit_workspace, dtype=src)[0], value)
            return self.b.read(self.unique("word_bits"), self.b.view(self.bit_workspace, dtype=dst)[0])
        raise Unsupported(f"bitcast {src} -> {dst}")

    def integer_float(self, x, dst, unsigned, bfloat):
        """Round a wide signless word through the AIV signed 32-bit converter.

        CANN 9 on dav-2201 can truncate i64 to its low signed word during
        scalar conversion. Keep 30 bits, including guard bits, and jam every
        discarded bit into bit zero before rounding. Right shift of a negative
        signed word rounds down, so the same sticky rule works on both signs.
        For BF16 keep 22 bits to make the intermediate FP32 exact.
        """
        one = const(1, "i64")
        x = self.save(x)
        if unsigned:
            masked = self.save(x.bit_and(const((1 << 63) - 1, "i64")))
            magnitude = masked
        else:
            magnitude = select(x < 0, x.bit_xor(const(-1, "i64")), x)
        leading = self.b.call("clz64", magnitude.bit_or(one).cast("u64"), dtype="i32")
        keep = 22 if bfloat else 30
        shift = make("max", (64 - keep) - leading, 0)
        if unsigned:
            shift = select(x < 0, 64 - keep, shift)
        shift = self.save(shift)
        if unsigned:
            high = select(x < 0, const(1 << (keep - 1), "i64"), const(0, "i64"))
            upper = (masked >> shift).bit_or(high)
        else:
            upper = x >> shift
        sticky = x.bit_and((one << shift) - one) != 0
        reduced = self.save(upper.bit_or(sticky.cast("i64")).cast("i32"))
        scale = self.bits((shift + 127) << 23, "f32")
        return cast(reduced.cast("f32") * scale, dst)

    def unsigned_divmod(self, op, x, y, ty):
        """Interpret MLIR signless words without any out-of-range SDK cast."""
        require(ty in ("i8", "i16", "i32", "i64") and x.dtype == y.dtype == ty, "invalid unsigned division operands")
        if ty != "i64":
            from .indexing import _cast_index
            args = [_cast_index("arith.extui", v, ty, "i64") for v in (x, y)]
            raw = make(op, *args, dtype="i64")
            return _cast_index("arith.trunci", raw, "i64", ty)
        # There is no wider signed scalar. Assemble the unsigned values from
        # their low 63 bits and a high flag. Disassemble the result likewise.
        low = const((1 << 63) - 1, "i64")
        high = const(1 << 63, "u64")

        def unsigned(value):
            return value.bit_and(low).cast("u64").bit_or(select(value < 0, high, const(0, "u64")))

        raw = self.save(make(op, unsigned(x), unsigned(y), dtype="u64"))
        sign = select(raw >= high, const(-(1 << 63), "i64"), const(0, "i64"))
        return raw.bit_and(low.cast("u64")).cast("i64").bit_or(sign)

    def sqrt32(self, value):
        """Correctly rounded FP32 root without a dependency on AscendC::Std::sqrt.

        Normalize subnormals by shifting the fraction, make the exponent
        even, then solve a 48-bit integer root. The initial estimate is at
        most 2x the true root. Six integer Newton iterations leave at most
        one excess unit. The final remainder chooses the nearest result.
        """
        raw = self.save(self.bits(value, "i32"))
        bits = self.save(select((raw > 0), raw, 0x3f800000))
        exponent = self.save(bits >> 23)
        frac = self.save(bits.bit_and(0x7fffff).bit_or(select(exponent == 0, 0, 0x800000)))
        shift = self.save(self.b.call("clz32", frac.cast("u32"), dtype="i32") - 8)
        power = self.save(make("max", exponent, 1) - 127 - shift)
        n = self.save((frac << shift).cast("i64") << (23 + power.bit_and(1)))
        root = const(1 << 24, "i64")
        for _ in range(6):
            root = self.save((root + make("div", n, root, dtype="i64")) >> 1)
        root = self.save(root - (root * root > n).cast("i64"))
        rounded = self.save(root + (n - root * root > root).cast("i64"))
        enc = self.save(((power + 252) >> 1) << 23)
        result = self.bits(enc + rounded.cast("i32"), "f32")
        nan = self.bits(const(0x7fc00000, "i32"), "f32")
        special = make("or", raw.bit_and(0x7fffffff) == 0, raw >= 0x7f800000)
        return select(special, value, select(raw < 0, nan, result))

    def divide_float(self, x, y, ty):
        """Preserve IEEE exceptional results for zero denominators.

        A partial copy zero-fills inactive lanes. The SDK checks every
        scalar expression, including the lanes discarded by a later store.
        Guard the actual divide and construct the signed infinity or quiet
        NaN for *observable* lanes as well. Never replace a real 0/0 by 0.
        """
        operand = lift(y)
        if (operand.op == "literal" and type(operand.args[0]) in (int, float)
                and 2**-14 <= abs(operand.args[0]) <= 65504):
            return make("div", x, y, dtype=ty)
        xb = self.save(self.bits(cast(x, "f32"), "i32"))
        yb = self.save(self.bits(cast(y, "f32"), "i32"))
        zero = yb.bit_and(0x7fffffff) == 0
        ax = xb.bit_and(0x7fffffff)
        nan = make("or", ax == 0, ax > 0x7f800000)
        negative = make("ne", xb < 0, yb < 0)
        inf = select(negative, const(-0x800000, "i32"), const(0x7f800000, "i32"))
        special = self.bits(select(nan, 0x7fc00000, inf), "f32")
        quotient = make("div", x, select(zero, 1.0, y), dtype=ty)
        return select(zero, cast(special, ty), quotient)

    def literal(self, attrs, ty):
        value = attrs["value"]
        if isinstance(value, dict):
            if value["width"] == 16 and ty == "f16":
                bits = value["bits"]
                require(type(bits) is int and 0 <= bits <= 0xffff, "invalid binary16 literal")
                return self.bits(const(bits - 65536 if bits >= 32768 else bits, "i16"), "f16")
            require(value["width"] == 32 and ty in ("f32", "bf16"), "unsupported special float")
            return cast(self.bits(const(value["bits"], "u32"), "f32"), ty)
        return const(value, ty)

    def abs(self, x):
        if x.dtype == "f32":
            return self.bits(self.bits(x, "i32").bit_and(0x7fffffff), "f32")
        return select(x < 0, -x, x)

    def is_nan(self, x):
        return self.bits(cast(x, "f32"), "u32").bit_and(0x7fffffff) > 0x7f800000

    def is_inf(self, x):
        return self.bits(cast(x, "f32"), "u32").bit_and(0x7fffffff) == 0x7f800000

    def compare(self, pred, x, y):
        if pred in CMP:
            return make(CMP[pred], x, y)
        if pred in ("ord", "uno", "one", "ugt", "uge", "ult", "ule", "ueq") and x.dtype.startswith("f"):
            unordered = make("or", self.is_nan(x), self.is_nan(y))
            if pred == "ord":
                return ~unordered
            if pred == "uno":
                return unordered
            if pred == "one":
                return make("and", ~unordered, x != y)
            return make("or", unordered, make(pred[1:], x, y))
        if pred in ("ugt", "uge", "ult", "ule") and x.dtype == y.dtype == "bool":
            # A reduction over a mask compares unsigned i1 as 0 or 1.
            return make(pred[1:], cast(x, "i32"), cast(y, "i32"))
        if pred in ("ugt", "uge", "ult", "ule") and x.dtype.startswith("i"):
            # Flip the sign bit to compare in unsigned order. Casting a
            # negative input to an SDK unsigned scalar can fail verification.
            sign = const(-(1 << (int(x.dtype[1:]) - 1)), x.dtype)
            return make(pred[1:], x.bit_xor(sign), y.bit_xor(sign))
        raise Unsupported(f"predicate {pred}")

    def apply(self, name, attrs, args, ty):
        if "f64_operands" in attrs:
            from .binary64 import Binary64
            return Binary64(self).apply(name, attrs, args, ty)
        if "bf16_operands" in attrs:
            from .bf16 import decode, encode
            values = [decode(self, x) if i in attrs["bf16_operands"] else x for i, x in enumerate(args)]
            result = self._apply(name, attrs, values, "f32" if attrs["bf16_result"] else ty)
            return encode(self, result) if attrs["bf16_result"] else result
        # The AIV scalar unit cannot execute half arithmetic. Extend
        # operands exactly and round each result back at the original SSA
        # boundary, including the intermediate results of fused maps.
        if (name in ARITH or name.startswith("math.")
                or name in ("arith.cmpf", "tt.clampf", "tt.precise_divf", "tt.precise_sqrt")) and any(x.dtype == "f16"
                                                                                                      for x in args):
            wide = [cast(x, "f32") if x.dtype == "f16" else x for x in args]
            result = self._apply(name, attrs, wide, "f32" if ty == "f16" else ty)
            return cast(result, ty)
        return self._apply(name, attrs, args, ty)

    def _apply(self, name, attrs, args, ty):
        if name == "arith.constant":
            return self.literal(attrs, ty)
        x = args[0]
        if name in ("tt.splat", "tt.broadcast", "tt.expand_dims", "tt.reshape", "tt.unsplat"):
            require(x.dtype == ty, "invalid type-changing view")
            return x
        if name in ("arith.cmpi", "arith.cmpf"):
            return self.compare(attrs["predicate"], *args)
        if name == "arith.select":
            return select(*args)
        if name == "tt.fp_to_fp":
            from .fp8 import decode, encode
            require("fp8" in attrs and len(args) == 1, "unsupported float conversion")
            convert = encode if attrs["narrow"] else decode
            return convert(self, x, attrs["fp8"])
        if name in ("tt.bitcast", "arith.bitcast"):
            return self.bits(x, ty)
        if name == "tt.clampf":
            require(attrs.get("nan") in ("none", "all") and len(args) == 3, "invalid clamp mode")
            maximum, minimum = (("arith.maximumf", "arith.minimumf") if attrs["nan"] == "all" else
                                ("arith.maxnumf", "arith.minnumf"))
            lower = self._apply(maximum, {}, args[:2], ty)
            return self._apply(minimum, {}, [lower, args[2]], ty)
        if name == "tt.mulhiui":
            require(ty == "i32", "expected unsigned 32-bit multiply-high operands")
            mask = const((1 << 32) - 1, "i64")
            a, b = [v.cast("i64").bit_and(mask).cast("u64") for v in args]
            return wrap_i32(((a * b) >> 32).cast("i64"))
        if name in ("arith.muli", "arith.addi", "arith.subi") and ty == "i32":
            # Preserve Triton's modulo-2**32 arithmetic for RNG counters.
            return wrap_i32(make(ARITH[name], *(v.cast("i64") for v in args)))
        if name in CONVERT | {"arith.uitofp", "arith.fptoui", "arith.extui", "arith.index_cast"}:
            if name == "arith.trunci" and ty == "bool":
                return x.bit_and(1) != 0
            if name == "arith.trunci" and x.dtype.startswith("i") and ty.startswith("i"):
                from .indexing import _cast_index
                return _cast_index(name, x, x.dtype, ty)
            if name in ("arith.sitofp", "arith.uitofp") and x.dtype in ("i32", "i64"):
                unsigned = name == "arith.uitofp"
                bfloat = attrs.get("bf16_result", False)
                if x.dtype == "i64" or unsigned or bfloat:
                    if x.dtype == "i32":
                        x = x.cast("i64")
                        if unsigned:
                            x = x.bit_and(const((1 << 32) - 1, "i64"))
                    return self.integer_float(x, ty, unsigned, bfloat)
            if name in ("arith.extui", "arith.uitofp") and x.dtype.startswith("i"):
                width = int(x.dtype[1:])
                if width < 64:
                    x = x.cast("i64").bit_and(const((1 << width) - 1, "i64"))
                else:
                    x = x.cast("u64")
            if name == "arith.fptoui":
                require(ty in ("i8", "i16", "i32", "i64"), "unsupported unsigned result width")
                if ty == "i64":
                    # Convert the high unsigned interval by moving the sign
                    # bit into the signed domain before the cast.
                    value = cast(x, "f32")
                    threshold = const(float(2**63), "f32")
                    large = self.save(value >= threshold)
                    low = select(large, value - threshold, value).cast("i64")
                    return low.bit_or(select(large, const(-(1 << 63), "i64"), const(0, "i64")))
                from .indexing import _cast_index
                return _cast_index("arith.trunci", x.cast("i64"), "i64", ty)
            return cast(x, ty)
        if name in ("arith.andi", "arith.ori", "arith.xori") and ty == "bool":
            return make({"arith.andi": "and", "arith.ori": "or", "arith.xori": "ne"}[name], *args)
        if name in ("arith.minui", "arith.maxui"):
            if ty == "bool":
                # An unsigned i1 has exactly the ordered domain {0, 1}.
                return make("and" if name == "arith.minui" else "or", *args)
            require(ty in ("i8", "i16", "i32", "i64"), "unsupported unsigned min/max width")
            pred = "ult" if name == "arith.minui" else "ugt"
            return select(self.compare(pred, *args), *args)
        if name in ("tt.precise_divf", "arith.divf"):
            return self.divide_float(x, args[1], ty)
        if name in ("arith.divsi", "arith.divui"):
            if name.endswith("ui"):
                return self.unsigned_divmod("div", x, args[1], ty)
            return make("div", *args, dtype=ty)
        if name == "arith.shrui":
            from .indexing import _shift
            return _shift(name, x, args[1], ty)
        if name in ("arith.remsi", "arith.remui"):
            y = args[1]
            if name.endswith("ui"):
                return self.unsigned_divmod("mod", x, y, ty)
            return x - make("div", x, y, dtype=ty) * y
        if name in ("math.absf", "math.absi"):
            return self.abs(x)
        if name == "math.fma":
            from .fma import fused_multiply_add
            return fused_multiply_add(self, *args)
        if name in ("math.sqrt", "math.rsqrt", "tt.precise_sqrt"):
            root = self.sqrt32(cast(x, "f32"))
            return cast(const(1.0, "f32") / root if name == "math.rsqrt" else root, ty)
        if name in ARITH and not name.startswith("math."):
            if name in ("arith.maximumf", "arith.minimumf", "arith.maxnumf", "arith.minnumf"):
                y = args[1]
                numeric = name in ("arith.maxnumf", "arith.minnumf")
                base = make(ARITH[name], x, y, dtype=ty)
                return select(self.is_nan(x), y if numeric else x, select(self.is_nan(y), x if numeric else y, base))
            return make(ARITH[name], *args, dtype=ty)
        if name == "tt.extern_elementwise":
            symbol = attrs["symbol"]
            if symbol == "__hmf_reluf":
                require(len(args) == 1 and x.dtype == ty == "f32", "unexpected ReLU signature")
                return select(x < 0.0, 0.0, x)
            if symbol in ("__hmf_isnan", "__hmf_isinf"):
                return cast(self.is_nan(x) if symbol.endswith("nan") else self.is_inf(x), ty)
            name = symbol
        from .transcendental import evaluate_math
        return evaluate_math(self, name, args, ty)
