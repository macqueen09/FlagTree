"""Host checks for typed scalar arithmetic using the pinned SDK interpreter."""

import ctypes
import ctypes.util
import math
import os
import random
import struct
import unittest

try:
    from cake_ir import schedule
except ModuleNotFoundError as exc:
    if exc.name != "cake_ir":
        raise
    raise unittest.SkipTest("requires the optional FlagEvoCompiler Ascend SDK") from exc

from cake_ir.expr import E, evaluate, lift
from agent.binary64 import Binary64, bits, word
from agent.fma import fused_multiply_add
from agent.scalar import ScalarOps


class Evaluator:
    """Evaluate each produced SSA binding before constructing its users."""

    def __init__(self):
        self.builder = schedule("test", "dav-2201", aiv=1)

    def bind(self, name, expression):
        return E(lift(evaluate(expression, payload=True), lift(expression).dtype))

    assign = bind

    def call(self, *args, **kwargs):
        return self.builder.call(*args, **kwargs)


def as_float(word):
    return struct.unpack("<f", struct.pack("<I", word))[0]


def as_double(word):
    return struct.unpack("<d", struct.pack("<Q", word % (1 << 64)))[0]


def raw32(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def execute(expr):
    return as_double(evaluate(expr, payload=True))


def samples():
    return int(os.environ.get("TLE_ARITHMETIC_SAMPLES", "24"))


class TestArithmetic(unittest.TestCase):

    def setUp(self):
        self.rng = random.Random(403)
        self.scalar = ScalarOps(Evaluator(), lambda _: "x")
        self.core = Binary64(self.scalar)
        self.edge = [
            0.0,
            -0.0,
            as_double(1),
            as_double(1 - (1 << 63)),
            as_double(1 << 52),
            as_double((1 << 52) - 1),
            as_double(0x7fefffffffffffff),
            1.0,
            -1.0,
            math.pi / 2,
            1.0 + 2**-51,
            math.inf,
            -math.inf,
            math.nan,
        ]

    def exact(self, expected, actual, encode=bits):
        if math.isnan(expected):
            self.assertTrue(math.isnan(actual))
        else:
            self.assertEqual(encode(expected), encode(actual), (expected.hex(), actual.hex()))

    def test_fp8_rounding(self):
        from agent.fp8 import decode, encode

        def expected(w, m, bias, last):
            mag = w & 127
            if mag > last:
                x = math.inf if mag == 124 else math.nan
            else:
                e, mantissa = divmod(mag, 1 << m)
                x = math.ldexp(mantissa / (1 << m) + bool(e), max(e, 1) - bias)
            return -x if w < 0 else x

        for fmt, m, bias, last, overflow in (
            ("f8E4M3FN", 3, 7, 126, 127),
            ("f8E5M2", 2, 15, 123, 124),
        ):

            def value(w):
                return expected(w, m, bias, last)

            def quantize(x):
                expr = self.scalar.bits(E(lift(raw32(x), "u32")), "f32")
                return evaluate(encode(self.scalar, expr, fmt), payload=True)

            for code in range(-128, 128):
                actual = evaluate(decode(self.scalar, E(lift(code, "i8")), fmt), payload=True)
                self.exact(value(code), actual, raw32)
            for code in range(last + 1):
                lo = value(code)
                hi = value(code + 1) if code < last else lo + (lo - value(code - 1))
                center = raw32((lo + hi) / 2)
                upper = code + 1 if code < last else overflow
                for off, nearest in ((-1, code), (0, upper if code & 1 else code), (1, upper)):
                    x = as_float(center + off)
                    self.assertEqual(quantize(x), nearest)
                    self.assertEqual(quantize(-x), nearest - 128)
            for x, code in ((0., 0), (math.inf, overflow), (math.nan, 127)):
                self.assertEqual(quantize(x), code)
                self.assertEqual(quantize(-x), code - 128)

    def test_fp8_contract(self):
        from agent.fp8 import legalize
        from agent.reader import Unsupported

        def convert(op, rounding=None):
            graph = {
                "types": {"a": "f32", "b": "f8E5M2"}, "ops":
                [dict(name=op, inputs=["a"], outputs=["b"], attrs=dict(rounding=rounding) if rounding else {})]
            }
            result = legalize(graph)
            self.assertEqual(graph["types"]["b"], "f8E5M2")
            return result

        self.assertEqual(convert("tt.fp_to_fp", "rtne")["types"]["b"], "i8")
        for op, rounding in (("tt.fp_to_fp", None), ("tt.fp_to_fp", "rtz"), ("tt.dot", None), ("arith.addf", None)):
            with self.assertRaises(Unsupported):
                convert(op, rounding)

    def test_double_dot_requires_a_double_accumulator(self):
        from agent.binary64 import legalize
        from agent.reader import Unsupported

        types = dict(a="tensor<3x4xf64>", b="tensor<4x2xf64>", c="tensor<3x2xf64>", d="tensor<3x2xf64>")
        dot = dict(name="tt.dot", inputs=["a", "b", "c"], outputs=["d"], attrs={})
        target = legalize(dict(types=types, ops=[dot]))
        self.assertEqual(target["types"]["a"], "tensor<3x4xi64>")
        self.assertEqual(target["ops"][0]["attrs"], dict(f64_operands=[0, 1, 2], f64_result=True))
        self.assertEqual(dot["attrs"], {})
        for key in types:
            bad = dict(types)
            bad[key] = bad[key].replace("f64", "f32")
            with self.assertRaisesRegex(Unsupported, "mixed binary64 dot"):
                legalize(dict(types=bad, ops=[dot]))

    def test_fp8_dot_decodes_both_operands(self):
        from agent.fp8 import legalize
        from agent.reader import Unsupported

        types = dict(a="tensor<3x4xf8E4M3FN>", b="tensor<4x2xf8E4M3FN>", c="tensor<3x2xf32>", d="tensor<3x2xf32>")
        zero = dict(name="arith.constant", inputs=[], outputs=["a"], attrs=dict(value=-0.0))
        dot = dict(name="tt.dot", inputs=["a", "b", "c"], outputs=["d"], attrs={})
        graph = dict(types=types, ops=[zero, dot])
        target = legalize(graph)
        signed, lhs, rhs, product = target["ops"]
        self.assertEqual(signed["attrs"]["value"], -128)
        for op, source, ty in ((lhs, "a", "tensor<3x4xf32>"), (rhs, "b", "tensor<4x2xf32>")):
            self.assertEqual(op["name"], "tt.fp_to_fp")
            self.assertEqual(op["inputs"], [source])
            self.assertEqual(op["attrs"], dict(fp8="f8E4M3FN", narrow=False))
            self.assertEqual(target["types"][op["outputs"][0]], ty)
        self.assertEqual(product["inputs"], lhs["outputs"] + rhs["outputs"] + ["c"])
        self.assertEqual(len(types), 4)
        for bad in (dict(types, b="tensor<4x2xf8E5M2>"), dict(types,
                                                              d="tensor<3x2xi32>"), dict(types, b="tensor<4x2xi8>")):
            with self.assertRaises(Unsupported):
                legalize(dict(graph, types=bad))
        with self.assertRaises(Unsupported):
            legalize(dict(graph, ops=[dict(zero, attrs=dict(value=1.0)), dot]))

    def test_signed_address_sum(self):
        from agent.indexing import add_offset64

        points = (0, -1, 1, 1 << 32, -(1 << 32), 2**63 - 1, -(2**63), 71)
        for x in points:
            for y in points:
                result = add_offset64(E(lift(x, "i64")), E(lift(y, "i64")))
                self.assertEqual(evaluate(result, payload=True), ctypes.c_int64(x + y).value)

    def test_unsigned_division_and_remainder(self):
        for width in (8, 16, 32, 64):
            ty = f"i{width}"
            sign = 1 << (width - 1)
            for x in (-1, -sign, -sign + 1, 0, 1, sign - 1):
                for y in (-1, -sign, 1, 2, 3, sign - 1):
                    a, b = (v % (2 * sign) for v in (x, y))
                    args = [E(lift(v, ty)) for v in (x, y)]
                    for op, reference in (("arith.divui", a // b), ("arith.remui", a % b)):
                        result = self.scalar.apply(op, {}, args, ty)
                        expected = (reference + sign) % (2 * sign) - sign
                        self.assertEqual(evaluate(result, payload=True), expected, (op, width, x, y))

    def test_unsigned_predicate_reduction(self):
        for x in (False, True):
            for y in (False, True):
                args = [E(lift(v, "bool")) for v in (x, y)]
                for pred, expected in (("ult", x < y), ("ule", x <= y), ("ugt", x > y), ("uge", x >= y)):
                    self.assertEqual(evaluate(self.scalar.compare(pred, *args), payload=True), expected)

    def test_unsigned_comparison(self):
        for size in (8, 16, 32, 64):
            sign = 1 << (size - 1)
            for x in (0, -1, -sign, sign - 1):
                for y in (0, -1, -sign, sign - 1):
                    a, b = (v % (2 * sign) for v in (x, y))
                    args = [E(lift(v, f"i{size}")) for v in (x, y)]
                    for pred, expected in (("ult", a < b), ("uge", a >= b), ("ugt", a > b), ("ule", a <= b)):
                        self.assertEqual(evaluate(self.scalar.compare(pred, *args), payload=True), expected)

    def test_logical_shift(self):
        from agent.indexing import _shift

        for size in (8, 16, 32, 64):
            ty = f"i{size}"
            for val in (-1, -(1 << (size - 1)), 0, 1, (1 << (size - 1)) - 1):
                for count in (0, 1, size // 2, size - 1):
                    a, b = E(lift(val, ty)), E(lift(count, ty))
                    expected = val if not count else (val % (1 << size)) >> count
                    for lhs, rhs in ((val, count), (a, count), (a, b)):
                        answer = _shift("arith.shrui", lhs, rhs, ty)
                        if isinstance(answer, E):
                            answer = evaluate(answer, payload=True)
                        self.assertEqual(answer, expected)

    def test_zero_denominators(self):
        for op in ("arith.divf", "tt.precise_divf"):
            for x in (-math.inf, -2.0, -0.0, 0.0, 3.0, math.inf, math.nan):
                for y in (-0.0, 0.0, 2.0, -2.0):
                    args = [self.scalar.bits(E(lift(raw32(t), "u32")), "f32") for t in (x, y)]
                    actual = evaluate(self.scalar.apply(op, {}, args, "f32"), payload=True)
                    if y:
                        expected = x / y
                    elif not x or math.isnan(x):
                        expected = math.nan
                    else:
                        expected = math.copysign(math.inf, x) * math.copysign(1, y)
                    self.exact(expected, actual, raw32)

    def test_integer_float_rounding(self):
        # Compute the rounding decision on integers. Converting to Python
        # double first loses the side of a halfway point for large i64 words.
        for width in (32, 64):
            limit = 1 << width
            for precision in (8, 24):
                values = {0, 1, -1, 5876976011617997899, -(limit >> 1), (limit >> 1) - 1}
                for exponent in (precision, width - 2, width - 1):
                    half = 1 << (exponent - precision)
                    for offset in (-1, 0, 1):
                        for bit in (1, 3):
                            halfway = (1 << exponent) + bit * half
                            values.update((halfway + offset, -halfway - offset))
                values.update(self.rng.getrandbits(width) for _ in range(samples()))
                for unsigned in (True, False):
                    name = "arith.uitofp" if unsigned else "arith.sitofp"
                    attrs = {"bf16_operands": [], "bf16_result": True} if precision == 8 else {}
                    for value in values:
                        signed = (value + limit // 2) % limit - limit // 2
                        x = signed % limit if unsigned else signed
                        drop = max(0, abs(x).bit_length() - precision)
                        upper, tail = divmod(abs(x), 1 << drop)
                        upper += 2 * tail > (1 << drop) or (2 * tail == (1 << drop) and (upper & 1))
                        want = math.copysign(float(upper << drop), x)
                        arg = E(lift(signed, f"i{width}"))
                        out = self.scalar.apply(name, attrs, [arg], "i16" if precision == 8 else "f32")
                        actual = evaluate(out, payload=True)
                        got = as_float((actual & 0xffff) << 16) if precision == 8 else actual
                        self.assertEqual(got, want, (name, width, precision, x))

    def test_binary64(self):
        values = self.edge
        pairs = list(zip(values, reversed(values)))
        pairs.extend(
            (as_double(self.rng.getrandbits(64)), as_double(self.rng.getrandbits(64))) for _ in range(samples()))
        for x, y in pairs:
            a, b = (self.core.parts(word(bits(t))) for t in (x, y))
            self.exact(x + y, execute(self.core.add(a, b)))
            self.exact(x * y, execute(self.core.product(a, b)))
            if y:
                self.exact(x / y, execute(self.core.product(a, b, divide=True)))

    def test_binary64_to_half(self):
        values = [0., -0., math.inf, -math.inf, math.nan, -math.nan, 65520., -65520., 1.e42]
        for boundary in (2.**-25, 2.**-14 - 2.**-25, 1 + 2.**-11, 1 + 3 * 2.**-11, 65520.):
            for x in (math.nextafter(boundary, 0), boundary, math.nextafter(boundary, math.inf)):
                values.extend((x, -x))
        for value in values:
            actual = evaluate(self.core.half_bits(self.core.parts(word(bits(value)))), payload=True)
            try:
                want = struct.unpack("<h", struct.pack("<e", value))[0]
            except OverflowError:
                want = 0x7c00 if value > 0 else -1024
            self.assertEqual(actual, want, value)

    def test_binary64_integral(self):
        import numpy as np

        values = self.edge + [v * sign for v in (0.1, 0.5, 0.75, 1.5, 2.5, 3.5, 2**51 + 0.5, 2**52) for sign in (-1, 1)]
        values += [as_double(self.rng.getrandbits(64)) for _ in range(samples())]
        for x in values:
            for name, op in (("floor", np.floor), ("ceil", np.ceil), ("trunc", np.trunc), ("roundeven", np.rint),
                             ("round", lambda a: np.copysign(np.floor(abs(a)) + (np.modf(abs(a))[0] >= 0.5), a))):
                actual = self.core.apply("math." + name, {"f64_operands": [0]}, [word(bits(x))], "i64")
                self.exact(float(op(float(x))), execute(actual))

    def test_fp64_specials(self):
        import numpy as np

        def apply(name, x, y=None):
            args = [word(bits(x))]
            if y is not None:
                args.append(word(bits(y)))
            return execute(self.core.apply(name, {"f64_operands": list(range(len(args)))}, args, "i64"))

        with np.errstate(all="ignore"):
            for name, op in (("math.sin", np.sin), ("math.cos", np.cos), ("math.exp2", np.exp2), ("math.exp", np.exp),
                             ("math.log", np.log), ("math.log2", np.log2), ("math.sqrt", np.sqrt),
                             ("math.rsqrt", lambda x: 1.0 / np.sqrt(x)), ("__tle_pow_f64", np.power)):
                for i in range(len(self.edge) + samples()):
                    if i < len(self.edge):
                        x = self.edge[i]
                    elif name in ("math.exp", "math.exp2"):
                        x = self.rng.uniform(-1120, 1110)
                    elif name == "__tle_pow_f64":
                        x = self.rng.uniform(-1, 4)
                    else:
                        x = as_double(self.rng.getrandbits(63 if i % 2 else 64))
                    y = self.rng.choice(
                        [self.rng.uniform(-60, 60),
                         self.rng.randint(-16, 16),
                         self.rng.choice(self.edge)]) if name == "__tle_pow_f64" else None
                    result = apply(name, x, y)
                    expected = (op(x) if y is None else op(x, float(y))).item()
                    if name.endswith("sqrt"):
                        self.exact(expected, result)
                    elif math.isnan(expected):
                        self.assertTrue(math.isnan(result), (name, x, y, result))
                    else:
                        self.assertTrue(math.isclose(result, expected, rel_tol=2e-12, abs_tol=2e-14),
                                        (name, x, y, expected, result))

    def test_fused_f64(self):
        runtime = "ucrtbase.dll" if os.name == "nt" else ctypes.util.find_library("m")
        try:
            reference = ctypes.CDLL(runtime).fma
        except (OSError, AttributeError):
            self.skipTest("no platform fma reference")
        reference.argtypes = [ctypes.c_double] * 3
        reference.restype = ctypes.c_double
        limit = as_double(0x7fefffffffffffff)
        cases = [(1.0 + 2**-52, 1.0 - 2**-52, -1.0), (1.5, 1.5, -2.25), (0.0, math.inf, 1.0), (-0.0, 1.0, -0.0),
                 (math.inf, 1.0, -math.inf), (as_double(1), 0.5, as_double(1)), (limit, 2.0, -limit)]
        for _ in range(samples()):
            cases.append(tuple(as_double(self.rng.getrandbits(64)) for _ in range(3)))
            a, b = (self.rng.uniform(-2., 2.) for _ in range(2))
            cases.append((a, b, -(a * b)))
        for values in cases:
            args = [word(bits(x)) for x in values]
            result = self.core.apply("math.fma", {"f64_operands": [0, 1, 2]}, args, "i64")
            self.exact(reference(*values), execute(result))

    def test_fused_f32(self):
        runtime = "ucrtbase.dll" if os.name == "nt" else ctypes.util.find_library("m")
        try:
            reference = ctypes.CDLL(runtime).fmaf
        except (OSError, AttributeError):
            self.skipTest("no platform fmaf reference")
        reference.argtypes = [ctypes.c_float] * 3
        reference.restype = ctypes.c_float
        cases = [(1.0 + 2**-23, 1.0 - 2**-23, -1.0), (0.0, math.inf, 1.0), (-0.0, 1.0, -0.0),
                 (as_float(1), 0.5, as_float(1))]
        cases.extend(tuple(as_float(self.rng.getrandbits(32)) for _ in range(3)) for _ in range(samples()))
        for values in cases:
            generated = fused_multiply_add(self.scalar, *(E(x) for x in values))
            self.exact(reference(*values), evaluate(generated, payload=True), raw32)
