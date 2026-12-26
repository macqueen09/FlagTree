"""Small independent CPU oracle for the FlagGems scalar-body Common IR corpus.

Interprets verified SSA on NumPy arrays. No Agent schedule, generated C++,
Ascend scalar helper or lowering code is used to compute expected values.
Intentionally incomplete: raise on unknown operations, missing operands,
non-total outputs, illegal memory or unsupported regions.
"""
from collections import defaultdict
from dataclasses import dataclass
import ctypes
import math
import re
import sys

import numpy as np

TYPES = {
    "f8E4M3FN": np.int8,
    "i1": np.bool_,
    "i8": np.int8,
    "i16": np.int16,
    "i32": np.int32,
    "i64": np.int64,
    "f64": np.float64,
    "f16": np.float16,
    "bf16": np.float32,
    "f32": np.float32,
    "index": np.int32,
}
ABI = {
    "*fp64": np.float64, "*fp32": np.float32, "*fp16": np.float16, "*i8": np.int8, "*i32": np.int32, "*i64": np.int64
}
BINARY = {
    "arith.addf": np.add,
    "arith.addi": np.add,
    "arith.subf": np.subtract,
    "arith.subi": np.subtract,
    "arith.mulf": np.multiply,
    "arith.muli": np.multiply,
    "arith.divf": np.divide,
    "tt.precise_divf": np.divide,
    "arith.andi": np.bitwise_and,
    "arith.ori": np.bitwise_or,
    "arith.xori": np.bitwise_xor,
    "arith.minsi": np.minimum,
    "arith.maxsi": np.maximum,
    "arith.minnumf": np.fmin,
    "arith.maxnumf": np.fmax,
    "arith.minimumf": np.minimum,
    "arith.maximumf": np.maximum,
    "arith.remf": np.fmod,
    "arith.shli": np.left_shift,
    "arith.shrsi": np.right_shift,
    "__hmf_powf": np.power,
    "__hmf_fmod_fp32": np.fmod,
    "__tle_pow_f64": np.power,
    "__tle_ldexp_f64": np.ldexp,
}
UNARY = {
    "math.exp": np.exp,
    "math.exp2": np.exp2,
    "math.log": np.log,
    "math.log2": np.log2,
    "math.cos": np.cos,
    "math.sin": np.sin,
    "math.sqrt": np.sqrt,
    "tt.precise_sqrt": np.sqrt,
    "math.floor": np.floor,
    "math.ceil": np.ceil,
    "math.absf": np.abs,
    "math.erf": np.vectorize(math.erf, otypes=[np.float32]),
    "__hmf_atanf": np.arctan,
    "__hmf_tanf": np.tan,
    "__hmf_tanhf": np.tanh,
    "__hmf_isnan": np.isnan,
    "__hmf_isinf": np.isinf,
    "__hmf_log1pf": np.log1p,
}
CMP = {"lt": np.less, "le": np.less_equal, "gt": np.greater, "ge": np.greater_equal, "eq": np.equal, "ne": np.not_equal}


def _fma(x, y, z):
    f = ctypes.CDLL("ucrtbase" if sys.platform == "win32" else None).fmaf
    f.argtypes = (ctypes.c_float, ) * 3
    f.restype = ctypes.c_float
    return np.vectorize(f, otypes=[np.float32])(x, y, z)


def _layout(ty):
    m = re.fullmatch(r"tensor<((?:\d+x)+)(.+)>", ty)
    if m is None:
        return (), ty
    return tuple(int(k) for k in m[1][:-1].split("x")), m[2]


def _coerce(raw, ty):
    shape, element = _layout(ty)
    if isinstance(raw, dict):
        raw = np.asarray(raw["bits"], dtype=f"uint{raw['width']}").view(f"float{raw['width']}")
    data = np.asarray(raw).astype(TYPES[element])
    if element == "bf16":
        bits = data.view(np.uint32)
        rounded = (bits.astype(np.uint64) + 32767 + ((bits.astype(np.uint64) // 65536) % 2))
        masked = np.bitwise_and(rounded.astype(np.uint32), np.uint32(0xffff0000))
        data = np.where(np.isnan(data), np.float32(np.nan), masked.view(np.float32))
    return np.broadcast_to(data, shape)


@dataclass
class Pointer:
    number: int
    offsets: np.ndarray


@dataclass
class Tile:
    data: np.ndarray | None = None


class ScalarProgram:

    def __init__(self, graph, buffers, output_count):
        self.g = graph
        self.memory = buffers
        self.writes = {
            i: np.zeros_like(buffers[i], dtype=np.int32)
            for i in range(len(buffers) - output_count, len(buffers))
        }
        self.program = defaultdict(list)
        for op in graph["ops"]:
            self.program[op["block"]].append(op)

    def access(self, op, args):
        ptr, *rest = args
        i = ptr.number
        mem = self.memory[i]
        offsets = ptr.offsets
        if op == "tt.load":
            assert i not in self.writes
            mask = rest[0] if rest else np.ones_like(offsets, dtype=bool)
            other = rest[1] if len(rest) > 1 else 0
        else:
            assert i in self.writes
            mask = rest[1] if len(rest) > 1 else np.ones_like(offsets, dtype=bool)
        ids = offsets[mask]
        assert np.all((ids >= 0) & (ids < len(mem)))
        if op == "tt.load":
            return np.where(mask, mem[np.where(mask, offsets, 0)], other).astype(mem.dtype)
        mem[ids] = rest[0][mask]
        np.add.at(self.writes[i], ids, 1)
        return None

    def apply(self, op, args, ty):
        name, attrs = op["name"], op["attrs"]
        shape, kind = _layout(ty)
        if name == "tt.extern_elementwise":
            name = attrs["symbol"]
        if name == "arith.constant":
            return attrs["value"]
        if name == "tt.get_program_id":
            assert attrs.get("axis", 0) == 0
            return self.pid
        if name == "tt.make_range":
            return np.arange(attrs["start"], attrs["end"])
        if name == "tt.splat":
            if isinstance(args[0], Pointer):
                return Pointer(args[0].number, np.broadcast_to(args[0].offsets, shape))
            return args[0]
        if name == "tt.addptr":
            return Pointer(args[0].number, args[0].offsets + args[1])
        if name == "tile.alloc":
            return Tile()
        if name == "tile.store_tensor":
            args[1].data = args[0].copy()
            return None
        if name == "tile.to_tensor":
            assert args[0].data is not None
            return args[0].data.copy()
        if name in ("tt.load", "tt.store"):
            return self.access(name, args)
        if name in BINARY:
            return BINARY[name](*args)
        if name in UNARY:
            return UNARY[name](*args)
        if name == "arith.select":
            return np.where(*args)
        if name in ("arith.cmpi", "arith.cmpf"):
            pred = attrs["predicate"]
            if name == "arith.cmpf" and pred not in ("oeq", "une", "olt", "ole", "ogt", "oge"):
                raise NotImplementedError(pred)
            if name == "arith.cmpi" and pred in ("ult", "ule", "ugt", "uge"):
                words = [v if v.dtype == np.bool_ else v.view(f"uint{v.itemsize * 8}") for v in args]
                return CMP[pred[1:]](*words)
            if name == "arith.cmpi" and pred not in ("eq", "ne", "slt", "sle", "sgt", "sge"):
                raise NotImplementedError(pred)
            return CMP[pred[-2:]](*args)
        if name == "arith.divsi":
            return np.trunc(args[0].astype(np.float64) / args[1])
        if name == "arith.shrui":
            return args[0].view(np.uint32) >> args[1].astype(np.uint32)
        if name in ("arith.extui", "arith.uitofp"):
            a, = args
            return a if a.dtype == np.bool_ else a.view(f"uint{8*a.itemsize}")
        if name in ("arith.sitofp", "arith.fptosi", "arith.extf", "arith.truncf", "arith.extsi"):
            return args[0]
        if name in ("tt.bitcast", "arith.bitcast"):
            source = _layout(self.g["types"][op["inputs"][0]])[1]
            value = args[0]
            # The CPU oracle stores BF16 as exactly representable f32.
            # Bitcasts expose its high 16 bits, including signed zero.
            if source == "bf16":
                value = (value.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
            if kind == "bf16":
                if value.itemsize != 2:
                    raise ValueError("expected a 16-bit input to BF16 bitcast")
                return (value.view(np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)
            if value.itemsize != np.dtype(TYPES[kind]).itemsize:
                raise ValueError("invalid scalar bitcast width")
            return value.view(TYPES[kind])
        if name == "tt.reshape":
            return args[0].reshape(shape)
        if name == "math.fma":
            return _fma(*args)
        raise NotImplementedError(name)

    def block(self, index, captured, actual):
        env = dict(captured)
        if index is None:
            return []
        while True:
            self.budget -= 1
            if self.budget < 0:
                raise ValueError("oracle control-flow budget exceeded")
            for key, value in zip(self.g["blocks"][index], actual, strict=True):
                env[key] = value
            for op in self.program[index]:
                args = [env[k] for k in op["inputs"]]
                name = op["name"]
                out = op["outputs"]
                regions = op["regions"]
                if name in ("tt.return", "tt.map_elementwise.return", "tt.reduce.return", "scf.yield"):
                    return args
                if name in ("cf.br", "cf.cond_br"):
                    choice = int(name == "cf.cond_br" and not bool(args[0]))
                    index = op["successors"][choice]
                    n = len(self.g["blocks"][index])
                    start = 0 if name == "cf.br" else 1
                    if choice:
                        start += len(self.g["blocks"][op["successors"][0]])
                    actual = args[start:start + n]
                    break
                if name == "scf.for":
                    result = args[3:]
                    for i in range(*map(int, args[:3])):
                        result = self.block(regions[0], env, [np.asarray(i, np.int32)] + result)
                elif name == "scf.if":
                    arm = 0 if args[0] else 1
                    result = self.block(regions[arm], env, []) if arm < len(regions) else []
                elif name == "tt.map_elementwise":
                    assert op["attrs"]["pack"] == 1
                    rows = [self.block(regions[0], env, xs) for xs in zip(*args, strict=True)]
                    result = [np.stack(v) for v in zip(*rows, strict=True)]
                elif name == "tt.reduce":
                    assert op["attrs"]["axis"] == 0
                    it = iter(zip(*args, strict=True))
                    result = list(next(it))
                    for values in it:
                        result = self.block(regions[0], env, result + list(values))
                else:
                    value = self.apply(op, args, self.g["types"][out[0]] if out else "")
                    result = [value] if out else []
                for key, val in zip(out, result, strict=True):
                    env[key] = val if isinstance(val, (Pointer, Tile)) else _coerce(val, self.g["types"][key])
            else:
                raise ValueError("missing terminator in oracle")

    def run(self, blocks):
        self.budget = 200000
        args = [Pointer(i, np.asarray(0, np.int64)) for i in range(len(self.memory))]
        with np.errstate(all="ignore"):
            for self.pid in range(blocks):
                assert not self.block(self.g["entry"], {}, args)
        assert all(np.all(w == 1) for w in self.writes.values())
        return self.memory


def sample(record, seed):
    """Use nonzero divisors, small shift counts, and mixed signs on even seeds."""
    rng = np.random.default_rng(seed)
    buffers = []
    n = record["size"]
    for key, ty in record["signature"].items():
        dtype = ABI[ty]
        if key.startswith("z"):
            values = np.full(n, -59, dtype=dtype)
        elif ty == "*i8":
            values = rng.integers(0, 2, n, dtype=np.int8)
        elif ty == "*i32":
            values = rng.integers(1, 9, n, dtype=np.int32)
        else:
            values = rng.uniform(0.125, 0.875, n) if seed % 2 else rng.uniform(-2.75, 2.75, n)
            values = np.where(np.abs(values) < 0.125, 0.125, values).astype(dtype)
        buffers.append(values)
    return buffers
