"""CPU replay of captured tensor Common IR, independent of the Agent IR importer.

Runs the original SSA, including regions and pointer order, on explicit
prototype inputs. Track individual addresses and reject uninitialized reads.
No generated device code or schedule instructions are used by this evaluator.
"""

from dataclasses import dataclass
from math import prod
import re

import numpy as np

from reference import Pointer, ScalarProgram, TYPES, _coerce, _layout


def check(condition, reason):
    if not np.all(condition):
        raise ValueError(reason)


def _slice(shape, offsets, sizes, strides):
    result = []
    for dim, off, size, step in zip(shape, offsets, sizes, strides, strict=True):
        start = int(off)
        check(step > 0 and 0 <= start and start + (size - 1) * step < dim, "slice outside parent")
        result.append(slice(start, start + size * step, step))
    return tuple(result)


@dataclass
class PointerPair:
    left: Pointer
    right: Pointer


@dataclass
class Window:
    base: Pointer
    shape: tuple
    strides: tuple
    origin: tuple
    tile: tuple

    def address(self, boundary):
        offsets = np.broadcast_to(self.base.offsets, self.tile).astype(np.int64)
        valid = np.ones(self.tile, dtype=bool)
        for d, coord in enumerate(np.indices(self.tile, sparse=True)):
            lane = coord + self.origin[d]
            offsets += self.strides[d] * lane
            ok = (lane >= 0) & (lane < self.shape[d])
            if d in boundary:
                valid &= ok
            else:
                check(ok, "block pointer outside unmasked dimension")
        return Pointer(self.base.number, offsets), valid


@dataclass
class Storage:
    data: np.ndarray
    ready: np.ndarray

    def read(self):
        check(self.ready, "read of uninitialized tile")
        return self.data.copy()

    def store(self, x):
        check(x.size == self.data.size, "incorrect tile store size")
        self.data[...] = x.reshape(self.data.shape)
        self.ready[...] = True


@dataclass
class Shared:
    tile: Storage
    offsets: tuple

    def access(self, name, operands):
        shape = self.offsets[0].shape
        check(
            len(self.offsets) == self.tile.data.ndim and all(a.shape == shape for a in self.offsets),
            "local pointer rank mismatch")
        result = np.zeros(shape, dtype=self.tile.data.dtype)
        load = name == "agent.local_load"
        atomic = name == "agent.local_add"
        pos = 0 if load else 1
        enabled = operands[pos] if len(operands) > pos else np.ones(shape, dtype=bool)
        if load and len(operands) == 2:
            result[...] = operands[-1]
        written = set()
        for lane in np.ndindex(shape):
            if not enabled[lane]:
                continue
            index = tuple(int(a[lane]) for a in self.offsets)
            check(all(0 <= j < n for j, n in zip(index, self.tile.data.shape)), "bad shared coordinate")
            if load or atomic:
                check(self.tile.ready[index], "uninitialized shared value")
                result[lane] = self.tile.data[index]
            if atomic:
                self.tile.data[index] += operands[0][lane]
            elif not load:
                check(index not in written, "shared store collision")
                self.tile.data[index] = operands[0][lane]
                self.tile.ready[index] = True
                written.add(index)
        return result


def proposals(kind, args, dst):
    """High-level reference for paired scores and bit-preserved int32 indices."""
    x = args[0]
    if kind == "sort_1d_pack":
        _, _, desc, count, base, _ = args
        scores = x if desc else -x
        order = np.argsort(-scores, kind="stable")[:int(count)]
        packed = np.empty((len(order), 2), dtype=np.float32)
        packed[:, 0] = scores[order]
        packed[:, 1] = (order + base).astype(np.int32).view(np.float32)
        return [packed.ravel()]
    if kind == "unpack_sort":
        pairs = x[:2 * int(args[1])].reshape(-1, 2)
        return [pairs[:, 0], pairs[:, 1].view(np.int32)]
    if kind != "merge_exhaust_sort4":
        raise NotImplementedError(kind)
    cursor = np.zeros(4, dtype=np.int32)
    packed = dst[0].copy()
    live = []
    for j in range(4):
        start, size = int(args[2 + j]), int(args[6 + j])
        if size:
            check(0 <= start and 2 * (start + size) <= x.size, "run outside proposals")
            live.append((j, x[2 * start:2 * (start + size)].reshape(-1, 2)))
    check(len(live) == int(args[1]), "inconsistent run count")
    out = 0
    while live and all(cursor[j] < len(run) for j, run in live):
        j, run = max(live, key=lambda item: item[1][cursor[item[0]], 0])
        packed[out:out + 2] = run[cursor[j]]
        cursor[j] += 1
        out += 2
    return [packed, cursor]


class TensorProgram(ScalarProgram):

    def __init__(self, graph, buffers, access):
        super().__init__(graph, buffers, 0)
        self.accesses = tuple(access)
        self.reads = [np.zeros_like(b, dtype=np.int32) for b in buffers]
        self.writes = [np.zeros_like(b, dtype=np.int32) for b in buffers]
        self.owners = [np.full_like(b, -1, dtype=np.int32) for b in buffers]
        # A later writer cannot silently race a read by an earlier program.
        # -1 denotes untouched storage, -2 denotes several read-only users.
        self.read_owners = [np.full_like(b, -1, dtype=np.int32) for b in buffers]
        self.tile_sources = {}
        self.addresses = {}
        self.descriptor = None
        self.assertions = 0
        self.uses = {k: [] for k in graph["types"]}
        for op in graph["ops"]:
            for pos, key in enumerate(op["inputs"]):
                self.uses[key].append((op, pos))

    def guarded_return(self, atomic):
        """Allow a masked position only when inactive lanes cannot be observed.

        A position may index a store under the same mask. An optional range
        comparison must be ANDed with that mask before any use. No gather,
        rearrangement or cross-lane consumption of undefined positions.
        """
        mask = atomic["inputs"][2]
        users = self.uses[atomic["outputs"][0]]
        valid = {mask}
        for user, _ in users:
            if user["name"] != "arith.cmpi":
                continue
            for op, _ in self.uses[user["outputs"][0]]:
                if op["name"] != "arith.andi" or mask not in op["inputs"]:
                    return False
                valid.add(op["outputs"][0])
        for user, pos in users:
            if user["name"] == "arith.cmpi":
                continue
            if user["name"] != "tt.addptr" or pos != 1:
                return False
            for op, slot in self.uses[user["outputs"][0]]:
                if (op["name"] != "tt.store" or slot != 0 or len(op["inputs"]) != 3 or op["inputs"][2] not in valid):
                    return False
        return True

    def access(self, op, args, *, word=None):
        ptr, *rest = args
        read = op == "tt.load"
        off = np.asarray(ptr.offsets)
        number = ptr.number
        if number == -2:
            check(read and not rest and self.descriptor is not None, "invalid descriptor access")
            check((off >= 0) & (off < self.descriptor.size), "descriptor index out of range")
            return self.descriptor[off]
        check(number >= 0, "access to discarded operand")
        data = self.memory[number]
        raw_bf16 = word == "!tt.ptr<i16>" and number in self.bf16_slots
        if raw_bf16 and read:
            data = (data.view(np.uint32) >> 16).astype(np.uint16).view(np.int16)
        mask = rest[int(not read)] if len(rest) > int(not read) else True
        enabled = np.broadcast_to(mask, off.shape).astype(bool)
        ids = off[enabled]
        check((ids >= 0) & (ids < data.size), f"GM[{number}] out of bounds")
        owners = self.owners[number]
        if read:
            if self.accesses[number] == "w":
                check(self.writes[number][ids] > 0, "output read before write")
            check((owners[ids] == -1) | (owners[ids] == self.pid), "cross-program dependence")
            readers = self.read_owners[number]
            readers[ids] = np.where((readers[ids] == -1) | (readers[ids] == self.pid), self.pid, -2)
            np.add.at(self.reads[number], ids, 1)
            other = rest[1] if len(rest) > 1 else 0
            return np.where(enabled, data[np.where(enabled, off, 0)], other).astype(data.dtype)
        check(self.accesses[number] != "r", "store to input")
        check(np.unique(ids).size == ids.size, "duplicate writer in one store")
        check((owners[ids] == -1) | (owners[ids] == self.pid), "cross-program store race")
        prior = self.read_owners[number][ids]
        check((prior == -1) | (prior == self.pid), "cross-program read before store")
        stored = np.broadcast_to(rest[0], off.shape)[enabled]
        if raw_bf16:
            stored = (stored.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        data[ids] = stored
        owners[ids] = self.pid
        np.add.at(self.writes[number], ids, 1)
        return None

    def copy(self, src, dst, attrs):
        if isinstance(src, Window):
            ptr, valid = src.address(attrs.get("boundary", ()))
            check(valid.all() or attrs.get("padding") == "zero", "missing block padding")
            dst.store(self.access("tt.load", [ptr, valid]))
        elif isinstance(dst, Window):
            ptr, valid = dst.address(attrs.get("boundary", ()))
            self.access("tt.store", [ptr, src.read(), valid])
        elif isinstance(src, Pointer):
            dst.store(self.access("tt.load", [src]))
        elif isinstance(dst, Pointer):
            self.access("tt.store", [dst, src.read()])
        else:
            dst.store(src.read())

    def apply(self, op, args, ty):
        name, a = op["name"], op["attrs"]
        shape, kind = _layout(ty)
        if name in ("tt.get_program_id", "tt.get_num_programs"):
            axis = a.get("axis", 0)
            dim = self.grid[axis]
            return dim if name == "tt.get_num_programs" else (self.pid // prod(self.grid[:axis])) % dim
        if name == "arith.select" and any(isinstance(v, Pointer) for v in args[1:]):
            cond, left, right = args
            check(cond.ndim == 0 and isinstance(left, Pointer) and isinstance(right, Pointer),
                  "expected a scalar pointer choice")
            return left if bool(cond.item()) else right
        if name == "tt.int_to_ptr":
            raw, = args
            check(raw.size == 1, "vector of unrelated pointers")
            token = int(raw.item())
            check(token in self.addresses, "unknown pointer token")
            slot = self.addresses[token]
            check(slot >= 0 and TYPES[kind[8:-1]] == self.memory[slot].dtype, "pointer token type")
            return Pointer(slot, np.zeros(shape, dtype=np.int64))
        if name == "tt.bitcast" and isinstance(args[0], Pointer):
            source = _layout(self.g["types"][op["inputs"][0]])[1]
            check(
                kind == source or {kind, source} in ({"!tt.ptr<i1>", "!tt.ptr<i8>"}, {"!tt.ptr<bf16>", "!tt.ptr<i16>"}),
                "pointer view changes type")
            if kind == "!tt.ptr<bf16>" and source != kind:
                check(args[0].number in self.bf16_slots, "expected original BF16 storage")
            return args[0]
        if name == "tt.atomic_cas":
            ptr, compare, update = args
            check(prod(self.grid) == 1 and compare.dtype.kind == "i", "unsupported compare and swap")
            previous = self.access("tt.load", [ptr])
            # Concurrent comparisons to the same element would not have
            # a unique lane order. Use only disjoint lanes in this oracle.
            check(np.unique(ptr.offsets).size == previous.size, "colliding compare and swap")
            self.access("tt.store", [ptr, update, previous == compare])
            return previous
        if name == "tt.atomic_rmw":
            ptr, data, *mask = args
            # Check the active addresses. An all-masked program has no
            # writers. Separate programs must own disjoint updates.
            funcs = {
                "add": np.add, "fadd": np.add, "or": np.bitwise_or, "and": np.bitwise_and, "xor": np.bitwise_xor, "max":
                np.maximum, "min": np.minimum
            }
            enabled = np.broadcast_to(mask[0] if mask else True, data.shape)
            if not enabled.all() and self.uses[op["outputs"][0]] and not self.guarded_return(op):
                raise NotImplementedError("masked atomic return value")
            previous = self.access("tt.load", [ptr, enabled])
            ids = np.asarray(ptr.offsets)[enabled]
            if np.unique(ids).size != ids.size:
                # Histogram increments are identical and their return value
                # is dead. Other collisions could depend on lane order.
                check(a["kind"] in ("add", "fadd") and not self.uses[op["outputs"][0]] and np.all(data[enabled] == 1),
                      "order-sensitive colliding atomic")
                slot = ptr.number
                check(self.accesses[slot] == "rw", "atomic requires a read-write parameter")
                check(self.read_owners[slot][ids] == self.pid, "cross-program histogram update")
                np.add.at(self.memory[slot], ids, 1)
                self.owners[slot][ids] = self.pid
                np.add.at(self.writes[slot], ids, 1)
                return previous
            current = data if a["kind"] in ("exch", "xchg") else funcs[a["kind"]](previous, data)
            self.access("tt.store", [ptr, current, enabled])
            return previous
        if name in ("arith.divui", "arith.remui"):
            x, y = args
            check(y != 0, "unsigned division by zero")
            dtype = np.dtype("u" + str(x.itemsize))
            binary = np.floor_divide if name == "arith.divui" else np.remainder
            return binary(x.view(dtype), y.view(dtype)).view(x.dtype)
        if name == "tt.fp_to_fp":
            fmt = _layout(self.g["types"][op["inputs"][0]])[1]
            check(fmt == "f8E4M3FN" and kind == "f32", "unexpected FP8 conversion")
            bits = args[0].view(np.uint8)
            fraction = bits & 7
            exponent = (bits >> 3).astype(np.int16) & 15
            mantissa = np.where(exponent, 8 + fraction, fraction).astype(np.float32)
            value = np.ldexp(mantissa, np.maximum(exponent, 1) - 10)
            return np.where(bits & 128, -value, value) * np.where((bits & 127) == 127, np.nan, 1.0)
        if name == "arith.shrui":
            a, b = args
            unsigned = np.dtype("u" + str(a.itemsize))
            return a.view(unsigned) >> b.astype(unsigned)
        if name == "ttg.local_alloc":
            return Storage(np.zeros(a["shape"], dtype=TYPES[a["dtype"]]), np.zeros(a["shape"], dtype=bool))
        if name == "tle.local_pointers":
            return Shared(args[0], tuple(args[1:]))
        if name in ("agent.local_load", "agent.local_store", "agent.local_add"):
            return args[0].access(name, args[1:])
        if name == "tile.alloc":
            match = re.fullmatch(r"!tile.buf<\[(.*?)\], (\w+), \w+>", ty)
            if match is None:
                raise NotImplementedError(ty)
            dims = tuple(map(int, match[1].split(",")))
            return Storage(np.zeros(dims, dtype=TYPES[match[2]]), np.zeros(dims, dtype=bool))
        if name == "tile.copy":
            return self.copy(*args, a)
        if name == "tile.subview":
            src = args[0]
            sizes = a["sizes"] if "sizes" in a else (a["width"], )
            strides = a["strides"] if "strides" in a else (a["stride"], )
            slices = _slice(src.data.shape, args[1:], sizes, strides)
            return Storage(src.data[slices], src.ready[slices])
        if name == "tile.store_tensor":
            return args[1].store(args[0])
        if name == "tile.to_tensor":
            src = args[0]
            key, = op["outputs"]
            self.tile_sources[key] = src
            if not src.ready.all():
                for user, pos in self.uses[key]:
                    attrs = user["attrs"]
                    if user["name"] == "hivm.hir.custom" and pos >= attrs["inputs"]:
                        # Destination passed by reference. Ordinary consumers
                        # after the custom instruction see its written result.
                        break
                    check(user["name"] == "hivm.hir.custom", "read before tile initialization")
                    if pos < attrs["inputs"] and not (attrs["kind"] == "sort_1d_pack" and pos == 1):
                        check(attrs["kind"] == "unpack_sort" and pos == 0, "uninitialized proposal")
                        result_shape, _ = _layout(self.g["types"][user["outputs"][0]])
                        check(src.ready.flat[:2 * prod(result_shape)], "incomplete unpack prefix")
            return src.data.copy().reshape(shape)
        if name == "tt.make_tensor_ptr":
            dims = len(a["order"])
            sizes = tuple(map(int, args[1:]))
            return Window(args[0], sizes[:dims], sizes[dims:2 * dims], sizes[2 * dims:], _layout(ty[8:-1])[0])
        if name == "tt.advance":
            w = args[0]
            origin = tuple(int(x) + d for x, d in zip(args[1:], w.origin, strict=True))
            return Window(w.base, w.shape, w.strides, origin, w.tile)
        if name in ("tt.load", "tt.store") and isinstance(args[0], Pointer):
            return self.access(name, args, word=_layout(self.g["types"][op["inputs"][0]])[1])
        if name in ("tt.load", "tt.store") and isinstance(args[0], Window):
            ptr, valid = args[0].address(a.get("boundary", ()))
            if name == "tt.load":
                check(valid.all() or a.get("padding") == "zero", "missing load padding")
            return self.access(name, [ptr, *args[1:], valid])
        if name in ("tt.reshape", "tt.expand_dims", "tt.trans") and isinstance(args[0], Pointer):
            ptr = args[0]
            if name == "tt.trans":
                offsets = np.transpose(ptr.offsets, a["order"])
            elif name == "tt.expand_dims":
                offsets = np.expand_dims(ptr.offsets, a["axis"])
            else:
                offsets = ptr.offsets.reshape(shape)
            check(tuple(offsets.shape) == tuple(shape), "pointer layout shape")
            return Pointer(ptr.number, offsets)
        if name == "tt.broadcast":
            if isinstance(args[0], Pointer):
                return Pointer(args[0].number, np.broadcast_to(args[0].offsets, shape))
            return np.broadcast_to(args[0], shape)
        if name == "tt.expand_dims":
            return np.expand_dims(args[0], a["axis"])
        if name == "tt.trans":
            return np.transpose(args[0], a["order"])
        if name == "tt.dot":
            x, y, z = args
            return np.matmul(x.astype(z.dtype), y.astype(z.dtype)) + z
        if name == "ascend.sort":
            axis = a["axis"]
            ordered = np.sort(args[0], axis=axis, kind="stable")
            return np.flip(ordered, axis=axis) if a["descending"] else ordered
        if name == "tt.gather":
            check((args[1] >= 0) & (args[1] < args[0].shape[a["axis"]]), "gather out of bounds")
            return np.take_along_axis(args[0], args[1], axis=a["axis"])
        if name == "tt.unsplat":
            check(args[0].size == 1 and args[0].ndim and not shape, "invalid unsplat")
            return args[0].reshape(())
        if name == "tt.cat":
            if any(isinstance(v, Pointer) for v in args):
                check(len(args) == 2 and all(isinstance(v, Pointer) for v in args), "invalid pointer pair")
                first, second = args
                check(
                    first.number != second.number and first.offsets.ndim == second.offsets.ndim == 1
                    and first.offsets.shape == second.offsets.shape, "expected two separate address ranges")
                return PointerPair(first, second)
            return np.concatenate(args)
        if name == "tt.store" and isinstance(args[0], PointerPair):
            pair, *items = args
            width = pair.left.offsets.size
            check(all(v.shape == (2 * width, ) for v in items), "invalid segmented store")
            for part, ptr in enumerate((pair.left, pair.right)):
                word = _layout(self.g["types"][op["inputs"][0]])[1]
                self.access(name, [ptr] + [v[part * width:(part + 1) * width] for v in items], word=word)
            return None
        if name == "tt.join":
            return np.stack(args, axis=-1)
        if name == "tt.mulhiui":
            check(kind == "i32", "mulhi width")
            x, y = [v.view(np.uint32).astype(np.uint64) for v in args]
            return ((x * y) >> np.uint64(32)).astype(np.uint32).view(np.int32)
        if name == "arith.fptoui":
            x = np.trunc(args[0].astype(np.float64))
            check((x >= 0) & (x < 2.0**int(kind[1:])), "invalid unsigned conversion")
            return x.astype("uint" + kind[1:]).view(TYPES[kind])
        if name == "tt.histogram":
            x = args[0][args[1]] if len(args) == 2 else args[0].ravel()
            check(len(shape) == 1 and np.all((x >= 0) & (x < shape[0])), "invalid bucket")
            return np.bincount(x, minlength=shape[0])
        if name == "tt.clampf":
            x, lo, hi = args
            if a["nan"] == "none":
                return np.fmin(np.fmax(x, lo), hi)
            return np.clip(x, lo, hi)
        if name == "tt.extern_elementwise" and a["symbol"] == "__hmf_reluf":
            return np.maximum(args[0], 0)
        if name == "tensor.insert_slice":
            source, dest, *dynamic = args
            it = iter(dynamic)
            starts = [next(it) if x is None else x for x in a["offsets"]]
            check(next(it, None) is None, "extra slice indices")
            dst = dest.copy()
            dst[_slice(dst.shape, starts, a["sizes"], a["strides"])] = source.reshape(a["sizes"])
            return dst
        if name == "tensor.extract_slice":
            it = iter(args[1:])
            starts = [next(it) if x is None else x for x in a["offsets"]]
            return args[0][_slice(args[0].shape, starts, a["sizes"], a["strides"])].reshape(shape)
        if name == "tensor.extract":
            dims = tuple(map(int, args[1:]))
            check(all(0 <= x < d for x, d in zip(dims, args[0].shape, strict=True)), "bad extraction")
            return args[0][dims]
        if name == "tt.assert":
            check(args[0], a.get("message", "Common IR assertion"))
            self.assertions += 1
            return None
        if name == "agent.trap_if":
            check(not bool(args[0]), "conditional device trap")
            self.assertions += 1
            return 0
        if name == "hivm.hir.sync_block":
            check(prod(self.grid) == 1 and a.get("all_pipes"), "global barrier needs a single program")
            return None
        if name == "gpu.barrier":
            return None
        if name in ("arith.index_cast", "arith.trunci"):
            return args[0]
        if name == "arith.remsi":
            x, y = args
            check(y != 0, "integer remainder by zero")
            return x - np.trunc(x.astype(np.float64) / y).astype(x.dtype) * y
        if name == "math.absi":
            return np.abs(args[0])
        if name == "math.rsqrt":
            return 1.0 / np.sqrt(args[0])
        if name == "tt.extern_elementwise" and a["symbol"] == "__hmf_recipf":
            return np.reciprocal(args[0])
        if name == "arith.divsi":
            check(args[1] != 0, "integer division by zero")
        return super().apply(op, args, ty)

    def collective(self, op, env, args):
        axis = op["attrs"]["axis"]
        scan = op["name"] == "tt.scan"
        data = [np.moveaxis(x, axis, -1) for x in args]
        result = [np.empty_like(x) if scan else np.empty(x.shape[:-1], dtype=x.dtype) for x in data]
        order = list(range(data[0].shape[-1]))
        if op["attrs"].get("reverse"):
            order.reverse()
        for index in np.ndindex(data[0].shape[:-1]):
            acc = []
            for j in order:
                xs = [x[index][j] for x in data]
                acc = self.block(op["regions"][0], env, acc + xs) if acc else xs
                if scan:
                    for target, item in zip(result, acc, strict=True):
                        target[index][j] = item
            if not scan:
                for target, item in zip(result, acc, strict=True):
                    target[index] = item
        return [np.moveaxis(x, -1, axis) for x in result] if scan else result

    def block(self, index, captured, actual):
        self.budget -= 1
        check(self.budget >= 0, "excessive control flow")
        if index is None:
            return []
        env = dict(captured)
        env.update(zip(self.g["blocks"][index], actual, strict=True))
        for op in self.program[index]:
            self.op = op
            args = [env[k] for k in op["inputs"]]
            name = op["name"]
            out = op["outputs"]
            regions = op["regions"]
            if name in ("tt.return", "tt.reduce.return", "tt.scan.return", "scf.yield", "scf.condition",
                        "scope.return"):
                return args
            if name in ("cf.br", "cf.cond_br"):
                arm = int(name == "cf.cond_br" and not bool(args[0]))
                target = op["successors"][arm]
                offset = int(name == "cf.cond_br")
                if arm:
                    offset += len(self.g["blocks"][op["successors"][0]])
                return self.block(target, env, args[offset:offset + len(self.g["blocks"][target])])
            if name == "scf.for":
                result = args[3:]
                check(int(args[2]) > 0, "invalid loop stride")
                for i in range(*map(int, args[:3])):
                    result = self.block(regions[0], env, [np.asarray(i, args[0].dtype)] + result)
            elif name == "scf.if":
                arm = 0 if bool(args[0]) else 1
                result = self.block(regions[arm], env, []) if arm < len(regions) else []
            elif name == "scf.while":
                values = args
                while True:
                    again, *result = self.block(regions[0], env, values)
                    if not bool(again):
                        break
                    values = self.block(regions[1], env, result)
            elif name == "scope.scope":
                result = self.block(regions[0], env, args)
            elif name in ("tt.reduce", "tt.scan"):
                result = self.collective(op, env, args)
            elif name == "tt.split":
                check(args[0].shape[-1] == 2, "invalid split")
                result = [args[0][..., i] for i in range(2)]
            elif name == "hivm.hir.custom":
                n = op["attrs"]["inputs"]
                result = proposals(op["attrs"]["kind"], args[:n], args[n:])
                for k, raw in zip(op["inputs"][n:], result, strict=True):
                    if k in self.tile_sources:
                        self.tile_sources[k].store(raw)
                        env[k] = self.tile_sources[k].read()
            else:
                value = self.apply(op, args, self.g["types"][out[0]] if out else "")
                result = [value] if out else []
            for key, val in zip(out, result, strict=True):
                env[key] = val if isinstance(val, (Pointer, PointerPair, Storage, Shared,
                                                   Window)) else _coerce(val, self.g["types"][key])
        raise ValueError("unterminated block")

    def replay(self, record, *, permutation=None, inactive=False):
        self.budget = 300000
        p = record["profile"]
        self.grid = tuple(p.get("grid", (1, 1, 1)))
        order = record["permutation"] if permutation is None else permutation
        pos = {original: slot for slot, original in enumerate(order)}
        args, pointers = [], 0
        self.bf16_slots = set()
        scalars = {int(k): v for k, v in p["scalars"].items()}
        table = p.get("descriptor")
        if table is not None:
            axis, row, count = table["row"]
            check(row == 0 and count == 1 and self.grid[axis] == 1, "expected a complete singleton descriptor row")
            keys = [i for i in range(len(self.g["args"])) if i not in scalars]
            ordinal = keys.index(table["index"])
            fields = []
            for value in table["fields"]:
                if isinstance(value, str):
                    # Use synthetic aligned tags in the original int64 table.
                    # A tag never refers to actual process or device storage.
                    tag = 65536 + 64 * len(self.addresses)
                    self.addresses[tag] = pos.get(ordinal, -1)
                    fields.append(tag)
                    ordinal = len(keys) + len(self.addresses) - 1
                else:
                    fields.append(value if value is not None else -1)
            self.descriptor = np.array(fields, dtype=np.int64)
        values_only = record.get("role") == "helper" and not any("!tt.ptr<" in self.g["types"][k]
                                                                 for k in self.g["args"])
        for j, key in enumerate(self.g["args"]):
            if values_only and self.uses[key]:
                port = pos[pointers]
                check(self.accesses[port] == "r" and self.memory[port].size == 1, "helper scalar ABI")
                value = self.memory[port][0]
                self.reads[port][0] += 1
                if self.g["types"][key] == "i1":
                    value = int(value) & 1
                args.append(_coerce(value, self.g["types"][key]))
                pointers += 1
            elif table is not None and j == table["index"]:
                args.append(Pointer(-2, np.asarray(0, np.int64)))
                pointers += 1
            elif j in scalars:
                args.append(_coerce(scalars[j], self.g["types"][key]))
            else:
                offsets = p.get("storage_offsets")
                start = offsets[pointers] if offsets is not None else 0
                if self.g["types"][key] == "!tt.ptr<bf16>" and pointers in pos:
                    self.bf16_slots.add(pos[pointers])
                args.append(Pointer(pos.get(pointers, -1), np.asarray(start, np.int64)))
                pointers += 1
        with np.errstate(all="ignore"):
            for self.pid in range(prod(self.grid)):
                self.tile_sources.clear()
                results = self.block(self.g["entry"], {}, args)
                for j, result in enumerate(results):
                    slot = pos[pointers + j]
                    check(prod(self.grid) == 1 and self.memory[slot].size == result.size, "invalid helper return")
                    check(self.accesses[slot] != "r", "helper return overwrites input")
                    self.memory[slot][:] = result.ravel()
                    self.writes[slot][:] += 1
        for i, mode in enumerate(self.accesses):
            if mode == "w":
                check(self.writes[i] != 0, f"partial writes on output {i}")
        wrote = any(np.any(w) for w in self.writes)
        if inactive:
            check(not wrote, "empty launch wrote an output")
        elif not wrote:
            check(self.assertions and all(mode == "r" for mode in self.accesses), "no active write or assertion")
        return self.memory
