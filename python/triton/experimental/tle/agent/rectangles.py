"""Shared address and immutable staging checks for static matrix layouts."""
from functools import lru_cache
from math import prod

from .indexing import Value, shape_of
from .probe import _visit
from .reader import require


def coordinate(op, vals, ty, blocks, pid):
    require(
        op["name"] in {
            "tt.get_program_id", "tt.get_num_programs", "tt.make_range", "tt.splat", "tt.expand_dims", "tt.broadcast",
            "tt.addptr", "arith.extsi", "arith.addi", "arith.subi", "arith.muli", "arith.cmpi", "arith.divsi",
            "arith.remsi", "arith.constant", "arith.andi", "arith.ori", "arith.xori"
        } and all(isinstance(v, Value) and v.pure for v in vals), "unsupported operation in a matrix layout")
    shape = shape_of(ty)
    require(prod(shape) <= 65536, "large coordinate expression")
    v = _visit(op, vals, ty, shape, 0, (blocks, 1, 1), pid)
    require(isinstance(v, Value) and v.pure, "unresolved coordinate")
    return Value(v.shape, v.ty, lru_cache(maxsize=min(256, prod(v.shape)))(v.at), True, v.pointer)


def stage(slots, op, vals, ty, types):
    """Permit one unmodified tensor per UB allocation. No pointer or alias staging."""
    name = op["name"]
    if name == "tile.alloc":
        require(not vals and op["attrs"].get("space") == "ub" and ty.endswith(", ub>"),
                "expected private UB allocation")
        key, = op["outputs"]
        slots[key] = None
        return key
    if name == "tile.store_tensor":
        tensor, key = vals
        require(isinstance(key, str) and key in slots and slots[key] is None, "mutable staging slot")
        source = types[op["inputs"][0]]
        dims = shape_of(source)
        elem = source[:-1].split("x")[-1]
        require(
            len(dims) in (1, 2) and elem in ("f16", "f32") and types[key] == f"!tile.buf<{list(dims)}, {elem}, ub>",
            "invalid staging type")
        slots[key] = (tensor, source)
        return None
    require(name == "tile.to_tensor", "unsupported explicit tile protocol")
    key, = vals
    require(
        isinstance(key, str) and key in slots and slots[key] is not None and slots[key][1] == ty,
        "invalid staging read")
    return slots[key][0]
