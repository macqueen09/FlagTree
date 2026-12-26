"""Prune provably inactive tails of a lane-independent, bound JIT program.

Several vendor wrappers choose a fixed persistent tile of 4096-16384 lanes.
For a small concrete input this can dominate UB space and replay. Keep the
original TTIR and block bases, and specialize only the scheduling view when
*every* discarded lane is disabled on *every* memory operation and program.
"""

from math import prod
import re

from .indexing import Value, shape_of
from .reader import Unsupported, require

_LANE = {
    "tt.addptr",
    "tt.get_program_id",
    "tt.get_num_programs",
    "tt.make_range",
    "tt.splat",
    "tt.load",
    "tt.store",
    "tt.return",
    "tt.bitcast",
    "tt.clampf",
    "tt.extern_elementwise",
    "tt.mulhiui",
    "tt.precise_divf",
    "tt.precise_sqrt",
    "tile.alloc",
    "tile.store_tensor",
    "tile.to_tensor",
}


def _active_width(graph, grid, width):
    from .probe import _visit

    entry, types = graph["entry"], graph["types"]
    inputs = {k: Value((), types[k], lambda _: 0, True, i) for i, k in enumerate(graph["args"])}
    program_count = prod(grid)
    require(width * program_count <= 1 << 20, "excessive tail proof")
    enabled = 0
    for block in range(program_count):
        env = dict(inputs)
        masks = set()
        for op in graph["ops"]:
            name = op["name"]
            if op["block"] != entry:
                require(
                    name.startswith(("arith.", "math.")) or name in (
                        "scf.yield",
                        "scf.if",
                        "scf.for",
                        "tt.splat",
                        "tt.broadcast",
                        "tt.bitcast",
                        "tt.extern_elementwise",
                        "tt.clampf",
                        "tt.mulhiui",
                        "tt.precise_divf",
                        "tt.precise_sqrt",
                        "tt.map_elementwise.return",
                    ), "region may couple lanes")
                continue
            if name in ("scf.if", "scf.for", "tt.map_elementwise"):
                # Region results can carry payloads but must never establish
                # that an access is disabled. Validate every nested op too.
                env.update({key: None for key in op["outputs"]})
                continue
            require(not op["regions"], "region may couple lanes")
            require(name in _LANE or name.startswith(("arith.", "math.")), "not lane-independent")
            if name in ("tt.load", "tt.store"):
                slot = 1 if name == "tt.load" else 2
                require(len(op["inputs"]) > slot, "unmasked memory operation")
                mask = op["inputs"][slot]
                if mask not in masks:
                    masks.add(mask)
                    flag = env[mask]
                    require(flag is not None and flag.ty == "bool" and flag.shape == (width, ) and flag.pure,
                            "memory predicate is not a static lane mask")
                    for lane in range(width - 1, enabled - 1, -1):
                        if flag.get(lane):
                            enabled = lane + 1
                            break
                if enabled == width:
                    return width
            for index, result in enumerate(op["outputs"]):
                ty = types[result]
                if name in ("tt.get_program_id", "tt.get_num_programs"):
                    axis = op["attrs"].get("axis", 0)
                    coordinate = grid[axis] if name == "tt.get_num_programs" else (block //
                                                                                   prod(grid[:axis])) % grid[axis]
                    value = Value((), "i32", lambda _, x=coordinate: x, True)
                else:
                    args = [env[k] for k in op["inputs"]]
                    value = None
                    if all(isinstance(a, Value) and a.pure
                           for a in args) and name not in ("tt.load", "tile.alloc", "tile.to_tensor"):
                        value = _visit(op, args, ty, shape_of(ty), index)
                env[result] = value
    return enabled


def compact(graph, grid):
    """Return the unmodified graph on a missing proof or unsupported topology."""
    if "inouts" not in graph:
        return graph
    types = graph["types"]
    shapes = {shape_of(t) for t in types.values() if t.startswith("tensor<")}
    if len(shapes) != 1:
        return graph
    shape, = shapes
    if len(shape) != 1 or shape[0] <= 128:
        return graph
    width, = shape
    for ty in types.values():
        if ty.startswith("!tile.") and not re.fullmatch(rf"!tile\.buf<\[{width}\], \w+, ub>", ty):
            return graph
    try:
        keep = _active_width(graph, grid, width)
    except (Unsupported, ValueError, KeyError, TypeError, IndexError, ArithmeticError):
        return graph
    if not 0 < keep < width:
        return graph
    edits = {}
    for key, ty in types.items():
        if ty.startswith("tensor<"):
            edits[key] = ty.replace(f"tensor<{width}x", f"tensor<{keep}x")
        elif ty.startswith("!tile.buf<"):
            edits[key] = ty.replace(f"[{width}]", f"[{keep}]")
    ops = []
    for op in graph["ops"]:
        if op["name"] == "tt.make_range":
            attrs = op["attrs"]
            if attrs["end"] - attrs["start"] != width:
                return graph
            op = dict(op, attrs=dict(attrs, end=attrs["start"] + keep))
        ops.append(op)
    return dict(graph, types={**types, **edits}, ops=ops, lane_prefix=dict(source=width, scheduled=keep,
                                                                           programs=prod(grid)))
