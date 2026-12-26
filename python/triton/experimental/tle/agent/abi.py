"""Specialize scalar JIT inputs and normalize the device pointer ABI by SSA effects."""
import math
import re
import struct

from .reader import Unsupported, require
from .structured import destinations, pointer_origins


def _literal(raw, ty):
    if ty in ("f64", "f32", "f16"):
        fmt = {"f64": "<d", "f32": "<f", "f16": "<e"}[ty]
        require(type(raw) in (int, float), "expected floating point specialization")
        value, = struct.unpack(fmt, struct.pack(fmt, raw))
        require(math.isfinite(value), "specialized scalar must be finite")
        return value
    if ty == "i1":
        require(raw in (True, False), "invalid boolean specialization")
        return bool(raw)
    require(ty in ("i8", "i16", "i32", "i64", "index") and type(raw) is int, f"unsupported scalar specialization {ty}")
    bits = 32 if ty == "index" else int(ty[1:])
    require(-(1 << (bits - 1)) <= raw < (1 << bits), "scalar specialization does not fit")
    return raw if raw < (1 << (bits - 1)) else raw - (1 << bits)


def _nonnull(graph, pointers):
    """A bound tensor with positive extents is non-null.

    Leave integer pointer arithmetic, reinterprets, and nonzero comparisons
    untouched. The launcher validates the pointer contract at every bind.
    """
    bits = {}
    zero = set()
    for op in graph["ops"]:
        if op["name"] == "tt.ptr_to_int" and op["inputs"][0] in pointers and (graph["types"][op["outputs"][0]]
                                                                              == "i64"):
            bits[op["outputs"][0]] = op["inputs"][0]
        if op["name"] == "arith.constant" and op["attrs"]["value"] == 0:
            zero.update(op["outputs"])
    if not bits:
        return graph
    statements = []
    replaced = set()
    for op in graph["ops"]:
        if op["name"] == "arith.cmpi" and op["attrs"].get("predicate") in ("eq", "ne"):
            a, b = op["inputs"]
            if b in bits:
                a, b = b, a
            if a in bits and b in zero:
                op = dict(op, name="arith.constant", attrs={"value": op["attrs"]["predicate"] == "ne"}, inputs=[])
                replaced.add(a)
        statements.append(op)
    if not replaced:
        return graph
    live = {k for op in statements for k in op["inputs"]}
    redundant = replaced - live
    return dict(graph, ops=[s for s in statements if redundant.isdisjoint(s["outputs"])],
                checked_nonnull=sorted({bits[k]
                                        for k in replaced}))


def tie_pointers(graph, pointers, aliases):
    """Coalesce identical JIT storage before computing read/write effects.

    Aliases are pointer ordinals, independent of positional scalar arguments.
    Explicit ties must point to an earlier canonical operand.  Replacing the
    SSA uses (rather than snapshotting an input) preserves a load following
    a store to an exact alias. Partial overlap is never a legal binding.
    """
    require(len(aliases) == len(pointers), "invalid pointer alias arity")
    renames = {}
    for i, owner in enumerate(aliases):
        require(type(owner) is int and 0 <= owner <= i and aliases[owner] == owner, "invalid canonical pointer")
        x, y = pointers[i], pointers[owner]
        require(graph["types"][x] == graph["types"][y], "pointer alias changes element type")
        if owner != i:
            renames[x] = y
    if not renames:
        return graph
    ops = [dict(op, inputs=[renames.get(k, k) for k in op["inputs"]]) for op in graph["ops"]]
    return dict(graph, ops=ops, pointer_aliases=list(aliases))


def _rebase(graph, pointers, offsets):
    """Represent a view's first element relative to its aligned GM buffer.

    Offsets are in elements and use the original pointer order. Insert explicit
    pointer arithmetic before alias/effect analysis, including nested uses.
    Bounds are still verified against the physical storage at each memory op.
    """
    require(isinstance(offsets, (list, tuple)) and len(offsets) == len(pointers), "invalid storage offset arity")
    types = dict(graph["types"])
    used = {v for op in graph["ops"] for v in op["inputs"]}
    replacements = {}
    prefix = []
    for i, (ptr, offset) in enumerate(zip(pointers, offsets)):
        require(type(offset) is int and 0 <= offset < 2**31, "invalid storage offset")
        if offset == 0 or ptr not in used:
            continue
        amount, result = f"origin_{i}", f"view_{i}"
        require(amount not in types and result not in types, "storage offset name collision")
        types[amount] = "i64"
        types[result] = types[ptr]
        prefix.append(
            dict(name="arith.constant", line=0, block=graph["entry"], inputs=[], outputs=[amount], regions=[],
                 attrs={"value": offset}))
        prefix.append(
            dict(name="tt.addptr", line=0, block=graph["entry"], inputs=[ptr, amount], outputs=[result], regions=[],
                 attrs={}))
        replacements[ptr] = result
    if not replacements:
        return graph
    ops = [dict(op, inputs=[replacements.get(k, k) for k in op["inputs"]]) for op in graph["ops"]]
    return dict(graph, types=types, ops=prefix + ops, storage_offsets=list(offsets))


def specialize(graph, scalars, *, aliases=None, grid=None, descriptor=None, storage_offsets=None):
    """Return a new graph and permutation into the original pointer list.

    Position keys refer to actual MLIR arguments (constexpr arguments have
    already disappeared). Scalars retain their declared type and SSA value.
    The original verified MLIR remains the provenance of the specialization.
    """
    if descriptor is not None:
        from .descriptors import expand_table

        require(descriptor["index"] not in scalars, "descriptor cannot be a scalar")
        graph = expand_table(graph, descriptor, grid, scalars)
    args = graph["args"]
    require(graph["blocks"][graph["entry"]] == args, "invalid input block")
    require(all(type(index) is int and 0 <= index < len(args) for index in scalars),
            "scalar index outside the function signature")
    prefix = []
    pointers = []
    for i, arg in enumerate(args):
        ty = graph["types"][arg]
        if i in scalars:
            literal = _literal(scalars[i], ty)
            prefix.append(
                dict(name="arith.constant", line=0, block=graph["entry"], inputs=[], outputs=[arg], regions=[],
                     attrs={"value": literal}))
        else:
            require(re.fullmatch(r"!tt\.ptr<\w+>", ty), "unbound scalar in launch")
            pointers.append(arg)

    if storage_offsets is not None:
        graph = _rebase(graph, pointers, storage_offsets)
    if aliases is not None:
        graph = tie_pointers(graph, pointers, aliases)

    from .choices import split_pointer_stores
    graph = split_pointer_stores(_nonnull(graph, pointers))
    users = {k for op in graph["ops"] for k in op["inputs"]}
    origins = pointer_origins(graph)
    try:
        written = {arg for _, arg in destinations(graph, origins)}
    except Unsupported:
        # A uniform program or a static scalar can select between two
        # distinct pointer parameters. Resolve it only when the original
        # control flow can be specialized on the exact launch grid. The
        # second effect analysis must establish a unique owner per write.
        from .structured import expand, needs_specialization

        if grid is None or not needs_specialization(graph) or graph.get("expanded"):
            raise
        dims = tuple(grid) if type(grid) in (list, tuple) else (grid, )
        require(1 <= len(dims) <= 3 and all(type(x) is int and x > 0 for x in dims), "invalid launch grid")
        blocks = list(graph["blocks"])
        blocks[graph["entry"]] = pointers
        rooted = dict(graph, args=pointers, blocks=blocks, ops=prefix + graph["ops"])
        specialized = expand(rooted, dims + (1, ) * (3 - len(dims)))
        specialized["effect_grid"] = list(dims + (1, ) * (3 - len(dims)))
        return specialize(specialized, {})
    atomic = set()
    loaded = set()
    for op in graph["ops"]:
        inputs = op["inputs"]
        if not inputs or inputs[0] not in origins:
            continue
        owner = origins[inputs[0]]
        if op["name"] in ("tt.atomic_cas", "tt.atomic_rmw"):
            atomic.add(owner)
        elif op["name"] in ("tt.load", "tile.copy"):
            loaded.add(owner)
    for op in graph["ops"]:
        if op["name"] == "tile.cube_launch":
            written.add(origins.get(op["inputs"][-1]))
    require(written <= set(pointers) and atomic <= written, "unresolved output parameter")
    # A pointer choice may leave an entire destination unchanged. Staging
    # all possible targets as read/write also gives the launch one AIV
    # owner and enables the cross-program collision proof.
    inouts = atomic | (written & loaded)
    inouts.update(origins[op["inputs"][0]] for op in graph["ops"] if op.get("conditional_write"))
    active = [arg for arg in pointers if arg in users]
    params = sorted(active, key=lambda k: 0 if k not in written else 1 if k in inouts else 2)
    assertion = any(op["name"] in ("agent.trap_if", "tt.assert") for op in graph["ops"])
    require(len(params) == len(set(params)) and (written or assertion), "missing writes or repeated parameters")
    blocks = list(graph["blocks"])
    blocks[graph["entry"]] = params
    result = dict(graph, args=params, blocks=blocks, ops=prefix + graph["ops"], inouts=len(inouts))
    permutation = tuple(pointers.index(arg) for arg in params)
    return result, permutation


def bind_grid(graph, order, blocks, *, dynamic_iterations=0):
    """Recompute effects after specializing control flow on the actual grid.

    A zero-trip loop or one-sided branch can remove a complete group of GM
    operands. Rebind surviving arguments in their *original* launch order.
    Never turn a store-free kernel into a fabricated output.
    """
    from .structured import expand, needs_specialization

    grid = tuple(blocks) if isinstance(blocks, (list, tuple)) else (blocks, )
    require(1 <= len(grid) <= 3 and all(type(n) is int and n > 0 for n in grid), "invalid launch grid")
    if "effect_grid" in graph:
        require(tuple(graph["effect_grid"]) == grid + (1, ) * (3 - len(grid)), "pointer proof grid mismatch")
        return graph, order
    if not needs_specialization(graph):
        return graph, order
    expanded = expand(graph, grid + (1, ) * (3 - len(grid)), dynamic_iterations=dynamic_iterations)
    rebound, perm = specialize(expanded, {})
    return rebound, tuple(order[i] for i in perm)
