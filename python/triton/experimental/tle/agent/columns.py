"""Shorten a provably inactive output-column suffix of an oversized dot chain.

Keep the original Common IR and GM dimensions. Only change the scheduling
view of the final axis. Require an independently masked read or a guarded
block pointer for every affected memory access. No splitting of the K axis,
horizontal operations, aliases or cross-program effects is permitted.
"""

from collections import Counter
import re

from .indexing import shape_of
from .reader import Unsupported, require

_ELEMENTWISE = {
    "arith.constant", "arith.extf", "arith.truncf", "arith.addf", "arith.subf", "arith.mulf", "arith.addi",
    "arith.andi", "arith.cmpi", "arith.select", "tt.splat", "tt.broadcast", "tt.addptr"
}


def _shape(t):
    if t.startswith("!tile.buf<"):
        match = re.fullmatch(r"!tile\.buf<\[([0-9, ]+)\], [a-z]+\d+, ub>", t)
        require(match, "unsupported dot storage")
        return tuple(int(d) for d in match[1].split(","))
    return shape_of(t)


def _literal(defs, x):
    op = defs[x]
    require(op["name"] == "arith.constant" and type(op["attrs"]["value"]) is int, "expected static integer")
    return op["attrs"]["value"]


def _disabled(defs, shapes, types, key, width, keep, depth=0):
    """Prove the predicate contains a column upper bound in signed i32."""
    if depth > 8 or shapes[key][-1] != width:
        return False
    op = defs[key]
    name, args = op["name"], op["inputs"]
    if name in ("tt.broadcast", "arith.andi"):
        return any(
            _disabled(defs, shapes, types, k, width, keep, depth + 1)
            for k in args
            if shapes[k] and shapes[k][-1] == width)
    if name != "arith.cmpi" or op["attrs"].get("predicate") != "slt":
        return False
    x, upper = args
    if not (types[x].endswith("xi32>") and types[x] == types[upper] and defs[upper]["name"] == "arith.constant"):
        return False
    bound = _literal(defs, upper)
    offset = 0
    if defs[x]["name"] == "arith.addi":
        x, shift = defs[x]["inputs"]
        if defs[shift]["name"] != "arith.constant":
            return False
        offset = _literal(defs, shift)
    while defs[x]["name"] in ("tt.expand_dims", "tt.broadcast"):
        x = defs[x]["inputs"][0]
        if not shapes[x] or shapes[x][-1] != width:
            return False
    return (defs[x]["name"] == "tt.make_range" and defs[x]["attrs"] == dict(start=0, end=width)
            and 0 <= offset <= 2**31 - width and -(2**31) <= bound <= keep + offset)


def _retile_types(types, shapes, touched, width, keep):
    edits = {}
    for v in touched:
        ty = types[v]
        dims = shapes[v]
        require(1 <= len(dims) <= 2 and dims[-1] == width, "invalid final dimension")
        if ty.startswith("!tile.buf<"):
            old = "[" + ", ".join(map(str, dims)) + "]"
            new = "[" + ", ".join(map(str, (*dims[:-1], keep))) + "]"
        else:
            prefix = "tensor<" + "".join(f"{n}x" for n in dims[:-1])
            old, new = f"{prefix}{width}x", f"{prefix}{keep}x"
        require(ty.count(old) == 1, "inconsistent column axis")
        edits[v] = ty.replace(old, new)
    return {**types, **edits}


def _prune(ops, defs, shapes, types, touched, width, empty):
    """Discard fully masked writes and compute their private backward slice."""
    live = set()
    out = []
    removed = []
    for i in reversed(range(len(ops))):
        op = ops[i]
        name, args = op["name"], op["inputs"]
        skip = (i in empty or (name == "tile.store_tensor" and args[1] in touched and args[1] not in live)
                or (op["outputs"] and op["outputs"][0] in touched and op["outputs"][0] not in live))
        if skip and name == "tt.load":
            skip = _disabled(defs, shapes, types, args[1], width, 0)
        if skip:
            removed.append(op["line"])
        else:
            live.update(args)
            out.append(op)
    return out[::-1], removed[::-1]


def _project(graph):
    ops, types = graph["ops"], graph["types"]
    require(graph.get("inouts") == 0 and not graph.get("bounded_loops"), "need independent GM outputs")
    require(all(o["block"] == graph["entry"] and not o["regions"] and "guard" not in o for o in ops),
            "requires straight-line SSA")
    defs = {k: op for op in ops for k in op["outputs"]}
    shapes = {x: _shape(types[x]) for x in defs}
    widths = {shapes[op["outputs"][0]][-1] for op in ops if op["name"] == "tt.dot"}
    require(len(widths) == 1, "expected a shared dot output axis")
    width, = widths
    require(width >= 16, "small dot")
    touched = {k for k, sh in shapes.items() if sh and sh[-1] == width}
    require(all(not _shape(types[a]) for a in graph["args"]), "changed argument layout")
    uses = Counter(x for op in ops for x in op["inputs"])
    private = {}
    pending = []
    empty = set()
    keep = 0
    new_ops = []
    for op in ops:
        name, args, out, attrs = op["name"], op["inputs"], op["outputs"], op["attrs"]
        new_ops.append(op)
        if not touched.intersection((*args, *out)):
            continue
        if name == "tt.store":
            ptr = defs[args[0]]
            require(
                len(args) == 2 and all(k in touched for k in args) and ptr["name"] == "tt.make_tensor_ptr"
                and 1 in attrs.get("boundary", ()), "unproven column extent")
            extent = _literal(defs, ptr["inputs"][2])
            start = _literal(defs, ptr["inputs"][6])
            require(0 <= start <= 2**31 - width and 0 < extent <= 2**31, "invalid block bounds")
            if start >= extent:
                empty.add(len(new_ops) - 1)
            keep = max(keep, extent - start)
        elif name == "tile.store_tensor":
            require(
                len(args) == 2 and all(k in touched for k in args) and not attrs
                and defs[args[1]]["name"] == "tile.alloc" and shapes[args[0]] == shapes[args[1]],
                "shared staging storage")
            require(private[args[1]] == "empty", "another private tile write")
            private[args[1]] = "initialized"
        else:
            require(len(out) == 1 and out[0] in touched, "column axis escapes")
            key, = out
            if name in _ELEMENTWISE:
                if name == "arith.constant":
                    require(type(attrs["value"]) in (bool, int, float), "nonuniform constant")
                continue
            if name == "tt.dot":
                require(
                    args[0] not in touched and args[1] in touched and args[2] in touched
                    and len(shapes[key]) == len(shapes[args[1]]) == 2, "coupled dot axes")
            elif name == "tt.make_range":
                require(attrs == dict(start=0, end=width), "unrecognized range")
            elif name == "tt.expand_dims":
                require(attrs.get("axis") == 0 and args[0] in touched, "column moved")
            elif name == "tt.make_tensor_ptr":
                require(
                    len(args) == 7 and not touched.intersection(args) and len(shapes[key]) == 2 and uses[key] == 1,
                    "unsupported descriptor")
            elif name == "tt.load":
                require(
                    len(args) >= 2 and not attrs.get("volatile") and args[0] in touched
                    and not types[args[0]].startswith("!tt.ptr<tensor<"), "unmasked input")
                pending.append(args[1])
            elif name == "tile.alloc":
                require(attrs == {"space": "ub"} and uses[key] == 2, "non-private tile")
                private[key] = "empty"
            elif name == "tile.to_tensor":
                require(
                    not attrs and args[0] in touched and defs[args[0]]["name"] == "tile.alloc"
                    and shapes[key] == shapes[args[0]] and private[args[0]] == "initialized", "aliasing read")
                private[args[0]] = "read"
            else:
                raise Unsupported("unsupported column user")
    require(all(s == "read" for s in private.values()), "escaping private tile")
    require(0 < keep < width and keep % 8 == 0, "no compact vector tile")
    require(all(_disabled(defs, shapes, types, mask, width, keep) for mask in pending), "live input lanes")
    for index, op in enumerate(ops):
        if op["name"] == "tt.make_range" and op["outputs"][0] in touched:
            new_ops[index] = dict(op, attrs=dict(start=0, end=keep))
    from .structured import pointer_roots
    new_ops, removed = _prune(new_ops, defs, shapes, types, touched, width, empty)
    result = dict(graph, types=_retile_types(types, shapes, touched, width, keep), ops=new_ops,
                  column_prefix=dict(source=width, scheduled=keep, masked_reads=len(pending), removed_lines=removed))
    require(pointer_roots(graph) == pointer_roots(result), "changed outputs")
    return result


def compact_columns(graph):
    """Fail closed when any read, write or data dependency needs the suffix."""
    try:
        return _project(graph)
    except (Unsupported, ValueError, KeyError, TypeError, IndexError, ArithmeticError):
        return graph
