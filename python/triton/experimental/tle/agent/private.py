"""Represent the logical contents of an unaliased CTA-local tile in UB.

A shared layout only determines physical locations. When every use addresses
logical coordinates through tle.local_pointers and the CTA is serialized on
one AIV, a row-major UB allocation and ordered snapshots preserve the values.
Raw addresses, escapes and partial initialization are not interchangeable.
"""

from dataclasses import dataclass
from math import prod
import re

from .reader import require


def _row_offsets(graph):
    """Recover indexed CTA coordinates from a splat of the row origin.

    Replacing the zero origin is exact even for masked negative indices.
    Keep every offset and the original store mask for the checked gather
    or scatter. Pointer arithmetic from other bases remains unsupported.
    """
    users = {}
    definitions = {}
    types = graph["types"]
    for op in graph["ops"]:
        for k in op["outputs"]:
            definitions[k] = op
        for k in op["inputs"]:
            users.setdefault(k, []).append(op)

    selected = {}
    for k, op in definitions.items():
        if op["name"] != "tt.splat" or len(op["inputs"]) != 1 or op["attrs"] or op["regions"]:
            continue
        origin = definitions.get(op["inputs"][0])
        if not origin or origin["name"] != "tle.local_pointers" or len(origin["inputs"]) != 2:
            continue
        base, coord = origin["inputs"]
        literal = definitions.get(coord)
        if not literal or literal["name"] != "arith.constant" or literal["attrs"].get("value") != 0:
            continue
        if types[coord] not in ("i32", "i64") or not types[op["inputs"][0]].startswith("!tt.ptr<"):
            continue
        matched = re.fullmatch(r"tensor<((?:\d+x)+)" + re.escape(types[op["inputs"][0]]) + ">", types[k])
        if not matched:
            continue
        consumers = users.get(k)
        if consumers and all(
                u["name"] == "tt.addptr" and len(u["inputs"]) == 2 and u["inputs"][0] == k and not u["regions"]
                and not u["attrs"] and len(u["outputs"]) == 1 and types[u["outputs"][0]] == types[k]
                and types[u["inputs"][1]] in {f"tensor<{matched[1]}i32>", f"tensor<{matched[1]}i64>"}
                for u in consumers):
            selected[k] = base
    if not selected:
        return graph["ops"]
    result = []
    for op in graph["ops"]:
        if any(k in selected for k in op["outputs"]):
            continue
        if op["name"] == "tt.addptr" and op["inputs"][0] in selected:
            ptr, offset = op["inputs"]
            op = dict(op, name="tle.local_pointers", inputs=[selected[ptr], offset])
        result.append(op)
    return result


def classify(graph):
    """Separate CTA-local effects from GM without reinterpreting the source."""
    allocations = {}
    pointers = {}
    types = graph["types"]
    records = []
    for op in _row_offsets(graph):
        name, args, outputs = op["name"], op["inputs"], op["outputs"]
        if name == "ttg.local_alloc":
            require(not args and len(outputs) == 1 and not op["regions"], "expected private shared memory")
            attrs = op["attrs"]
            dims = attrs["shape"]
            prefix = "!ttg.memdesc<" + "x".join(map(str, dims)) + "x" + attrs["dtype"] + ","
            desc = types[outputs[0]]
            require(
                desc.startswith(prefix) and desc.endswith(", mutable>") and 0 < prod(dims) <= 65536,
                "invalid CTA allocation type or extent")
            allocations[outputs[0]] = attrs
        elif name == "tle.local_pointers":
            require(args and args[0] in allocations and len(outputs) == 1, "expected local pointer base")
            info = allocations[args[0]]
            require(
                len(args) == 1 + len(info["shape"]) and not op["regions"]
                and all(re.fullmatch(r"i(?:32|64)|tensor<(?:\d+x)+i(?:32|64)>", types[i]) for i in args[1:]),
                "expected integral CTA coordinates")
            pattern = r"!tt\.ptr<" + info["dtype"] + r", 3>"
            require(re.fullmatch(pattern + r"|tensor<(?:\d+x)+" + pattern + ">", types[outputs[0]]),
                    "unexpected shared address space")
            pointers[outputs[0]] = args[0]
        else:
            require(not set(args).intersection(allocations), "CTA allocation escapes")
            if set(args).intersection(pointers):
                require(
                    name in ("tt.load", "tt.store", "agent.local_add") and args[0] in pointers
                    and not set(args[1:]).intersection(pointers) and not op["regions"]
                    and not set(op["attrs"]) - {"hints"}, "unsupported shared pointer use")
                if name != "agent.local_add":
                    op = dict(op, name="agent.local_load" if name == "tt.load" else "agent.local_store")
            else:
                require(name != "agent.local_add", "atomic argument did not originate in CTA storage")
        records.append(op)
    require(allocations and set(allocations) == set(pointers.values()), "unaddressed CTA storage")
    return dict(graph, ops=records)


@dataclass
class PrivateTile:
    shape: tuple
    ty: str
    arena: object
    ready: list


def indexed(tile, op, args, key):
    """Apply one subscript at a time to a fully initialized private row.

    Local additions linearize in lane order. A dynamic plain store must
    have unique enabled destinations within its statement. Use constant-
    footprint loops and roll back all GM writes on a rejected operation.
    """
    from cake_ir import make
    from .checked import NeedsRuntimeCheck
    from .indexing import shape_of
    from .scalar import cast, const, dtype, select, wrap_i32

    if tile.checked is None:
        raise NeedsRuntimeCheck("dynamic private indices need checked memory")
    base, indices, shape = args[0]
    atomic = op["name"] == "agent.local_add"
    load = op["name"] == "agent.local_load"
    width = prod(base.shape)
    require(
        len(indices) == 1 and prod(shape) * width <= 65536 and all(len(p) == width for p in base.ready),
        "expected a fully initialized shared row")
    require(len(args) in ((1, 2, 3) if load else (2, 3)), "invalid indexed local operation")
    if not load:
        require(args[1].ty == base.ty and args[1].shape == shape, "invalid indexed local update")
    if atomic:
        require(base.ty == "i32" and len(args) == 3, "unsupported local atomic type")
    if load or atomic:
        require(key and dtype(tile.types[key]) == base.ty and shape_of(tile.types[key]) == shape,
                "invalid indexed local result")
        snapshot = tile.buffer(key)
    else:
        require(not key, "unexpected local store result")
        touched = tile.reserve(width, "i32")
        with tile.loop(width, "clear") as i:
            tile.b.write(touched[i], 0)
    pos = 1 if load else 2
    mask = args[pos] if len(args) > pos else None
    if mask is not None:
        require(mask.shape == shape and mask.ty == "bool", "invalid private mask")
    if load and len(args) == 3:
        require(args[2].shape == shape and args[2].ty == base.ty, "invalid masked private load")
    with tile.loop(prod(shape), "local") as i:
        index = indices[0].item(i)
        active = mask.item(i) if mask is not None else const(True, "bool")
        tile.checked.check(index, active, width)
        if load or atomic:
            fallback = args[2].item(i) if load and len(args) == 3 else cast(const(0, "i32"), base.ty)
            result = tile.scalar.save(fallback)
        if not load:
            value = args[1].item(i)
        with tile.loop(width, "word") as j:
            matched = tile.scalar.save(make("and", active, index == cast(j, index.dtype)))
            old = tile.b.read(tile.unique("shared"), base.arena[j])
            if load or atomic:
                tile.b.assign(result, select(matched, old, result))
            if not load:
                if atomic:
                    data = wrap_i32(old.cast("i64") + value.cast("i64"))
                else:
                    seen = tile.b.read(tile.unique("seen"), touched[j])
                    tile.checked.conflict(make("and", matched, seen > 0))
                    tile.b.write(touched[j], select(matched, 1, seen))
                    data = value
                tile.b.write(base.arena[j], select(matched, data, old))
        if load or atomic:
            tile.b.write(snapshot[i], result)


def emit(tile, op, args, key):
    from .indexing import ravel, shape_of
    from .scalar import cast, const, dtype

    name = op["name"]
    require("guard" not in op and not op["regions"], "expected unconditional private tile operation")
    if name == "ttg.local_alloc":
        dims = tuple(op["attrs"]["shape"])
        ty = op["attrs"]["dtype"]
        require(0 < prod(dims) <= 65536 and not args and key, "invalid local allocation")
        tile.values[key] = PrivateTile(dims, ty, tile.reserve(prod(dims), ty), [set() for _ in range(tile.grid)])
        return
    if name == "tle.local_pointers":
        base, *indices = args
        shape = shape_of(tile.types[key])
        require(
            isinstance(base, PrivateTile) and len(indices) == len(base.shape)
            and all(i.pointer is None and i.shape == shape and i.ty in ("i32", "i64") for i in indices),
            "invalid local coordinates")
        tile.values[key] = base, indices, shape
        return
    base, indices, shape = args[0]
    if name == "agent.local_add" or any(not c.pure for c in indices):
        return indexed(tile, op, args, key)
    writing = name == "agent.local_store"
    slot = 2 if writing else 1
    mask = args[slot] if len(args) > slot else None
    size = prod(shape)
    require(0 < size * tile.grid <= 1 << 20 and len(args) in ((2, 3) if writing else (1, 2, 3)),
            "invalid shared transfer")
    require(mask is None or (mask.pure and mask.ty == "bool" and mask.shape == shape),
            "a shared transfer needs a static mask")
    if writing:
        require(key is None and args[1].ty == base.ty and args[1].shape == shape, "invalid shared store")
    else:
        require(dtype(tile.types[key]) == base.ty and shape_of(tile.types[key]) == shape, "invalid shared load")

    def coordinates(lane):
        return tuple(index.get(lane) for index in indices)

    saved = tile.active
    try:
        for j in range(tile.grid):
            tile.active = j
            targets = set()
            for i in range(size):
                if mask is not None and not mask.get(i):
                    continue
                coords = coordinates(i)
                require(all(type(c) is int and 0 <= c < d for c, d in zip(coords, base.shape, strict=True)),
                        "CTA coordinate outside the tile")
                offset = ravel(coords, base.shape)
                if writing:
                    require(offset not in targets, "duplicate CTA writer")
                    targets.add(offset)
                else:
                    require(offset in base.ready[j], "uninitialized CTA read")
            base.ready[j].update(targets)
    finally:
        tile.active = saved
    if not writing:
        snapshot = tile.buffer(key)
    with tile.loop(size, "shared") as lane:
        offset = ravel(coordinates(lane), base.shape)
        if writing:
            if mask is not None:
                with tile.b.if_(mask.get(lane)):
                    tile.b.write(base.arena[offset], args[1].item(lane))
            else:
                tile.b.write(base.arena[offset], args[1].item(lane))
        else:
            if mask is None:
                value = tile.b.read(tile.unique("shared_value"), base.arena[offset])
            else:
                other = args[2].item(lane) if len(args) == 3 else cast(const(0, "i32"), base.ty)
                # Never read an arbitrary element for a disabled lane.
                value = tile.scalar.save(other)
                with tile.b.if_(mask.get(lane)):
                    tile.b.assign(value, tile.b.read(tile.unique("shared_value"), base.arena[offset]))
            tile.b.write(snapshot[lane], value)
