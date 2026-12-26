"""Normalize native 3.5.x TensorView memory operations before ABI analysis.

Use verified SSA types for the mapping and operands for sizes, strides and
coordinates. The result uses the same masked GM and UB operations as the
portable TLE frontend. Views must not escape to unmodelled consumers.
"""
import math
import re

from .reader import require

_BASE = re.compile(r"!tv\.tensor_view<((?:\?x)+)(\w+), strides=\[(\?(?:, \?)*)\]>")
_VECTOR = r"(\d+(?:, \d+)*)"


def _mapping(ty, parent, kind, rank):
    prefix = parent[:-1] + ", #tv." + kind + "<tile = ["
    require(ty.startswith(prefix), "TensorView source or encoding mismatch")
    sparse = kind == "gather_scatter_view"
    field = "sparse_dim" if sparse else "dim_map"
    pattern = _VECTOR + r"\], " + field + r" = \[" + _VECTOR + r"\], padding_value = zero"
    spec = re.fullmatch(pattern + (", bounds_check = true" if sparse else "") + ">>", ty[len(prefix):])
    require(spec, "expected zero padding and a bounds-checked TensorView")
    tile, mapping = [tuple(map(int, values.split(", "))) for values in spec.groups()]
    require(
        len(tile) == rank and all(0 < n <= 65536 for n in tile) and math.prod(tile) <= 65536, "invalid TensorView tile")
    if sparse:
        require(len(mapping) == 1 and mapping[0] < rank, "expected a single TensorView sparse axis")
        return tile, mapping[0]
    require(mapping == tuple(range(rank)), "non-identity TensorView mapping")
    return tile, None


def expand_views(graph):
    types = dict(graph["types"])
    bases, views, records, origins = {}, {}, [], []
    for op in graph["ops"]:
        name = op["name"]
        args = op["inputs"]
        outs = op["outputs"]
        if name not in {
                "tv.make_tensor_view", "tv.make_partition_view", "tv.make_gather_scatter_view", "tile.load",
                "tile.store"
        }:
            require(not any(types[k].startswith("!tv.") for k in args + outs), "unsupported TensorView use")
            records.append(op)
            continue
        require(not op["regions"], "unexpected TensorView region")
        if name.startswith("tv."):
            require(len(outs) == 1 and not op["attrs"], "invalid TensorView definition")
            out, = outs
            if name == "tv.make_tensor_view":
                m = _BASE.fullmatch(types[out])
                require(m and args, "invalid TensorView base")
                rank = m[1].count("?")
                require(
                    m[3].count("?") == rank and len(args) == 1 + 2 * rank and types[args[0]] == f"!tt.ptr<{m[2]}>"
                    and all(types[k] == "index" for k in args[1:]), "TensorView shape, stride or pointer mismatch")
                bases[out] = args[0], args[1:rank + 1], args[rank + 1:], m[2]
            else:
                require(len(args) == 1 and args[0] in bases, "expected a direct TensorView encoding")
                parent, = args
                layout = bases[parent]
                tile, sparse = _mapping(types[out], types[parent], name[len("tv.make_"):], len(layout[1]))
                views[out] = layout, tile, sparse
            continue
        load = name == "tile.load"
        require(
            len(outs) == int(load) and len(args) >= (2 if load else 3) and op["attrs"] == {"space": "ub"},
            "expected an Ascend UB TensorView access")
        view, *coords = args if load else args[1:]
        require(view in views, "missing TensorView encoding")
        (ptr, sizes, strides, tag), tile, sparse = views[view]
        data = outs[0] if load else args[0]
        require(len(coords) == len(tile) and types[data] == _tensor(tile, tag), "TensorView access shape mismatch")
        origins.append(dict(line=op["line"], name=name, tile=list(tile), sparse=sparse, space="ub"))
        _access(op, records, types, ptr, sizes, strides, tag, tile, sparse, coords, data, load)
    return dict(graph, ops=records, types=types, tensor_views=origins)


def _tensor(shape, tag):
    return "tensor<" + "".join(f"{n}x" for n in shape) + tag + ">"


def _access(op, records, types, ptr, sizes, strides, tag, tile, sparse, coords, data, load):

    def emit(name, ty, *args, result=None, **attrs):
        key = result
        if ty is not None and key is None:
            key = f"view{len(types)}"
            require(key not in types, "duplicate TensorView SSA value")
            types[key] = ty
        records.append(dict(op, name=name, inputs=list(args), outputs=[] if key is None else [key], attrs=attrs))
        return key

    def widened(key):
        require(types[key] == "index", "expected a scalar TensorView index")
        return emit("arith.index_cast", "i64", key)

    def broadcast(value, axis, dtype):
        if len(tile) == 1:
            return value
        shape = [1] * len(tile)
        shape[axis] = tile[axis]
        lane = emit("tt.reshape", _tensor(shape, dtype), value)
        return emit("tt.broadcast", _tensor(tile, dtype), lane)

    ptrs = _tensor(tile, types[ptr])
    predicates = _tensor(tile, "i1")
    addresses = emit("tt.splat", ptrs, ptr)
    mask = None
    for d, (width, coord) in enumerate(zip(tile, coords, strict=True)):
        vector = f"tensor<{width}xi64>"
        bits = f"tensor<{width}xi1>"
        if d == sparse:
            if types[coord] == vector:
                pos = coord
            else:
                require(types[coord] == f"tensor<{width}xi32>", "invalid TensorView sparse coordinates")
                pos = emit("arith.extsi", vector, coord)
        else:
            start = emit("arith.muli", "i64", widened(coord), emit("arith.constant", "i64", value=width))
            lane = emit("tt.make_range", f"tensor<{width}xi32>", start=0, end=width)
            pos = emit("arith.addi", vector, emit("tt.splat", vector, start), emit("arith.extsi", vector, lane))
        valid = emit("arith.andi", bits,
                     emit("arith.cmpi", bits, pos, emit("arith.constant", vector, value=0), predicate="sge"),
                     emit("arith.cmpi", bits, pos, emit("tt.splat", vector, widened(sizes[d])), predicate="slt"))
        live = broadcast(valid, d, "i1")
        mask = live if mask is None else emit("arith.andi", predicates, mask, live)
        offset = emit("arith.muli", vector, pos, emit("tt.splat", vector, widened(strides[d])))
        addresses = emit("tt.addptr", ptrs, addresses, broadcast(offset, d, "i64"))

    ty = types[data]
    if load:
        value = emit("tt.load", ty, addresses, mask, emit("arith.constant", ty, value=0))
    else:
        value = data
    slot = emit("tile.alloc", f"!tile.buf<{list(tile)}, {tag}, ub>", space="ub")
    emit("tile.store_tensor", None, value, slot)
    staged = emit("tile.to_tensor", ty, slot, result=data if load else None)
    if not load:
        emit("tt.store", None, addresses, staged, mask)
