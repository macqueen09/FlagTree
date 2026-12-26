"""Decompose complete Ascend SIMD row gathers before ABI and bounds analysis."""
import re

from .reader import require


def expand_rows(graph):
    """Read a matrix row per signed i32 index with an explicit range check.

    The TTIR gather carries source dimensions and offsets as SSA values, and
    axis and read shape as attributes. Accept only complete, contiguous rows.
    Invalid lanes select the first row *before* multiplication. The assertion
    is part of the transactional error path and no output survives a failure.
    """
    types = dict(graph["types"])
    constants = {
        op["outputs"][0]: op["attrs"]["value"]
        for op in graph["ops"]
        if op["name"] == "arith.constant" and types[op["outputs"][0]] == "index"
    }
    records = []
    for op in graph["ops"]:
        if op["name"] != "ascend.index_select_simd":
            records.append(op)
            continue
        require(not op["regions"] and len(op["inputs"]) == 6 and len(op["outputs"]) == 1, "invalid row selection arity")
        base, index, *layout = op["inputs"]
        result, = op["outputs"]
        n, width, first, column = [constants.get(k) for k in layout]
        require(
            type(n) is int and type(width) is int and n > 0 and width > 0 and n * width < 2**31
            and (first, column) == (-1, 0) and op["attrs"] == {"axis": 0, "read_shape": [-1, width]},
            "only static complete rows with matching extents are supported")
        pointer = re.fullmatch(r"!tt\.ptr<(\w+)>", types[base])
        lanes = re.fullmatch(r"tensor<(\d+)xi32>", types[index])
        require(pointer and lanes, "row selection requires a GM base and i32 indices")
        count = int(lanes[1])
        require(0 < count and count * width <= 65536 and types[result] == f"tensor<{count}x{width}x{pointer[1]}>",
                "invalid row selection result type")
        vector = types[index]
        shape = f"tensor<{count}x{width}xi32>"
        ptrs = f"tensor<{count}x{width}x{types[base]}>"

        def emit(name, ty, *inputs, **attrs):
            key = None
            if ty is not None:
                key = f"{result}_row{len(records)}"
                require(key not in types, "duplicate gather intermediate")
                types[key] = ty
            records.append(dict(op, name=name, inputs=list(inputs), outputs=[] if key is None else [key], attrs=attrs))
            return key

        limit = emit("arith.constant", vector, value=n)
        valid = emit("arith.cmpi", f"tensor<{count}xi1>", index, limit, predicate="ult")
        emit("tt.assert", None, valid, message="row selection index out of range")
        safe = emit("arith.select", vector, valid, index, emit("arith.constant", vector, value=0))
        starts = emit("arith.muli", vector, safe, emit("arith.constant", vector, value=width))
        rows = emit("tt.expand_dims", f"tensor<{count}x1xi32>", starts, axis=1)
        coords = emit("tt.make_range", f"tensor<{width}xi32>", start=0, end=width)
        cols = emit("tt.expand_dims", f"tensor<1x{width}xi32>", coords, axis=0)
        offsets = emit("arith.addi", shape, emit("tt.broadcast", shape, rows), emit("tt.broadcast", shape, cols))
        addresses = emit("tt.addptr", ptrs, emit("tt.splat", ptrs, base), offsets)
        records.append(dict(op, name="tt.load", inputs=[addresses], attrs={}))
    return dict(graph, types=types, ops=records)
