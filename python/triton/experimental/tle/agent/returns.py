"""Adapt value-returning Triton helper functions to a device ABI.

An inlined helper normally has no independent launch. For isolated testing,
expose its values as explicit typed GM parameters. The SSA computation and
original MLIR digest remain intact. This adapter is never applied implicitly
to kernels in the runtime launch path.
"""

from math import prod
import re

from .indexing import shape_of
from .reader import require
from .structured import destinations


def _element(ty):
    elem = ty[:-1].rsplit("x", 1)[-1] if ty.startswith("tensor<") else ty
    require(re.fullmatch(r"i(?:1|8|16|32|64)|f(?:16|32|64)|bf16", elem), f"unsupported return type {ty}")
    return "i8" if elem == "i1" else elem


def _outline(graph):
    """Isolate a pure scalar function CFG as one map with its original exits."""
    top = graph["function_blocks"]
    params = graph["args"]
    types = dict(graph["types"])
    returns = [stmt for stmt in graph["ops"] if stmt["name"] == "tt.return"]
    require(returns and all(stmt["block"] in top for stmt in returns), "invalid helper exits")
    result_types = [types[k] for k in returns[0]["inputs"]]
    require(result_types and all([types[k] for k in op["inputs"]] == result_types for op in returns),
            "inconsistent helper result types")
    for ty in result_types + [types[k] for k in params]:
        require(not shape_of(ty), "multi-block helper requires scalar inputs and results")
        _element(ty)
    entry = len(graph["blocks"])
    args = [f"map_arg{i}" for i in range(len(params))]
    values = [f"map_out{i}" for i in range(len(result_types))]
    require(not set(args + values).intersection(types), "map argument collision")
    types.update(zip(args, (types[k] for k in params)))
    types.update(zip(values, result_types))
    ops = [
        dict(stmt, name="tt.map_elementwise.return") if stmt["name"] == "tt.return" else stmt for stmt in graph["ops"]
    ]
    ops.append(
        dict(name="tt.map_elementwise", inputs=args, outputs=values, attrs={"pack": 1}, regions=[graph["entry"]],
             line=returns[0]["line"], block=entry, cfg=top))
    ops.append(dict(returns[0], inputs=values, block=entry))
    return dict(graph, blocks=graph["blocks"] + [args], args=args, entry=entry, types=types, function_blocks=[],
                ops=ops)


def expose(graph):
    """Return an SSA graph with explicit result pointers and input bindings.

    Scalar parameters of scalar-only functions become single-element inputs,
    allowing different device data with the same binary. With existing GM
    pointers, preserve scalar argument indices for normal JIT specialization.
    """
    if graph.get("function_blocks"):
        graph = _outline(graph)
    terms = [stmt for stmt in graph["ops"] if stmt["name"] == "tt.return"]
    require(len(terms) == 1 and terms[0]["inputs"], "expected one value-returning exit")
    # Preserve original memory operations, including writes by scan and
    # unique helpers. Append fresh result buffers only at the common exit.
    # Destination analysis still rejects writes through unbound addresses.
    effects = list(destinations(graph))
    term, = terms
    require(term["block"] == graph["entry"] and term is graph["ops"][-1], "expected single-exit helper")
    types = dict(graph["types"])
    require(graph["blocks"][graph["entry"]] == graph["args"], "unexpected entry parameters")
    used = {i for stmt in graph["ops"] for i in stmt["inputs"]}
    original = graph["args"]
    values_only = not any("!tt.ptr<" in types[k] for k in original)
    require(not values_only or not effects, "writes require existing GM bindings")
    args, prefix, suffix = [], [], []

    def fresh(ty):
        v = f"port{len(types)}"
        require(v not in types, "helper binding collision")
        types[v] = ty
        return v

    def pointer(ty):
        param = fresh(f"!tt.ptr<{_element(ty)}>")
        args.append(param)
        return param

    def emit(section, operation, inputs, dst=None, **attrs):
        section.append(
            dict(name=operation, inputs=inputs, outputs=[dst] if dst else [], attrs=attrs, regions=[],
                 line=term["line"] if section is suffix else 0, block=graph["entry"]))

    if values_only:
        for v in original:
            if v not in used:
                continue
            ty = types[v]
            require(not shape_of(ty), "direct tensor parameters need an explicit calling layout")
            src = pointer(ty)
            if ty == "i1":
                byte = fresh("i8")
                emit(prefix, "tt.load", [src], byte)
                emit(prefix, "arith.trunci", [byte], v)
            else:
                emit(prefix, "tt.load", [src], v)
    else:
        args.extend(original)
    for result in term["inputs"]:
        ty = types[result]
        shape = shape_of(ty)
        count = prod(shape)
        elem = _element(ty)
        dst = pointer(ty)
        if shape:
            require(count <= 65536 and count & (count - 1) == 0, "unsupported helper result extent")
            if len(shape) > 1:
                ty = f"tensor<{count}x{ty[:-1].rsplit('x',1)[1]}>"
                flat = fresh(ty)
                emit(suffix, "tt.reshape", [result], flat)
                result = flat
            lanes = fresh(f"tensor<{count}xi32>")
            ptr_ty = f"tensor<{count}x!tt.ptr<{elem}>>"
            base, addr = fresh(ptr_ty), fresh(ptr_ty)
            emit(suffix, "tt.make_range", [], lanes, start=0, end=count)
            emit(suffix, "tt.splat", [dst], base)
            emit(suffix, "tt.addptr", [base, lanes], addr)
            dst = addr
        if ty == "i1" or ty.endswith("xi1>"):
            byte = fresh(ty.replace("i1", "i8"))
            emit(suffix, "arith.extui", [result], byte)
            result = byte
        emit(suffix, "tt.store", [dst, result])
    blocks = list(graph["blocks"])
    blocks[graph["entry"]] = args
    ops = prefix + graph["ops"][:-1] + suffix + [dict(term, inputs=[])]
    return dict(
        graph, args=args, blocks=blocks, types=types, ops=ops,
        return_abi=dict(inputs="values" if values_only else "pointers", results=len(term["inputs"]),
                        source=term["line"]))
