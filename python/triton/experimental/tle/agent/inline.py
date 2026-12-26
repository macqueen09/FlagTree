"""Resolve private Triton helper calls while preserving block ownership and SSA.

The stock inliner may leave calls containing tile operations until the HIVM
stage. The Agent path consumes the module earlier. Materialize an independent
copy for each call in the captured graph, including reduction regions.
"""
from collections import defaultdict

from .reader import require


def inline(graph, functions, *, max_depth=64, max_ops=100000):
    source = defaultdict(list)
    for op in graph["ops"]:
        source[op["block"]].append(op)
    types, blocks, records = {}, [], []
    visited = set()

    def fresh(key):
        new_key = f"v{len(types)}"
        types[new_key] = graph["types"][key]
        return new_key

    top = graph.get("function_blocks", [graph["entry"]])
    remap = {}
    global_env = {}

    def region(block, env, stack, into=None, arguments=(), *, arm=False):
        require(block is not None and block in source, "missing callee or region")
        require(block not in stack, "recursive TTIR call")
        require(len(stack) < max_depth, "TTIR region nesting limit reached")
        old = graph["blocks"][block]
        values = dict(env)
        if into is None:
            index = len(blocks)
            args = [fresh(p) for p in old]
            blocks.append(args)
            if block in top:
                remap[block] = index
        else:
            if block in functions.values():
                visited.add(block)
            index = into
            args = arguments
            require(len(old) == len(args), "call argument count mismatch")
            require(all(graph["types"][a] == types[b] for a, b in zip(old, args)), "call argument type mismatch")
        values.update(zip(old, args))
        stack = stack + (block, )
        for pos, op in enumerate(source[block]):
            require(len(records) < max_ops, "inlined module too large")
            require(all(k in values for k in op["inputs"]), f"line {op['line']}: missing operand")
            inputs = [values[key] for key in op["inputs"]]
            if op["name"] == "tt.return" and into is not None:
                require(pos + 1 == len(source[block]), "unreachable code after call return")
                return inputs
            if op["name"] == "cf.cond_br" and into is not None:
                # A private early return with two void exits is a structured if.
                require(
                    len(inputs) == 1 and len(op["successors"]) == 2 and pos + 1 == len(source[block]),
                    "unsupported private branch operands")
                children = []
                for dest in op["successors"]:
                    require(not graph["blocks"][dest] and source[dest][-1]["name"] == "tt.return",
                            "private control flow needs reconvergence")
                    children.append(region(dest, values, stack, arm=True))
                records.append(
                    dict(name="scf.if", inputs=inputs, outputs=[], block=index, regions=children, line=op["line"],
                         attrs={}))
                return []
            if arm and op["name"] == "tt.return":
                require(not inputs, "private branch with a return value")
                op = dict(op, name="scf.yield")
            if op["name"] == "tt.call":
                name = op["attrs"]["callee"]
                require(name in functions, f"unresolved TTIR call to {name}")
                outputs = region(functions[name], {}, stack, index, inputs)
                require(len(outputs) == len(op["outputs"]), "call result count mismatch")
                require(all(types[b] == graph["types"][a] for a, b in zip(op["outputs"], outputs)),
                        "call result type mismatch")
            else:
                regions = [region(child, values, stack) if child is not None else None for child in op["regions"]]
                outputs = [fresh(key) for key in op["outputs"]]
                records.append(dict(op, inputs=inputs, outputs=outputs, regions=regions, block=index))
            values.update(zip(op["outputs"], outputs))
        require(into is None, "missing call return")
        if block in top:
            global_env.update(values)
        return index

    for block in top:
        region(block, global_env, ())
    entry = remap[graph["entry"]]
    for rec in records:
        if "successors" in rec:
            require(rec["block"] in remap.values() and all(v in remap for v in rec["successors"]),
                    "non-entry branch in a private helper")
            rec["successors"] = [remap[v] for v in rec["successors"]]
    if len(top) > 1:
        graph = dict(graph, function_blocks=[remap[b] for b in top])
    require(visited == set(functions.values()), "unreachable private TTIR function")
    return dict(graph, types=types, blocks=blocks, args=blocks[entry], entry=entry, ops=records)
