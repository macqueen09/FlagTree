"""Lower a choice of bound pointers to predicated accesses to the real operands.

A conditional read must preserve both the bounds of the selected allocation
and the padding of the original mask. Never construct an address from an
integer loaded from an arbitrary caller allocation.
"""

from .indexing import shape_of
from .reader import require


def split_pointer_stores(graph):
    """Distribute a flat concatenated store over its two pointer roots.

    Slice the actual post-staging value and mask in the same order as
    indexing.pack. All original bounds, ownership and alias checks still
    apply independently to the resulting writes.
    """
    from collections import Counter

    ty = graph["types"]
    pairs = {
        op["outputs"][0]: op
        for op in graph["ops"]
        if op["name"] == "tt.cat" and op["outputs"] and "!tt.ptr<" in ty[op["outputs"][0]]
    }
    if not pairs:
        return graph
    from .structured import pointer_origins
    origins = pointer_origins(graph)
    ty = dict(ty)
    users = Counter(v for op in graph["ops"] for v in op["inputs"])
    records = []
    split = set()
    for op in graph["ops"]:
        args = op["inputs"]
        if op["name"] != "tt.store" or args[0] not in pairs:
            records.append(op)
            continue
        key = args[0]
        source = pairs[key]
        require(
            users[key] == 1 and len(args) in (2, 3) and not op["attrs"] and not op["outputs"] and not source["attrs"]
            and len(source["inputs"]) == 2, "unsupported concatenated pointer use")
        shape = shape_of(ty[key])
        require(
            len(shape) == 1 and shape[0] % 2 == 0 and all(shape_of(ty[k]) == shape for k in args),
            "expected equal flat concatenations")
        roots = {origins.get(v) for v in source["inputs"]}
        require(len(roots) == 2 and roots <= set(graph["args"]), "concatenated destinations must be distinct buffers")
        count = shape[0] // 2
        split.add(key)
        for side, ptr in enumerate(source["inputs"]):
            require(ty[ptr] == ty[key].replace(f"tensor<{shape[0]}x", f"tensor<{count}x", 1),
                    "inconsistent concatenated pointer halves")
            operands = [ptr]
            for raw in args[1:]:
                name = "cat_part" + str(len(ty))
                require(name not in ty, "duplicate store slice")
                ty[name] = ty[raw].replace(f"tensor<{shape[0]}x", f"tensor<{count}x", 1)
                attrs = dict(offsets=[side * count], sizes=[count], strides=[1])
                records.append(dict(op, name="tensor.extract_slice", inputs=[raw], outputs=[name], attrs=attrs))
                operands.append(name)
            records.append(dict(op, inputs=operands))
    return dict(graph, types=ty, ops=[op for op in records if op["name"] != "tt.cat" or op["outputs"][0] not in split])


def split_reads(graph):
    ty = dict(graph["types"])
    records = []
    choices = {}
    names = {"tt.splat", "tt.addptr", "tt.broadcast", "tt.reshape", "tt.unsplat", "tt.trans", "tt.expand_dims"}
    limit = 4096

    def emit(parent, name, args, result, attrs=None, key=None):
        if key is None:
            key = "choice" + str(len(ty))
            require(key not in ty, "duplicate pointer projection")
            ty[key] = result
        require(len(ty) - len(graph["types"]) <= limit, "too many conditional pointer projections")
        records.append(dict(parent, name=name, inputs=list(args), outputs=[key], regions=[], attrs=attrs or {}))
        return key

    def map_leaves(value, apply, depth=0):
        require(depth < 32, "excessive pointer choice depth")
        if isinstance(value, str):
            return apply(value)
        test, yes, no = value
        return test, map_leaves(yes, apply, depth + 1), map_leaves(no, apply, depth + 1)

    def access(op, tree, mask, result, key=None):
        writing = op["name"] == "tt.store"
        if isinstance(tree, str):
            if writing:
                records.append(dict(op, inputs=[tree, op["inputs"][1], mask], conditional_write=True))
                return None
            args = [tree, mask, *op["inputs"][2:]]
            return emit(op, "tt.load", args, result, op["attrs"], key)
        test, yes, no = tree
        shape = shape_of(result)
        mask_type = "tensor<" + "x".join(map(str, shape)) + "xi1>" if shape else "i1"
        pred = emit(op, "tt.splat", [test], mask_type) if shape else test
        one = emit(op, "arith.constant", [], mask_type, {"value": True})
        negative = emit(op, "arith.xori", [pred, one], mask_type)
        left, right = pred, negative
        if mask is not None:
            require(ty[mask] == mask_type, "conditional access mask rank mismatch")
            left = emit(op, "arith.andi", [mask, pred], mask_type)
            right = emit(op, "arith.andi", [mask, negative], mask_type)
        a = access(op, yes, left, result)
        b = access(op, no, right, result)
        if writing:
            return None
        return emit(op, "arith.select", [pred, a, b], result, key=key)

    for op in graph["ops"]:
        tag = op["name"]
        args = op["inputs"]
        outputs = op["outputs"]
        # A tensor of element pointers keeps a single owner. index_math
        # selects its lane offsets after verifying both arms at lowering.
        if tag == "arith.select" and ty[outputs[0]].startswith("!tt.ptr<"):
            test, yes, no = args
            key, = outputs
            require(
                op["block"] == graph["entry"] and ty[test] == "i1" and ty[yes] == ty[no] == ty[key]
                and ty[key].startswith("!tt.ptr<"), "only uniform choices of like-typed pointers are supported")
            choices[key] = test, choices.get(yes, yes), choices.get(no, no)
        elif any(a in choices for a in args):
            require(args[0] in choices and all(a not in choices for a in args[1:]) and op["block"] == graph["entry"],
                    "conditional pointer escaped into a nested expression")
            require(tag in names or tag in ("tt.load", "tt.store"), "unsupported conditional pointer consumer")
            tree = choices[args[0]]
            if tag == "tt.store":
                require(not outputs and len(args) in (2, 3) and not op["attrs"], "expected ordinary masked store")
                access(op, tree, args[2] if len(args) == 3 else None, ty[args[1]])
                continue
            key, = outputs
            if tag in names:
                choices[key] = map_leaves(tree, lambda p: emit(op, tag, [p, *args[1:]], ty[key], op["attrs"]))
            else:
                require(len(args) in (1, 2, 3) and "boundary" not in op["attrs"], "expected ordinary masked read")
                access(op, tree, args[1] if len(args) > 1 else None, ty[key], key)
        else:
            records.append(op)
    if not choices:
        return graph
    return dict(graph, ops=records, types=ty, pointer_choices=len(choices))
