"""Replace a statically selected descriptor row by explicit typed GM operands.

The caller supplies tensors directly. There is no device address in the
launch schema or in the program cache. Integer fields can only feed data
uses. A tensor field can only feed a typed conversion or a presence check.
"""
from collections import Counter
import re

from .reader import require


def expanded_names(names, index, fields):
    """The first named tensor replaces the table. Other tensors append."""
    labels = [s for s in fields if isinstance(s, str)]
    require(labels and len(labels) == len(set(labels)) and all(s.isidentifier() for s in labels),
            "invalid descriptor tensor names")
    require(type(index) is int and 0 <= index < len(names), "invalid descriptor operand")
    outer = list(names)
    outer[index] = labels[0]
    outer.extend(labels[1:])
    require(len(set(outer)) == len(outer), "duplicate descriptor operand")
    return outer


def expand_table(graph, descriptor, grid, scalars=None):
    """Eliminate one immutable int64 table before scalar/effect analysis.

    index is the argument number in the verified MLIR function. The row is
    (axis, id, count). The launcher invokes a singleton axis once per row.
    None fields have no binding and cannot be loaded by this row.
    """
    axis, row, count = descriptor["row"]
    fields = descriptor["fields"]
    slot = descriptor["index"]
    dims = tuple(grid) if type(grid) in (tuple, list) else (grid, )
    require(1 <= len(dims) <= 3 and all(type(n) is int and 0 < n < 2**31 for n in dims), "invalid descriptor launch")
    dims += (1, ) * (3 - len(dims))
    require(
        all(type(n) is int for n in (axis, row, count)) and 0 <= axis < 3 and dims[axis] == 1
        and 0 <= row < count < 2**31, "invalid descriptor row")
    require(
        type(fields) in (list, tuple)
        and all(x is None or type(x) is str or (type(x) is int and -(1 << 63) <= x < 1 << 63) for x in fields),
        "invalid descriptor fields")
    args = graph["args"]
    names = expanded_names(args, slot, fields)
    require(graph["blocks"][graph["entry"]] == args, "invalid descriptor function")
    types = dict(graph["types"])
    require(types[args[slot]] == "!tt.ptr<i64>", "expected an int64 descriptor")
    tensors = {ident for ident in fields if isinstance(ident, str)}
    require(tensors.isdisjoint(types), "descriptor field clashes with an SSA id")
    tables = {args[slot]: 0}
    known, symbols, alias = {}, {}, {}
    aligned = set()
    if scalars:
        from .abi import _literal

        for i, value in scalars.items():
            require(type(i) is int and 0 <= i < len(args) and i != slot, "invalid scalar descriptor index")
            if types[args[i]] in ("i32", "i64"):
                known[args[i]] = _literal(value, types[args[i]])
    ops = []

    def constant(op, value):
        return dict(op, name="arith.constant", attrs={"value": value}, inputs=[])

    users = Counter(k for op in graph["ops"] for k in op["inputs"])
    skip = 0
    for location, op in enumerate(graph["ops"]):
        if skip:
            skip -= 1
            continue
        tag = op["name"]
        out = op["outputs"]
        k = out[0] if len(out) == 1 else None
        a = op["inputs"]
        attrs = op["attrs"]
        if tag in ("tt.get_program_id", "tt.get_num_programs") and attrs["axis"] == axis:
            op = constant(op, row if tag == "tt.get_program_id" else count)
        if op["name"] == "arith.constant" and types[k] in ("i32", "i64") and type(op["attrs"]["value"]) is int:
            known[k] = op["attrs"]["value"]
        if tag in ("arith.addi", "arith.muli", "arith.subi") and all(v in known for v in a):
            left, right = map(known.get, a)
            result = {"arith.addi": left + right, "arith.subi": left - right, "arith.muli": left * right}[tag]
            bits = {"i32": 32, "i64": 64}[types[k]]
            if -(1 << (bits - 1)) <= result < (1 << (bits - 1)):
                known[k] = result
        if tag in ("arith.divsi", "arith.remsi") and all(v in known for v in a):
            left, right = map(known.get, a)
            bits = {"i32": 32, "i64": 64}[types[k]]
            require(right != 0 and not (left == -(1 << (bits - 1)) and right == -1),
                    "invalid signed descriptor division")
            # MLIR divsi truncates toward zero also for negative row offsets.
            q = abs(left) // abs(right)
            q = -q if (left < 0) != (right < 0) else q
            known[k] = q if tag == "arith.divsi" else left - q * right
        if tag == "arith.extsi" and a[0] in known and types[a[0]] == "i32" and types[k] == "i64":
            known[k] = known[a[0]]
        if tag == "tt.splat" and a[0] in tables and types[k] == "tensor<1x!tt.ptr<i64>>":
            tables[k] = tables[a[0]]
            continue
        if tag == "arith.ori" and all(v in symbols or v in aligned for v in a):
            aligned.add(k)
            continue
        if tag == "arith.andi" and any(v in symbols or v in aligned for v in a):
            # Every tensor binding is checked for 32-byte alignment.
            # Match masks over the low five bits only.
            masks = [known[v] for v in a if v in known]
            require(len(masks) == 1 and 0 <= masks[0] < 32, "unproven pointer alignment")
            ops.append(constant(op, 0))
            continue
        if tag == "tt.addptr" and a[0] in tables:
            require(len(a) == 2 and a[1] in known and types[k] == "!tt.ptr<i64>", "descriptor address is not static")
            tables[k] = tables[a[0]] + known[a[1]]
            continue
        if tag == "tt.load" and a[0] in tables:
            pos = tables[a[0]]
            require(not attrs and len(a) == 1 and types[k] in ("i64", "tensor<1xi64>") and 0 <= pos < len(fields),
                    "expected an in-bounds unmasked descriptor load")
            # The TLE frontend stages singleton words in a private UB
            # tile. Remove only an exact single-use round trip in this block.
            staged = graph["ops"][location + 1:location + 4]
            if (types[k] == "tensor<1xi64>"
                    and [s["name"] for s in staged] == ["tile.alloc", "tile.store_tensor", "tile.to_tensor"]):
                alloc, store, read = staged
                tmp, = alloc["outputs"]
                if (alloc["attrs"].get("space") == "ub" and store["inputs"] == [k, tmp] and read["inputs"] == [tmp]
                        and types[read["outputs"][0]] == types[k] and users[tmp] == 2 and users[k] == 1
                        and all(s["block"] == op["block"] for s in staged)):
                    skip = 3
                    k, = read["outputs"]
                    op = read
            value = fields[pos]
            require(value is not None, "unbound descriptor slot")
            if isinstance(value, str):
                symbols[k] = value
                continue
            ops.append(constant(op, value))
            continue
        if tag == "tt.int_to_ptr":
            word = types[k]
            one = word.startswith("tensor<1x") and word.endswith(">")
            if one:
                word = word[9:-1]
            require(
                len(a) == 1 and a[0] in symbols and re.fullmatch(r"!tt\.ptr<\w+>", word), "untyped descriptor pointer")
            field = symbols[a[0]]
            require(types.setdefault(field, word) == word, "inconsistent descriptor word type")
            if one:
                ops.append(dict(op, name="tt.splat", inputs=[field], attrs={}))
            else:
                alias[k] = field
            continue
        if (tag == "arith.cmpi" and a[0] in symbols and known.get(a[1]) == 0 and attrs["predicate"] == "sge"
                and types[k] == "i1"):
            # The named operand is an explicitly present source, never a
            # negative sentinel. Its position can only be dereferenced as
            # a tensor. The launcher verifies the non-empty binding.
            ops.append(constant(op, True))
            continue
        require(all(v not in symbols and v not in tables and v not in aligned for v in a), "descriptor value escaped")
        ops.append(dict(op, inputs=[alias.get(v, v) for v in a]))
    require(tensors <= types.keys(), "unused descriptor tensor")
    blocks = list(graph["blocks"])
    blocks[graph["entry"]] = names
    return dict(graph, blocks=blocks, args=names, types=types, ops=ops, descriptor=descriptor)
