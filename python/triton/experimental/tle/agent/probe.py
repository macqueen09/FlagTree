"""Derive minimal static GM bindings for a compile-only launch.

Used by the source census only. The launcher always uses the caller's actual
storage. For indirect addressing the caller can provide a concrete fixture extent,
in which case the schedule must carry a recoverable address check. Guessed
extents never authorize a device launch.
"""

from functools import lru_cache
from math import prod

from .abi import bind_grid, specialize
from .bounded import iteration_limits
from .indexing import Value, index_math, indirect_address, pack, shape_of, transform
from .reader import Unsupported, require
from .scalar import dtype
from .views import Window, gm_offset


def _unknown(_):
    raise Unsupported("device data cannot determine a prototype extent")


def _visit(op, args, ty, shape, ordinal, grid=(1, 1, 1), pid=0):
    name = op["name"]
    if name == "arith.constant":
        raw = op["attrs"]["value"]
        if type(raw) in (int, bool):
            return Value(shape, dtype(ty), lambda _: raw, True)
    if name in ("tt.get_program_id", "tt.get_num_programs"):
        axis = op["attrs"].get("axis", 0)
        require(type(axis) is int and 0 <= axis < 3, "invalid program axis")
        size = grid[axis]
        value = size if name == "tt.get_num_programs" else (pid // prod(grid[:axis])) % size
        return Value((), "i32", lambda _: value, True)
    if name == "tt.make_range":
        return Value(shape, dtype(ty), lambda j: j + op["attrs"]["start"], True)
    if name in ("tt.join", "tt.split", "tt.cat"):
        return pack(name, args, shape, ordinal)
    if name == "tt.make_tensor_ptr":
        return Window.create(args, ty, op["attrs"]["order"])
    if name == "tt.advance":
        return args[0].advance(args[1:])
    if name == "tile.gm_offset":
        return gm_offset(args)
    if name in ("tt.splat", "tt.expand_dims", "tt.broadcast", "tt.reshape", "tt.unsplat", "tt.trans"):
        return transform(name, op["attrs"], args[0], shape)
    if name == "tt.addptr" and not all(a.pure for a in args):
        return indirect_address(*args, shape)
    if (name == "arith.select" and "!tt.ptr<" in ty
            or name == "tt.bitcast" and isinstance(args[0], Value) and args[0].pointer is not None
            or all(isinstance(a, Value) and a.pure for a in args)):
        return index_math(op, args, shape, ty)
    return None


def _access(op, args, extents, bounds, fixture, checked, storage):
    p = args[0]
    name = op["name"]
    window = isinstance(p, Window)
    if window:
        if p.dynamic:
            p.prove_geometry()
        p, mask = p.resolve(op["attrs"].get("boundary", ()))
    else:
        slot = 1 if name == "tt.load" else 3 if name == "tt.atomic_cas" else 2
        mask = args[slot] if len(args) > slot else None
    require(p.pointer is not None, "unknown pointer base")
    if not p.pure:
        from .checked import NeedsRuntimeCheck

        try:
            if window or name == "tt.store":
                raise NeedsRuntimeCheck("runtime block origin or indirect write")
            require(name in ("tt.load", "tt.atomic_rmw", "tt.atomic_cas"), "unsupported indirect transfer")
            maximum = bounds.footprint(op["inputs"][0], op["inputs"][slot] if mask is not None else None,
                                       extent=storage.get(p.pointer))
        except NeedsRuntimeCheck:
            if fixture is None:
                raise
            maximum = storage.get(p.pointer, fixture)
            checked.add(p.pointer)
        extents[p.pointer] = max(extents[p.pointer], maximum)
        return prod(p.shape)
    count = prod(p.shape)
    require(count <= 65536, "source probe exceeds the per-instruction budget")
    for j in range(count):
        if mask is None or not mask.pure or mask.get(j):
            off = p.get(j)
            if (name in ("tt.load", "tt.store") and fixture is not None and p.pointer in storage
                    and ("guard" in op or (mask is not None and not mask.pure)) and type(off) is int
                    and not 0 <= off < storage[p.pointer]):
                checked.add(p.pointer)
                extents[p.pointer] = max(extents[p.pointer], storage[p.pointer])
                continue
            require(type(off) is int and 0 <= off < 2**31 - 1, "invalid static offset")
            extents[p.pointer] = max(extents[p.pointer], off + 1)
    return count


def binding(graph, record, *, checked_elements=None, with_permutation=False):
    scalars = {int(k): v for k, v in record["profile"]["scalars"].items()}
    if record.get("role") == "helper":
        from .returns import expose
        graph = expose(graph)
        if graph["return_abi"]["inputs"] == "values":
            scalars = {}
    # Larger grids still use the caller's exact storage and a finite proof budget.
    sized = bool(record['profile'].get('storage_elements'))
    grid = tuple(record["profile"].get("grid", (1, 1, 1)))
    require(
        len(grid) == 3 and all(type(n) is int and n > 0 for n in grid) and prod(grid) <= (64 if sized else 32),
        "invalid compile-only grid")
    table = record["profile"].get("descriptor")
    normalized, order = specialize(graph, scalars, grid=grid, descriptor=table,
                                   storage_offsets=record["profile"].get("storage_offsets"))
    require(list(order) == list(record["permutation"]), "different pointer permutation")
    limit = record["profile"].get("dynamic_iterations", 8)
    iteration_limits(limit, minimum=1, maximum=8)
    graph, effective = bind_grid(normalized, order, grid, dynamic_iterations=limit if checked_elements else 0)
    extents = [0] * len(graph["args"])
    storage = {}
    if "storage_elements" in record["profile"]:
        # A bit-packed index can address much more than the allocation
        # supplied by its real caller. Carry the caller's size through
        # elimination and rebinding, and demand an actual bounds check
        # whenever the static proof cannot establish that tighter range.
        sizes = record["profile"]["storage_elements"]
        require(record.get("role") != "helper" and isinstance(sizes, dict), "invalid launch storage")
        names = [k for k, t in record["profile"]["signature"].items() if t.startswith("*")]
        if table is not None:
            from .descriptors import expanded_names

            index = table["index"] - sum(i < table["index"] for i in scalars)
            names = expanded_names(names, index, table["fields"])
        require(all(k in names and type(n) is int and 0 < n < 2**31 for k, n in sizes.items()),
                "invalid launch storage")
        require(all(0 <= k < len(names) for k in effective), "invalid storage order")
        storage = {j: sizes[names[k]] for j, k in enumerate(effective) if names[k] in sizes}
    complete = len(storage) == len(extents)
    require(prod(grid) <= 32 or complete, 'large grid needs exact storage extents')
    budget = (1 << 24) if complete else (1 << 20)
    visited = 0
    checked = set()
    require(checked_elements is None or type(checked_elements) is int and 0 < checked_elements < 2**31,
            "invalid indirect fixture extent")
    for pid in range(prod(grid)):
        env = {k: Value((), graph["types"][k], lambda _: 0, True, j) for j, k in enumerate(graph["args"])}
        from .bounds import Bounds
        bounds = Bounds(graph["types"], {k: op for op in graph["ops"] for k in op["outputs"]}, env)
        for op in graph["ops"]:
            if op["block"] != graph["entry"]:
                continue
            args = [env[k] for k in op["inputs"]]
            if "guard" in op and op["name"] in ("tt.load", "tt.store", "tt.atomic_rmw", "tt.atomic_cas", "tile.copy"):
                predicate = env[op["guard"]]
                enabled = not predicate.pure or predicate.get(0)
            else:
                enabled = True
            if enabled and op["name"] == "tile.copy":
                for slot, arg in enumerate(args):
                    if isinstance(arg, Window) or isinstance(arg, Value) and arg.pointer is not None:
                        transfer = dict(op, name="tt.store" if slot else "tt.load", inputs=[op["inputs"][slot]])
                        visited += _access(transfer, [arg], extents, bounds, checked_elements, checked, storage)
            if enabled and op["name"] in ("tt.load", "tt.store", "tt.atomic_rmw", "tt.atomic_cas"):
                visited += _access(op, args, extents, bounds, checked_elements, checked, storage)
            # Use the larger ceiling only with explicitly sized allocations.
            require(visited <= budget, "compile-only footprint budget exhausted")
            for ordinal, key in enumerate(op["outputs"]):
                ty = graph["types"][key]
                shape = shape_of(ty)
                value = _visit(op, args, ty, shape, ordinal, grid, pid)
                # Each environment belongs to one concrete program. Memoize
                # repeated coordinate requests (including tensor predicates)
                # without retaining the entire footprint of a large tile.
                if isinstance(value, Value) and value.pure:
                    cache = lru_cache(maxsize=min(128, prod(value.shape)))(value.at)
                    value = Value(value.shape, value.ty, cache, True, value.pointer)
                element = ty[:-1].split("x")[-1] if ty.startswith("tensor<") else ty
                env[key] = value if value is not None else Value(shape, "bool" if element == "i1" else element,
                                                                 _unknown)
    if not all(extents):
        # Even a statically masked load has a real backing tensor. A
        # nonempty one-element fixture is sufficient for a dead operand.
        # Keep the operand (and report it) so validation still checks every
        # access and preserves partially written results. An all-dead probe
        # cannot establish a meaningful computation.
        from .structured import pointer_roots

        outputs = pointer_roots(graph)
        require(checked_elements is not None and any(extents[i] for i, k in enumerate(graph["args"]) if k in outputs),
                "empty or unused GM operand")
        graph = dict(graph, inactive_fixture=[i for i, n in enumerate(extents) if n == 0])
        extents = [max(1, n) for n in extents]
    for i, size in storage.items():
        require(extents[i] <= size, "direct access exceeds provided storage")
        extents[i] = size
    if checked:
        graph = dict(graph, checked_fixture={str(i): extents[i] for i in sorted(checked)})
    shapes = [(size, ) for size in extents]
    if with_permutation:
        return graph, shapes, list(effective)
    return graph, shapes
