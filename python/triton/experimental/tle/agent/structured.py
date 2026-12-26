"""Specialize bounded tensor loops, preserving loop-carried SSA and slot lifetimes."""
from collections import defaultdict
import operator

from .reader import require


def _exact_scalar(op, keys, ty, known):
    """Fold only normal FP32 results that are exact before and after rounding.

    This covers scale-derived loop bounds without guessing an iteration
    count, assuming fast-math semantics or changing ties in a comparison.
    """
    from fractions import Fraction
    import math
    import struct

    name = op["name"]
    if name == "arith.constant" and ty == "f32":
        result = op["attrs"]["value"]
        if type(result) is not float or not math.isfinite(result):
            return None
    elif not keys or not all(type(known.get(k)) is float for k in keys):
        return None
    elif name == "arith.cmpf" and ty == "i1":
        cmp = {
            "oeq": operator.eq, "one": operator.ne, "olt": operator.lt, "ole": operator.le, "ogt": operator.gt, "oge":
            operator.ge
        }
        fn = cmp.get(op["attrs"]["predicate"])
        return fn(*(known[k] for k in keys)) if fn else None
    elif name == "arith.fptosi" and ty in ("i32", "i64"):
        return int(known[keys[0]])
    elif ty == "f32" and name in ("arith.addf", "arith.subf", "arith.mulf"):
        fn = {"arith.addf": operator.add, "arith.subf": operator.sub, "arith.mulf": operator.mul}[name]
        result = fn(*(Fraction(known[k]) for k in keys))
    else:
        return None
    if abs(result) > 3.4028234663852886e38 or 0 < abs(result) < 2.0**-126:
        return None
    rounded = struct.unpack("<f", struct.pack("<f", float(result)))[0]
    return rounded if rounded == result else None


def needs_specialization(graph):
    if graph.get("function_blocks"):
        return True
    # Scalar lane loops accept literal i32 bounds only. Expand the other
    # entry-point loops so a nonliteral bound is either proved statically
    # or protected by a recoverable trip check in the checked ABI.
    if any(op["name"] in ("scf.for", "ub.poison") for op in graph["ops"]):
        literal = {
            v
            for op in graph["ops"] if op["name"] == "arith.constant" for v in op["outputs"]
            if graph["types"][v] == "i32"
        }
        for op in graph["ops"]:
            if op["name"] == "ub.poison" or (op["name"] == "scf.for" and not literal.issuperset(op["inputs"][:3])):
                return True
    # A scalar branch can select the clamped start of a full tile.
    # Specialize such an offset before proving the eventual GM access.
    offsets = set()
    for op in reversed(graph["ops"]):
        if op["name"] in ("tt.addptr", "tt.make_tensor_ptr", "tile.gm_offset", "tt.advance"):
            offsets.update(op["inputs"][1:])
        if offsets.intersection(op["outputs"]):
            if op["name"] == "scf.if":
                return True
            if op["name"] != "tt.load":
                offsets.update(op["inputs"])
    nested = {
        "agent.local_load", "agent.local_store", "agent.local_add", "tensor.extract_slice", "tensor.insert_slice",
        "tensor.extract", "agent.trap_if", "tt.assert", "tt.load", "tt.store", "tile.copy", "tile.store_tensor",
        "tile.cube_launch", "tt.atomic_rmw", "tt.atomic_cas", "tt.reduce", "tt.scan", "tt.gather", "tt.dot"
    }
    return any(op["name"] in ("scf.while", "scope.scope") or (op["name"] in ("arith.select", "scf.if") and any(
        "!tt.ptr<" in graph["types"][key]
        for key in op["outputs"])) or (op["block"] != graph["entry"] and op["name"] in nested)
               for op in graph["ops"])


def expand(graph, grid, *, max_operations=32768, max_iterations=256, dynamic_iterations=0):
    """Statically expand a loop containing memory effects.

    Unroll only the scheduling loop, leaving the lane reduction or scan
    region represented as a region. In flight operations are serialized
    conservatively. Preserve stage/iteration annotations for diagnostics.
    """
    source = defaultdict(list)
    for op in graph["ops"]:
        source[op["block"]].append(op)
    from .predicate import isolate_staging
    isolate_staging(source, graph["types"])
    known, records, blocks, types = {}, [], [], {}
    from .merge_bounds import MergeBounds
    progress = MergeBounds(known, types)
    arithmetic = {"arith.addi": operator.add, "arith.subi": operator.sub, "arith.muli": operator.mul}
    pids = {}
    comparisons = {
        "eq": operator.eq, "ne": operator.ne, "slt": operator.lt, "sle": operator.le, "sgt": operator.gt, "sge":
        operator.ge
    }
    arithmetic.update({
        "arith.minsi": min, "arith.maxsi": max, "arith.andi": operator.and_, "arith.ori": operator.or_, "arith.xori":
        operator.xor
    })

    from .uniform import GridFacts
    uniform = GridFacts(grid, known, types, arithmetic, comparisons)

    def fresh(old):
        new = f"v{len(types)}"
        types[new] = graph["types"][old]
        return new

    def append(op, target, args, outputs, regions, loops):
        require(len(records) < max_operations, "specialized tensor program exceeds the operation budget")
        result = dict(op, block=target, inputs=args, outputs=outputs, regions=regions)
        if loops:
            result["loops"] = list(loops)
        records.append(result)
        progress.observe(op["name"], op["attrs"], args, outputs)
        if len(outputs) != 1:
            return
        name, key = op["name"], outputs[0]
        if name == "arith.constant" and type(
                op["attrs"]["value"]) in (int, bool) and not types[key].startswith("tensor"):
            known[key] = op["attrs"]["value"]
        elif name == "tt.get_num_programs":
            known[key] = grid[op["attrs"]["axis"]]
        elif name == "tt.get_program_id":
            extent = grid[op["attrs"]["axis"]]
            if extent == 1:
                known[key] = 0
            else:
                pids[key] = extent
        elif name in ("arith.divsi", "arith.remsi") and all(i in known for i in args):
            a, b = (known[i] for i in args)
            require(b != 0, "division by zero in static control flow")
            q = abs(a) // abs(b)
            if (a < 0) != (b < 0):
                q = -q
            known[key] = q if name == "arith.divsi" else a - q * b
        elif name == "arith.cmpi" and all(i in known for i in args) and op["attrs"]["predicate"] in comparisons:
            known[key] = comparisons[op["attrs"]["predicate"]](*(known[i] for i in args))
        elif name in arithmetic and all(i in known for i in args):
            known[key] = arithmetic[name](*(known[i] for i in args))
        elif name in ("arith.shli", "arith.shrsi", "arith.shrui") and all(k in known for k in args):
            from .indexing import _shift
            from .scalar import dtype
            known[key] = _shift(name, known[args[0]], known[args[1]], dtype(types[key]))
        elif name in ("arith.extsi", "arith.extui", "arith.trunci", "arith.index_cast") and args[0] in known:
            from .indexing import _cast_index
            from .scalar import dtype
            known[key] = _cast_index(name, known[args[0]], dtype(types[args[0]]), dtype(types[key]))
        elif name == "arith.select" and args[0] in known:
            choice = args[1] if known[args[0]] else args[2]
            if choice in known:
                known[key] = known[choice]
        elif name in ("arith.extsi", "arith.index_cast") and args[0] in pids:
            pids[key] = pids[args[0]]
        if key not in known and types[key] in ("f32", "i1", "i32",
                                               "i64") and name in ("arith.constant", "arith.cmpf", "arith.fptosi",
                                                                   "arith.addf", "arith.subf", "arith.mulf"):
            exact = _exact_scalar(op, args, types[key], known)
            if exact is not None:
                known[key] = exact
        uniform.observe(name, op["attrs"], args, key)
        if key in known and types[key] in ("i32", "i64"):
            limit = 1 << (int(types[key][1:]) - 1)
            if not -limit <= known[key] < limit:
                # A payload word (e.g. a Philox limb) may wrap at its MLIR
                # width. Drop the speculative constant, never use it to
                # unroll a loop or specialize a branch. Coordinate overflow
                # is still rejected by the separate memory proof.
                require(types[key] == "i32" and name in ("arith.muli", "arith.addi", "arith.subi"),
                        "overflow in static loop arithmetic")
                del known[key]

    from .predicate import Predicates
    from .bounded import BoundedLoops
    predicates = Predicates(types, append, known)
    bounded = BoundedLoops(predicates, dynamic_iterations, known, append)

    def body(block, env, loops, target=None, actual=(), predecessors=(), guard=None):
        require(block in source and len(loops) < 32, "unexpected loop or region nesting")
        env = dict(env)
        formal = graph["blocks"][block]
        inline = target is not None
        if not inline:
            target = len(blocks)
            actual = [fresh(v) for v in formal]
            blocks.append(actual)
        require(len(actual) == len(formal), "loop argument mismatch")
        env.update(zip(formal, actual))
        local = set()
        for pos, op in enumerate(source[block]):
            inputs = [env[v] for v in op["inputs"]]
            if op["name"] in ("cf.br", "cf.cond_br"):
                require(pos == len(source[block]) - 1 and block in graph.get("function_blocks", ()),
                        "unexpected branch in scheduling loop")
                targets = op["successors"]
                if op["name"] == "cf.cond_br":
                    if inputs[0] not in known:
                        yes, no = predicates.fork(op, target, loops, guard, inputs[0])
                        start = 1
                        for successor, enabled in zip(targets, (yes, no), strict=True):
                            require(
                                successor in graph["function_blocks"] and successor not in predecessors
                                and successor != block, "cyclic or foreign function block")
                            count = len(graph["blocks"][successor])
                            body(successor, env, loops, target, inputs[start:start + count], predecessors + (block, ),
                                 enabled)
                            start += count
                        if guard is None:
                            append(dict(name="tt.return", line=op["line"], attrs={}), target, [], [], [], loops)
                        return target
                    branch = 0 if known[inputs[0]] else 1
                    start = 1 + sum(len(graph["blocks"][j]) for j in targets[:branch])
                else:
                    branch, start = 0, 0
                successor = targets[branch]
                require(successor in graph["function_blocks"] and successor not in predecessors and successor != block,
                        "cyclic or foreign function block")
                n = len(graph["blocks"][successor])
                return body(successor, env, loops, target, inputs[start:start + n], predecessors + (block, ), guard)
            if op["name"] == "tt.return" and guard is not None:
                require(not inputs and pos == len(source[block]) - 1 and predecessors,
                        "unexpected conditional return value")
                return target
            if inline and op["name"] in ("scf.yield", "scf.condition", "scope.return"):
                require(pos == len(source[block]) - 1, "non-final yield")
                return inputs
            require(not op.get("cfg"), "a multi-block scalar map inside a tensor loop must be outlined")

            def emit_iteration(child, nest, carried, enabled):
                return body(child, env, nest, target, carried, guard=enabled)

            if op["name"] == "scf.while":
                before, after = op["regions"]
                require(source[before][-1]["name"] == "scf.condition" and source[after][-1]["name"] == "scf.yield",
                        "malformed while regions")
                outputs = bounded.while_loop(op, inputs, target, loops, guard, emit_iteration, max_iterations)
            elif op["name"] == "scf.for" and any(x not in known for x in inputs[:3]) and inputs[0] not in pids:
                outputs = bounded.for_loop(op, inputs, target, loops, guard, emit_iteration)
            elif op["name"] == "scf.for":
                require(
                    len(op["regions"]) == 1 and len(inputs) >= 3 and all(v in known for v in inputs[1:3])
                    and (inputs[0] in known or inputs[0] in pids), "memory loop bounds must be specialized")
                start = known.get(inputs[0], 0)
                stop, step = known[inputs[1]], known[inputs[2]]
                if inputs[0] in pids:
                    require(step == pids[inputs[0]] and stop % step == 0, "nonuniform grid-stride loop")
                require(step > 0 and len(range(start, stop, step)) <= max_iterations, "invalid tensor loop extent")
                carried = inputs[3:]
                child = op["regions"][0]
                stages = op["attrs"].get("num_stages", 1)
                require(stages >= 1, "invalid pipeline stage count")
                for trip, value in enumerate(range(start, stop, step)):
                    induction = fresh(graph["blocks"][child][0])
                    frame = dict(line=op["line"], iteration=trip, stages=stages, slot=trip % stages)
                    nest = loops + (frame, )
                    append(dict(name="arith.constant", attrs={"value": value}, line=op["line"]), target, [],
                           [induction], [], nest)
                    if inputs[0] in pids:
                        offset = induction
                        induction = fresh(graph["blocks"][child][0])
                        append(dict(name="arith.addi", attrs={}, line=op["line"]), target, [inputs[0], offset],
                               [induction], [], nest)
                    carried = body(child, env, nest, target, [induction] + carried, guard=guard)
                outputs = carried
            elif (op["name"] == "arith.select" and inputs[0] in known
                  and "!tt.ptr<" in graph["types"][op["outputs"][0]]):
                outputs = [inputs[1] if known[inputs[0]] else inputs[2]]
            elif op["name"] == "scf.if" and inputs[0] in known:
                branch = 0 if known[inputs[0]] else 1
                outputs = (body(op["regions"][branch], env, loops, target, guard=guard)
                           if branch < len(op["regions"]) and op["regions"][branch] is not None else [])
            elif op["name"] == "scf.if" and target == 0:
                enabled = predicates.fork(op, target, loops, guard, inputs[0])
                arms = list(op["regions"])
                require(len(arms) in (1, 2), "invalid conditional region")
                if len(arms) == 1:
                    arms.append(None)
                results = [
                    body(arm, env, loops, target, guard=cond) if arm is not None else []
                    for arm, cond in zip(arms, enabled, strict=True)
                ]
                outputs = predicates.merge(op, target, loops, inputs[0], *results)
            elif op["name"] == "scope.scope":
                core = op["attrs"].get("core", "VECTOR")
                require(core in ("VECTOR", "CUBE") and len(op["regions"]) == 1, "unsupported accelerator scope")
                outputs = body(op["regions"][0], env, loops + (dict(line=op["line"], core=core), ), target, inputs,
                               guard=guard)
            else:
                children = [body(index, env, loops) if index is not None else None for index in op["regions"]]
                outputs = [fresh(v) for v in op["outputs"]]
                if guard is not None:
                    op, inputs = predicates.protect(op, target, loops, guard, inputs, local)
                append(op, target, inputs, outputs, children, loops)
                if op["name"] == "tile.alloc":
                    local.update(outputs)
            require(
                len(outputs) == len(op["outputs"])
                and all(types[new] == graph["types"][old] for new, old in zip(outputs, op["outputs"])),
                "loop result type mismatch")
            env.update(zip(op["outputs"], outputs))
        require(not inline or (predecessors and source[block][-1]["name"] == "tt.return"), "missing region terminator")
        return target

    entry = body(graph["entry"], {}, ())
    # MLIR sometimes seeds a loop-carried register with poison and
    # overwrites it on the first iteration. Only after expansion do we
    # know whether the seed is genuinely dead, including zero-trip loops.
    if any(op["name"] == "ub.poison" for op in records):
        live = {k for op in records for k in op["inputs"]}
        live.update(op["guard"] for op in records if "guard" in op)
        for op in records:
            if op["name"] == "ub.poison":
                require(live.isdisjoint(op["outputs"]), "live poison after structured expansion")
        records = [op for op in records if op["name"] != "ub.poison"]
    cube = any(op["name"] in ("tt.dot", "tile.cube_launch") for op in records)
    cores = {frame["core"] for op in records for frame in op.get("loops", ()) if "core" in frame}
    require(cores <= ({"CUBE"} if cube else {"VECTOR"}), "mixed-role scope needs an explicit CV protocol")
    if bounded.checked:
        graph = dict(graph, bounded_loops=bounded.checked)
    from .choices import split_reads

    return split_reads(
        dict(graph, blocks=blocks, ops=records, types=types, args=blocks[entry], entry=entry, function_blocks=[],
             expanded=True))


def pointer_origins(graph):
    """Resolve pointers through SSA, loop arguments and CFG successor operands.

    A merge is safe only if every incoming pointer has the same owner.
    Dynamic pointers synthesized from loaded integers have no such owner.
    """
    from collections import defaultdict
    incoming = defaultdict(set)
    args = {k for k in graph["args"] if "!tt.ptr<" in graph["types"][k]}

    def connect(dst, src):
        if "!tt.ptr<" in graph["types"][dst]:
            incoming[dst].add(src)

    yields = {op["block"]: op["inputs"] for op in graph["ops"] if op["name"] == "scf.yield"}
    conditions = {op["block"]: op["inputs"][1:] for op in graph["ops"] if op["name"] == "scf.condition"}
    for op in graph["ops"]:
        name = op["name"]
        if name in {
                "tt.splat", "tt.addptr", "tt.broadcast", "tt.reshape", "tt.unsplat", "tt.trans", "tt.expand_dims",
                "tt.make_tensor_ptr", "tt.advance", "tile.gm_offset", "tt.bitcast"
        }:
            connect(op["outputs"][0], op["inputs"][0])
        elif name == "arith.select":
            for choice in op["inputs"][1:]:
                connect(op["outputs"][0], choice)
        elif name == "scf.for":
            block, = op["regions"]
            carried = graph["blocks"][block][1:]
            for var, init, last, result in zip(carried, op["inputs"][3:], yields[block], op["outputs"], strict=True):
                connect(var, init)
                connect(var, last)
                connect(result, var)
        elif name == "scf.while":
            before, after = op["regions"]
            for param, init, carried in zip(graph["blocks"][before], op["inputs"], yields[after], strict=True):
                connect(param, init)
                connect(param, carried)
            for param, value, out in zip(graph["blocks"][after], conditions[before], op["outputs"], strict=True):
                connect(param, value)
                connect(out, value)
        elif name == "scf.if":
            for block in op["regions"]:
                if block is not None:
                    for result, value in zip(op["outputs"], yields[block], strict=True):
                        connect(result, value)
        elif name in ("cf.br", "cf.cond_br"):
            values = iter(op["inputs"][int(name == "cf.cond_br"):])
            for block in op["successors"]:
                for param in graph["blocks"][block]:
                    connect(param, next(values))
    # A loop edge can point back to itself. Collect the complete set of
    # reachable roots rather than trusting the first path through a join.
    owners = {k: {k} for k in args}
    consumers = defaultdict(list)
    for key, parents in incoming.items():
        owners[key] = set()
        for parent in parents:
            consumers[parent].append(key)
    for parent in consumers:
        owners.setdefault(parent, {None})
    from collections import deque
    pending = deque(k for k in owners if owners[k])
    while pending:
        key = pending.popleft()
        for out in consumers[key]:
            if not owners[key] <= owners[out]:
                owners[out].update(owners[key])
                pending.append(out)
    return {k: next(iter(v)) for k, v in owners.items() if len(v) == 1 and None not in v}


def destinations(graph, origins=None):
    """Trace each GM write back to its ABI operand."""
    origins = pointer_origins(graph) if origins is None else origins
    for op in graph["ops"]:
        if op["name"] in ("tt.store", "tt.atomic_rmw", "tt.atomic_cas"):
            ptr = op["inputs"][0]
        elif op["name"] == "tile.copy" and "!tt.ptr<" in graph["types"][op["inputs"][1]]:
            ptr = op["inputs"][1]
        else:
            continue
        require(ptr in origins, "unresolved GM store pointer")
        yield op, origins[ptr]


def pointer_roots(graph):
    """Trace written ABI arguments, allowing several disjoint stores to one result."""
    return {arg for _, arg in destinations(graph)}
