"""Translate pure scalar control flow in a tt.map_elementwise region."""
from collections import defaultdict
from graphlib import TopologicalSorter, CycleError

from .reader import Unsupported, require
from cake_ir import make
from .scalar import const, select


def map_values(state, op, outer, operands):
    """Convert an acyclic map CFG into guarded blocks with typed join values.

    Convert control flow into typed payload selects. The SDK requires loop
    bounds and branch conditions to be statically provable. This region
    permits only pure computations and fixed loops, never memory effects.
    """
    require(op["attrs"]["pack"] == 1 and len(op["regions"]) == 1, "unsupported map packing")
    entry = op["regions"][0]
    cfg = op.get("cfg", [entry])
    require(cfg[0] == entry and len(set(cfg)) == len(cfg), "invalid map entry")
    predecessors = {block: set() for block in cfg}
    params = state.g["blocks"]
    for block in cfg:
        require(block not in state.regions, "reused map block")
        state.regions.add(block)
        body = state.body[block]
        require(body and body[-1]["name"] in ("cf.br", "cf.cond_br", "tt.map_elementwise.return"),
                "missing map terminator")
        for other in body[-1].get("successors", ()):
            require(other in predecessors, "branch outside map")
            predecessors[other].add(block)
    require([i for i, pred in predecessors.items() if not pred] == [entry], "unreachable map component")
    try:
        order = tuple(TopologicalSorter(predecessors).static_order())
    except CycleError as exc:
        raise Unsupported("cyclic map CFG requires explicit scf.for") from exc

    require(len(params[entry]) == len(operands), "map argument count mismatch")
    env = dict(outer)
    env.update(zip(params[entry], operands))
    incoming = defaultdict(list)
    returned = []
    save = state.scalar.save

    def merge(edges):
        enabled, first = edges[0]
        values = list(first)
        for condition, next_values in edges[1:]:
            require(len(next_values) == len(values), "map edge arity mismatch")
            for j, (current, update) in enumerate(zip(values, next_values)):
                require(current.dtype == update.dtype, "map edge type mismatch")
                values[j] = save(select(condition, update, current))
            enabled = save(make("or", enabled, condition))
        return enabled, values

    for block in order:
        active = state.enabled
        if block != entry:
            active, args = merge(incoming[block])
            require(len(params[block]) == len(args), "map parameter count mismatch")
            env.update(zip(params[block], args))
        body = state.body[block]
        with state.predicate(active):
            for stmt in body[:-1]:
                state.statement(stmt, env)
        term = body[-1]
        values = [env[k] for k in term["inputs"]]
        if term["name"] == "tt.map_elementwise.return":
            returned.append((active, values))
        elif term["name"] == "cf.br":
            incoming[term["successors"][0]].append((active, values))
        else:
            left, right = term["successors"]
            split = 1 + len(params[left])
            pred = values[0]
            incoming[left].append((save(make("and", active, pred)), values[1:split]))
            incoming[right].append((save(make("and", active, pred == const(False, "bool"))), values[split:]))
    require(returned, "missing map return")
    return merge(returned)[1]
