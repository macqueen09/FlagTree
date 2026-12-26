"""Reuse AIV scalar scratch after the last emitted use of a tensor.

GVN, deferred gathers and tile views can extend an SSA value's lifetime. Work
on the final schedule where reads and writes are explicit. Keep a whole loop
or conditional indivisible. GM transfers, aliases, synchronization state and
the checked launcher transaction are never storage candidates.
"""

from collections import defaultdict
from dataclasses import fields, is_dataclass, replace
from math import prod

from cake_ir import ir
from .reader import require


def footprint(buffers):
    total = 0
    for buf in buffers:
        if buf.space == "UB":
            n = (prod(buf.shape) * ir.DType(buf.dtype).bits + 7) // 8
            total += (n + buf.align - 1) // buf.align * buf.align * buf.stages
    return total


def _visit(obj, process, scalar=None):
    if isinstance(obj, ir.View):
        return process(obj, scalar)
    if isinstance(obj, ir.Expr):
        return obj
    if isinstance(obj, tuple):
        updated = tuple(_visit(x, process) for x in obj)
        return obj if all(x is y for x, y in zip(obj, updated)) else updated
    if not is_dataclass(obj):
        return obj
    edits = {}
    for field in fields(obj):
        old = getattr(obj, field.name)
        access = None
        if field.name == "at" and isinstance(obj, (ir.Read, ir.Write)):
            access = "read" if isinstance(obj, ir.Read) else "write"
        new = _visit(old, process, access)
        if new is not old:
            edits[field.name] = new
    return replace(obj, **edits) if edits else obj


def _intervals(schedule, candidates):
    require(len(schedule.roles) == 1 and schedule.roles[0].kind == "AIV", "expected a pure AIV schedule")
    role, = schedule.roles
    spans = {}
    eligible = {
        b.name: b
        for b in schedule.buffers
        if b.name in candidates and b.space == "UB" and b.stages == 1 and b.placement is None and b.owner == "AIV"
    }

    def observe(view, access):
        key = view.base
        if key in eligible:
            if (not access or view.dtype is not None or view.rank is not None
                    or (key not in spans and access != "write")):
                del eligible[key]
            else:
                start, _ = spans.get(key, (site, site))
                spans[key] = (start, site)
        return view

    for site, stmt in enumerate(role.body):
        _visit(stmt, observe)

    return role, spans, eligible


def _identity_copy(node, eligible):
    """Recognize the exact scalar full-tile copy emitted by a slice insertion."""
    if not isinstance(node, ir.For) or len(node.body) != 2:
        return None
    read, write = node.body
    if not isinstance(read, ir.Read) or not isinstance(write, ir.Write):
        return None
    src, dst = read.at.base, write.at.base
    if src == dst or src not in eligible or dst not in eligible:
        return None
    old, new = eligible[src], eligible[dst]
    if replace(new, name=src) != old or len(old.shape) != 1 or old.layout != "ND":
        return None
    index = ir.Expr("ref", "i32", (node.index, ))
    if (node.start != ir.Expr("literal", "i32", (0, )) or node.step != ir.Expr("literal", "i32", (1, ))
            or node.stop != ir.Expr("literal", "i32", old.shape) or read.at != ir.View(src, origin=(index, ), shape=())
            or write.at != ir.View(dst, origin=(index, ), shape=())
            or write.value != ir.Expr("ref", old.dtype,
                                      (read.name, )) or read.dtype != old.dtype or write.dtype != old.dtype):
        return None
    return src, dst


def fold_slice_copies(schedule, candidates, trace):
    """Hand a dead private UB allocation to its next tensor.insert_slice.

    A previously created subview can defer a read until the slice update
    itself or a still later operation. Test the last use on emitted code.
    Never transfer ownership across a branch, serial grid or DMA.
    """
    sites = {
        r["schedule_sites"][0]
        for r in trace
        if r["op"] == "tensor.insert_slice" and len(r["schedule_sites"]) == 2 and "guard" not in r
        and "serial_programs" not in r
    }
    if not sites:
        return schedule
    role, spans, eligible = _intervals(schedule, candidates)
    remove = set()
    aliases = {}
    for site in sorted(sites):
        pair = _identity_copy(role.body[site], eligible)
        if pair is None:
            continue
        src, dst = pair
        if spans[src][0] < site == spans[src][1] and spans[dst][0] == site:
            aliases[dst] = aliases.get(src, src)
            remove.add(site)
    if not remove:
        return schedule
    body = []
    remap = {}
    for i, stmt in enumerate(role.body):
        if i not in remove:
            remap[i] = len(body)
            body.append(stmt)
    for row in trace:
        if any(i in remove for i in row["schedule_sites"]):
            row["reused_ub"] = True
        row["schedule_sites"] = [remap[i] for i in row["schedule_sites"] if i not in remove]
    return _rename(schedule, replace(role, body=tuple(body)), aliases)


def coalesce(schedule, candidates):
    """Greedy interval coloring restricted to identically typed scalar buffers."""
    role, spans, eligible = _intervals(schedule, candidates)
    slots = defaultdict(list)
    aliases = {}
    for key in sorted(set(eligible) & spans.keys(), key=lambda k: (*spans[k], k)):
        start, stop = spans[key]
        signature = replace(eligible[key], name="")
        pool = slots[signature]
        for i, (end, existing) in enumerate(pool):
            if end < start:
                aliases[key] = existing
                pool[i] = stop, existing
                break
        else:
            pool.append((stop, key))
    if not aliases:
        return schedule

    return _rename(schedule, role, aliases)


def _rename(schedule, role, aliases):

    def rewrite(view, access):
        if view.base in aliases:
            require(access is not None, "a reused buffer escaped scalar execution")
            return replace(view, base=aliases[view.base])
        return view

    roles = (replace(role, body=_visit(role.body, rewrite)), )
    return replace(schedule, buffers=tuple(b for b in schedule.buffers if b.name not in aliases), roles=roles)
