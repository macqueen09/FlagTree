"""Typed if-conversion for statically scheduled tensor programs.

Conditional stores are predicated in UB.  Scalar conditions are kept apart
from lane masks, so the original masks still prove physical tensor bounds.
No branch may speculate a synchronization operation, unguarded pointer cast,
or update to a shared tile.  The original MLIR is never edited.
"""
from .indexing import shape_of
from .reader import require


def isolate_staging(source, types):
    """Sink a shared allocation when each region overwrites it before reading.

    A full synchronous DMA followed solely by tile.to_tensor in the same
    block is a fresh snapshot. Keep all other outer slots shared, including
    slots read after the branches join. Each invocation of a region receives
    its own SSA names from the expander.
    """
    from collections import defaultdict

    uses = defaultdict(lambda: defaultdict(list))
    allocs = {}
    for block, ops in source.items():
        for op in ops:
            if (op["name"] == "tile.alloc" and len(op["outputs"]) == 1 and op["attrs"] == {"space": "ub"}
                    and not op["inputs"]):
                allocs[op["outputs"][0]] = op
            for key in op["inputs"]:
                uses[key][block].append(op)
    for key, alloc in allocs.items():
        users = uses[key]
        if not users or alloc["block"] in users:
            continue
        for ops in users.values():
            dma = ops[0]
            if not (dma["name"] == "tile.copy" and len(dma["inputs"]) == 2 and dma["inputs"][1] == key
                    and "!tt.ptr" in types[dma["inputs"][0]] and set(dma["attrs"]) <= {"inter_no_alias"}
                    and len(ops) > 1 and all(op["name"] == "tile.to_tensor" for op in ops[1:])):
                break
        else:
            source[alloc["block"]].remove(alloc)
            for block, ops in users.items():
                index = source[block].index(ops[0])
                source[block].insert(index, dict(alloc, block=block, private_staging=True))


class Predicates:

    def __init__(self, types, append, known):
        self.types = types
        self.append = append
        self.known = known

    def emit(self, op, block, loops, name, ty, args=(), **attrs):
        result = f"v{len(self.types)}"
        self.types[result] = ty
        stmt = dict(name=name, attrs=attrs, line=op["line"])
        self.append(stmt, block, list(args), [result], [], loops)
        return result

    def fork(self, op, block, loops, outer, test):
        require(self.types[test] == "i1", "a tensor branch requires a scalar condition")
        one = self.emit(op, block, loops, "arith.constant", "i1", value=True)
        opposite = self.emit(op, block, loops, "arith.xori", "i1", (test, one))
        if outer is None:
            return test, opposite
        return tuple(self.emit(op, block, loops, "arith.andi", "i1", (outer, flag)) for flag in (test, opposite))

    def merge(self, op, block, loops, test, yes, no):
        require(len(yes) == len(no) == len(op["outputs"]), "mismatched branch values")
        outputs = []
        for a, b in zip(yes, no):
            ty = self.types[a]
            pointer = "!tt.ptr<" in ty and "!tt.ptr<tensor<" not in ty
            require(ty == self.types[b] and ("!" not in ty or pointer), "unsupported branch alias")
            if a == b:
                outputs.append(a)
                continue
            shape = shape_of(ty)
            mask = test
            if shape:
                pred_ty = "tensor<" + "x".join(map(str, shape)) + "xi1>"
                mask = self.emit(op, block, loops, "tt.splat", pred_ty, (test, ))
            outputs.append(self.emit(op, block, loops, "arith.select", ty, (mask, a, b)))
        return outputs

    def protect(self, op, block, loops, guard, args, local):
        """Mask observable effects, and avoid undefined integer speculation."""
        name = op["name"]
        if name in ("tt.load", "tt.store", "tt.atomic_rmw", "tt.atomic_cas", "agent.trap_if", "tt.assert"):
            return dict(op, guard=guard), args
        if name == "tile.copy":
            # Loading into an outer tile could clobber the value seen after
            # the join. A synchronous store only reads its UB source, which
            # may be initialized outside the branch. The scheduler checks
            # initialization, the program predicate and the GM footprint.
            require(len(args) == 2 and not op["attrs"].get("async"), "conditional DMA must be synchronous")
            src, dst = (self.types[v] for v in args)
            incoming = args[1] in local and "!tt.ptr" in src
            outgoing = src.startswith("!tile.buf<") and src.endswith(", ub>") and "!tt.ptr" in dst
            require(incoming or outgoing, "conditional DMA needs a private destination or a UB source")
            return dict(op, guard=guard), args
        if name == "tile.store_tensor":
            require(args[1] in local, "conditional mutation of an outer tile")
        # A logical CTA executes in order on a single AIV. A local
        # gpu.barrier has no cross-core effect under this schedule.
        require(
            name not in ("agent.local_load", "agent.local_store", "agent.local_add", "tile.copy", "tile.cube_launch",
                         "tile.set_flag", "tile.wait_flag", "tile.pipe_barrier", "hivm.hir.custom"),
            f"conditional protocol operation {name}")
        if name in ("arith.divsi", "arith.divui", "arith.remsi", "arith.remui", "arith.shrsi", "arith.shrui",
                    "arith.shli"):
            pos, default = 1, 1
        elif name in ("arith.fptosi", "arith.fptoui"):
            pos, default = 0, 0.0
        else:
            return op, args
        # An already specialized, legal divisor is independent of the
        # branch and should retain its affine/index representation.
        if pos == 1 and args[pos] in self.known and self.known[args[pos]] >= 1:
            return op, args
        ty = self.types[args[pos]]
        safe = self.emit(op, block, loops, "arith.constant", ty, value=default)
        args = list(args)
        marker = dict(op, outputs=[args[pos]])
        args[pos], = self.merge(marker, block, loops, guard, [args[pos]], [safe])
        return op, args
