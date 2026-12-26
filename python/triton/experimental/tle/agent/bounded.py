"""Specialize payload-dependent SCF loops with an explicit device trip check.

For the final predicate evaluation no body is emitted. A live predicate at
that point sets a recoverable error bit. A kernel with this check must run
under the transactional, single-owner ABI, never as a truncated loop.
"""

from .reader import require


class BoundedLoops:

    def __init__(self, predicates, limit, known, append):
        require(type(limit) is int and 0 <= limit <= 256, "invalid dynamic iteration limit")
        self.p = predicates
        self.limit = limit
        self.known = known
        self.append = append
        self.checked = []

    def _active(self, op, block, loops, outer, test):
        if outer is None:
            return test
        return self.p.emit(op, block, loops, "arith.andi", "i1", (outer, test))

    def _finish(self, op, target, nest, active):
        line = op["line"]
        self.append(dict(name="agent.loop_limit", line=line, attrs=dict(limit=self.limit)), target, [active], [], [],
                    nest)
        self.checked.append(dict(line=line, limit=self.limit))

    def for_loop(self, op, inputs, target, loops, guard, body):
        start, stop, step, *carried = inputs
        require(target == 0 and self.limit > 0 and step in self.known and self.known[step] > 0,
                "memory loop bounds must be specialized")
        ty = self.p.types[start]
        require(ty in ("i32", "i64", "index") and self.p.types[stop] == self.p.types[step] == ty,
                "incompatible dynamic loop bounds")
        child, = op["regions"]
        stages = op["attrs"].get("num_stages", 1)
        require(stages >= 1, "invalid pipeline stage count")
        index = start
        active = guard
        for turn in range(self.limit + 1):
            frame = dict(line=op["line"], iteration=turn, stages=stages, slot=turn % stages, dynamic=True)
            nest = loops + (frame, )
            test = self.p.emit(op, target, nest, "arith.cmpi", "i1", (index, stop), predicate="slt")
            active = self._active(op, target, nest, active, test)
            if turn == self.limit:
                self._finish(op, target, nest, active)
                break
            update = body(child, nest, [index, *carried], active)
            carried = self.p.merge(op, target, nest, active, update, carried)
            index = self.p.emit(op, target, nest, "arith.addi", ty, (index, step))
        return carried

    def while_loop(self, op, inputs, target, loops, guard, body, max_iterations):
        before, after = op["regions"]
        carried = inputs
        active = guard
        pending = None
        dynamic = 0
        for turn in range(max_iterations + self.limit + 1):
            frame = dict(line=op["line"], iteration=turn, stages=1, slot=0)
            nest = loops + (frame, )
            test, *forwarded = body(before, nest, carried, active)
            if not dynamic and test in self.known:
                if not self.known[test]:
                    return forwarded
                require(turn < max_iterations, "while trip limit exceeded")
                carried = body(after, nest, forwarded, active)
                continue
            require(target == 0 and self.limit > 0, "while condition depends on device data")
            # The exit values need not have the types of the loop-carried
            # operands. Retain the first false condition's forwarded tuple.
            pending = forwarded if pending is None else self.p.merge(op, target, nest, active, forwarded, pending)
            active = self._active(op, target, nest, active, test)
            if dynamic == self.limit:
                self._finish(op, target, nest, active)
                return pending
            carried = body(after, nest, forwarded, active)
            dynamic += 1
        raise ValueError("invalid dynamic loop expansion")
