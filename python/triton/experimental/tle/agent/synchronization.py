"""Translate explicit TLE pipeline events and track implicit transfer fences."""
from collections import Counter
from cake_ir import local
from .reader import require


class Events:
    """A set/wait pair consumes a credit on exactly one hardware channel."""

    def __init__(self, builder, role):
        self.b = builder
        self.allowed = {"S", "MTE2", "MTE1", "M", "FIX"} if role == "AIC" else {"S", "MTE2", "MTE3", "V"}
        self.generation = Counter()
        self.pending = {}
        self.cursor = Counter()

    def _check(self, src, dst, event):
        require(src in self.allowed and dst in self.allowed and src != dst, "invalid pipe pair for role")
        require(type(event) is int and 0 <= event < 6, "invalid event slot")
        return local(src, dst, event)

    def emit(self, name, attrs):
        if name == "tile.pipe_barrier":
            require(attrs["pipe"] in self.allowed, "invalid barrier for role")
            # Scalar instructions are ordered. PIPE_S is illegal on 910B4.
            if attrs["pipe"] != "S":
                self.b.barrier("pipe", attrs["pipe"])
            return
        channel = self._check(**attrs)
        if name == "tile.set_flag":
            require(channel not in self.pending, "set_flag overwrote pending event")
            self.pending[channel] = self.generation[channel]
            self.b.set(channel, self.pending[channel])
        else:
            require(name == "tile.wait_flag" and channel in self.pending, "wait_flag without a matching set_flag")
            self.b.wait(channel, self.pending.pop(channel))
            self.generation[channel] += 1

    def link(self, src, dst, *, offset=None):
        # Automatic links are closed immediately. A slot can be reused only
        # after its wait; advance its generation on every reuse.
        for _ in range(6):
            slot = self.cursor[src, dst] % 6
            self.cursor[src, dst] += 1
            channel = self._check(src, dst, slot)
            if channel not in self.pending:
                generation = self.generation[channel]
                self.b.link(channel, generation if offset is None else offset + generation)
                self.generation[channel] += 1
                return
        raise ValueError("all event slots busy")

    def check(self):
        require(not self.pending, f"unconsumed event(s): {sorted(self.pending)}")
