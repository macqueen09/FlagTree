"""UB value and address identity for the staged vector importer."""
from dataclasses import dataclass, field
from .reader import require


@dataclass
class Storage:
    width: int
    dtype: str
    handle: object = None
    claimed: set = field(default_factory=set)
    initialized: set = field(default_factory=set)


@dataclass
class Slot:
    width: int
    dtype: str
    data: object = None
    base: Storage | None = None
    offset: int = 0
    stride: int = 1

    def positions(self):
        return range(self.offset, self.offset + self.width * self.stride, self.stride)

    def subview(self, builder, key, offset, width, stride):
        require(self.data is None, "unexpected subview of an SSA-staged tile")
        require(all(type(v) is int for v in (offset, width, stride)), "non-static UB subview")
        require(offset >= 0 and width > 0 and stride > 0 and offset + (width - 1) * stride < self.width,
                "strided UB subview out of bounds")
        if self.base is None:
            require(self.width <= 196608, "oversize UB tile")
            arena = builder.buffer(key, "UB", self.dtype, (self.width, ))
            self.base = Storage(self.width, self.dtype, arena)
        child = Slot(width, self.dtype, base=self.base, offset=self.offset + offset * self.stride,
                     stride=self.stride * stride)
        if self.width == self.base.width:
            require(self.base.claimed.isdisjoint(child.positions()), "overlapping live UB views")
            self.base.claimed.update(child.positions())
        return child

    def write(self, state, data):
        require(self.data is None and data.handle.dtype == self.dtype and data.shape == (self.width, ),
                "invalid UB binding or re-initialization")
        if self.base is None:
            # Direct single-assignment store_tensor / to_tensor pairs allow
            # buffer forwarding; views need a real, shared physical base.
            self.data = data
            return
        require(state.valid() is None, "masked strided UB store requires full initialization")
        require(self.base.initialized.isdisjoint(self.positions()), "overlapping UB writes")
        state.advance("S")
        with state.b.for_(state.unique("slot"), 0, self.width) as lane:
            payload = state.b.read(state.unique("payload"), data.handle[lane])
            state.b.write(self.base.handle[self.offset + lane * self.stride], payload)
        self.base.initialized.update(self.positions())

    def read(self, state):
        if self.base is None:
            require(self.data is not None, "read before initialization")
            return self.data
        require(self.base.initialized.issuperset(self.positions()), "uninitialized UB lane")
        require(state.width == self.width, "strided load width mismatch")
        compact = state.temp(self.dtype)
        state.advance("S")
        with state.b.for_(state.unique("slot"), 0, self.width) as lane:
            payload = state.b.read(state.unique("payload"), self.base.handle[self.offset + lane * self.stride])
            state.b.write(compact.handle[lane], payload)
        return compact
