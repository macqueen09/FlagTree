"""Ascend TensorView descriptors for portable TLE-to-Common-IR capture.

A descriptor is an ordinary Triton tuple of the base, sizes, element pitches,
static tile lengths and an optional sparse axis. It has no host-side address.
Dense indices are tile numbers. Sparse indices are logical element numbers.
Out-of-bounds reads are zero, and stores never write padded or negative lanes.
"""
import math

import triton.language.core as tl
from triton.language.core import _unwrap_if_constexpr as unwrap

from .ascend import UB
from .core import builtin, load, store


class _ViewType(tl.base_type):

    def __init__(self, fields):
        self.fields = fields

    def __eq__(self, other):
        return isinstance(other, _ViewType) and self.fields == other.fields

    def mangle(self):
        return "TV" + self.fields.mangle()

    def _flatten_ir_types(self, builder, out):
        self.fields._flatten_ir_types(builder, out)

    def _unflatten_ir(self, handles, cursor):
        fields, cursor = self.fields._unflatten_ir(handles, cursor)
        return _View(fields), cursor


class _View(tl.base_value):
    """Prevent normal tuple assignment from materializing static tile lengths."""

    def __init__(self, fields):
        self.fields = fields
        self.type = _ViewType(fields.type)

    def _flatten_ir(self, handles):
        self.fields._flatten_ir(handles)


def _vector(values):
    return tl.tuple([v if isinstance(v, (tl.tensor, tl.constexpr)) else tl.constexpr(v) for v in unwrap(values)])


def _descriptor(base, shape, strides, tile, sparse):
    if not isinstance(base, tl.tensor) or base.type.is_block() or not base.dtype.is_ptr():
        raise TypeError("TensorView requires a scalar base pointer")
    dimensions = tl._unwrap_shape(tile)
    rank = len(dimensions)
    if not 1 <= rank <= 5 or len(shape) != rank or len(strides) != rank:
        raise ValueError("TensorView rank, tile and pitches must match")
    if any(type(n) is not int or n < 1 or n & (n - 1) for n in dimensions):
        raise ValueError("expected positive power-of-two TensorView tiles")
    if math.prod(dimensions) > 65536:
        raise ValueError("oversized TensorView tile")
    for seq in (shape, strides):
        for part in tl._unwrap_shape(seq):
            if type(part) is int:
                if part < 0:
                    raise ValueError("negative TensorView shape or stride")
            elif not isinstance(part, tl.tensor) or part.type.is_block() or not part.dtype.is_int():
                raise TypeError("TensorView shapes and pitches must be integral scalars")
    return _View(tl.tuple([base, _vector(shape), _vector(strides), _vector(dimensions), tl.constexpr(sparse)]))


@builtin
def make_partition_view(base, shape, strides, tile, _semantic=None):
    """Describe a regular partition. The tile origin is index * tile."""
    return _descriptor(base, shape, strides, tile, -1)


@builtin
def make_gather_scatter_view(base, shape, strides, tile, sparse_dim, bounds_check=True, _semantic=None):
    """Replace a single tile dimension by an explicit vector of logical rows."""
    dims = tl._unwrap_shape(sparse_dim)
    if len(dims) != 1 or type(dims[0]) is not int or not 0 <= dims[0] < len(shape):
        raise ValueError("expected one in-range sparse dimension")
    if unwrap(bounds_check) is not True:
        raise ValueError("portable sparse TensorView requires bounds_check=True")
    return _descriptor(base, shape, strides, tile, dims[0])


def _address(view, index, space, semantic):
    if unwrap(space) != UB:
        raise ValueError("portable TensorView requires Ascend UB")
    if not isinstance(view, _View):
        raise TypeError("expected a TLE TensorView")
    ptr, shape, strides, tile, sparse = view.fields
    widths = tl._unwrap_shape(tile)
    indices = tl._unwrap_shape(index)
    if len(widths) != len(indices):
        raise ValueError("one TensorView index per dimension is required")
    active = None
    for d, (width, number) in enumerate(zip(widths, indices)):
        item = semantic.to_tensor(number)
        if not item.dtype.is_int():
            raise TypeError("TensorView indices must be integral")
        if d == unwrap(sparse):
            if not item.type.is_block() or tl._unwrap_shape(item.shape) != [width]:
                raise ValueError("sparse index length must match its tile dimension")
            pos = item
        else:
            if item.type.is_block():
                raise TypeError("dense tile index must be a scalar")
            lane = tl.arange(0, width, _semantic=semantic)
            start = item.__mul__(width, _semantic=semantic)
            pos = lane.__add__(start, _semantic=semantic)
        if len(widths) > 1:
            axes = [1] * len(widths)
            axes[d] = width
            pos = tl.reshape(pos, axes, _semantic=semantic)
        valid = pos.__ge__(0, _semantic=semantic).__and__(pos.__lt__(shape[d], _semantic=semantic), _semantic=semantic)
        active = valid if active is None else active.__and__(valid, _semantic=semantic)
        offset = pos.__mul__(strides[d], _semantic=semantic)
        ptr = ptr.__add__(offset, _semantic=semantic)
    return ptr, active


@builtin
def tile_load(view, index, dst_space, _semantic=None):
    """Read one masked tile into an explicit Unified Buffer value."""
    pointer, enabled = _address(view, index, dst_space, _semantic)
    return load(pointer, mask=enabled, other=0, _semantic=_semantic)


@builtin
def tile_store(view, value, index, src_space, _semantic=None):
    """Move an exact-shape UB value into the enabled logical lanes."""
    pointer, enabled = _address(view, index, src_space, _semantic)
    if tl._unwrap_shape(value.shape) != tl._unwrap_shape(pointer.shape) or value.dtype != pointer.dtype.element_ty:
        raise TypeError("stored TensorView value must match the tile shape and element type")
    return store(pointer, value, mask=enabled, _semantic=_semantic)
