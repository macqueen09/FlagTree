# Copyright 2026- Xcoresigma Technology Co., Ltd

import triton.language.core as tl
from triton.language.core import (_unwrap_if_constexpr, tensor, constexpr)

from typing import List, TypeVar
from functools import wraps

from . import semantic as tle_semantic
from .types import address_space, buffer

T = TypeVar("T")

TRITON_BUILTIN = "__triton_builtin__"
TLE_BUILTIN = "__tle_builtin__"


def builtin(fn: T) -> T:
    """
    Decorator for builtin functions to mark a function as a tle language builtin function.
    """
    assert callable

    @wraps(fn)
    def wrapper(*args, **kwargs):
        if "_semantic" not in kwargs or kwargs["_semantic"] is None:
            raise ValueError("Did you forget to add @triton.jit ? "
                             "(`_semantic` argument must be provided outside of JIT functions.)")
        return fn(*args, **kwargs)

    setattr(wrapper, TRITON_BUILTIN, True)
    setattr(wrapper, TLE_BUILTIN, True)

    return wrapper


def is_builtin(fn) -> bool:
    """
    Returns whether a function is a builtin function.
    """
    return getattr(fn, TLE_BUILTIN, False)


class range():
    """
    Iterator that counts upward forever.

    .. highlight:: python
    .. code-block:: python

        @triton.jit
        def kernel(...):
            for i in tl.range(10, num_stages=3):
                ...
    :note: This is a special iterator used to implement similar semantics to Python's :code:`range` in the context of
        :code:`triton.jit` functions. In addition, it allows user to pass extra attributes to the compiler.
    """

    def __init__(self, arg1, arg2=None, step=None, num_stages=None, loop_unroll_factor=None,
                 disallow_acc_multi_buffer=False, flatten=False, warp_specialize=False, disable_licm=False):
        if step is None:
            self.step = constexpr(1)
        else:
            self.step = step
        if arg2 is None:
            self.start = constexpr(0)
            self.end = arg1
        else:
            self.start = arg1
            self.end = arg2
        self.num_stages = num_stages
        self.loop_unroll_factor = loop_unroll_factor
        self.disallow_acc_multi_buffer = disallow_acc_multi_buffer
        self.flatten = flatten
        self.warp_specialize = warp_specialize
        self.disable_licm = disable_licm

    def __iter__(self):
        raise RuntimeError("tl.range can only be used in @triton.jit'd functions")

    def __next__(self):
        raise RuntimeError("tl.range can only be used in @triton.jit'd functions")


class pipeline(range):
    """
    Iterator that counts upward forever, with software pipeline semantics.
    """

    def __init__(self, arg1, arg2=None, step=None, num_stages=None, loop_unroll_factor=None):
        super().__init__(arg1, arg2, step, num_stages, loop_unroll_factor)


class parallel(range):
    """
    Iterator that counts upward forever, with parallel execution semantics.
    """

    def __init__(self, arg1, arg2=None, step=None, num_stages=None, loop_unroll_factor=None):
        super().__init__(arg1, arg2, step, num_stages, loop_unroll_factor)


@builtin
def from_buffer_to_tensor_pointer(src: buffer, _semantic=None) -> tl.tensor:
    buffer_ty = src.type
    ele_type = buffer_ty.element_ty
    shape = buffer_ty.shape
    block_type = tl.block_type(ele_type, shape)
    return tl.tensor(src.handle, block_type)


@builtin
def copy(src, dst, shape, inter_no_alias=False, _semantic=None):
    """Copy data from `src` to `dst` shaped by `shape`.

    :param inter_no_alias: If True, the copy is annotated as no aliasing between different iterations.
    """
    assert len(shape) != 0, "Can't deduce copy extents from args"

    shape = _unwrap_if_constexpr(shape)
    inter_no_alias = _unwrap_if_constexpr(inter_no_alias)
    if getattr(_semantic.builder.options, "tle_stage_memory", False):
        if _bounded_copy(src, dst, shape, _semantic):
            return
    tle_semantic.copy(src, dst, shape, inter_no_alias, _semantic.builder)


def _bounded_copy(src, dst, shape, semantic):
    """Protect a GM/UB tail when the 3.5 tile.copy binding drops extents.

    Full tiles retain their DMA operation. Inactive lanes of a partial read
    are zero padded. A partial write leaves inactive GM lanes untouched.
    """
    if isinstance(src, buffer) == isinstance(dst, buffer):
        return False
    tile, ptr = (src, dst) if isinstance(src, buffer) else (dst, src)
    from .ascend import UB
    if tile.space != UB:
        return False
    extents = [_unwrap_if_constexpr(n) for n in shape]
    sizes = list(tl._unwrap_shape(tile.shape))
    if len(sizes) != len(extents):
        raise ValueError("copy extent rank does not match the UB tile")
    if all(type(n) is int and n == size for n, size in zip(extents, sizes)):
        return False
    geometry = getattr(ptr, "_tle_geometry", None)
    if geometry is not None:
        if list(ptr.type.element_ty.shape) != sizes:
            raise ValueError("partial copy requires matching block and UB shapes")
        base, lengths, strides, offsets = geometry
        lanes = base
    elif not isinstance(ptr, tensor) or not ptr.type.is_block() or list(tl._unwrap_shape(ptr.shape)) != sizes:
        raise ValueError("a partial GM copy requires lane pointers or a traceable block pointer")
    mask = None
    for axis, (n, width) in enumerate(zip(extents, sizes)):
        if type(n) is int:
            if n < 0 or n > width:
                raise ValueError("copy exceeds the UB tile")
            if n == width and geometry is None:
                continue
        elif not isinstance(n, tensor) or n.type.is_block() or not n.dtype.is_int():
            raise TypeError("copy extent must be a scalar integer")
        index = tl.arange(0, width, _semantic=semantic)
        if len(sizes) > 1:
            dimensions = [1] * len(sizes)
            dimensions[axis] = width
            index = tl.reshape(index, dimensions, _semantic=semantic)
        valid = index.__lt__(n, _semantic=semantic)
        if geometry is not None:
            # A descriptor boundary and the requested copy extent are two
            # independent predicates. Check both before any access to GM.
            start = semantic.cast(offsets[axis], tl.int64)
            pos = start.__add__(index, _semantic=semantic)
            valid = semantic.and_(valid, pos.__ge__(0, _semantic=semantic))
            valid = semantic.and_(valid, semantic.less_than(pos, lengths[axis]))
            lanes = lanes.__add__(pos.__mul__(strides[axis], _semantic=semantic), _semantic=semantic)
        mask = valid if mask is None else mask.__and__(valid, _semantic=semantic)
    if geometry is not None:
        if isinstance(src, buffer):
            dst = lanes
        else:
            src = lanes
    masked_copy(src, dst, mask, _semantic=semantic)
    return True


@builtin
def masked_copy(src, dst, mask, other=None, _semantic=None):
    """Copy GM pointer lanes to/from a buffer with an explicit predicate.

    Masked-out reads use other (zero by default). Masked-out writes are suppressed. Keep
    the mask in TTIR even when the tile.copy binding has no extent operands.
    """
    if not isinstance(mask, tl.tensor) or mask.dtype != tl.int1:
        raise TypeError("masked_copy requires a boolean lane mask")
    other = _unwrap_if_constexpr(other)
    if isinstance(dst, buffer) and not isinstance(src, buffer):
        values = tl.load(src, mask=mask, other=0 if other is None else other, _semantic=_semantic)
        if values.dtype != dst.dtype:
            raise TypeError("masked_copy requires matching element types")
        to_buffer(values, bind_buffer=dst, _semantic=_semantic)
    elif isinstance(src, buffer) and not isinstance(dst, buffer):
        if other is not None:
            raise ValueError("other is only meaningful for a masked read")
        values = to_tensor(src, writable=False, _semantic=_semantic)
        if dst.dtype.element_ty != values.dtype:
            raise TypeError("masked_copy requires matching element types")
        tl.store(dst, values, mask=mask, _semantic=_semantic)
    else:
        raise TypeError("masked_copy expects exactly one tile buffer")


def _stage(value, semantic):
    """Give ranked data an explicit UB lifetime. Scalars and pointer SSA stay in TTIR."""
    if not isinstance(value, tensor) or not value.type.is_block() or value.dtype.is_ptr():
        return value
    # MLIR i1 is a predicate. Never reinterpret a packed predicate as a byte allocation.
    if value.dtype == tl.int1:
        return value
    from .ascend import UB
    buf = tle_semantic.to_buffer(value, UB, None, semantic.builder)
    return tle_semantic.to_tensor(buf, False, semantic.builder)


@builtin
def load(pointer, mask=None, other=None, boundary_check=(), padding_option="", cache_modifier="", eviction_policy="",
         volatile=False, care_padding=True, _semantic=None):
    """Read a global tile through an explicit UB value, preserving the original TT load attributes."""
    value = tl.load(pointer, mask=mask, other=other, boundary_check=boundary_check, padding_option=padding_option,
                    cache_modifier=cache_modifier, eviction_policy=eviction_policy, volatile=volatile,
                    care_padding=care_padding, _semantic=_semantic)
    return _stage(value, _semantic)


@builtin
def store(pointer, value, mask=None, boundary_check=(), cache_modifier="", eviction_policy="", _semantic=None):
    """Stage a ranked value before a GM store. The mask applies to the GM write only."""
    return tl.store(pointer, _stage(value, _semantic), mask=mask, boundary_check=boundary_check,
                    cache_modifier=cache_modifier, eviction_policy=eviction_policy, _semantic=_semantic)


@builtin
def partition_view(base, shape, strides, offsets, block_shape, order, _semantic=None):
    """Describe a strided GM partition with the standard Triton block pointer ABI."""
    return tl.make_block_ptr(base, shape, strides, offsets, block_shape, order, _semantic=_semantic)


@builtin
def stride_view(src, offsets, sizes, strides, _semantic=None):
    """Create a storage-preserving tile view; strides and offsets count elements."""
    return subview(src, offsets, sizes, strides, _semantic=_semantic)


@builtin
def add(input, other, result, _semantic=None):
    tle_semantic.add(input, other, result, _semantic.builder)


@builtin
def sub(input, other, result, _semantic=None):
    tle_semantic.sub(input, other, result, _semantic.builder)


@builtin
def mul(input, other, result, _semantic=None):
    tle_semantic.mul(input, other, result, _semantic.builder)


@builtin
def div(input, other, result, _semantic=None):
    tle_semantic.div(input, other, result, _semantic.builder)


@builtin
def max(input, other, result, _semantic=None):
    # elementwise binary vector maximum op
    tle_semantic.max(input, other, result, _semantic.builder)


@builtin
def min(input, other, result, _semantic=None):
    # elementwise binary vector minimum op
    tle_semantic.min(input, other, result, _semantic.builder)


@builtin
def alloc(shape: List[tl.constexpr], dtype: tl.dtype, mem_addr_space: address_space, _semantic=None) -> buffer:
    """
    Allocates a region of local memory with the specified shape and type.
    """
    assert (mem_addr_space is not None)
    return tle_semantic.alloc(dtype, shape, mem_addr_space, _semantic.builder)


@builtin
def to_buffer(tensor: tl.tensor, space: address_space = None, bind_buffer: buffer = None, _semantic=None) -> buffer:
    """
    Convert a tensor to a buffer.
    """
    return tle_semantic.to_buffer(tensor, space, bind_buffer, _semantic.builder)


@builtin
def to_tensor(memref: buffer, writable: bool = True, target_shape=None, _semantic=None) -> tl.tensor:
    """
    Create a tl.tensor from a bl.buffer.
    """
    return tle_semantic.to_tensor(memref, writable, _semantic.builder, target_shape=target_shape)


@builtin
def subview(src: buffer, offsets: List[tl.constexpr], sizes: List[tl.constexpr], strides: List[tl.constexpr],
            _semantic=None) -> buffer:
    '''
    Creates a subview of the source buffer with the specified offsets, sizes, and strides.

    :param src: The source buffer to create a subview from.
    :type src: buffer
    :param offsets: Offsets in each dimension. Items may be constexpr/int literals or dynamic tl.tensor values.
    :type offsets: List
    :param sizes: A list of non-negative integers representing the sizes in each dimension.
    :type sizes: List[tl.constexpr]
    :param strides: A list of non-negative integers representing the strides in each dimension.
    :type strides: List[tl.constexpr]
    :return: A new buffer representing the subview of the source buffer.
    :rtype: buffer
    '''
    new_sizes = []
    for i, size in enumerate(sizes):
        if isinstance(size, int):
            new_sizes.append(tl.constexpr(size))
        elif isinstance(size, tl.constexpr):
            new_sizes.append(size)
        else:
            raise TypeError(f"sizes[{i}] must be constexpr, got {type(size).__name__}")

    new_strides = []
    for i, stride in enumerate(strides):
        if isinstance(stride, int):
            new_strides.append(tl.constexpr(stride))
        elif isinstance(stride, tl.constexpr):
            new_strides.append(stride)
        else:
            raise TypeError(f"strides[{i}] must be constexpr, got {type(stride).__name__}")

    new_offsets = []
    for offset in offsets:
        if isinstance(offset, tl.constexpr):
            if offset < 0:
                raise ValueError(f"Offset value must be non-negative, got {offset}")
            new_offsets.append(_semantic.to_tensor(offset))
        elif isinstance(offset, int):
            if offset < 0:
                raise ValueError(f"Offset value must be non-negative, got {offset}")
            new_offsets.append(_semantic.to_tensor(tl.constexpr(offset)))
        else:
            new_offsets.append(offset)

    return tle_semantic.subview(src, new_offsets, new_sizes, new_strides, _semantic.builder)


def hint(**kwargs):
    """Dummy function for AST parsing. Not executed during JIT compilation."""
    raise RuntimeError("tle.hint() cannot be called directly.")


setattr(hint, TRITON_BUILTIN, True)
setattr(hint, TLE_BUILTIN, True)


@builtin
def insert_slice(ful: tensor, sub: tensor, offsets: List[tensor], sizes: List[int], strides: List[int],
                 _semantic=None) -> tensor:
    """
    Insert a tensor to another tensor as specified by the operation’s offsets, sizes and strides arguments.
    """
    assert len(ful.shape) > 0
    assert len(ful.shape) == len(sub.shape)
    assert (len(ful.shape) == len(sizes))
    assert (len(ful.shape) == len(strides))
    new_offsets = [_semantic.to_tensor(o) if isinstance(o, constexpr) else o for o in offsets]
    out = tle_semantic.insert_slice(ful, sub, new_offsets, sizes, strides, _semantic.builder)
    return out


@builtin
def extract_tile(ful, index, tile_shape, _semantic=None, _generator=None) -> tensor:
    """Select a complete tile by tile coordinates, distinct from element offsets."""
    if not len(index) == len(ful.shape) == len(tile_shape):
        raise ValueError("tile rank must match the input rank")
    offsets = []
    sizes = []
    for axis, (idx, size) in enumerate(zip(index, tile_shape)):
        pos = _unwrap_if_constexpr(idx)
        width = _unwrap_if_constexpr(size)
        if type(width) is not int or width < 1 or type(pos) is not int or pos < 0:
            raise ValueError("extract_tile requires constant non-negative indices and positive sizes")
        if (pos + 1) * width > _unwrap_if_constexpr(ful.shape[axis]):
            raise ValueError("tile exceeds source extent")
        offsets.append(constexpr(pos * width))
        sizes.append(constexpr(width))
    return extract_slice(ful, offsets, sizes, [constexpr(1)] * len(sizes), _semantic=_semantic)


@builtin
def extract_slice(ful, offsets, sizes, strides, _semantic=None, _generator=None) -> tensor:
    """
    Extract a tensor from another tensor as specified by the operation’s offsets, sizes and strides arguments.
    """
    assert len(ful.shape) > 0
    new_offsets = [_semantic.to_tensor(o) if isinstance(o, constexpr) else o for o in offsets]
    sub = tle_semantic.extract_slice(ful, new_offsets, sizes, strides, _semantic.builder)
    return sub


@builtin
def extract_element(src, indice, _semantic=None, _generator=None):
    """
    get_element op reads a ranked tensor and returns one element as specified by the given indices.
    """
    assert len(src.shape) > 0
    new_indice = [_semantic.to_tensor(i) if isinstance(i, constexpr) else i for i in indice]
    return tle_semantic.extract_element(src, new_indice, _semantic.builder)


# ==============================================================================
# CommonIR builtin functions — 3-task flash attention operations
# ==============================================================================


@builtin
def tile_alloc(shape: List[tl.constexpr], dtype: tl.dtype, mem_addr_space: address_space, _semantic=None,
               _generator=None) -> buffer:
    """Allocate a buffer in a specific memory space (CommonIR path)."""
    assert (mem_addr_space is not None)
    return tle_semantic.tile_alloc(dtype, shape, mem_addr_space, _semantic.builder)


@builtin
def tile_copy(src, dst, shape, inter_no_alias=False, _semantic=None, _generator=None):
    """Copy data using CommonIR tile.copy op."""
    assert len(shape) != 0, "Can't deduce copy extents from args"
    shape = _unwrap_if_constexpr(shape)
    inter_no_alias = _unwrap_if_constexpr(inter_no_alias)
    tle_semantic.tile_copy(src, dst, shape, inter_no_alias, _semantic.builder)


@builtin
def tile_subview(src: buffer, offsets: List, sizes: List[tl.constexpr], strides: List[tl.constexpr], _semantic=None,
                 _generator=None) -> buffer:
    """Extract a subview from a buffer using CommonIR tile.subview op."""
    new_sizes = []
    for i, size in enumerate(sizes):
        if isinstance(size, int):
            new_sizes.append(tl.constexpr(size))
        elif isinstance(size, tl.constexpr):
            new_sizes.append(size)
        else:
            raise TypeError(f"sizes[{i}] must be constexpr, got {type(size).__name__}")

    new_strides = []
    for i, stride in enumerate(strides):
        if isinstance(stride, int):
            new_strides.append(tl.constexpr(stride))
        elif isinstance(stride, tl.constexpr):
            new_strides.append(stride)
        else:
            raise TypeError(f"strides[{i}] must be constexpr, got {type(stride).__name__}")

    new_offsets = []
    for offset in offsets:
        if isinstance(offset, tl.constexpr):
            if offset < 0:
                raise ValueError(f"Offset value must be non-negative, got {offset}")
            new_offsets.append(_semantic.to_tensor(offset, _semantic.builder))
        elif isinstance(offset, int):
            if offset < 0:
                raise ValueError(f"Offset value must be non-negative, got {offset}")
            new_offsets.append(_semantic.to_tensor(tl.constexpr(offset), _semantic.builder))
        else:
            new_offsets.append(offset)

    return tle_semantic.tile_subview(src, new_offsets, new_sizes, new_strides, _semantic.builder)


@builtin
def tile_to_tensor(memref: buffer, writable: bool = True, target_shape=None, _semantic=None,
                   _generator=None) -> tl.tensor:
    """Create a tl.tensor from a buffer (CommonIR path)."""
    return tle_semantic.tile_to_tensor(memref, writable, _semantic.builder, target_shape=target_shape)


def _pipe_id(pipe):
    # FLIR CommonIRAttrDefs.td and the Ascend extension assign DIFFERENT
    # ordinals to the same names. A raw integer always names the FLIR ABI.
    names = ("PIPE_M", "PIPE_V", "PIPE_MTE1", "PIPE_MTE2", "PIPE_MTE3", "PIPE_FIX", "PIPE_S")
    pipe = _unwrap_if_constexpr(pipe)
    if getattr(pipe, "name", None) in names:
        return names.index(pipe.name)
    if type(pipe) is not int or not 0 <= pipe < len(names):
        raise ValueError(f"unsupported CommonIR pipe {pipe!r}")
    return pipe


def _event_id(event):
    event = _unwrap_if_constexpr(event)
    if type(event) is not int or not 0 <= event <= 5:
        raise ValueError("CommonIR event ID must be an integer in [0, 5]")
    return event


@builtin
def tile_set_flag(producer_pipe, consumer_pipe, event_id, _semantic=None, _generator=None):
    """Set a cross-engine synchronization flag (CommonIR tile.set_flag)."""
    tle_semantic.set_flag(_pipe_id(producer_pipe), _pipe_id(consumer_pipe), _event_id(event_id), _semantic.builder)


@builtin
def tile_wait_flag(producer_pipe, consumer_pipe, event_id, _semantic=None, _generator=None):
    """Wait for a cross-engine synchronization flag (CommonIR tile.wait_flag)."""
    tle_semantic.wait_flag(_pipe_id(producer_pipe), _pipe_id(consumer_pipe), _event_id(event_id), _semantic.builder)


@builtin
def tile_pipe_barrier(pipe, _semantic=None, _generator=None):
    """Insert an intra-engine pipeline barrier (CommonIR tile.pipe_barrier)."""
    tle_semantic.pipe_barrier(_pipe_id(pipe), _semantic.builder)


@builtin
def tensor_to_tile(src: tl.tensor, space: address_space = None, _semantic=None, _generator=None) -> buffer:
    """Convert a tt.ptr/tensor to a !tile.buf in the given memory space.

    Uses tile.copy to load data from the tensor pointer into a newly
    allocated tile.buf, then returns the buffer.
    If space is not specified, defaults to GM (global memory).
    """
    return tle_semantic.tensor_to_tile(src, space, _semantic.builder)


@builtin
def tile_gm_offset(base, indices, strides, _semantic=None, _generator=None) -> tl.tensor:
    """Compute a GM pointer with multi-dimensional offsets (CommonIR tile.gm_offset)."""
    return tle_semantic.tile_gm_offset(base, indices, strides, _semantic.builder)


@builtin
def tile_cube_launch(a: buffer, b: buffer, acc: buffer, stage_a: buffer, stage_b: buffer, dst,
                     transpose_a: bool = False, transpose_b: bool = False, init: bool = False, mma: str = "",
                     _semantic=None, _generator=None):
    """Launch a Cube matmul using CommonIR tile.cube_launch."""
    transpose_a = _unwrap_if_constexpr(transpose_a)
    transpose_b = _unwrap_if_constexpr(transpose_b)
    init = _unwrap_if_constexpr(init)
    mma = _unwrap_if_constexpr(mma)
    tle_semantic.tile_cube_launch(a, b, acc, stage_a, stage_b, dst, transpose_a, transpose_b, init, mma,
                                  _semantic.builder)


@builtin
def tile_cube_wait(_semantic=None, _generator=None):
    """Wait for CommonIR Cube work using tile.cube_wait."""
    tle_semantic.tile_cube_wait(_semantic.builder)


class Workspace:
    __triton_compile_time_value__ = True

    def __init__(self, base, capacity, shape, dtype, strides=None, stage_stride=None):
        self.base = base
        self.capacity = _unwrap_if_constexpr(capacity)
        if not isinstance(self.capacity, int):
            raise TypeError("workspace capacity must be a compile-time integer")
        if self.capacity < 1:
            raise ValueError("workspace capacity must be positive")
        self.shape = tl._unwrap_shape(shape)
        if not isinstance(self.shape, (tuple, list)):
            raise TypeError("workspace shape must be list/tuple")
        self.shape = list(self.shape)
        self.dtype = _unwrap_if_constexpr(dtype)
        if strides is None:
            stride = 1
            computed_strides = []
            for dim in reversed(self.shape):
                computed_strides.insert(0, stride)
                stride *= dim
            self.strides = computed_strides
        else:
            self.strides = list(tl._unwrap_shape(strides))
        if stage_stride is None:
            stage_stride_value = 1
            for dim in self.shape:
                stage_stride_value *= dim
            self.stage_stride = stage_stride_value
        else:
            self.stage_stride = _unwrap_if_constexpr(stage_stride)

    def slot(self, stage, _semantic=None):
        # A workspace slot is pointer arithmetic over the caller-provided GM ring buffer.
        if isinstance(stage, tensor):
            stage_offset = stage.__mul__(self.stage_stride, _semantic=_semantic)
        else:
            stage_offset = stage * self.stage_stride
        if len(self.shape) == 1:
            offs = tl.arange(0, self.shape[0], _semantic=_semantic)
            elem_offset = offs.__mul__(self.strides[0], _semantic=_semantic)
            if isinstance(stage_offset, tensor):
                offset = stage_offset.__add__(elem_offset, _semantic=_semantic)
            else:
                offset = elem_offset.__add__(stage_offset, _semantic=_semantic)
            if isinstance(self.base, tensor):
                return self.base.__add__(offset, _semantic=_semantic)
            return self.base + offset
        if len(self.shape) == 2:
            offs_m = tl.arange(0, self.shape[0], _semantic=_semantic).__getitem__((slice(None), None),
                                                                                  _semantic=_semantic)
            offs_n = tl.arange(0, self.shape[1], _semantic=_semantic).__getitem__((None, slice(None)),
                                                                                  _semantic=_semantic)
            m_offset = offs_m.__mul__(self.strides[0], _semantic=_semantic)
            n_offset = offs_n.__mul__(self.strides[1], _semantic=_semantic)
            if isinstance(stage_offset, tensor):
                row_offset = stage_offset.__add__(m_offset, _semantic=_semantic)
            else:
                row_offset = m_offset.__add__(stage_offset, _semantic=_semantic)
            if isinstance(self.base, tensor):
                rows = self.base.__add__(row_offset, _semantic=_semantic)
            else:
                rows = self.base + row_offset
            if isinstance(rows, tensor):
                return rows.__add__(n_offset, _semantic=_semantic)
            return rows + n_offset
        raise NotImplementedError("workspace supports rank 1 or rank 2 payloads")


def workspace(base, capacity, shape, dtype, strides=None, stage_stride=None, _semantic=None):
    return Workspace(base, capacity, shape, dtype, strides, stage_stride)


# Descriptor constructor: pure Python with no builder work, so it stays callable from
# host code (tests construct workspaces outside kernels); only the builtin marker is
# needed to satisfy JIT reference checks.
setattr(workspace, TRITON_BUILTIN, True)
setattr(workspace, TLE_BUILTIN, True)
