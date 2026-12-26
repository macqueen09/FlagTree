"""TLE entry points. All scalar sizes are specialized at compile time."""

import triton
import triton.language as tl
import triton.experimental.tle as tle


@triton.jit
def binary(x, y, z, N: tl.constexpr, B: tl.constexpr, OP: tl.constexpr, SHIFT: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    a = tle.dsa.alloc([B], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    b = tle.dsa.alloc([B], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    if N % B == 0:
        tle.dsa.copy(x + (i + SHIFT), a, [B])
        tle.dsa.copy(y + i, b, [B])
    else:
        mask = i < N
        tle.dsa.masked_copy(x + (i + SHIFT), a, mask)
        tle.dsa.masked_copy(y + i, b, mask)
    c = tle.dsa.alloc([B], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    if OP == 0:
        tle.dsa.add(a, b, c)
    elif OP == 1:
        tle.dsa.sub(a, b, c)
    else:
        tle.dsa.mul(a, b, c)
    if N % B == 0:
        tle.dsa.copy(c, z + i, [B])
    else:
        tle.dsa.masked_copy(c, z + i, mask)


@triton.jit
def row_sum(x, z, B: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * B + tl.arange(0, B)
    a = tle.dsa.alloc([B], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    tle.dsa.copy(x + i, a, [B])
    s = tl.sum(a.to_tensor(writable=False), axis=0)
    tl.store(z + pid, s)


@triton.jit
def matmul(a, b, c, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BK: tl.constexpr):
    acc = tl.zeros((M, N), tl.int32 if a.dtype.element_ty == tl.int8 else tl.float32)
    for k in tl.static_range(0, K, BK):
        ap = tl.make_block_ptr(a, (M, K), (K, 1), (0, k), (M, BK), (1, 0))
        bp = tl.make_block_ptr(b, (K, N), (N, 1), (k, 0), (BK, N), (1, 0))
        al = tle.dsa.alloc([M, BK], dtype=a.dtype.element_ty, mem_addr_space=tle.dsa.ascend.L1)
        bl = tle.dsa.alloc([BK, N], dtype=b.dtype.element_ty, mem_addr_space=tle.dsa.ascend.L1)
        tle.dsa.copy(ap, al, [M, BK])
        tle.dsa.copy(bp, bl, [BK, N])
        acc = tl.dot(
            tle.dsa.to_tensor(al, writable=False),
            tle.dsa.to_tensor(bl, writable=False),
            acc,
            out_dtype=tl.int32 if a.dtype.element_ty == tl.int8 else tl.float32,
        )
    cp = tl.make_block_ptr(c, (M, N), (N, 1), (0, 0), (M, N), (1, 0))
    tl.store(cp, acc.to(c.dtype.element_ty))


@triton.jit
def shared_views(x, y, z, B: tl.constexpr, Y_OFFSET: tl.constexpr):
    """Two nonoverlapping views of one UB allocation; aliasing test."""
    i = tl.program_id(0) * B + tl.arange(0, B)
    arena = tle.dsa.alloc([2 * B], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    a = arena.subview([0], [B], [1])
    b = arena.subview([Y_OFFSET], [B], [1])
    c = tle.dsa.alloc([B], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    tle.dsa.copy(x + i, a, [B])
    tle.dsa.copy(y + i, b, [B])
    tle.dsa.add(a, b, c)
    tle.dsa.copy(c, z + i, [B])
