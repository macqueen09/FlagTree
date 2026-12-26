"""Ascend opt-in device tests for explicit DMA, atomics and read-write ABI.

Run this script directly in an idle single-device Ascend environment.
The caller owns the device selection, working directory and SDK path.
"""

import argparse
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401
import triton
import triton.experimental.tle as tle
import triton.language as tl
from triton.experimental.tle.agent.front import compile_agent


@triton.jit
def _sparse(x, z, B: tl.constexpr):
    lane = tl.arange(0, B)
    i = tl.program_id(0) * B + lane
    value = tle.dsa.load(x + i)
    tle.dsa.store(z + 2 * i + 1, value + 2.0)


@triton.jit
def _two_atomics(x, y, z, B: tl.constexpr):
    lane = tl.arange(0, B)
    value = tle.dsa.load(x + tl.program_id(0) * B + lane)
    tl.atomic_add(y + lane, value)
    tl.atomic_add(z + lane, value + 1.0)


@triton.jit
def _snapshot(x, y, z, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    value = tle.dsa.load(y + i)
    increment = tle.dsa.load(x + i)
    tle.dsa.store(y + i, value + increment)
    tle.dsa.store(z + i, value - increment)


@triton.jit
def _indexed(x, index, z, B: tl.constexpr, WRITE: tl.constexpr):
    i = tl.arange(0, B)
    idx = tle.dsa.load(index + i)
    valid = (idx >= 0) & (idx < 7)
    if WRITE:
        val = tle.dsa.load(x + i)
        tl.atomic_add(z + 1 + idx * 3, val, mask=valid)
    else:
        val = tle.dsa.load(x + 1 + idx * 3, valid, -9.0)
        tle.dsa.store(z + i, val)


@triton.jit
def _predicated(x, z, B: tl.constexpr):
    i = tl.arange(0, B)
    v = tle.dsa.load(x + i)
    pred = v > 3
    data = tle.dsa.load(x + B + i, pred, 7.0)
    tle.dsa.store(z + B + i, data)
    tle.dsa.store(z + i, v + 5, mask=pred)


@triton.jit
def _ordered(x, z, B: tl.constexpr):
    i = tl.arange(0, B)
    v = tle.dsa.load(x + i)
    tle.dsa.store(z + i, v + 1)
    tle.dsa.store(z + i, v - 1, i < 13)


@triton.jit
def _ranked_copy(x, z, M: tl.constexpr, N: tl.constexpr):
    i = tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :]
    buf = tle.dsa.alloc([M, N], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    tle.dsa.copy(x + i, buf, [M, N])
    value = tle.dsa.to_tensor(buf, writable=False)
    tle.dsa.store(z + i, value * 2.0)


@triton.jit
def _blocked_copy(x, z, M: tl.constexpr, N: tl.constexpr):
    ptr = tl.make_block_ptr(x, (M, N), (N, 1), (0, 0), (M, N), (1, 0))
    buf = tle.dsa.alloc([M, N], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    tle.dsa.copy(ptr, buf, [M, N])
    out = tl.make_block_ptr(z, (M, N), (N, 1), (0, 0), (M, N), (1, 0))
    tl.store(out, tle.dsa.to_tensor(buf, writable=False) - 4.0)


@triton.jit
def _tail(x, z, size, B: tl.constexpr):
    i = tl.arange(0, B)
    src = tle.dsa.alloc([B], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    tle.dsa.copy(x + i, src, [size])
    t = tle.dsa.to_tensor(src)
    # Materialize the padded input too. This detects an accidental full
    # read followed by a correctly masked store.
    tle.dsa.store(z + i, t)
    tle.dsa.copy(src, z + B + i, [size])


@triton.jit
def _corner(x, z, rows, cols, M: tl.constexpr, N: tl.constexpr):
    i = tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :]
    tile = tle.dsa.alloc([M, N], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    tle.dsa.copy(x + i, tile, [rows, cols])
    tle.dsa.copy(tile, z + i, [rows, cols])


@triton.jit
def _short_histogram(x, z, B: tl.constexpr, BINS: tl.constexpr, MASKED: tl.constexpr):
    lane = tl.arange(0, B)
    data = tle.dsa.load(x + lane).to(tl.int32)
    if MASKED:
        counts = tl.histogram(data, BINS, mask=lane != 2)
    else:
        counts = tl.histogram(data, BINS)
    tle.dsa.store(z + tl.arange(0, BINS), counts.to(tl.float32))


@triton.jit
def _guarded_export(x, z, B: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * B + tl.arange(0, B)
    tile = tle.dsa.to_buffer(tle.dsa.load(x + i) + 4.0, tle.dsa.ascend.UB)
    if pid != 1:
        tle.dsa.copy(tile, z + i, [B])


@triton.jit
def _tile_update(x, z, rows, cols, M: tl.constexpr, N: tl.constexpr):
    # The two reads of the same UB allocation are separated by a write.
    # Treating to_tensor as pure can make the final copy read stale data.
    i = tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :]
    buf = tle.dsa.alloc([M, N], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    tle.dsa.copy(x + i, buf, [rows, cols])
    initial = tle.dsa.to_tensor(buf)
    tle.dsa.to_buffer(initial * 2.0 + 3.0, tle.dsa.ascend.UB, buf)
    tle.dsa.copy(buf, z + i, [rows, cols])


def _reference(name, items, grid):
    x, *others = items
    if name in ("indirect", "scatter"):
        index, z = others
        valid = (index >= 0) & (index < 7)
        positions = index[valid] * 3 + 1
        if name == "indirect":
            z.fill_(-9)
            z[valid] = x[positions.long()]
        else:
            z.scatter_add_(0, positions.long(), x[valid])
    elif name == "predicated":
        mask = x[:32] > 3
        others[0][32:] = torch.where(mask, x[32:], 7.0)
        others[0][:32][mask] = x[:32][mask] + 5
    elif name == "ordered":
        others[0].copy_(x + 1)
        others[0][:13] = x[:13] - 1
    elif name == "tail":
        others[0][:32].zero_()
        others[0][:19].copy_(x[:19])
        others[0][32:51].copy_(x[:19])
    elif name in ("short_histogram", "plain_histogram"):
        valid = (x >= 0) & (x < 64)
        if name == "short_histogram":
            valid &= torch.arange(x.numel()) != 2
        others[0].copy_(torch.bincount(x[valid].long(), minlength=64))
    elif name == "guarded_export":
        others[0][:32] = x[:32] + 4.0
        others[0][64:] = x[64:] + 4.0
    elif name == "tile_update":
        others[0].copy_(x * 2.0 + 3.0)
    elif name == "corner":
        others[0].view(8, 16)[:5, :13].copy_(x.view(8, 16)[:5, :13])
    elif name == "sparse":
        others[0][1::2] = x + 2.0
    elif name == "two_atomics":
        others[0].add_(x.reshape(grid, -1).sum(0))
        others[1].add_((x + 1).reshape(grid, -1).sum(0))
    elif name == "snapshot":
        others[1].copy_(others[0] - x)
        others[0].add_(x)
    elif name == "ranked":
        others[0].copy_(x * 2.0)
    elif name == "blocked":
        others[0].copy_(x - 4.0)
    else:
        raise ValueError(name)


CASES = {
    "indirect": (_indexed, 1, dict(B=32, WRITE=False), (21, 32, 32)),
    "scatter": (_indexed, 1, dict(B=32, WRITE=True), (32, 32, 21)),
    "predicated": (_predicated, 1, dict(B=32), (64, 64)),
    "ordered": (_ordered, 1, dict(B=32), (32, 32)),
    "sparse": (_sparse, 3, dict(B=32), (96, 192)),
    "two_atomics": (_two_atomics, 3, dict(B=32), (96, 32, 32)),
    "snapshot": (_snapshot, 3, dict(B=32), (96, 96, 96)),
    "ranked": (_ranked_copy, 1, dict(M=8, N=16), (128, 128)),
    "blocked": (_blocked_copy, 1, dict(M=8, N=16), (128, 128)),
    "tail": (_tail, 1, dict(B=32), (32, 64)),
    "short_histogram": (_short_histogram, 1, dict(B=8, BINS=64, MASKED=True), (8, 64)),
    "plain_histogram": (_short_histogram, 1, dict(B=8, BINS=64, MASKED=False), (8, 64)),
    "guarded_export": (_guarded_export, 3, dict(B=32), (96, 96)),
    "tile_update": (_tile_update, 1, dict(M=8, N=16), (128, 128)),
    "corner": (_corner, 1, dict(M=8, N=16), (128, 128)),
}


def check(name, folder, *, native=True):
    kernel, grid, constants, lengths = CASES[name]
    sig = {key: "*fp32" for key in kernel.arg_names[:len(lengths)]}
    if name in ("indirect", "scatter"):
        sig["index"] = "*i32"
    scalars = {"tail": (19, ), "corner": (5, 13), "tile_update": (8, 16)}.get(name, ())
    sig.update({kernel.arg_names[len(lengths) + i]: "i32" for i in range(len(scalars))})
    histogram = name in ("short_histogram", "plain_histogram")
    staged = bool(scalars) or histogram
    compiled = compile_agent(kernel, sig, constants, shapes=[(n, ) for n in lengths], blocks=grid, folder=folder,
                             stage_memory=staged, scalars={len(lengths) + i: n
                                                           for i, n in enumerate(scalars)})
    if grid > 1:
        assert compiled.blocks == 1
        assert compiled.access[1] == "rw"
    if name == "two_atomics":
        assert compiled.access == ("r", "rw", "rw")
    report = []
    for seed in (5, 7, 31):
        rng = torch.Generator().manual_seed(seed)
        inputs = [torch.randint(-50, 50, (n + 128, ), generator=rng).float() for n in lengths]
        if name in ("indirect", "scatter"):
            inputs[1] = torch.randint(-3, 10, (160, ), generator=rng, dtype=torch.int32)
            inputs[1][64:70] = torch.tensor([-1, 0, 1, 6, 6, 7])
        if histogram:
            inputs[0][64:71] = torch.tensor([-1, 5, 5, 5, 63, 64, 0])
        expected = [t.clone() for t in inputs]
        _reference(name, [t[64:-64] for t in expected], grid)
        for route in ("agent", "tle") if native else ("agent", ):
            storage = [t.npu() for t in inputs]
            actual = [t[64:-64] for t in storage]
            if route == "agent":
                compiled.bind([actual[i] for i in compiled.argument_indices])()
            else:
                kernel[(grid, )](*actual, *scalars, **constants, tle_stage_memory=staged)
            torch.npu.synchronize()
            for a, e in zip(storage, expected, strict=True):
                torch.testing.assert_close(a.cpu(), e, atol=0, rtol=0)
            report.append(
                dict(route=route, seed=seed, guard=64, logical=grid,
                     physical=compiled.blocks if route == "agent" else grid))
            (folder / "checks.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(name, len(report), "passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--agent-only", action="store_true")
    args = parser.parse_args()
    for case in args.cases:
        check(case, args.output / case, native=not args.agent_only)
