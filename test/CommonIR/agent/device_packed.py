"""Bit-exact proposal pack, unpack and exhaustion-merge tests on Ascend."""

import argparse
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401
import triton
import triton.experimental.tle as tle
import triton.experimental.tle.language.raw as raw
import triton.language as tl
from triton.experimental.tle.agent.front import compile_agent


@triton.jit
def _pack(x, z, B: tl.constexpr, K: tl.constexpr, DESC: tl.constexpr):
    index = tl.arange(0, B)
    src = tle.dsa.load(x + index)
    scratch = tl.full((4 * B if DESC else 8 * B, ), 0.0, tl.float32)
    dst = tle.dsa.alloc([2 * K], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    raw.call("ascend_sort_1d_pack", src, scratch, DESC, K, 7, 0, out=tle.dsa.to_tensor(dst))
    # Deliberately read the original destination instead of the SSA result.
    tle.dsa.store(z + tl.arange(0, 2 * K), tle.dsa.to_tensor(dst))


@triton.jit
def _unpack(x, y, z, B: tl.constexpr):
    pos = tl.arange(0, B)
    src = tle.dsa.load(x + tl.arange(0, 2 * B))
    values, indices = raw.call("ascend_unpack_sort", src, B, out=[tl.zeros([B], tl.float32), tl.zeros([B], tl.int32)])
    tle.dsa.store(y + pos, values)
    tle.dsa.store(z + pos, indices)


@triton.jit
def _merge(x, y, z, B: tl.constexpr, N: tl.constexpr):
    i = tl.arange(0, B * 2)
    src = tle.dsa.load(x + i)
    items, consumed = raw.call(
        "ascend_merge_exhaust_sort4",
        src,
        N,
        0,
        8,
        16,
        24,
        8,
        8 if N == 4 else 0,
        8 if N > 1 else 0,
        8 if N == 4 else 0,
        out=[tl.zeros([B * 2], tl.float32), tl.zeros([4], tl.int32)],
    )
    tle.dsa.store(y + i, items)
    tle.dsa.store(z + tl.arange(0, 4), consumed)


def _pack_reference(x, idx):
    return torch.stack((x.view(torch.int32), idx.to(torch.int32)), dim=-1).flatten().view(torch.float32)


def _reference(kind, opts, seed):
    rng = torch.Generator().manual_seed(seed)
    n = opts["B"]
    data = torch.randint(-5, 6, (n, ), generator=rng).float()
    index = torch.randperm(n, generator=rng).int() + 17
    if kind == "pack":
        # Use nonzero repeated values and both NaN signs to exercise
        # the canonical key order without comparing floating-point NaNs.
        data[:4] = torch.tensor([float("inf"), -float("inf"), float("nan"), -float("nan")])
        if not opts["DESC"]:
            data = -data
        bits = data.view(torch.int32)
        keys = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
        perm = torch.argsort(keys, descending=True, stable=True)[:opts["K"]]
        return data if opts["DESC"] else -data, [_pack_reference(data[perm], perm + 7)]
    if kind == "unpack":
        return _pack_reference(data, index), [data, index]
    active = {1: [0], 2: [0, 2], 4: list(range(4))}[opts["N"]]
    data = torch.sort(data.view(4, 8), descending=True, dim=1).values.flatten()
    src = _pack_reference(data, index)
    cursor = torch.zeros(4, dtype=torch.int32)
    expected = torch.zeros_like(src)
    for p in range(n):
        front = {k: 8 * k + int(cursor[k]) for k in active}
        best = max(active, key=lambda k: data[front[k]].item())
        ix = front[best]
        expected[2 * p:2 * p + 2] = src[2 * ix:2 * ix + 2]
        cursor[best] += 1
        if cursor[best] == 8:
            break
    return src, [expected, cursor]


CASES = {
    "pack": (_pack, dict(B=32, K=32, DESC=True), [32, 64]),
    "pack_asc": (_pack, dict(B=32, K=16, DESC=False), [32, 32]),
    "unpack": (_unpack, dict(B=32), [64, 32, 32]),
    "merge_tail": (_merge, dict(B=32, N=1), [64, 64, 4]),
    "merge_gap": (_merge, dict(B=32, N=2), [64, 64, 4]),
    "merge_full": (_merge, dict(B=32, N=4), [64, 64, 4]),
}


def check(name, folder):
    kernel, opts, sizes = CASES[name]
    sig = {"x": "*fp32", "y": "*fp32", "z": "*i32"} if len(sizes) == 3 else {"x": "*fp32", "z": "*fp32"}
    launch = compile_agent(kernel, sig, opts, shapes=[(n, ) for n in sizes], blocks=1, folder=folder, scalars={})
    checks = []
    for seed in (17, 39, 210):
        source, expected = _reference(name.split("_")[0], opts, seed)
        cpu = []
        for i, value in enumerate([source] + expected):
            guard = torch.full((value.numel() + 128, ), -9, dtype=value.dtype)
            if i == 0:
                guard[64:-64].copy_(value)
            cpu.append(guard)
        storage = [t.npu() for t in cpu]
        launch.bind([storage[i][64:-64] for i in launch.argument_indices])()
        torch.npu.synchronize()
        for i, (result, target) in enumerate(zip(storage, cpu, strict=True)):
            if i:
                target[64:-64].copy_(expected[i - 1])
            torch.testing.assert_close(result.cpu().view(torch.int32), target.view(torch.int32), atol=0, rtol=0)
        checks.append(dict(case=name, seed=seed, guard=64, bits=True))
    return checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--select", nargs="+", choices=CASES, default=list(CASES))
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    results = []
    for case in args.select:
        results.extend(check(case, args.output / case))
        print(case, "ok")
        (args.output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
