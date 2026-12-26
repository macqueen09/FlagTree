"""Device contracts for software implementations of selected Ascend TLE primitives."""

import argparse
import json
from pathlib import Path

import triton
import triton.experimental.tle as tle
import triton.experimental.tle.language as tile
import triton.language as tl
import triton.language.extra.cann.extension as al


@triton.jit
def _assertion(x, out):
    pos = tl.arange(0, 32)
    data = tle.dsa.load(x + pos)
    tle.dsa.store(out + pos, data + 1)
    bad = tl.max((data < 0).to(tl.int32), 0)
    tl.inline_asm_elementwise(
        "{ .reg .pred p; setp.ne.b32 p, $1, 0; @p trap; mov.u32 $0, 0; }",
        constraints="=r,r",
        args=[bad],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _scan(x, y, total, REVERSE: tl.constexpr):
    pos = tl.arange(0, 16)
    source = tile.load(x + pos, is_async=True)
    with tle.scope(core_mode="vector"):
        result, end = tile.cumsum(source, 0, reverse=REVERSE, dtype=tl.int32)
    lo = tile.extract_tile(result, index=[0], tile_shape=[8])
    hi = tile.extract_tile(result, index=[1], tile_shape=[8])
    tle.dsa.store(y + tl.arange(0, 8), lo)
    tle.dsa.store(y + 8 + tl.arange(0, 8), hi)
    tle.dsa.store(total, end)


@triton.jit
def _int_gather(x, index, out):
    i = tl.arange(0, 16)
    data = tle.dsa.load(x + i)
    j = tle.dsa.load(index + i)
    tle.dsa.store(out + i, tl.gather(data, j, 0))


@triton.jit
def _pick(x, y, out):
    pid = tl.program_id(0)
    offset = tl.arange(0, 16)
    selected = tl.where(pid == 0, x, y)
    size = tl.where(pid == 0, 9, 16)
    data = tle.dsa.load(selected + offset, offset < size, 31)
    tle.dsa.store(out + pid * 16 + offset, data)


@triton.jit
def _sparse(x, index, out):
    i = tl.arange(0, 32)
    loc = tle.dsa.load(index + i)
    values = tle.dsa.ascend.raw(
        "__builtin_gather_load",
        x,
        loc,
        bound=24,
        dim=0,
        src_stride=(1, ),
        index_shape=(32, ),
        offsets=(0, ),
        out=tl.full((32, ), -17, tl.float32),
    )
    tle.dsa.store(out + i, values)


@triton.jit
def _diagonal(x, out):
    result = tle.dsa.ascend.raw(
        "flag_gems_diagonal_copy_strided_dma",
        x,
        tl.full((), 5, tl.int64),
        tl.full((), 3, tl.int64),
        tl.full((), 16, tl.int64),
        tl.full((), 2, tl.int64),
        out=tl.full((8, 8), 0, tl.float32),
    )
    flat = tl.reshape(result, (64, ))
    tle.dsa.store(out + tl.arange(0, 64), flat)


@triton.jit
def _ordered(x, ids, keys, out, MERGE: tl.constexpr):
    i = tl.arange(0, 64)
    v = tle.dsa.load(x + i)
    labels = tle.dsa.load(ids + i).to(tl.uint32, bitcast=True)
    pairs = al.custom("sort32", v, labels, 2, out=tl.full((128, ), 0, tl.float32))
    if MERGE:
        pairs = al.custom("mrgsort", pairs, 0, 32, 0, 0, 32, 32, 0, 0, False, 3, 1, out=tl.full((128, ), 0, tl.float32))
    values, tags = tl.split(tl.reshape(pairs, (64, 2)))
    tle.dsa.store(keys + i, values)
    tle.dsa.store(out + i, tags.to(tl.int32, bitcast=True))


@triton.jit
def _masked(x, y, cut, bits, out, n, MODE: tl.constexpr):
    i = tl.arange(0, 32)
    v = tle.dsa.load(x + i)
    payload = tle.dsa.load(y + i).to(tl.float16, bitcast=True)
    threshold = tle.dsa.load(cut)
    mask = al.custom("compare_scalar", v, threshold, MODE, 32, out=tl.full((2, ), 0, tl.uint16))
    packed, count = al.custom("gather_mask_custom_pattern", payload, mask, True, 32, 1, 1, 8, 1,
                              out=[tl.full((32, ), 0, tl.float16),
                                   tl.full((1, ), 0, tl.int64)])
    tle.dsa.store(bits + tl.arange(0, 2), mask.to(tl.int16, bitcast=True))
    tle.dsa.store(out + i, packed.to(tl.int16, bitcast=True))
    tle.dsa.store(n, tl.max(count, 0))


@triton.jit
def _device_check(x, out, STATUS_ONLY: tl.constexpr):
    lane = tl.arange(0, 32)
    values = tl.load(x + lane)
    if not STATUS_ONLY:
        tl.store(out + lane, values + 1)
    tl.device_assert(values >= 0, "negative input", mask=lane != 0)


@triton.jit
def _fixup(x, out, AXIS: tl.constexpr):
    pid = tl.program_id(AXIS)
    if pid > 0:
        lane = tl.arange(0, 8)
        change = tle.dsa.load(x + pid - 1)
        vle = tle.dsa.load(out + pid * 8 + lane)
        tle.dsa.store(out + pid * 8 + lane, vle + change)


def cases():
    yield _scan, dict(x="*i32", y="*i32", total="*i32"), dict(REVERSE=False), [16, 16, 1]
    yield _scan, dict(x="*i32", y="*i32", total="*i32"), dict(REVERSE=True), [16, 16, 1]
    yield _assertion, dict(x="*i32", out="*i32"), {}, [32, 32]
    yield _int_gather, dict(x="*i64", index="*i32", out="*i64"), {}, [16, 16, 16]
    yield _sparse, dict(x="*fp32", index="*i32", out="*fp32"), {}, [24, 32, 32]
    yield _diagonal, dict(x="*fp32", out="*fp32"), {}, [32, 64]
    for mode in (1, 2, 4):
        yield (_masked, dict(x="*fp16", y="*i16", cut="*fp32", bits="*i16", out="*i16",
                             n="*i64"), dict(MODE=mode), [32, 32, 1, 2, 32, 1])
    for merge in (False, True):
        yield (_ordered, dict(x="*fp32", ids="*i32", keys="*fp32", out="*i32"), dict(MERGE=merge), [64] * 4)
    yield _pick, dict(x="*i32", y="*i32", out="*i32"), {}, [9, 16, 32]
    for axis in range(3):
        yield _fixup, dict(x="*i32", out="*i32"), dict(AXIS=axis), [2, 24]
    yield _device_check, dict(x="*i32", out="*i32"), dict(STATUS_ONLY=False), [32, 32]
    yield _device_check, dict(x="*i32", out="*i32"), dict(STATUS_ONLY=True), [32, 32]


def reference(torch, name, cfg, seed):
    generator = torch.Generator().manual_seed(seed)

    def rand(n, a=-5, b=6):
        return torch.randint(a, b, (n, ), generator=generator, dtype=torch.int32)

    if name == "_fixup":
        x = rand(2)
        y = torch.full((3, 8), 13, dtype=torch.int32)
        y[1:] += x[:, None]
        return [x], [y.flatten()]
    if name == "_scan":
        x = rand(16)
        y = x.flip(0) if cfg["REVERSE"] else x
        z = y.cumsum(0).int() - y
        return [x], [z.flip(0) if cfg["REVERSE"] else z, x.sum().int().view(1)]
    if name in ("_assertion", "_device_check"):
        x = rand(32, 0, 100)
        if name == "_device_check":
            x[0] = -11
        if seed % 2:
            x[-1] = -1
        return [x], [torch.full_like(x, 13) if cfg.get("STATUS_ONLY") else x + 1]
    if name == "_int_gather":
        x, idx = (rand(16).long() << 55) + rand(16).long(), rand(16, 0, 16)
        return [x, idx], [x[idx.long()]]
    if name == "_pick":
        x, y = rand(9), rand(16)
        return [x, y], [torch.cat((x, torch.full((7, ), 31, dtype=torch.int32), y))]
    if name == "_sparse":
        x, idx = rand(24).float(), rand(32, -12, 36)
        return [x, idx], [torch.where((idx >= 0) & (idx < 24), x[idx.long().clamp(0, 23)], -17)]
    if name == "_diagonal":
        x = rand(32).float()
        z = torch.zeros(64)
        z[:48:8] = x[[0, 5, 10, 16, 21, 26]]
        return [x], [z]
    if name == "_masked":
        x = rand(32).half()
        y = rand(32, -32768, 32768).short()
        y[:4] = torch.tensor([-1, -32768, 0x7C01, 0x7FFF], dtype=torch.int16)
        x[:4] = 0.0
        cut = torch.tensor([{0: 0.0, 1: -10.0, 2: 10.0}[seed % 3]])
        pick = {1: x > cut, 2: x == cut, 4: x >= cut}[cfg["MODE"]]
        n = int(pick.sum())
        z = torch.zeros_like(y)
        z[:n] = y[pick]
        mask = (pick.view(2, 16).int() << torch.arange(16)).sum(1).short()
        return [x, y, cut], [mask, z, torch.tensor([n])]
    size = 64 if cfg["MERGE"] else 32
    x = rand(64).float().view(-1, size)
    ids = rand(64, -(1 << 31), (1 << 31) - 1)
    ids[:4] = torch.tensor([0x7FC01234, -1, 0x7F800000, -2147483648], dtype=torch.int32)
    order = torch.argsort(x, dim=1, descending=True, stable=True)
    return [x.flatten(), ids], [x.gather(1, order).flatten(), ids.view_as(x).gather(1, order).flatten()]


def run(args):
    import torch
    import torch_npu  # noqa: F401
    from triton.experimental.tle.agent.front import compile_agent

    if torch.npu.device_count() != 1:
        raise RuntimeError("isolate a single NPU")
    results = []
    for i, (kernel, sig, consts, lengths) in enumerate(cases()):
        if args.select and i not in args.select:
            continue
        name = kernel.__name__
        grid = 2 if name == "_pick" else 1
        if name == "_fixup":
            grid = tuple(3 if d == consts["AXIS"] else 1 for d in range(3))
        job = compile_agent(kernel, sig, consts, shapes=[(n, ) for n in lengths], blocks=grid,
                            folder=args.output / str(i), scalars={}, checked_indices=True, stage_memory=True)
        for seed in (120, 121, 122, 123):
            inputs, expected = reference(torch, name, consts, seed)
            trap = name in ("_assertion", "_device_check") and seed % 2
            buffers = [*inputs, *(torch.full_like(x, 13) for x in expected)]
            host = [torch.full((n + 128, ), 42, dtype=t.dtype) for t, n in zip(buffers, lengths, strict=True)]
            for p, t in zip(host, buffers, strict=True):
                p[64:-64].copy_(t)
            actual = [t.npu() for t in host]
            try:
                job.bind([actual[k][64:-64] for k in job.argument_indices])()
            except IndexError as exc:
                if not trap or "conditional device trap" not in str(exc):
                    raise
            else:
                if trap:
                    raise AssertionError("missing conditional trap")
                for p, t in zip(host[len(inputs):], expected, strict=True):
                    p[64:-64].copy_(t)
            for want, got in zip(host, actual, strict=True):
                torch.testing.assert_close(got.cpu(), want, atol=0, rtol=0)
            results.append(dict(i=i, op=name, constants=consts, seed=seed, trap=bool(trap), guard=64))
            (args.output / "results.json").write_text(json.dumps(results, indent=2))
        print(name, consts, len(results), "passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--select", nargs="+", type=int)
    run(parser.parse_args())
