"""Test descriptor bounds and requested copy bounds independently on Ascend."""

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
def _edge(x, y, z, count, START: tl.constexpr, STEP: tl.constexpr, LENGTH: tl.constexpr):
    tile = tle.dsa.alloc([16], tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    view = tl.make_block_ptr(x, (LENGTH, ), (STEP, ), (START - 1, ), (16, ), (0, ))
    view = tl.advance(view, (1, ))
    tle.dsa.copy(view, tile, [count])
    value = tle.dsa.to_tensor(tile, writable=False)
    tl.store(y + tl.arange(0, 16), value)
    view = tl.make_block_ptr(z, (LENGTH, ), (STEP, ), (START, ), (16, ), (0, ))
    tle.dsa.copy(tile, view, [count])


@triton.jit
def _plane(x, y, z, rows, cols):
    tile = tle.dsa.alloc([4, 8], tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    view = tl.make_block_ptr(x, (7, 9), (16, 1), (4, 3), (4, 8), (1, 0))
    tle.dsa.copy(view, tile, [rows, cols])
    value = tle.dsa.to_tensor(tile, writable=False)
    offset = tl.arange(0, 4)[:, None] * 8 + tl.arange(0, 8)[None, :]
    tl.store(y + offset, value)
    view = tl.make_block_ptr(z, (7, 9), (16, 1), (4, 3), (4, 8), (1, 0))
    tle.dsa.copy(tile, view, [rows, cols])


def cases():
    for start, step, size, count in ((2, 2, 32, 13), (4, 1, 12, 15), (-2, 1, 22, 14)):
        yield "_edge", dict(START=start, STEP=step, LENGTH=size), dict(count=count)
    for rows, cols in ((2, 7), (4, 5)):
        yield "_plane", {}, dict(rows=rows, cols=cols)


def run(root):
    if torch.npu.device_count() != 1:
        raise ValueError("isolate a single Ascend device")
    results = []
    for index, (symbol, cfg, scalars) in enumerate(cases()):
        plane = symbol == "_plane"
        n = 32 if plane else 16
        sig = dict(x="*fp32", y="*fp32", z="*fp32", **dict.fromkeys(scalars, "i32"))
        program = compile_agent(globals()[symbol], sig, cfg, shapes=[(128, ), (n, ),
                                                                     (128, )], blocks=1, folder=root / str(index),
                                stage_memory=True, scalars=dict(enumerate(scalars.values(), 3)), checked_indices=True)
        for seed in (14, 271, 4096):
            rng = torch.Generator().manual_seed(seed)
            host = [torch.randint(3, 98, (128 + k, ), generator=rng).float() for k in (128, n, 128)]
            device = [t.npu() for t in host]
            x, y, z = (t[64:-64] for t in host)
            y.zero_()
            for i in range(n):
                if plane:
                    row, col = divmod(i, 8)
                    valid = row < min(3, scalars["rows"]) and col < min(6, scalars["cols"])
                    p = (row + 4) * 16 + col + 3
                else:
                    pos = i + cfg["START"]
                    valid = i < scalars["count"] and 0 <= pos < cfg["LENGTH"]
                    p = pos * cfg["STEP"]
                if valid:
                    y[i] = x[p]
                    z[p] = x[p]
            program.bind([device[i][64:-64] for i in program.argument_indices])()
            for got, want in zip(device, host, strict=True):
                torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)
            results.append(dict(seed=seed, cfg=cfg, extents=scalars, name=symbol, guard=64, phase="passed"))
            (root / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(symbol, cfg, scalars, "passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
