"""Check unsigned divide/remainder across the sign boundary on one Ascend NPU."""

import argparse
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
from triton.experimental.tle.agent.front import compile_agent


@triton.jit
def words(x, y, q, r, U: tl.constexpr, N: tl.constexpr):
    lane = tl.arange(0, N)
    a = tl.load(x + lane).to(U, bitcast=True)
    b = tl.load(y + lane).to(U, bitcast=True)
    tl.store(q + lane, a // b)
    tl.store(r + lane, a % b)


def cases(width):
    limit = 1 << width
    sign = limit >> 1
    values = [0, 1, -1, -sign, -sign + 1, sign - 1, -2, 3]
    divisors = [3, 2, 1, -1, sign - 1, -sign, -3, 11]
    for offset in range(8):
        shifted = divisors[offset:] + divisors[:offset]
        reference = [divmod(a % limit, b % limit) for a, b in zip(values, shifted)]
        columns = [[(pair[j] + sign) % limit - sign for pair in reference] for j in (0, 1)]
        yield values, shifted, *columns


def run(root):
    if torch.npu.device_count() != 1:
        raise RuntimeError("isolate a single Ascend NPU")
    records = []
    for width in (8, 16, 32, 64):
        folder = root / f"i{width}"
        program = compile_agent(words, {k: f"*i{width}"
                                        for k in ("x", "y", "q", "r")}, dict(U=getattr(tl, f"uint{width}"), N=8),
                                shapes=[(8, )] * 4, blocks=1, folder=folder, scalars={}, stage_memory=True)
        dtype = getattr(torch, f"int{width}")
        for k, case in enumerate(cases(width)):
            buffers = [torch.full((136, ), -61, dtype=dtype) for _ in case]
            for t, values in zip(buffers[:2], case[:2]):
                t[64:-64].copy_(torch.tensor(values, dtype=dtype))
            device = [t.npu() for t in buffers]
            for t, values in zip(buffers[2:], case[2:]):
                t[64:-64].copy_(torch.tensor(values, dtype=dtype))
            program.bind([device[j][64:-64] for j in program.argument_indices])()
            torch.npu.synchronize()
            for got, expected in zip(device, buffers):
                torch.testing.assert_close(got.cpu(), expected, atol=0, rtol=0)
            records.append(dict(phase="passed", width=width, case=k, lanes=8, guard=64, arch=program.arch))
            (root / "results.json").write_text(json.dumps(records, indent=2))
        print(width, len(records), "passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
