"""Test wide integer conversions against exact integer rounding on one Ascend NPU."""

import argparse
import json
from pathlib import Path
import random

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
from triton.experimental.tle.agent.front import compile_agent


@triton.jit
def convert(x, y, SRC: tl.constexpr, DST: tl.constexpr, N: tl.constexpr):
    lane = tl.arange(0, N)
    value = tl.load(x + lane).to(SRC, bitcast=True)
    tl.store(y + lane, value.to(DST))


def reference(x, precision):
    drop = max(0, abs(x).bit_length() - precision)
    scale = 1 << drop
    q, r = divmod(abs(x), scale)
    if 2 * r > scale or (2 * r == scale and q % 2):
        q += 1
    return float((-q if x < 0 else q) * scale)


def vectors(width, precision, n):
    limit = 1 << width
    rng = random.Random(517)
    values = [0, 1, -1, 5876976011617997899, -(limit >> 1), (limit >> 1) - 1, 65519, 65520]
    for exponent in range(precision, width):
        half = 1 << (exponent - precision)
        for delta in (-1, 0, 1):
            for bit in (1, 3):
                value = (1 << exponent) + half * bit + delta
                values.extend((value, -value))
    values.extend(rng.getrandbits(width) for _ in range(n + (-len(values)) % n))
    for start in range(0, len(values), n):
        yield [(x + limit // 2) % limit - limit // 2 for x in values[start:start + n]]


def run(root):
    if torch.npu.device_count() != 1:
        raise RuntimeError("isolate a single Ascend device")
    records = []
    n = 128
    for unsigned, width in [(True, 32), (False, 64), (True, 64), (False, 32)]:
        for dst, dtype, precision in [("fp32", torch.float32, 24), ("bf16", torch.bfloat16, 8),
                                      ("fp16", torch.float16, 11)]:
            src = ("uint" if unsigned else "int") + str(width)
            folder = root / f"{src}_{dst}"
            program = compile_agent(convert, {"x": f"*i{width}", "y": "*" + dst},
                                    dict(SRC=getattr(tl, src), DST=getattr(tl,
                                                                           str(dtype).split(".")[-1]), N=n),
                                    shapes=[(n, )] * 2, blocks=1, folder=folder, scalars={}, stage_memory=True)
            for j, values in enumerate(vectors(width, precision, n)):
                x = torch.full((n + 128, ), -41, dtype=getattr(torch, f"int{width}"))
                x[64:-64].copy_(torch.tensor(values, dtype=x.dtype))
                want = torch.full((n + 128, ), -61, dtype=dtype)
                device = [x.npu(), want.npu()]
                inputs = [v % (1 << width) for v in values] if unsigned else values
                data = [reference(v, precision) for v in inputs]
                want[64:-64].copy_(torch.tensor(data, dtype=torch.float32).to(dtype))
                program.bind([device[i][64:-64] for i in program.argument_indices])()
                torch.npu.synchronize()
                torch.testing.assert_close(device[0].cpu(), x, atol=0, rtol=0)
                got = device[1].cpu()
                torch.testing.assert_close(got, want, atol=0, rtol=0)
                records.append(
                    dict(phase="passed", source=src, destination=dst, case=j, lanes=n, guard=64, arch=program.arch))
                (root / "results.json").write_text(json.dumps(records, indent=2))
            print(src, dst, len(records), "passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
