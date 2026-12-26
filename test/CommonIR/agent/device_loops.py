"""Check dynamic SCF loop results and recoverable overflow on a single NPU."""
import argparse
from pathlib import Path
import json

import torch
import torch_npu  # noqa: F401
import triton
import triton.experimental.tle as tle
from triton.experimental.tle.agent.front import compile_agent
from triton.experimental.tle.agent.runtime import LoopLimitExceeded


@triton.jit
def accumulate(x, count, y, z, WHILE: triton.language.constexpr):
    end = tle.dsa.load(count)
    total = 0.0
    if WHILE:
        left = end
        step = 0
        while left > 0:
            value = tle.dsa.load(x + step)
            total = total + value
            tle.dsa.store(y + step, total)
            left = left >> 1
            step += 1
    else:
        for step in range(0, end):
            value = tle.dsa.load(x + step)
            total = total + value
            tle.dsa.store(y + step, total)
    tle.dsa.store(z, total)


def run(root):
    if torch.npu.device_count() != 1:
        raise ValueError("isolate a single device")
    cases = []
    limit = 4
    for use_while in (False, True):
        program = compile_agent(
            accumulate,
            dict(x="*fp32", count="*i32", y="*fp32", z="*fp32"),
            dict(WHILE=use_while),
            shapes=[(limit, ), (1, ), (limit, ), (1, )],
            blocks=1,
            folder=root / str(use_while),
            scalars={},
            checked_indices=True,
            dynamic_iterations={"for": 1, "while": limit} if use_while else {"for": limit, "while": 1},
        )
        if not program.checked:
            raise AssertionError("expected a device trip check")
        for count in (0, 1, 3, 7, 8, 15, 16) if use_while else (0, 1, 3, 4, 5, 77):
            n = count.bit_length() if use_while else count
            source = [
                torch.tensor([3.0, -2.0, 0.5, 11.0]),
                torch.tensor([count], dtype=torch.int32),
                torch.arange(4.0) + 200,
                torch.tensor([-20.0])
            ]
            guarded = [torch.full((128 + x.numel(), ), 18, dtype=x.dtype) for x in source]
            for buffer, value in zip(guarded, source, strict=True):
                buffer[64:-64].copy_(value)
            actual = [x.npu() for x in guarded]
            try:
                program.bind([actual[i][64:-64] for i in program.argument_indices])()
            except LoopLimitExceeded:
                if n <= limit:
                    raise
            else:
                if n > limit:
                    raise AssertionError("the output was silently truncated")
                guarded[2][64:64 + n].copy_(torch.cumsum(source[0][:n], 0))
                guarded[3][64] = source[0][:n].sum()
            for got, ref in zip(actual, guarded, strict=True):
                torch.testing.assert_close(got.cpu(), ref, atol=0, rtol=0)
            cases.append(dict(use_while=use_while, input=count, steps=n, limit=limit, rejected=n > limit, guard=64))
            (root / "results.json").write_text(json.dumps(cases, indent=2))
        print(use_while, len(cases), "passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
