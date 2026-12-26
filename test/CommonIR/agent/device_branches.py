"""Data-dependent early return, nested writes and live tensor results."""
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
def branch(x, flag, y, z, B: tl.constexpr, EARLY: tl.constexpr):
    i = tl.arange(0, B)
    v = tle.dsa.load(x + i)
    f = tle.dsa.load(flag)
    if EARLY:
        if f == 0:
            return
        tle.dsa.store(y + i, v + 1.0)
        tle.dsa.store(z + i, v - 2.0, i < 19)
    else:
        if f > 0:
            value = v * 2.0
            tle.dsa.store(y + i, value)
            if f == 2:
                tle.dsa.store(y + i, v + 7.0, i < 7)
        else:
            value = v + 15.0
            tle.dsa.store(y + i, value, i >= 12)
        tle.dsa.store(z + i, value - 3.0)


def run(root):
    if torch.npu.device_count() != 1:
        raise ValueError("isolate a single device")
    results = []
    for early in (True, False):
        sig = dict(x="*fp32", flag="*i32", y="*fp32", z="*fp32")
        launch = compile_agent(branch, sig, dict(B=32, EARLY=early), shapes=[(32, ), (1, ), (32, ), (32, )], blocks=1,
                               folder=root / str(early), scalars={})
        for flag in (-1, 0, 1, 2):
            rng = torch.Generator().manual_seed(715 + flag)
            x, y, z = [torch.randint(-20, 20, (160, ), generator=rng).float() for _ in range(3)]
            source = [x, torch.tensor([flag], dtype=torch.int32), y, z]
            storage = [arg.npu() for arg in source]
            view = [v[64:-64] if v.numel() > 1 else v for v in storage]
            launch.bind([view[i] for i in launch.argument_indices])()
            x, y, z = (v[64:-64] for v in (x, y, z))
            if early:
                if flag:
                    y.copy_(x + 1.0)
                    z[:19].copy_(x[:19] - 2.0)
            else:
                value = x * 2 if flag > 0 else x + 15
                z.copy_(value - 3)
                if flag > 0:
                    y.copy_(value)
                    if flag == 2:
                        y[:7].copy_(x[:7] + 7)
                else:
                    y[12:].copy_(value[12:])
            for actual, expected in zip(storage, source, strict=True):
                torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
            results.append(dict(early=early, flag=flag, guard=64))
            (root / "results.json").write_text(json.dumps(results, indent=2))
        print(early, "passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
