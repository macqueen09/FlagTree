"""Compare the opt-in Ascend tensor power and atan lowerings on a single card."""

import argparse
import json
import math
from pathlib import Path

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
from triton.experimental.tle.agent.front import compile_agent


@triton.jit
def power(x, y, out, N: tl.constexpr):
    lane = tl.arange(0, N)
    a = tl.load(x + lane)
    b = tl.load(y + lane)
    tl.store(out + lane, a**b)


@triton.jit
def arcsine(x, out, N: tl.constexpr):
    lane = tl.arange(0, N)
    a = tl.load(x + lane)
    tl.store(out + lane, tl.extra.libdevice.atan(a / tl.sqrt(1.0 - a * a)))


def reference(value, exponent):
    if not value and exponent < 0:
        return math.copysign(math.inf, value if exponent % 2 == 1 else 1.0)
    try:
        return math.pow(value, exponent)
    except ValueError:
        return math.nan


def cases():
    integers = [-1., -1., -1., 1., 2., -2., -2., 0., -0., -0., 0., .5, 3., -1., -.5, 1.5]
    powers = [2**24 + 1, -(2**24 + 1), -(2**31), 2**31 - 1, -3, 3, 2, 0, 3, -3, -4, -10, 2, 2**31 - 1, -3, 4]
    fractions = [-2., -2., -1., 4., 4., 0., 1., .25, .25, 1.5, .5, 2., -3., -8., -1., 16.]
    exponents = [.5, -3., .5, .5, -.5, 0., 4., .5, 1.5, -2., 2.5, 3.5, 3., 2., -2., .25]
    angles = [-1., -.999, -.9, -.7, -.5, -.01, -0., 0., .001, .1, .4, .5, .6, .8, .999, 1.]
    for tag, values, exps, dtype in [
        ("signed", integers, powers, torch.int32),
        ("fractional", fractions, exponents, torch.float32),
    ]:
        x = torch.tensor(values, dtype=torch.float32)
        y = torch.tensor(exps, dtype=dtype)
        want = torch.tensor([reference(a, b) for a, b in zip(x.tolist(), y.tolist())], dtype=torch.float32)
        yield tag, power, [x, y], want
    x = torch.tensor(angles, dtype=torch.float32)
    yield "atan", arcsine, [x], torch.asin(x)


def run(root):
    if torch.npu.device_count() != 1:
        raise RuntimeError("isolate a single Ascend device")
    results = []
    for tag, fn, inputs, expected in cases():
        n = len(expected)
        signature = {"x": "*fp32"}
        if fn is power:
            signature["y"] = "*i32" if tag == "signed" else "*fp32"
        signature["out"] = "*fp32"
        artifact = compile_agent(fn, signature, dict(N=n), shapes=[(n, )] * len(signature), blocks=1, folder=root / tag,
                                 scalars={}, stage_memory=True)
        for shift in (0, 5):
            tensors = []
            for x in [*inputs, expected]:
                raw = torch.full((n + 128, ), -61, dtype=x.dtype)
                raw[64:-64].copy_(x.roll(shift))
                tensors.append(raw)
            device = [a.npu() for a in tensors[:-1]] + [torch.full_like(tensors[-1], -17).npu()]
            # Match the guard words exactly on both sides of the output.
            tensors[-1][:64] = -17
            tensors[-1][-64:] = -17
            artifact.bind([device[j][64:-64] for j in artifact.argument_indices])()
            torch.npu.synchronize()
            for got, want in zip(device[:-1], tensors[:-1]):
                torch.testing.assert_close(got.cpu(), want, atol=0, rtol=0)
            got, want = device[-1].cpu(), tensors[-1]
            torch.testing.assert_close(got[:64], want[:64], atol=0, rtol=0)
            torch.testing.assert_close(got[-64:], want[-64:], atol=0, rtol=0)
            torch.testing.assert_close(got, want, equal_nan=True, atol=3e-6, rtol=3e-5)
            if tag == "signed":
                zero = want == 0
                torch.testing.assert_close(torch.signbit(got[zero]), torch.signbit(want[zero]))
            results.append(dict(phase="passed", case=tag, shift=shift, lanes=n, guard=64, arch=artifact.arch))
            (root / "results.json").write_text(json.dumps(results, indent=2))
            print(tag, shift, "passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
