"""Differential FP8 byte-ABI checks against the host tensor library."""

import json
from pathlib import Path
import sys

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
from triton.experimental.tle.agent.front import compile_agent


@triton.jit
def exchange(x, y, B: tl.constexpr):
    lane = tl.arange(0, B)
    value = tl.load(x + lane)
    tl.store(y + lane, value.to(y.dtype.element_ty))


def samples(dtype):
    """Include each finite midpoint and both neighboring float32 values."""
    codes = torch.arange(128, dtype=torch.int32).char().view(dtype).float()
    finite = codes[codes.isfinite()]
    mid = (finite[1:] + finite[:-1]) / 2
    mid = torch.cat((mid, torch.tensor([464., 61440.])))
    inf = torch.full_like(mid, float("inf"))
    specials = torch.tensor([0, float("nan"), float("inf"), 1.e-42, 3.e38])
    values = torch.cat((finite, mid, mid.nextafter(inf), mid.nextafter(-inf), specials))
    return torch.cat((values, -values))


def compare(x, reference, program, width):
    """Compare exact bytes, including signed zero. Permit NaN payload variation."""
    size = x.numel()
    result_type = reference.dtype
    widening = result_type == torch.float32
    x_storage = x.view(torch.int8) if widening else x
    padded = torch.nn.functional.pad(x_storage, (width, width + (-size % width)), value=42)
    dest = torch.full_like(padded, 73, dtype=torch.float32 if widening else torch.int8)
    src = padded.npu()
    dst = dest.npu()
    for k in range(width, size + width, width):
        args = [src[k:k + width].view(x.dtype), dst[k:k + width].view(result_type)]
        program.bind([args[i] for i in program.argument_indices])()
    torch.npu.synchronize()
    assert torch.equal(src.cpu().view(torch.int8), padded.view(torch.int8))
    out = dst.cpu()
    assert torch.equal(out[:width], dest[:width]) and torch.equal(out[-width:], dest[-width:])
    actual = out[width:width + size]
    if widening:
        torch.testing.assert_close(actual, reference, atol=0, rtol=0, equal_nan=True)
        assert torch.equal(actual.signbit(), reference.signbit())
    else:
        torch.testing.assert_close(actual, reference.view(torch.int8), atol=0, rtol=0)


def check(root, width=64):
    if torch.npu.device_count() != 1:
        raise ValueError("isolate one Ascend device")
    report = []
    for ty, dtype in (("fp8e4nv", torch.float8_e4m3fn), ("fp8e5", torch.float8_e5m2)):
        codes = torch.arange(-128, 128, dtype=torch.int32).char().view(dtype)
        for src, dst, x, out in (("fp32", ty, samples(dtype), dtype), (ty, "fp32", codes, torch.float32)):
            program = compile_agent(
                exchange,
                dict(x="*" + src, y="*" + dst),
                dict(B=width),
                shapes=[(width, )] * 2,
                blocks=1,
                folder=root / (src + "_" + dst),
                scalars={},
                stage_memory=True,
            )
            compare(x, x.to(out), program, width)
            report.append(dict(source=src, destination=dst, elements=x.numel(), width=width))
            (root / "results.json").write_text(json.dumps(report, indent=2))
            print(report[-1], flush=True)


if __name__ == "__main__":
    check(Path(sys.argv[1]))
