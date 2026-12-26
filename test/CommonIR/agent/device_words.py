"""Check all binary16 payloads in both directions, including non-canonical NaNs."""

import json
from pathlib import Path
import sys

import torch
import torch_npu  # noqa: F401
import triton
import triton.experimental.tle as tle
import triton.language as tl
from triton.experimental.tle.agent.front import compile_agent


@triton.jit
def exchange(x, z, B: tl.constexpr, TO_HALF: tl.constexpr):
    lane = tl.arange(0, B)
    value = tle.dsa.load(x + lane)
    if TO_HALF:
        y = value.to(tl.float16, bitcast=True)
    else:
        y = value.to(tl.int16, bitcast=True)
    tle.dsa.store(z + lane, y)


def check(root, width=256):
    if torch.npu.device_count() != 1:
        raise ValueError("isolate one Ascend device")
    fixture = torch.arange(-32768, 32768, dtype=torch.int32).short().view(-1, width)
    original = fixture.npu()
    report = []
    for enabled, (a, b) in enumerate((("*fp16", "*i16"), ("*i16", "*fp16"))):
        compiled = compile_agent(
            exchange,
            dict(x=a, z=b),
            dict(B=width, TO_HALF=bool(enabled)),
            shapes=[(width, )] * 2,
            blocks=1,
            folder=root / str(enabled),
            scalars={},
        )
        storage = torch.empty_like(original)
        src, dst = (original, storage.view(torch.float16)) if enabled else (original.view(torch.float16), storage)
        for i in range(fixture.shape[0]):
            compiled.bind([src[i], dst[i]])()
        torch.npu.synchronize()
        torch.testing.assert_close(storage.cpu(), fixture, atol=0, rtol=0)
        torch.testing.assert_close(original.cpu(), fixture, atol=0, rtol=0)
        report.append(dict(source=a, destination=b, words=fixture.numel(), width=width))
        (root / "results.json").write_text(json.dumps(report, indent=2))
        print(a, b, "passed", fixture.numel(), flush=True)


if __name__ == "__main__":
    check(Path(sys.argv[1]))
