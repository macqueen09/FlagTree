"""Exercise tuple operands across real Ascend JIT function boundaries."""

import argparse
import json
from pathlib import Path

import triton
import triton.experimental.tle as tle
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.experimental.tle.agent.front import compile_agent, compile_module
from triton.experimental.tle.agent.reader import capture


@triton.jit
def _pair(inputs, index, scale: tl.constexpr):
    return tle.dsa.load(inputs[0] + index) * scale + tle.dsa.load(inputs[1] + index)


@triton.jit
def _nested(groups, index, scales):
    return _pair(groups[0], index, scales[0]) - _pair(groups[1], index, scales[1])


@triton.jit
def apply_pairs(x, y, z, out, BLOCK: tl.constexpr):
    index = tl.arange(0, BLOCK)
    value = _nested(((x, y), (z, x)), index, (2, 4))
    tle.dsa.store(out + index, value)


SIGNATURE = dict(x="*fp32", y="*fp32", z="*fp32", out="*fp32")


def offline():
    module = compile_module(apply_pairs, SIGNATURE, dict(BLOCK=16), target=GPUTarget("npu", "Ascend910B4-1", 0),
                            stage_memory=True, agent_intrinsics=True)
    graph = capture(module)
    assert len(graph["args"]) == 4
    assert any(op["name"] == "tt.store" for op in graph["ops"])
    print(graph["source_sha256"])


def device(root):
    import torch
    import torch_npu  # noqa: F401

    if torch.npu.device_count() != 1:
        raise ValueError("isolate a single device")
    launch = compile_agent(apply_pairs, SIGNATURE, dict(BLOCK=16), shapes=[(16, )] * 4, blocks=1, folder=root / "pair",
                           scalars={}, stage_memory=True)
    results = []
    for seed in (101, 102, 103, 104):
        rng = torch.Generator().manual_seed(seed)
        source = [torch.randint(-32, 33, (144, ), generator=rng).float() for _ in range(4)]
        storage = [x.npu() for x in source]
        launch.bind([storage[i][64:80] for i in launch.argument_indices])()
        x, y, z, out = (v[64:80] for v in source)
        out.copy_(x + y - 4 * z)
        for actual, expected in zip(storage, source, strict=True):
            torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        results.append(dict(seed=seed, guard=64, elements=16, phase="passed"))
    (root / "results.json").write_text(json.dumps(results))
    print("Tuple tests passed", len(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device-output", type=Path)
    args = parser.parse_args()
    offline()
    if args.device_output:
        device(args.device_output)
