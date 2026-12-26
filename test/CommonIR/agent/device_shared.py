"""Exercise CTA-private integer updates on a single isolated NPU."""
import argparse
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton.experimental.tle.agent.front import compile_agent


@triton.jit
def update(initial, index, value, previous, out, ATOMIC: tl.constexpr):
    p = tl.program_id(0)
    buf = tle.gpu.alloc((4, ), dtype=tl.int32, layout=None, scope=tle.gpu.smem, nv_mma_shared_layout=False)
    lane = tl.arange(0, 4)
    ptr = tle.gpu.local_ptr(buf, (lane, ))
    tl.store(ptr, tl.load(initial + p * 4 + lane))
    slot = tl.load(index + p * 4 + lane)
    address = tle.gpu.local_ptr(buf, (slot, ))
    delta = tl.load(value + p * 4 + lane)
    enabled = lane < 3
    if ATOMIC:
        old = tl.atomic_add(address, delta, mask=enabled, sem="relaxed", scope="cta")
    else:
        old = tl.load(address, mask=enabled, other=0)
        tl.store(address, delta, mask=enabled)
    tl.store(previous + p * 4 + lane, old, mask=enabled)
    tl.store(out + p * 4 + lane, tl.load(ptr))


def run(folder):
    if torch.npu.device_count() != 1:
        raise ValueError("isolate one NPU")
    results = []
    for atomic in (True, False):
        sig = dict.fromkeys(("initial", "index", "value", "previous", "out"), "*i32")
        program = compile_agent(update, sig, dict(ATOMIC=atomic), shapes=[(8, )] * 5, blocks=2,
                                folder=folder / str(atomic), stage_memory=True, scalars={}, checked_indices=True)
        if not program.checked:
            raise AssertionError("missing bounds status")
        for coords in ((3, 2, 1, 5), (2, 2, 2, -1), (0, 2, -1, 0), (0, 1, 4, 0)):
            expected = "success"
            if min(coords[:3]) < 0 or max(coords[:3]) >= 4:
                expected = "bounds"
            elif not atomic and len(set(coords[:3])) < 3:
                expected = "conflict"
            values = [[1, -5, 2**31 - 1, 17, -2, 9, -2**31, 45],
                      list(coords) + [2, 3, 1, 7], [1, -1, 3, 22, -1, -4, 1, 2], [-70] * 8, [-51] * 8]
            refs = [torch.tensor([-91] * 64 + v + [-91] * 64, dtype=torch.int32) for v in values]
            dev = [a.npu() for a in refs]
            try:
                program.bind([dev[i][64:-64] for i in program.argument_indices])()
            except IndexError as error:
                if expected != "bounds" or "outside tensor" not in str(error):
                    raise
            except ValueError as error:
                if expected != "conflict" or "conflicting" not in str(error):
                    raise
            else:
                if expected != "success":
                    raise AssertionError("invalid CTA store was accepted")
                refs[4][64:-64] = refs[0][64:-64]
                for p in range(2):
                    for j in range(3):
                        i = 64 + p * 4 + j
                        k = 64 + p * 4 + int(refs[1][i])
                        refs[3][i] = refs[4][k]
                        refs[4][k] = refs[4][k] + refs[2][i] if atomic else refs[2][i]
            for got, ref in zip(dev, refs, strict=True):
                torch.testing.assert_close(got.cpu(), ref, atol=0, rtol=0)
            row = dict(atomic=atomic, indices=coords, expected=expected, programs=2, guard=64)
            results.append(row)
            print(row, flush=True)
            (folder / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
