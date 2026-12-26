"""Exercise recoverable indexing faults on a single Ascend device."""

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
def indexed(x, index, z, B: tl.constexpr, OP: tl.constexpr):
    pos = tl.program_id(0) * B + tl.arange(0, B)
    key = tle.dsa.load(index + pos)
    if OP == "copy_read":
        tile = tle.dsa.alloc([B], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
        tle.dsa.copy(x + key, tile, [B])
        tl.store(z + pos, tle.dsa.to_tensor(tile))
    elif OP == "copy_write":
        tile = tle.dsa.to_buffer(tl.load(x + pos), tle.dsa.ascend.UB)
        tle.dsa.copy(tile, z + key, [B])
    elif OP == "word_read":
        p = (x + key).to(tl.pointer_type(tl.int32), bitcast=True)
        bits = tl.load(p)
        tl.store(z + pos, bits.to(tl.float32, bitcast=True))
    elif OP == "word_write":
        p = (z + key).to(tl.pointer_type(tl.int32), bitcast=True)
        value = tl.load(x + pos)
        tl.store(p, value.to(tl.int32, bitcast=True))
    elif OP == "cas":
        p = (z + key).to(tl.pointer_type(tl.int32), bitcast=True)
        value = tl.load(x + pos)
        tl.atomic_cas(p, tl.full((B, ), 0, tl.int32), value.to(tl.int32, bitcast=True))
    elif OP == "read":
        value = tle.dsa.load(x + key)
        tle.dsa.store(z + pos, value)
    elif OP == "write":
        value = tle.dsa.load(x + pos)
        tle.dsa.store(z + key, value)
    elif OP == "add":
        value = tle.dsa.load(x + pos)
        tl.atomic_add(z + key, value)
    else:
        value = tle.dsa.load(x + pos)
        tle.dsa.store(z + key, value)
        tle.dsa.store(z + key, value + 1)


def run(root):
    if torch.npu.device_count() != 1:
        raise ValueError("isolate a single Ascend device")
    records = []
    n = 16
    for op in ("read", "write", "add", "ordered", "copy_read", "copy_write", "word_read", "word_write", "cas"):
        program = compile_agent(
            indexed,
            dict(x="*fp32", index="*i32", z="*fp32"),
            dict(B=8, OP=op),
            shapes=[(n, )] * 3,
            blocks=2,
            folder=root / op,
            scalars={},
            checked_indices=True,
        )
        if not program.checked or program.blocks != 1:
            raise AssertionError("expected checked one-owner ABI")
        for seed in (57, 251):
            rng = torch.Generator().manual_seed(seed)
            for case in ("ok", "lower", "upper", "repeat", "cross"):
                args = [
                    torch.randint(-7, 7, (128 + n, ), generator=rng).to(dtype)
                    for dtype in (torch.float32, torch.int32, torch.float32)
                ]
                key = args[1][64:-64]
                key.copy_(torch.randperm(n, generator=rng))
                expected_error = None
                if case in ("lower", "upper"):
                    key[-1] = -1 if case == "lower" else n
                    expected_error = IndexError
                if case in ("repeat", "cross"):
                    key[-1] = key[-2] if case == "repeat" else key[0]
                    if op in ("write", "ordered", "copy_write", "word_write"):
                        expected_error = ValueError
                if op in ("word_read", "word_write", "cas"):
                    # Include signed zeros, subnormals, infinities and payloads.
                    words = [0, -2147483648, 1, -1, 0x7fc01234, 0x7f800000, -0x800000, 0x3f800000]
                    args[0][64:-64].view(torch.int32).copy_(torch.tensor(words * 2, dtype=torch.int32))
                    args[2][64:-64].view(torch.int32).copy_(torch.tensor([0, -2147483648] * 8, dtype=torch.int32))
                    if op == "cas":
                        # Colliding lanes all propose the same word. Across
                        # backends no order among simultaneous CAS is assumed.
                        args[0][64:-64].view(torch.int32).fill_(0x7fc01234)
                storage = [arg.npu() for arg in args]
                actual = [arg[64:-64] for arg in storage]
                x, z = args[0][64:-64], args[2][64:-64]
                launch = program.bind([actual[i] for i in program.argument_indices])
                try:
                    launch()
                except (IndexError, ValueError) as err:
                    if type(err) is not expected_error:
                        raise
                else:
                    if expected_error:
                        raise AssertionError(f"missing {expected_error} for {op}, {case}")
                    if op == "cas":
                        words = z.view(torch.int32)
                        for addr in key.tolist():
                            if words[addr] == 0:
                                words[addr] = 0x7fc01234
                    elif op in ("read", "copy_read", "word_read"):
                        z.copy_(x[key.long()])
                    elif op == "add":
                        z.scatter_add_(0, key.long(), x)
                    else:
                        z[key.long()] = x + 1 if op == "ordered" else x
                for device, expected in zip(storage, args, strict=True):
                    torch.testing.assert_close(device.cpu().view(torch.int32), expected.view(torch.int32), rtol=0,
                                               atol=0)
                records.append(
                    dict(op=op, seed=seed, case=case, guard=64,
                         error=expected_error.__name__ if expected_error else None))
                (root / "results.json").write_text(json.dumps(records, indent=2))
        print(op, len(records), "passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
