"""Verify checked, aligned indirect gathers, stores and atomic updates on one NPU."""

import argparse
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
from triton.experimental.tle.agent.front import compile_agent


@triton.jit
def exchange(pages, ids, value, result, S: tl.constexpr, B: tl.constexpr, ATOMIC: tl.constexpr):
    pid = tl.program_id(0)
    page = tl.load(ids + pid)
    lane = tl.arange(0, B)
    k = page * S + 2 * B + lane * 2
    gather = tl.load(pages + k, lane < B - 1, other=-3.0)
    add = tl.load(value + pid * B + lane)
    if ATOMIC:
        tl.atomic_add(result + k, gather + add, lane < B - 1)
    else:
        tl.store(result + k, gather + add, lane < B - 1)


@triton.jit
def page_copy(src, ids, result, PAGE: tl.constexpr):
    page = tl.load(ids)
    lane = tl.arange(0, PAGE)
    data = tl.load(src + (page * PAGE + lane))
    tl.store(result + lane, data)


def whole_page(root, records):
    width = 256
    for ty, dtype in (("i32", torch.int32), ("i64", torch.int64)):
        prog = compile_agent(page_copy, dict(src="*fp32", ids="*" + ty, result="*fp32"), dict(PAGE=width),
                             shapes=[(width, ), (1, ), (width, )], blocks=1, folder=root / ("whole_" + ty),
                             stage_memory=True, scalars={}, checked_indices=True)
        if not prog.checked:
            raise AssertionError("missing page guard")
        for index in (0, -1, 1, 12):
            src = [
                torch.arange(width, dtype=torch.float32) - 75.5,
                torch.tensor([index], dtype=dtype),
                torch.full((width, ), 47.)
            ]
            refs = [torch.nn.functional.pad(x, (64, 64), value=-93) for x in src]
            dev = [r.npu() for r in refs]
            try:
                prog.bind([dev[i][64:-64] for i in prog.argument_indices])()
            except IndexError as error:
                if index == 0 or "outside tensor" not in str(error):
                    raise
            else:
                if index != 0:
                    raise AssertionError("invalid whole-page id was accepted")
                refs[2][64:-64] = src[0]
            for actual, ref in zip(dev, refs, strict=True):
                torch.testing.assert_close(actual.cpu(), ref, atol=0, rtol=0)
            row = dict(whole=True, dtype=ty, page=index, stride=width, expected="bounds" if index else "success",
                       guard=64)
            print(row, flush=True)
            records.append(row)
            (root / "results.json").write_text(json.dumps(records, indent=2))


def run(root):
    if torch.npu.device_count() != 1:
        raise ValueError("isolate one device")
    records = []
    whole_page(root, records)
    for atomic in (False, True):
        # Keep a small unaligned case on the general selection path.
        for step, width, size in ((128, 32, 384), (15, 4, 48)):
            prog = compile_agent(exchange, dict(pages="*fp32", ids="*i32", value="*fp32", result="*fp32"),
                                 dict(S=step, B=width, ATOMIC=atomic), shapes=[(size, ), (2, ), (2 * width, ),
                                                                               (size, )], blocks=2,
                                 folder=root / f"exchange_{step}_{int(atomic)}", stage_memory=True, scalars={},
                                 checked_indices=True)
            if not prog.checked:
                raise AssertionError("expected checked address status")
            for indices in ((2, 0), (0, 2), (1, 1), (-1, 1), (2, 3)):
                pages = torch.arange(size, dtype=torch.float32) - 14.0
                vals = (torch.arange(2 * width).float() + 1.0) / 4.0
                src = [pages, torch.tensor(indices, dtype=torch.int32), vals, torch.full((size, ), -9.)]
                refs = [torch.nn.functional.pad(x, (64, 64), value=-93) for x in src]
                dev = [r.npu() for r in refs]
                expected = "bounds" if min(indices) < 0 or max(indices) >= 3 else (
                    "conflict" if not atomic and indices[0] == indices[1] else "success")
                try:
                    prog.bind([dev[i][64:-64] for i in prog.argument_indices])()
                except IndexError as error:
                    if expected != "bounds" or "outside tensor" not in str(error):
                        raise
                except ValueError as error:
                    if expected != "conflict" or "conflicting" not in str(error):
                        raise
                else:
                    if expected != "success":
                        raise AssertionError("invalid page change was committed")
                    for pid, page in enumerate(indices):
                        k = page * step + 2 * width + torch.arange(width - 1) * 2
                        data = pages[k] + vals[pid * width:(pid + 1) * width - 1]
                        if atomic:
                            refs[3][64 + k] += data
                        else:
                            refs[3][64 + k] = data
                for actual, ref in zip(dev, refs, strict=True):
                    torch.testing.assert_close(actual.cpu(), ref, atol=0, rtol=0)
                row = dict(atomic=atomic, stride=step, pages=indices, expected=expected, guard=64)
                records.append(row)
                print(row, flush=True)
                (root / "results.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
