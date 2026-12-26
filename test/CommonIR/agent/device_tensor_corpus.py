"""Replay verified tensor specializations on CPU, then on an isolated Ascend NPU.

Use --cpu-only for the independent interpreter without torch, CANN or the
compiler. Provide a trusted sample module on PYTHONPATH, e.g. FlagGems'
tools/tle/tensor_samples.py. Never infer valid indices from the footprint
alone. Each seed must pass the raw Common IR memory checks before launch.
"""

import argparse
import hashlib
import importlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from tensor_reference import TensorProgram, check

GUARD = 64


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(base, filename):
    return json.loads((base / filename).read_bytes())


def verified(captures, record, builds):
    folder, row = builds[record["i"]]
    check(row["phase"] == "ok" and row["verification"] == "valid", "verification missing")
    check(all(record[k] == row[k] for k in ("module", "fn", "i", "source", "common")), "stale capture")
    raw = json.dumps(record["profile"], separators=(",", ":")).encode()
    check(digest(raw) == row["profile_sha256"], "profile changed")
    root = captures / str(record["i"])
    raw = (root / "g.json").read_bytes()
    check(digest(raw) == row["graph_sha256"] == record.get("graph_sha256", row["graph_sha256"]), "changed SSA graph")
    graph = json.loads(raw)
    check(row["common"] == graph["source_sha256"] == digest((root / "common.mlir").read_bytes()), "changed Common IR")
    payload = (folder / "schedule.json").read_bytes()
    check(row["schedule"] == digest(payload), "changed schedule")
    recipe = json.loads(payload)
    check(not row.get("inactive_operands"), "profile has inactive GM inputs")
    checked = recipe["params"][-1]["name"] == "address_status"
    access = [p["access"] for p in recipe["params"]]
    if checked:
        access.pop()
    check(len(access) == len(row["shapes"]) == len(row["logical"]), "unexpected operand count")
    perm = row.get("permutation", record["permutation"])
    check(len(perm) == len(set(perm)) == len(access), "missing effective permutation")
    return graph, row, access, checked, recipe, folder


def load_runner(row, recipe, checked, folder):
    from cake_ir import from_dict
    from triton.experimental.tle.agent.runtime import Launcher

    schedule = from_dict(recipe)
    source = folder / (schedule.name + ".cpp")
    build = json.loads(source.with_suffix(".build.json").read_bytes())
    check(build["returncode"] == 0 and build["cpp"] == row["cpp"], "changed C++")
    shapes = list(row["shapes"])
    logical = [ty.removeprefix("!tt.ptr<").removesuffix(">") for ty in row["logical"]]
    if checked:
        shapes.append([1])
        logical.append("i32")
    return Launcher(source, build, schedule, shapes, logical=logical, checked=checked), build["so"]


def trial(graph, row, access, record, seed, samples):
    arrays = samples.sample(record, row, access, seed)
    cpu = TensorProgram(graph, [v.copy() for v in arrays], access)
    inactive = hasattr(samples, "inactive") and samples.inactive(record, row, arrays)
    expected = cpu.replay(record, permutation=row.get("permutation"), inactive=inactive)
    extra = samples.cross_check(record, row, arrays, expected) if hasattr(samples, "cross_check") else {}
    stats = dict(seed=seed, reads=[int(np.count_nonzero(v))
                                   for v in cpu.reads], writes=[int(np.count_nonzero(v)) for v in cpu.writes],
                 input_digest=[digest(v.tobytes()) for v in arrays],
                 reference_digest=[digest(v.tobytes()) for v in expected])
    stats.update(assertions=cpu.assertions, inactive=inactive, independent=extra)
    return arrays, expected, stats, cpu.writes


def compare(memory, expected, original, mode, written, exact):
    check(memory.dtype == expected.dtype and memory.size == expected.size + 2 * GUARD, "bad storage")
    marker = True if memory.dtype == np.bool_ else -97
    check((memory[:GUARD] == marker) & (memory[-GUARD:] == marker), "guard modified")
    got = memory[GUARD:-GUARD]
    untouched = written == 0
    check(got[untouched].tobytes() == original[untouched].tobytes(), "unwritten lane changed")
    if mode == "r":
        check(untouched, "input written by reference")
        return None
    if exact or got.dtype.kind != "f":
        t = "u" + str(got.itemsize)
        good = got.view(t) == expected.view(t)
        tol = (0, 0)
    else:
        tol = (2e-3, 5e-4) if got.dtype == np.float16 else (5e-5, 3e-6)
        good = np.isclose(got, expected, rtol=tol[0], atol=tol[1], equal_nan=True)
    valid = np.isfinite(got) & np.isfinite(expected)
    err = np.abs(got[valid].astype(np.float64) - expected[valid].astype(np.float64))
    detail = dict(checked=got.size, matched=int(np.count_nonzero(good)), rtol=tol[0], atol=tol[1],
                  untouched=int(untouched.sum()), max_abs=float(err.max(initial=0)), digest=digest(got.tobytes()))
    if not np.all(good):
        k = int(np.flatnonzero(~good)[0])
        detail.update(first=k, actual=str(got[k]), expected=str(expected[k]))
    return detail


def run(args):
    samples = importlib.import_module(args.samples)
    if not args.cpu_only:
        import torch
        import torch_npu  # noqa: F401

        check(torch.npu.device_count() == 1, "isolate one device")
        torch.npu.set_device(0)
    check(len(set(args.seeds)) == len(args.seeds) and args.seeds, "missing or duplicate seed")
    receipts = {}
    for path in args.builds:
        for row in read(path, "results.json"):
            if row["phase"] == "ok":
                receipts[row["i"]] = (path / str(row["i"]), row)
    selected = set(args.select or ())
    data = [r for r in read(args.captures, "data.json") if not selected or r["i"] in selected]
    check(bool(data) and (not selected or selected == {r["i"] for r in data}), "missing test case")
    check(len({r["i"] for r in data}) == len(data), "duplicate test case")
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for record in data:
        row = {k: record.get(k) for k in ("i", "fn", "module", "common", "source")}
        row.update(phase="integrity", trials=[])
        try:
            check(record.get("phase") == "captured", f"incomplete capture ({record.get('phase')})")
            check(record["i"] in receipts, "no successful build for this capture")
            graph, proof, access, checked, recipe, folder = verified(args.captures, record, receipts)
            row.update(phase="reference", schedule=proof["schedule"], cpp=proof["cpp"],
                       graph_sha256=proof["graph_sha256"], profile_sha256=proof["profile_sha256"], checked=checked)
            trials = [trial(graph, proof, access, record, s, samples) for s in args.seeds]
            if args.cpu_only:
                row.update(phase="replayed", trials=[t[2] for t in trials])
            else:
                row["phase"] = "library"
                runner, library = load_runner(proof, recipe, checked, folder)
                row.update(phase="device", library=library, architecture=runner.arch, guard=GUARD)
                exact = "hivm.hir.custom" in record["ops"]
                for inputs, expected, stats, writes in trials:
                    row["trials"].append(stats)
                    storage = []
                    for x, dtype in zip(inputs, runner.dtypes[:len(inputs)], strict=True):
                        tensor = torch.from_numpy(np.pad(x, GUARD, constant_values=-97))
                        if dtype == torch.bfloat16:
                            tensor = tensor.to(dtype)
                            check(np.array_equal(tensor.float().numpy()[GUARD:-GUARD], x), "unrounded BF16 sample")
                        if dtype == getattr(torch, "float8_e4m3fn", None):
                            check(tensor.dtype == torch.int8, "expected raw FP8 bytes")
                            storage.append(tensor.npu().view(dtype))
                        else:
                            storage.append(tensor.npu())
                    fn = runner.bind([x[GUARD:-GUARD] for x in storage])
                    torch.npu.synchronize()
                    t0 = perf_counter()
                    fn()
                    torch.npu.synchronize()
                    stats.update(seconds=perf_counter() - t0, outputs=[])
                    for j, items in enumerate(zip(storage, expected, inputs, access, writes, strict=True)):
                        tensor, ref, old, mode, mask = items
                        if tensor.dtype == getattr(torch, "float8_e4m3fn", None):
                            tensor = tensor.view(torch.int8)
                        host = tensor.cpu()
                        if host.dtype == torch.bfloat16:
                            host = host.float()
                        detail = compare(host.numpy(), ref, old, mode, mask, exact)
                        if detail is not None:
                            stats["outputs"].append(dict(port=j, **detail))
                ok = all(o["checked"] == o["matched"] for t in row["trials"] for o in t["outputs"])
                row["phase"] = "passed" if ok else "comparison"
        except (ValueError, TypeError, KeyError, IndexError, RuntimeError, ArithmeticError, AssertionError) as exc:
            row["error"] = f"{type(exc).__name__} {exc}"[:500]
        results.append(row)
        success = row["phase"] in ("replayed", "passed")
        if not success or len(results) % 20 == 0:
            print(len(results), row["i"], row["phase"], row.get("error", ""), flush=True)
        (args.output / f"{row['i']}.json").write_text(json.dumps(row))
    (args.output / "results.json").write_text(json.dumps(results, indent=1))
    return all(row["phase"] in ("replayed", "passed") for row in results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--builds", type=Path, nargs="+", required=True)
    parser.add_argument("--samples", default="tensor_samples")
    parser.add_argument("--seeds", type=int, nargs="+", default=[121, 122])
    parser.add_argument("--select", nargs="+", type=int)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    raise SystemExit(int(not run(parser.parse_args())))
