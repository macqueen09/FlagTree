"""Compare trusted local scalar-body builds with the independent CPU interpreter.

Pass capture_pointwise output and a freshly built agent.validate --emit tree
(compiled with agent.native in place). Only run on an idle Ascend test device.
A batch may be repeated using --select. Do not load third-party libraries.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import time
import traceback

import numpy as np
import torch
import torch_npu  # noqa: F401

from cake_ir import from_dict
from reference import ScalarProgram, sample
from triton.experimental.tle.agent.runtime import Launcher, digest

RTOL = 2e-5
ATOL = 2e-6
GUARD = 64


def records(inputs, filename):
    result = {}
    for root in inputs:
        for row in json.loads((root / filename).read_text(encoding="utf-8")):
            if row["phase"] in ("captured", "ok"):
                result[row["i"]] = (root / str(row["i"]), row)
    return result


def launchable(capture, build):
    src, record = capture
    folder, validated = build
    assert all(record[k] == validated[k] for k in ("i", "module", "fn"))
    assert validated["phase"] == "ok" and validated["verification"] == "valid"
    assert record.get("source") == validated.get("source")
    raw = (src / "g.json").read_bytes()
    assert digest(raw) == validated["graph_sha256"] == record.get("graph_sha256", validated["graph_sha256"])
    graph = json.loads(raw)
    assert validated["common"] == digest((src / "common.mlir").read_bytes()) == graph["source_sha256"]
    payload = (folder / "schedule.json").read_bytes()
    assert digest(payload) == validated["schedule"]
    schedule = from_dict(json.loads(payload))
    cpp = folder / (schedule.name + ".cpp")
    assert digest(cpp.read_bytes()) == validated["cpp"]
    info = json.loads(cpp.with_suffix(".build.json").read_bytes())
    assert info["returncode"] == 0 and info["cpp"] == validated["cpp"]
    logical = [graph["types"][a].removeprefix("!tt.ptr<").removesuffix(">") for a in graph["args"]]
    runner = Launcher(cpp, info, schedule, [(record["size"], )] * len(record["signature"]), logical=logical)
    assert runner.blocks == record["blocks"]
    assert runner.access == (("r", ) * (len(graph["args"]) - record["outputs"]) + ("w", ) * record["outputs"])
    return runner, graph, info


def compare(runner, graph, record, seed, directory):
    inputs = sample(record, seed)
    expected = ScalarProgram(graph, [x.copy() for x in inputs], record["outputs"]).run(record["blocks"])
    storage = [torch.from_numpy(np.pad(x, GUARD, constant_values=-97)).npu() for x in inputs]
    ninputs = len(inputs) - record["outputs"]
    runner.bind([x[GUARD:-GUARD] for x in storage])()
    torch.npu.synchronize()
    rows = []
    for k, (tensor, ref) in enumerate(zip(storage, expected, strict=True)):
        data = tensor.cpu().numpy()
        if not np.all(data[:GUARD] == -97) or not np.all(data[-GUARD:] == -97):
            raise RuntimeError("changed guard region")
        value = data[GUARD:-GUARD]
        if k < ninputs:
            np.testing.assert_array_equal(value.view(np.uint8), inputs[k].view(np.uint8))
            continue
        valid = np.isfinite(ref) & np.isfinite(value)
        absolute = np.abs(ref[valid].astype(np.float64) - value[valid].astype(np.float64))
        if ref.dtype.kind == "f":
            rtol, atol = (2e-12, 2e-14) if ref.dtype == np.float64 else (RTOL, ATOL)
            close = np.isclose(ref, value, rtol=rtol, atol=atol, equal_nan=True)
        else:
            close = value == ref
        row = dict(port=k - ninputs, max_abs=float(absolute.max(initial=0)), finite=int(valid.sum()), tested=ref.size,
                   mismatch=int(np.count_nonzero(~close)))
        if not close.all():
            j = int(np.flatnonzero(~close)[0])
            row["first"] = dict(lane=j, got=str(value[j]), expected=str(ref[j]))
            np.savez(directory / f"{record['i']}-{seed}-{k}.npz", *inputs, got=value, expected=ref)
        rows.append(row)
    return dict(seed=seed, guard=GUARD, outputs=rows)


def run(args):
    if not __debug__ or torch.npu.device_count() != 1:
        raise RuntimeError("use assertions and isolate one test device")
    captures = records(args.captures, "data.json")
    builds = records(args.builds, "results.json")
    indices = sorted(set(args.select or builds))
    if not indices or not set(indices) <= builds.keys() & captures.keys():
        raise ValueError("incomplete or empty batch")
    args.output.mkdir(exist_ok=False, parents=True)
    results = []
    for i in indices:
        record = captures[i][1]
        start = time.monotonic()
        result = {k: record[k] for k in ("i", "module", "fn", "size", "width")}
        result.update(phase="link", comparisons=[])
        try:
            runner, graph, info = launchable(captures[i], builds[i])
            result.update(phase="compare", arch=runner.arch, library=info["so"], cpp=info["cpp"],
                          source=record.get("source"), common=graph["source_sha256"],
                          graph_sha256=builds[i][1]["graph_sha256"], schedule=builds[i][1]["schedule"])
            for seed in args.seeds:
                result["comparisons"].append(compare(runner, graph, record, seed, args.output))
            result["phase"] = "different" if any(r["mismatch"]
                                                 for trial in result["comparisons"]
                                                 for r in trial["outputs"]) else "passed"
        except Exception as exc:
            (args.output / f"{i}.err").write_text(traceback.format_exc(), encoding="utf-8")
            result["error"] = str(exc)[-900:]
            if isinstance(exc, RuntimeError) or result["phase"] == "link":
                raise
        result["seconds"] = round(time.monotonic() - start, 4)
        (args.output / f"{i}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        results.append(result)
        if len(results) % 20 == 0 or result["phase"] != "passed":
            print(i, result["phase"], Counter(v["phase"] for v in results), flush=True)
    (args.output / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    counts = Counter(row["phase"] for row in results)
    print(counts, flush=True)
    return counts["passed"] == len(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path, nargs="+", required=True)
    parser.add_argument("--builds", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=(21, 32))
    parser.add_argument("--select", type=int, nargs="+")
    if not run(parser.parse_args()):
        raise SystemExit(1)
