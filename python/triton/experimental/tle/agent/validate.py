"""Offline Common IR corpus check. No device, native library or torch import.

From a FlagTree tree, set PYTHONPATH to python/triton/experimental/tle and
the selected FlagEvoCompiler ascend directory. Run python -m agent.validate
INPUT/data.json OUTPUT. Workers are isolated to bound verification time.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor


def _digest(value):
    return hashlib.sha256(value).hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


STAGES = ("lower", "roundtrip", "eject")


def check(record, root, emit=None, through="eject", checked_elements=None):
    """Return a JSON record at the first failing stage, with hashes for all successful stages."""
    from cake_ir import analyze, eject, from_dict, to_dict
    from .lower import lower
    from .pipeline import PROOF_OPTIONS

    _require(through in STAGES, "invalid check stage")
    start = time.monotonic()
    result = {k: record[k] for k in ("i", "module", "fn", "phase")}
    if result["phase"] != "captured":
        result["error"] = record.get("error", "missing Common IR")
        return result
    try:
        result["phase"] = "integrity"
        folder = root / str(int(record["i"]))
        source = _digest((folder / "common.mlir").read_bytes())
        raw = (folder / "g.json").read_bytes()
        graph_digest = _digest(raw)
        _require(record.get("graph_sha256", graph_digest) == graph_digest, "changed SSA graph")
        graph = json.loads(raw)
        _require(source == graph["source_sha256"] and source == record.get("common", source), "changed IR text")
        result.update(phase="lower", common=source, graph_sha256=graph_digest)
        if "source" in record:
            result.update(source=record["source"])
        if "profile" in record:
            from .probe import binding
            result.update(phase="footprint", source=record.get("source"),
                          profile_sha256=_digest(json.dumps(record["profile"], separators=(",", ":")).encode()))
            _require(
                record.get("profile_sha256", result["profile_sha256"]) == result["profile_sha256"],
                "changed launch profile")
            graph, shapes, effective = binding(graph, record, checked_elements=checked_elements, with_permutation=True)
            blocks = record["profile"].get("grid", 1)
            sample = "single_program" if blocks == 1 else "program_grid"
            result.update(phase="lower", sample=sample, grid=blocks, shapes=shapes, role=record.get("role", "kernel"),
                          permutation=effective, logical=[graph["types"][v] for v in graph["args"]])
        else:
            shapes = record.get("shapes")
            if shapes is None:
                shapes = [(record["size"], )] * len(record["signature"])
            blocks = record["blocks"]
        checked_sample = "checked_" + result.get("sample", "launch")
        if graph.get("inactive_fixture"):
            result.update(inactive_operands=graph["inactive_fixture"])
        checked = graph.get("checked_fixture")
        if checked:
            result.update(sample=checked_sample, guarded_operands=checked)
        if graph.get("bounded_loops"):
            result.update(sample=checked_sample, bounded_loops=graph["bounded_loops"])
        assertion = any(op["name"] in ("agent.trap_if", "tt.assert") for op in graph["ops"])
        if assertion:
            result.update(sample=checked_sample, conditional_trap=True)
        runtime = bool(checked or graph.get("bounded_loops") or assertion)
        schedule, trace = lower(graph, shapes, blocks, checked_indices=runtime)
        if runtime and schedule.params[-1].name != "address_status":
            # A single AIC panel can discharge an assertion statically.
            # Any dynamic address, loop bound or trap still needs a device status.
            proofs = [row for row in trace if row.get("assertion") == "all_lanes_proven"]
            assertions = [op for op in graph["ops"] if op["name"] in ("agent.trap_if", "tt.assert")]
            expected = Counter(op["line"] for op in assertions)
            seen = Counter(row["line"] for row in proofs if row["op"] == "tt.assert")
            _require(
                not checked and not graph.get("bounded_loops") and blocks == 1 and assertions
                and all(op["name"] == "tt.assert" for op in assertions) and seen >= expected,
                "missing device address check")
            result.update(sample="static_single_program", proven_assertions=sum(seen.values()))
        if through == "lower":
            return dict(result, phase="lowered", mappings=len(trace), seconds=round(time.monotonic() - start, 3))
        result.update(phase="roundtrip", mappings=len(trace))
        body = to_dict(schedule)
        _require(to_dict(from_dict(body)) == body, "lossy SDK serialization")
        payload = json.dumps(body, sort_keys=True).encode()
        result.update(phase="verify", schedule=_digest(payload))
        if emit is not None:
            emit.mkdir(exist_ok=True, parents=True)
            (emit / "schedule.json").write_bytes(payload)
        if through == "roundtrip":
            return dict(result, phase="serialized", seconds=round(time.monotonic() - start, 3))
        report = analyze(schedule, **PROOF_OPTIONS)
        _require(report.status == "valid", f"{report.status} {report.diagnostics[:1]}")
        result.update(phase="eject", verification=report.status)
        text = eject(schedule, **PROOF_OPTIONS).encode()
        if emit is not None:
            (emit / (schedule.name + ".cpp")).write_bytes(text)
        result.update(phase="ok", cpp=_digest(text), bytes=len(text))
    except Exception as exc:
        result.update(error=f"{type(exc).__name__} {exc}"[:1000])
    result.update(seconds=round(time.monotonic() - start, 3))
    return result


def run(data, output, workers, timeout, emit, through="eject", checked_elements=None):
    records = json.loads(data.read_text(encoding="utf-8"))
    _require(workers >= 1 and timeout > 0, "invalid worker count or timeout")
    _require(records and len({x["i"] for x in records}) == len(records), "invalid record set")
    output.mkdir(exist_ok=False, parents=True)

    def launch(record):
        index = str(int(record["i"]))
        result = {k: record[k] for k in ("i", "module", "fn", "phase")}
        if record["phase"] != "captured":
            result["error"] = record.get("error", "Common IR unavailable")
        else:
            command = [
                sys.executable, "-X", "utf8", "-m", __spec__.name,
                str(data),
                str(output), "--through", through, "--worker"
            ]
            if checked_elements is not None:
                command.extend(["--checked-elements", str(checked_elements)])
            if emit:
                command.append("--emit")
            try:
                worker = subprocess.run(command, input=json.dumps(record).encode(), timeout=timeout,
                                        capture_output=True, check=True)
                result = json.loads(worker.stdout)
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError, ValueError) as exc:
                result.update(phase="worker", error=str(exc))
                (output / (index + ".log")).write_bytes(getattr(exc, "stderr", None) or b"")
        (output / (index + ".json")).write_text(json.dumps(result), encoding="utf-8")
        return result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(launch, records))
    (output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    counts = Counter(r["phase"] for r in results)
    print(json.dumps(counts))
    success = dict(lower="lowered", roundtrip="serialized", eject="ok")
    return counts[success[through]] == len(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--emit", action="store_true")
    parser.add_argument("--through", choices=STAGES, default="eject")
    parser.add_argument("--checked-elements", type=int,
                        help="explicit indirect operand size for checked JIT prototypes")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        record = json.load(sys.stdin)
        folder = args.output / str(int(record["i"])) if args.emit else None
        print(json.dumps(check(record, args.data.parent, folder, args.through, args.checked_elements)))
    elif not run(args.data, args.output, args.workers, args.timeout, args.emit, args.through, args.checked_elements):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
