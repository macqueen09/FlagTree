"""Compile trusted --emit output with BiSheng, without loading libraries or accessing an NPU."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time

from .runtime import compile_lib, digest


def build(record, root):
    result = {k: record[k] for k in ("i", "module", "fn", "cpp", "schedule")}
    folder = root / str(int(result["i"]))
    start = time.monotonic()
    try:
        src, = folder.glob("common_*.cpp")
        payload = (folder / "schedule.json").read_bytes()
        if digest(payload) != record["schedule"] or digest(src.read_bytes()) != record["cpp"]:
            raise ValueError("validator artifact changed")
        schedule = json.loads(payload)
        if src.stem != schedule["name"] or record["verification"] != "valid":
            raise ValueError("source symbol or verification mismatch")
        kind = "AIC" if schedule["launch"]["aic"] else "AIV"
        result.update(kind=kind)
        info = compile_lib(src, kind)
        result.update(phase="compiled", library=info["so"])
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.TimeoutExpired) as exc:
        result.update(phase="error", error=str(exc))
    result["seconds"] = round(time.monotonic() - start, 3)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validated", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    root = args.validated.resolve()
    records = json.loads((root / "results.json").read_text(encoding="utf-8"))
    records = [r for r in records if r["phase"] == "ok"]
    if args.workers < 1 or not records or len(records) != len({int(r["i"]) for r in records}):
        raise ValueError("expected at least one successful specialization and unique case IDs")
    args.output.mkdir(exist_ok=False, parents=True)
    version = subprocess.check_output(["bisheng", "--version"])
    (args.output / "version.txt").write_bytes(version)
    results = []
    counts = Counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for r in pool.map(lambda rec: build(rec, root), records):
            results.append(r)
            counts[r["phase"]] += 1
            (args.output / f'{r["i"]}.json').write_text(json.dumps(r), encoding="utf-8")
            if len(results) % 25 == 0:
                print(len(results), counts, flush=True)
    (args.output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(counts)
    if counts["error"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
