"""Run multi-group SDK proofs outside a process with active device threads.

Only the pinned SDK is needed here. In particular, avoid loading Triton,
torch, CANN runtime objects or an inherited multiprocessing pool. Both paths
use the same analyzer, limits and code generator.
"""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import threading


def needs_worker(schedule):
    groups = max(schedule.launch.values(), default=0)
    return groups >= 4 and ("torch_npu" in sys.modules or threading.active_count() != 1
                            or threading.current_thread() is not threading.main_thread())


def _payload(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()


def _emit(api, schedule, options):
    report = api.analyze(schedule, **options)
    code = api.eject(schedule, **options) if report.status == "valid" else None
    return asdict(report), code


def verify_and_emit(schedule, options):
    import cake_ir as api

    if not needs_worker(schedule):
        return _emit(api, schedule, options)

    from .runtime import _run_compiler
    sdk = Path(api.__file__).resolve()
    data = _payload(dict(schedule=api.to_dict(schedule), options=options))
    digest = hashlib.sha256(data).hexdigest()
    with tempfile.TemporaryDirectory(prefix="flagtree-proof-") as directory:
        path = Path(directory)
        (path / "input.json").write_bytes(data)
        command = [sys.executable, "-I", "-B", str(Path(__file__).resolve()), str(sdk), str(path), digest]
        result = _run_compiler(command, timeout=1800)
        if result.returncode:
            raise RuntimeError("Agent IR worker: " + result.stdout.decode(errors="replace")[-1400:])
        output = json.loads((path / "output.json").read_bytes())
        if output["input"] != digest:
            raise RuntimeError("Agent IR worker returned an unrelated result")
        return output["report"], output["code"]


def _worker(sdk, directory, digest):
    data = (directory / "input.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("changed Agent IR worker input")
    sys.path.insert(0, str(sdk.parent.parent))
    import cake_ir as api

    if Path(api.__file__).resolve() != sdk:
        raise RuntimeError("unexpected SDK path in verification worker")
    spec = json.loads(data)
    schedule = api.from_dict(spec["schedule"])
    if _payload(api.to_dict(schedule)) != _payload(spec["schedule"]):
        raise ValueError("lossy Agent IR worker serialization")
    report, code = _emit(api, schedule, spec["options"])
    (directory / "output.json").write_bytes(_payload(dict(input=digest, report=report, code=code)))


if __name__ == "__main__":
    _worker(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
