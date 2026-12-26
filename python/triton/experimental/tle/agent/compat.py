"""Audit two trusted local Ascend SDK trees against the same captured SSA.

Run as python -m agent.compat from the TLE directory, or as a file. The
parent never imports either SDK. Probes run in isolated Python processes
to avoid sharing modules, global registrations, or a user site directory.
"""

import argparse
import dataclasses
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
import sys


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _hash(value):
    return _digest(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode())


def _tree(folder):
    """Hash the Python sources, including relative names but no machine paths."""
    files = sorted((folder / "cake_ir").rglob("*.py"))
    files += sorted((folder / "targets").rglob("*.py"))
    if (folder / "cake_backend.py").is_file():
        files.append(folder / "cake_backend.py")
    if not files:
        raise ValueError(f"no SDK sources in {folder}")
    return _hash({f.relative_to(folder).as_posix(): _digest(f.read_bytes()) for f in files})


def _field(f):
    item = {"type": str(f.type), "init": f.init}
    if f.default is not dataclasses.MISSING:
        item["default"] = repr(f.default)
    elif f.default_factory is not dataclasses.MISSING:
        item["factory"] = f.default_factory.__qualname__
    else:
        item["required"] = True
    return item


def _snapshot(api):
    ir = api.ir
    types = {
        cls.__name__: cls
        for cls in vars(ir).values()
        if isinstance(cls, type) and cls.__module__ == ir.__name__ and dataclasses.is_dataclass(cls)
    }
    methods = {
        name: str(inspect.signature(method))
        for name, method in inspect.getmembers(api.builder.Builder, inspect.isfunction)
        if not name.startswith("_")
    }
    features = {}
    for n in ("VECTOR_OPS", "EXPR_OPS", "VRF_OPS", "LAYOUTS", "PIPES"):
        for x in getattr(ir, n, ()):
            features[f"{n}.{x}"] = True
    for scope in ("SCALAR", "SIMT_ONLY"):
        for intrinsic in getattr(api.expr, "_" + scope + "_CALL_INTRINSICS", ()):
            features[f"{scope}_CALL.{intrinsic}"] = True
    for cls, operations in getattr(ir, "_OPS", {}).items():
        if cls.__name__ not in ("Vector", "Expr", "VrfOp"):
            for op in operations:
                features[f"{cls.__name__}_OPS.{op}"] = True
    for name, info in getattr(ir, "_DTYPES", {}).items():
        features[f"dtype.{name}"] = list(info)
    for name, cls in types.items():
        # A change in positional argument order can compile without failing
        # yet bind two fields in reverse order.
        features[f"order.{name}"] = [f.name for f in dataclasses.fields(cls) if f.init]
        for f in dataclasses.fields(cls):
            features[f"field.{name}.{f.name}"] = _field(f)
    features.update({f"builder.{k}": v for k, v in methods.items()})
    features.update({
        f"api.{n}": str(inspect.signature(getattr(api, n)))
        for n in ("analyze", "eject", "from_dict", "to_dict")
        if hasattr(api, n)
    })
    return {"version": str(api.VERSION), "schema": _hash(features), "features": features}


def _usage(data):
    """Return feature references in a serialized schedule, including nested regions."""
    usage = set()
    if isinstance(data, dict):
        cls = data.get("class")
        if cls:
            usage.add(f"order.{cls}")
            usage.update(f"field.{cls}.{k}" for k in data if k != "class")
            if "dtype" in data and isinstance(data["dtype"], str):
                usage.add("dtype." + data["dtype"])
            if cls in ("Vector", "Expr", "VrfOp") and "op" in data:
                category = {"Vector": "VECTOR_OPS", "Expr": "EXPR_OPS", "VrfOp": "VRF_OPS"}[cls]
                usage.add(category + "." + data["op"])
                if cls == "Expr" and data["op"] == "call" and data.get("args"):
                    usage.add("SCALAR_CALL." + str(data["args"][0]))
            elif "op" in data and isinstance(data["op"], str):
                usage.add(f"{cls}_OPS." + data["op"])
        for v in data.values():
            usage.update(_usage(v))
    elif isinstance(data, (list, tuple)):
        for v in data:
            usage.update(_usage(v))
    return usage


def _sites(body, trace):
    """Connect emission sites to the Common IR op responsible for emitting them."""
    uses = {}
    if len(body["roles"]) != 1:
        return uses
    statements = body["roles"][0]["body"]
    for rec in trace:
        for site in rec.get("schedule_sites", ()):
            if type(site) is not int or not 0 <= site < len(statements):
                continue
            for feature in _usage(statements[site]):
                uses.setdefault(feature, set()).add(rec["op"])
    return {k: sorted(v) for k, v in uses.items()}


def _case(api, root, case):
    from agent.lower import lower
    from agent.pipeline import PROOF_OPTIONS

    result = {"phase": "source"}
    try:
        file = (root / case["file"]).resolve()
        if not file.is_relative_to(root):
            raise ValueError("fixture path escapes its manifest")
        raw = file.read_bytes()
        result["ssa"] = _digest(raw)
        if result["ssa"] != case["sha256"]:
            raise ValueError(f"changed fixture {case['file']}")
        graph = json.loads(raw)
        result["common"] = graph["source_sha256"]
        result["operations"] = sorted({op["name"] for op in graph["ops"]})
        result["phase"] = "lower"
        shapes = [tuple(v) for v in case["shapes"]]
        schedule, trace = lower(graph, shapes, case["blocks"], checked_indices=case.get("checked", False))
        result["phase"] = "roundtrip"
        body = api.to_dict(schedule)
        if api.to_dict(api.from_dict(body)) != body:
            raise ValueError("lossy Agent IR serialization")
        result.update(schedule=_hash(body), uses=sorted(_usage(body)), sites=_sites(body, trace))
        result["phase"] = "verify"
        report = api.analyze(schedule, **PROOF_OPTIONS)
        if report.status != "valid":
            raise ValueError(f"{report.status} {report.diagnostics[:1]}")
        result["phase"] = "eject"
        result["cpp"] = _digest(api.eject(schedule, **PROOF_OPTIONS).encode())
        result["phase"] = "ok"
    except Exception as exc:
        result["error"] = f"{type(exc).__name__} {exc}"[:450]
    return result


def _probe(sdk, manifest):
    # The CLI requires an explicit, trusted SDK. Do not accept an incidental
    # package from system or editable site-packages.
    sys.path[:0] = [str(sdk), str(Path(__file__).resolve().parent.parent)]
    import cake_ir as api

    folder = sdk / "cake_ir"
    if Path(api.__file__).resolve().parent != folder.resolve():
        raise RuntimeError("unexpected SDK module path")
    snapshot = _snapshot(api)
    snapshot.update(sources=_tree(sdk), manifest=_digest(manifest.read_bytes()))
    tests = json.loads(manifest.read_bytes())
    if not isinstance(tests, dict) or not tests:
        raise ValueError("expected a named set of fixtures")
    snapshot["cases"] = {name: _case(api, manifest.parent, case) for name, case in tests.items()}
    return snapshot


def probe(sdk, manifest, timeout=300):
    """Import a trusted SDK in a clean interpreter. No device or compiler is required."""
    sdk, manifest = Path(sdk).resolve(), Path(manifest).resolve()
    if not (sdk / "cake_ir" / "__init__.py").is_file():
        raise ValueError(f"expected an Ascend SDK directory in {sdk}")
    command = [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--probe", str(sdk), str(manifest)]
    worker = subprocess.run(command, capture_output=True, timeout=timeout)
    if worker.returncode:
        raise RuntimeError(worker.stderr.decode(errors="replace")[-1500:])
    return json.loads(worker.stdout)


# Review suggestions only. Presence in a released vocabulary is not proof
# that a fusion is valid for the operand and rounding modes of a given kernel.
_PATTERNS = {
    "mla": (("arith.mulf", "arith.addf"), "Check accumulator order, FP contraction and aliased storage."),
    "madd": (("math.fma", ), "Check operand order, broadcast and one-rounding semantics."),
    "maddrelu": (("math.fma", "arith.maximumf"), "Prove zero bound, NaN handling and rounding."),
    "relu": (("arith.maximumf", ), "Prove zero bound, NaN behavior and the sign of zero."),
    "lrelu": (("arith.cmpf", "arith.select", "arith.mulf"), "Prove the slope, NaN policy and comparison."),
    "cmp_mask": (("arith.cmpf", ), "Check bit order, tail lanes and predicate encoding."),
    "sel_mask": (("arith.select", ), "Check bit order, tail lanes and branch types."),
    "gatherb": (("tt.load", "tt.addptr"), "Prove index bounds, byte scaling and alignment."),
}


def _affected(key, cases):
    prefix, field = key.split(".", 1)
    targets = {key}
    if prefix == "field":
        targets.add("order." + field.split(".", 1)[0])
    elif prefix == "builder":
        targets.add("order." + "".join(k.title() for k in field.split("_")))
    return {
        k: sorted({op
                   for token in targets
                   for op in v.get("sites", {}).get(token, ())})
        for k, v in cases.items()
        if prefix == "api" or targets.intersection(v.get("uses", ()))
    }


def compare(before, after):
    """Report structural changes, replay failures and byte drift independently."""
    if before["manifest"] != after["manifest"] or before["cases"].keys() != after["cases"].keys():
        raise ValueError("different replay sets")
    old, new = before["features"], after["features"]
    changes = []
    for key in sorted(set(old) | set(new)):
        if old.get(key) == new.get(key):
            continue
        kind = "added" if key not in old else "removed" if key not in new else "changed"
        item = {
            "feature": key, "kind": kind, "before": old.get(key), "after": new.get(key), "baseline_uses":
            _affected(key, before["cases"]), "candidate_uses": _affected(key, after["cases"])
        }
        if key.startswith("VECTOR_OPS.") and kind == "added":
            ops, guard = _PATTERNS.get(key.split(".", 1)[1], ((), "Review this new op with the SDK owner."))
            item["review"] = {
                "requires":
                guard, "ops":
                list(ops), "candidates":
                sorted(k for k, c in after["cases"].items() if ops and set(ops) <= set(c.get("operations", ())))
            }
        changes.append(item)
    tests = []
    for name, base in before["cases"].items():
        current = after["cases"][name]
        stages = {"before": base["phase"], "after": current["phase"]}
        if base.get("ssa") != current.get("ssa"):
            raise ValueError(f"different fixture for {name}")
        if current["phase"] != "ok":
            status = "regression" if base["phase"] == "ok" else "unresolved"
        elif base["phase"] != "ok":
            status = "fixed"
        else:
            status = "passed"
        tests.append(
            dict(case=name, status=status, **stages, schedule_changed=base.get("schedule") != current.get("schedule"),
                 cpp_changed=base.get("cpp") != current.get("cpp")))
    return {
        "versions": [before["version"], after["version"]], "same_inputs":
        all(before["cases"][k].get("ssa") == after["cases"][k].get("ssa") for k in before["cases"]), "same_schema":
        before["schema"] == after["schema"], "same_sources": before["sources"] == after["sources"], "changes": changes,
        "tests": tests, "clean": all(t["after"] == "ok" for t in tests)
    }


def lock(snapshot):
    """Keep exact SDK and schema fingerprints without copying SDK code."""
    return {k: snapshot[k] for k in ("version", "schema", "sources")}


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")


def main():
    if sys.argv[1:2] == ["--probe"]:
        print(json.dumps(_probe(Path(sys.argv[2]), Path(sys.argv[3])), ensure_ascii=True))
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True, help="trusted baseline SDK ascend directory")
    parser.add_argument("--after", type=Path, required=True, help="trusted candidate SDK ascend directory")
    parser.add_argument("--manifest", type=Path, required=True, help="named, hashed Common IR SSA fixtures")
    parser.add_argument("--output", type=Path, required=True, help="new report directory")
    parser.add_argument("--lock", type=Path, help="also require an exact candidate SDK fingerprint")
    parser.add_argument("--timeout", type=int, default=300, help="per SDK in seconds")
    parser.add_argument("--require-schema", action="store_true", help="fail if schema changes")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("timeout must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    snapshots = []
    for name in ("before", "after"):
        try:
            snapshot = probe(getattr(args, name), args.manifest, args.timeout)
        except (ValueError, OSError, subprocess.TimeoutExpired, RuntimeError) as exc:
            _write(args.output / "failure.json", {"sdk": name, "error": str(exc)})
            print(f"{name} SDK probe failed. See failure.json", file=sys.stderr)
            return 2
        _write(args.output / (name + ".json"), snapshot)
        snapshots.append(snapshot)
    report = compare(*snapshots)
    current = lock(snapshots[1])
    _write(args.output / "candidate.lock.json", current)
    report["lock_match"] = current == json.loads(args.lock.read_bytes()) if args.lock else None
    _write(args.output / "impact.json", report)
    print(
        json.dumps({
            "tests": len(report["tests"]), "changes": len(report["changes"]), "clean": report["clean"], "lock_match":
            report["lock_match"]
        }))
    return int(not report["clean"] or report["lock_match"] is False
               or (args.require_schema and not report["same_schema"]))


if __name__ == "__main__":
    raise SystemExit(main())
