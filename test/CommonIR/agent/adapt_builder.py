"""Propose named builder arguments across two trusted local SDK revisions.

The edit is limited to existing converter calls. Neither an SDK nor a
checkout is modified. A diff is released for review only after replaying
both SDKs in fresh interpreters. This is not a semantic optimizer.
"""

import argparse
import ast
import difflib
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def _load():
    if __name__ == "__main__" and len(sys.argv) == 5 and sys.argv[1] == "--observe":
        sys.path.insert(0, str(Path(sys.argv[2]).resolve().parent))
    from agent import compat as module

    return module


compat = _load()

ROOT = Path(__file__).resolve().parent
PACKAGE = Path("python/triton/experimental/tle/agent")
# Only the data operands stay positional, and only if they did not move.
DATA = {"copy": ("dst", "src"), "reduce": ("op", "dst", "src"), "mmad": ("c", "a", "b")}


def signature(value):
    """Read a simple Python signature as data. Do not execute a default."""
    if not isinstance(value, str) or len(value) > 2048:
        raise ValueError("invalid SDK signature")
    tree = ast.parse(f"def f{value}: pass")
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("unsupported declaration")
    node = tree.body[0]
    a = node.args
    if (a.posonlyargs or a.vararg or a.kwarg or node.returns or len(node.body) != 1
            or not isinstance(node.body[0], ast.Pass) or not a.args or a.args[0].arg != "self"):
        raise ValueError("unsupported builder ABI")
    p = inspect.Parameter
    params = []
    defs = [None] * (len(a.args) - len(a.defaults)) + a.defaults
    for items, defaults, kind in [(a.args[1:], defs[1:], p.POSITIONAL_OR_KEYWORD),
                                  (a.kwonlyargs, a.kw_defaults, p.KEYWORD_ONLY)]:
        for arg, default in zip(items, defaults, strict=True):
            if arg.annotation or (default is not None and not isinstance(default, ast.Constant)):
                raise ValueError("expected literal defaults without annotations")
            params.append(p(arg.arg, kind, default=p.empty if default is None else default.value))
    return inspect.Signature(params)


def proposed(op, original, target, call):
    """Bind symbolic operands twice, checking names and evaluation order."""
    if any(isinstance(a, ast.Starred) for a in call.args) or any(k.arg is None for k in call.keywords):
        raise ValueError("argument unpacking requires manual review")
    old = list(original.parameters)
    new = list(target.parameters)
    stable = DATA[op]
    if tuple(old[:len(stable)]) != stable or tuple(new[:len(stable)]) != stable:
        raise ValueError("data operand order changed")
    if not set(old) <= set(new):
        raise ValueError("removed or renamed builder parameter")
    for k, param in target.parameters.items():
        if k in original.parameters:
            prev = original.parameters[k].default
            if type(prev) is not type(param.default) or prev != param.default:
                raise ValueError("changed default for " + k)
        elif param.default is not None:
            raise ValueError("unrecognized required or non-null parameter " + k)
    symbols = [object() for _ in call.args]
    kwargs = {kw.arg: object() for kw in call.keywords}
    before = original.bind(*symbols, **kwargs)
    leave = min(len(stable), len(symbols))
    names = old[leave:len(symbols)]
    more = dict(zip(names, symbols[leave:], strict=True))
    named = {**more, **kwargs}
    after = target.bind(*symbols[:leave], **named)
    if dict(before.arguments) != dict(after.arguments):
        raise ValueError("binding changed")
    try:
        old_style = target.bind(*symbols, **kwargs)
        risk = dict(old_style.arguments) != dict(before.arguments)
    except TypeError:
        risk = True
    if not names:
        return [], risk
    # The former positional values precede the existing keywords in the
    # candidate. The original expression order must not change.
    return names, risk


def rewrite(source, deltas):
    """Rewrite only checked calls. Retain the exact bytes of each operand."""
    tree = ast.parse(source)
    changes = []
    edits = []
    lines = source.encode("utf-8").splitlines(keepends=True)
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call) or not isinstance(n.func, ast.Attribute):
            continue
        op = n.func.attr
        if op not in deltas or ast.unparse(n.func.value) not in ("self.b", "b"):
            continue
        before, after = deltas[op]
        fields, risk = proposed(op, before, after, n)
        if not fields:
            continue
        args = n.args[-len(fields):]
        n.args = n.args[:-len(fields)]
        added = []
        for name, arg in zip(fields, args, strict=True):
            edits.append((arg.lineno - 1, arg.col_offset, name.encode() + b"="))
            added.append(ast.keyword(arg=name, value=arg))
        n.keywords = added + n.keywords
        changes.append(dict(op=op, line=n.lineno, fields=fields, binding_would_change=risk))
    wrapped = set()
    for i, column, prefix in sorted(edits, reverse=True):
        row = lines[i]
        line = row[:column] + prefix + row[column:]
        # Break before the last named argument of a long one-line call.
        if i not in wrapped and len(row.rstrip()) + sum(len(s) for j, _, s in edits if j == i) > 120:
            fn = next((c for c in ast.walk(tree) if isinstance(c, ast.Call) and c.lineno == i +
                       1 and c.end_lineno == i + 1 and any(k.value.col_offset == column for k in c.keywords)), None)
            if fn and fn.func.end_col_offset is not None:
                line = row[:column].rstrip() + b"\n" + b" " * (fn.func.end_col_offset + 1) + prefix + row[column:]
                wrapped.add(i)
        lines[i] = line
    text = b"".join(lines).decode("utf-8")
    # A redundant pair of parentheses can move an AST offset inside an
    # expression. Reject any edit that fails to parse as the intended tree.
    if ast.dump(ast.parse(text)) != ast.dump(tree):
        raise ValueError("ambiguous source coordinates")
    for change in changes:
        change["candidate_line"] = change["line"] + sum(i + 1 < change["line"] for i in wrapped)
    return text, changes


def stage(src, dest, baseline, target):
    deltas = {}
    missing = []
    for op in sorted(DATA):
        key = "builder." + op
        old, new = baseline["features"][key], target["features"].get(key)
        if new is None:
            missing.append(op)
        elif old != new:
            deltas[op] = signature(old), signature(new)
    if missing:
        raise ValueError("missing builder methods: " + ", ".join(missing))
    diff = []
    records = []
    dest.mkdir()
    for path in sorted(src.glob("*.py")):
        if path.is_symlink() or path.parent != src:
            raise ValueError("expected regular package files")
        original = path.read_text(encoding="utf-8")
        proposed_text, sites = rewrite(original, deltas)
        (dest / path.name).write_bytes(proposed_text.encode("utf-8"))
        if not sites:
            continue
        rel = (PACKAGE / path.name).as_posix()
        diff.extend(
            difflib.unified_diff(original.splitlines(True), proposed_text.splitlines(True), fromfile="a/" + rel,
                                 tofile="b/" + rel))
        records.extend(dict(file=rel, **site) for site in sites)
    return "".join(diff), records


def observe(folder, sdk, manifest):
    # Executed only in the isolated child. Record the caller of each
    # builder method to distinguish exercised and unexercised patch sites.
    files = {str(f.resolve()): f.name for f in folder.glob("*.py")}
    hits = set()

    def watch(frame, event, arg):
        if event == "call" and frame.f_code.co_name in DATA:
            caller = frame.f_back
            if caller and caller.f_code.co_filename in files:
                hits.add((files[caller.f_code.co_filename], caller.f_lineno, frame.f_code.co_name))

    sys.setprofile(watch)
    try:
        result = compat._probe(sdk, manifest)
    finally:
        sys.setprofile(None)
    print(json.dumps([result, sorted(hits)], ensure_ascii=True))


def trial(folder, sdk, manifest, timeout):
    cmd = [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--observe", str(folder), str(sdk), str(manifest)]
    proc = subprocess.run(cmd, timeout=timeout, capture_output=True, check=True)
    return json.loads(proc.stdout)


def verify(original, candidate, *, accept_repairs=False):
    if compat.lock(original) != compat.lock(candidate):
        raise ValueError("SDK changed during replay")
    summary = compat.compare(original, candidate)
    repaired = []
    for row in summary["tests"]:
        name = row["case"]
        a, b = original["cases"][name], candidate["cases"][name]
        if row["status"] == "fixed" and accept_repairs:
            repaired.append(name)
            continue
        if (row["before"] != row["after"] or row["cpp_changed"] or row["schedule_changed"]
                or a.get("error") != b.get("error") or a.get("common") != b.get("common")):
            raise ValueError("unexpected replay difference: " + name)
    if accept_repairs and not summary["clean"]:
        raise ValueError("candidate SDK still has failing cases")
    return dict(cases=len(summary["tests"]), passed=sum(c["after"] == "ok" for c in summary["tests"]),
                repaired=repaired)


def suite(paths, dest):
    """Combine overlapping suites without granting paths outside a manifest."""
    dest.mkdir()
    merged = {}
    for path in paths:
        root = path.resolve().parent
        for name, case in json.loads(path.read_bytes()).items():
            src = (root / case["file"]).resolve()
            if not src.is_relative_to(root):
                raise ValueError("fixture path escapes its manifest")
            raw = src.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if digest != case["sha256"]:
                raise ValueError("unexpected fixture bytes: " + name)
            record = dict(case, file=digest + ".json")
            if name in merged and merged[name] != record:
                raise ValueError("conflicting input: " + name)
            merged[name] = record
            (dest / record["file"]).write_bytes(raw)
    manifest = dest / "cases.json"
    compat._write(manifest, merged)
    return manifest


def exercise(edits, hits_a, hits_b):
    for item in edits:
        key = [Path(item["file"]).name, item["candidate_line"], item["op"]]
        item.update(before_hit=key in hits_a, after_hit=key in hits_b)
    return all(e["after_hit"] for e in edits)


def run(args):
    target = args.output
    target.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as temp:
        manifest = suite(args.manifest, Path(temp) / "suite")
        assess(args, target, manifest)


def assess(args, target, manifest):
    expected = json.loads(args.lock.read_bytes())
    before, after = [p.resolve() for p in (args.before, args.after)]
    original = Path(compat.__file__).resolve().parent
    if original != (ROOT.parents[2] / PACKAGE).resolve():
        raise ValueError("run with this checkout's TLE directory on PYTHONPATH")
    baseline = compat.probe(before, manifest, args.timeout)
    candidate = compat.probe(after, manifest, args.timeout)
    if compat.lock(candidate) != expected:
        raise ValueError("the target SDK is not the approved snapshot")
    with tempfile.TemporaryDirectory() as tmp:
        package = Path(tmp).resolve() / "agent"
        patch, edits = stage(original, package, baseline, candidate)
        replay_a, hits_a = trial(package, before, manifest, args.timeout)
        replay_b, hits_b = trial(package, after, manifest, args.timeout)
        first = verify(baseline, replay_a)
        second = verify(candidate, replay_b, accept_repairs=True)
    covered = exercise(edits, hits_a, hits_b)
    raw = patch.encode()
    report = dict(status="review_only" if edits else "no_edit", before=first, after=second, edits=edits,
                  baseline=compat.lock(baseline), candidate=expected, manifest=candidate["manifest"],
                  sha256=hashlib.sha256(raw).hexdigest())
    if not covered:
        report["status"] = "missing_coverage"
    compat._write(target / "binding-report.json", report)
    if not covered:
        raise ValueError("candidate has unexercised builder call sites")
    if edits:
        (target / "builder.patch").write_bytes(raw)
    print(json.dumps(dict(changes=len(edits), exercised=sum(e["after_hit"] for e in edits), before=first,
                          after=second)))


def main():
    if len(sys.argv) == 5 and sys.argv[1] == "--observe":
        observe(*(Path(x) for x in sys.argv[2:]))
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--manifest", type=Path, nargs="+",
                        default=[ROOT / "compat_cases.json", ROOT / "builder_cases.json"])
    parser.add_argument("--lock", type=Path, default=ROOT / "sdk.lock.json")
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("timeout must be positive")
    try:
        run(args)
    except (KeyError, OSError, SyntaxError, RuntimeError, TypeError, ValueError, subprocess.SubprocessError) as exc:
        print(f"Builder adaptation stopped: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
