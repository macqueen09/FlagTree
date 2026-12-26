"""Opt-in static-shape path, separate from the original FlagTree compiler cache."""

import json
from math import prod
import re
from pathlib import Path
from cake_ir import to_dict, format_schedule
from .sdk_worker import verify_and_emit
from .reader import capture, require
from .lower import lower
from .runtime import Launcher, compile_lib, actual_device, digest

# Bound replay, including static special functions with hundreds of loop
# iterations. Both entry points perform the full strict SDK checks.
PROOF_OPTIONS = {"max_steps": 3_500_000}


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf8")


def materialize(module, shapes, blocks, folder, target="dav-2201", *, launch=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "common.mlir").write_text(module.str_nodebug())
    (folder / "locations.mlir").write_text(str(module))
    graph = capture(module)
    if launch is not None:
        from .abi import bind_grid, specialize

        save(folder / "raw.json", graph)
        descriptor = launch.get("descriptor")
        if descriptor is not None:
            from .descriptors import expand_table

            require(descriptor["index"] not in launch["scalars"], "descriptor cannot be a scalar")
            graph = expand_table(graph, descriptor, blocks, launch["scalars"])
        require(len(graph["args"]) == len(shapes) + len(launch["scalars"]), "invalid JIT ABI arity")
        if any(prod(s) == 0 for s in shapes):
            require(not any(op["name"] == "tt.ptr_to_int" for op in graph["ops"]),
                    "a nullable argument cannot use the non-null pointer specialization")
        aliases = launch.get("aliases")
        offsets = launch.get("storage_offsets")
        if offsets is not None:
            require(isinstance(offsets, (list, tuple)) and len(offsets) == len(shapes), "invalid storage offset arity")
            require(all(type(k) is int and (k == 0 or 0 < k < prod(s)) for k, s in zip(offsets, shapes)),
                    "pointer origin outside its GM storage")
        graph, permutation = specialize(graph, launch["scalars"], aliases=aliases, grid=blocks, storage_offsets=offsets)
        if aliases is not None:
            require(all(tuple(s) == tuple(shapes[i]) for s, i in zip(shapes, aliases, strict=True)),
                    "tied GM operands require identical extents")
        graph, permutation = bind_grid(
            graph,
            permutation,
            blocks,
            dynamic_iterations=launch.get("dynamic_iterations", 0) if launch.get("checked_indices") else 0,
        )
        shapes = [shapes[i] for i in permutation]
        require(all(all(type(n) is int and n > 0 for n in shape) for shape in shapes),
                "an active pointer has empty or invalid storage")
        launch.update(permutation=list(permutation), shapes=shapes)
        save(folder / "arguments.json", launch)
    save(folder / "ssa.json", graph)
    sched, trace = lower(graph, shapes, blocks, target, checked_indices=bool(launch and launch.get("checked_indices")))
    save(folder / "trace.json", trace)
    save(folder / "schedule.json", to_dict(sched))
    (folder / "schedule.txt").write_text(format_schedule(sched))
    report, code = verify_and_emit(sched, PROOF_OPTIONS)
    save(folder / "verification.json", report)
    require(report["status"] == "valid", f"Agent IR verifier: {report['status']} {report['diagnostics'][:2]}")
    require(isinstance(code, str) and code.strip(), "missing SDK output")
    src = folder / (sched.name + ".cpp")
    src.write_text(code)
    return sched, src


def build(module, shapes, blocks, folder, target="dav-2201"):
    check_target(module)
    sched, src = materialize(module, shapes, blocks, folder, target)
    return link_library(sched, src, shapes, blocks, target)


def check_target(module):
    _, arch = actual_device()
    targets = re.findall(r'hacc\.target = #hacc\.target<"([^"]+)">', module.str_nodebug())
    require(targets == [arch], f"expected a Common IR module for {arch}, got {targets}")


def link_library(sched, src, shapes, blocks, target):
    device, arch = actual_device()
    blocks = prod(blocks) if type(blocks) in (list, tuple) else blocks
    physical = sched.launch["aic"] or sched.launch["aiv"]
    if physical != blocks:
        trace = json.loads((src.parent / "trace.json").read_text(encoding="utf-8"))
        require(
            physical == sched.launch["aiv"] == 1 and blocks > 1 and trace
            and all(r.get("serial_programs") == blocks for r in trace), "unvalidated logical grid")
    require(sched.target == target, "recipe mismatch")
    info = compile_lib(src, "AIC" if sched.launch["aic"] else "AIV")
    graph = json.loads((src.parent / "ssa.json").read_text(encoding="utf-8"))
    logical = tuple(graph["types"][k].removeprefix("!tt.ptr<").removesuffix(">") for k in graph["args"])
    checked = sched.params[-1].name == "address_status"
    if checked:
        shapes = [*shapes, (1, )]
        logical = (*logical, "i32")
    launcher = Launcher(src, info, sched, shapes, logical=logical, checked=checked)
    save(
        src.parent / "artifact.json",
        dict(
            route="agent",
            device=device,
            soc=arch,
            recipe=target,
            blocks=physical,
            logical_blocks=blocks,
            shapes=shapes,
            logical_types=logical,
            storage_types=[p.dtype for p in sched.params],
            checked_indices=checked,
            symbol=launcher.symbol,
            source=src.name,
            library=src.with_suffix(".so").name,
            common=digest((src.parent / "common.mlir").read_bytes()),
            schedule=digest((src.parent / "schedule.json").read_bytes()),
            **info,
        ),
    )
    return launcher
