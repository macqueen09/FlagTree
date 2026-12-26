"""Capture the verified FlagTree module before CommonIRToHIVM."""

from triton.compiler.compiler import ASTSource
from triton._C.libtriton import buffer_ir, ir, tle as tle_ir
from triton._C.libtriton.ascend import ir as ascend_ir
from triton.backends.ascend.compiler import AscendBackend
from triton.runtime import driver
from flagtree import _flagprism


def _context(backend):
    ctx = ir.context()
    ir.load_dialects(ctx)
    buffer_ir.load_dialects(ctx)
    tle_ir.load_dialects(ctx)
    tle_ir.dsa_ir.load_tile_dialects(ctx)
    ascend_ir.load_dialects(ctx)
    backend.load_dialects(ctx)
    _flagprism.load_dialects(ctx)
    return ctx


def parse_ttir(path, *, target=None):
    """Read an actual original JIT .ttir artifact through MLIR, not a text rewriter."""
    ctx = _context(AscendBackend(target if target is not None else driver.active.get_current_target()))
    module = ir.parse_mlir_module(str(path), ctx)
    module.context = ctx
    if not module.verify():
        raise ValueError("invalid original TTIR module")
    return module


def _frontend(kernel, signature, constants, *, agent=False, stage_memory=None, options=None, target=None,
              observe_initial=None):
    """Generate a module at the last shared stage before ttadapter."""
    if target is None:
        target = driver.active.get_current_target()
    backend = AscendBackend(target)
    source = ASTSource(kernel, signature, constants)
    opts = dict(source.parse_options(), **(options or {}))
    if agent:
        opts["tle_agent_intrinsics"] = True
    if stage_memory is not None:
        opts = dict(opts, tle_stage_memory=stage_memory)
    options = backend.parse_options(opts)
    stages = {}
    if agent:
        backend.add_agent_stages(stages, options, source.language)
    else:
        backend.add_stages(stages, options, source.language)
    expected = ["ttir", "agent_ir", "agent_so"] if agent else ["ttir", "ttadapter"]
    if list(stages)[:len(expected)] != expected:
        raise RuntimeError(f"Unexpected stage order: {list(stages)}")
    ctx = _context(backend)
    module = source.make_ir(target, options, backend.get_codegen_implementation(options), backend.get_module_map(), ctx)
    module.context = ctx
    if not module.verify():
        raise ValueError("unverified Common IR")
    if observe_initial is not None:
        observe_initial(module)
        if not module.verify():
            raise ValueError("invalid initial module after observation")
    module = stages["ttir"](module, {"target": target})
    if not module.verify():
        raise ValueError("invalid canonical Common IR")
    return module, stages


def compile_module(kernel, signature, constants, *, stage_memory=None, target=None, agent_intrinsics=False,
                   observe_initial=None):
    """Stop before CommonIRToHIVM. An explicit GPUTarget allows compilation offline.

    A diagnostic observer may inspect the verified module before optimization.
    It must neither modify nor retain the module. TTIR passes mutate it in place.
    """
    return _frontend(kernel, signature, constants, stage_memory=stage_memory, target=target,
                     options={"tle_agent_intrinsics": agent_intrinsics}, observe_initial=observe_initial)[0]


def compile_agent(kernel, signature, constants, *, shapes, blocks, folder, recipe="dav-2201", stage_memory=None,
                  scalars=None, options=None, aliases=None, checked_indices=False, dynamic_iterations=8,
                  descriptor=None, storage_offsets=None):
    """Opt into AscendBackend's explicit Agent IR stages and launcher ABI."""
    from pathlib import Path
    from .pipeline import check_target, save

    module, stages = _frontend(kernel, signature, constants, agent=True, stage_memory=stage_memory, options=options)
    check_target(module)
    meta = dict(shapes=shapes, blocks=blocks, folder=folder, recipe=recipe)
    if descriptor is not None and scalars is None:
        raise ValueError("a descriptor needs a JIT binding")
    if storage_offsets is not None and scalars is None:
        raise ValueError("storage offsets require a JIT binding")
    if aliases is not None and scalars is None:
        raise ValueError("explicit aliases require a JIT binding")
    if scalars is not None:
        meta["launch"] = dict(scalars=scalars, aliases=aliases, checked_indices=checked_indices,
                              dynamic_iterations=dynamic_iterations, descriptor=descriptor,
                              storage_offsets=storage_offsets)
    result = stages["agent_ir"](module, meta)
    launcher = stages["agent_so"](result, meta)
    if scalars is not None:
        launcher.argument_indices = tuple(meta["launch"]["permutation"])
    save(
        Path(folder) / "backend.json",
        dict(backend="AscendBackend", stages=list(stages), symbol=launcher.symbol, arch=launcher.arch),
    )
    return launcher
