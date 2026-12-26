# Ascend TLE and Common IR to Agent IR

This is an opt-in path for the FlagTree 3.5 Ascend backend. Its output is a verified schedule and a freshly compiled, shape-specialized launcher. Ordinary JIT compilation keeps the existing `ttir → ttadapter` route. The Python package is under [triton.experimental.tle.agent](../../../python/triton/experimental/tle/agent/).

## Scope and prerequisites

- Use a matching FlagTree Python tree, native extension and Ascend plugin. A stock Triton import invalidates the experiment. The tests use Python 3.11, CANN 9.0.0 and an Ascend 910B4. A different SoC requires a fresh build and separate device qualification.
- The optional SDK is the Ascend Python package from FlagEvoCompiler. Point `SDK` at its `ascend` directory containing `cake_ir`. The tested snapshot is identified by [sdk.lock.json](sdk.lock.json). The version string alone does not identify the interface. No SDK sources or binaries are bundled here.
- Use a fresh output directory for each run. The scripts execute trusted local kernel definitions. They are intended for an isolated development machine or worker.

## Host tests and SDK migration

From the FlagTree root, run the following in the existing environment. This mode imports the converter as `agent` so it can run without initializing a device.

```bash
export RUN="$(mktemp -d)"
export FT="$PWD"
export QA="$FT/test/CommonIR/agent"
export PYTHONPATH="$FT/python/triton/experimental/tle:$SDK:$QA:${PYTHONPATH:-}"
python -c 'import agent, cake_ir; print(agent.__file__, cake_ir.__file__)'
python -m unittest discover -s "$QA" -p 'test_*.py'
python -m agent.compat --before "${OLD_SDK:-$SDK}" --after "$SDK" \
  --manifest "$QA/compat_cases.json" --lock "$QA/sdk.lock.json" \
  --output "$RUN/compat" --timeout 600
```

The example creates a fresh `RUN` directory. Set `OLD_SDK` to a trusted baseline if comparing two revisions. Verify that tests requiring the optional SDK ran. The two probes use separate Python processes. Each replays the same hashed SSA fixtures. The report separates schema changes, affected operations, verifier failures, schedule changes and C++ changes. `--require-schema` additionally rejects any schema drift. An unsuccessful comparison returns a nonzero exit code. Review `impact.json`, `before.json` and `after.json` before accepting a new fingerprint. Preserve the previous lock and add a failing example when extending the converter.

A compatibility report locates candidate sites. Reviewing changes to layouts, addressability, arithmetic and synchronization still requires a semantic decision and device checks. The probe never patches or installs an SDK.

### Propose builder signature edits

After reviewing and approving a target SDK fingerprint, try a bounded migration on a local checkout. Run the following from the FlagTree root using the variables above.

```bash
python "$QA/adapt_builder.py" --before "$OLD_SDK" --after "$SDK" \
    --lock "$QA/sdk.lock.json" --output "$RUN/bindings"
if test -f "$RUN/bindings/builder.patch"; then
    git apply --check "$RUN/bindings/builder.patch"
fi
```

The tool reads the two SDK signatures in isolated Python processes. It proposes replacing trailing positional options with their original parameter names for recognized `copy`, `reduce` and `mmad` builder calls. The data operands keep their order. A change to optional parameters can justify making the binding explicit even when the old call remains valid. Each record identifies whether the current positional binding would actually change.

The candidate package lives in a temporary directory. The default replay combines [contract fixtures](compat_cases.json) with [builder call sites](builder_cases.json) and deduplicates shared cases. It checks hashes, binding identity, expression order, previous failures, serialized schedules and generated C++ within each SDK revision. An isolated profiler records executed calls. The report names unexercised sites. A changed default, ambiguous parameter rename, changed data operand order, uncovered edit or failed target case blocks patch output. Replaying only the contract set with `--manifest "$QA/compat_cases.json"` can demonstrate the coverage guard when a proposed change also affects a windowed matrix multiply.

Review `binding-report.json` before trying the diff in a separate branch. Changes to mathematical behavior, layouts, synchronization or memory ownership need additional rules and numerical tests. This command neither applies the diff nor changes an SDK or a lock file.

## Device smoke tests

Check occupancy with `npu-smi info` and expose one available card to the worker. Set the CANN environment in the same shell. Keep the existing build's library paths.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export FLAGTREE_BACKEND=ascend
export PYTHONPATH="$FT/python:$SDK:$QA:${PYTHONPATH:-}"
python - <<'PY'
import torch, torch_npu, triton, triton._C.libtriton, cake_ir
from triton.experimental.tle import backends
assert torch.npu.device_count() == 1 and backends.BACKEND == "ascend"
print(triton.__version__, triton.__file__, triton._C.libtriton.__file__)
print(triton.runtime.driver.active.get_current_target(), cake_ir.__file__)
PY
python "$QA/device_tuples.py" --device-output "$RUN/tuples"
python "$QA/device_memory.py" "$RUN/memory" --agent-only
python "$QA/device_checked.py" "$RUN/indices"
python "$QA/device_unsigned.py" "$RUN/unsigned"
python "$QA/device_integer_float.py" "$RUN/conversions"
python "$QA/device_power.py" "$RUN/powers"
python "$QA/device_portable.py" "$RUN/portable"
```

Use a Python environment where the Ascend plugin is built and installed for this checkout. If the build produces a staged package, use that package on `PYTHONPATH` in place of `$FT/python`. Do not mix files across compiler revisions. The default driver and target are checked again on each compile.

## Compiler contract

| Boundary | Implementation | Evidence and rejection conditions |
| --- | --- | --- |
| Frontend | `front.py`, `AscendBackend.add_agent_stages` | Verifies the original module and canonical TTIR. The new chain is `ttir → agent_ir → agent_so` in SIMD mode. The target in the module must match the active device. |
| Memory and layout | `language/dsa`, `native_views.py`, `private.py` | Masked lanes remain explicit. Block-pointer extents and descriptor boundaries are intersected. TensorView metadata and supported CTA-local operations have explicit checks. |
| Common IR reader | `reader.py`, `structured.py`, `abi.py`, `control.py` | Tracks SSA identity, typed operands and results, region arguments, iteration state, pointer origins and aliases. Unsupported effects, unproven layouts and ambiguous writes produce diagnostics. |
| Scheduling | `lower.py`, `dense.py`, `lanes.py`, `tensor.py`, `packed.py` | Uses a compatible vector, Cube or scalar schedule. Bounded programs can serialize logical programs onto one physical AIV. Inspect the selected route and synchronization in the trace. |
| Arithmetic | `scalar.py`, `bf16.py`, `fp8.py`, `binary64.py`, `math64.py` | Bit-preserving storage views and explicitly lowered arithmetic. Scalar BF16 uses 16-bit storage. The software binary64 subset is expensive and does not imply arbitrary binary64 hardware support. |
| Verification | `pipeline.py`, `validate.py`, `sdk_worker.py` | The SDK must return `valid` before emitting C++. A timeout, unknown operation or exhausted analysis budget fails validation. The host corpus checker also round-trips the serialized schedule. |
| Execution | `runtime.py`, `checked.py` | Compiles fresh code with BiSheng. Checks device, shape, dtype, contiguity, alignment and overlap. Checked dynamic addressing adds a status tensor. A checked call synchronizes when reading its status. |

### Replaying larger proofs

A device process can already own runtime threads when a multi-group SDK replay starts. For a launch dimension of at least four with torch_npu or other Python threads present, the compiler uses a separate Python process to analyze and emit the same schedule. It verifies the SDK location, round-trip serialization and request digest. The worker receives the existing proof limits, has a 30-minute time limit and runs in a private process group on Linux. The caller rejects invalid proofs, missing outputs and failed workers. Choose `CAKE_REPLAY_WORKERS` according to available host CPU capacity. Keep enough host RAM for both the parent and the analysis.

For large reductions, unrolled inverse transforms or software floating-point arithmetic, check schedule size and SDK validation cost before increasing the specialization. A small valid tile does not imply that a full unrolled matrix fits the target. The private slice optimization in `liveness.py` only reuses storage when the exact read/write sequence and final use allow it.

The single-program dot retry in `columns.py` runs only after the ordinary lowering exhausts private storage. It requires a straight-line graph with one shared output-column axis, independent GM outputs and constant bounds for every changed block store. Each affected global load must exclude the discarded suffix. A reduction along that axis, a live input, a volatile load, an escaping tile or another incompatible use precludes compaction. Only the scheduling view shrinks. The source specialization and caller-visible dimensions stay fixed. The converter retains the original graph if the proof fails. A smaller candidate must still pass the same verifier and code generator.

For example, an output of width eight may be computed by a wider block when the source always compares the lane to eight and guards the final store. A proof for that specialization is not transferable to a call with sixteen live columns. Check the scheduled storage, read and write sets, and the state update against an independent expression. Inspect `test_columns.py` for positive and negative cases.

### Calling the compiler

`device_tuples.py` is a small runnable example. Use `compile_module` to stop at Common IR. Its optional diagnostic hook `observe_initial` sees the verified module before optimization. Capture data synchronously and leave the module unchanged. Use `compile_agent` for the complete route. Pass shapes in pointer argument order, physical extents in elements, a one- to three-dimensional grid, and a fresh output directory. Use `scalars={}` for the JIT specialization path even when every argument is a pointer. For runtime scalar arguments supply their flattened argument indices and values. Pass only the launcher's `argument_indices` to `bind`, in the returned order. This permutation incorporates captures, inactive operands and input/output order.

`tle_stage_memory` enables explicit memory staging. `tle_precise_math` enables the precise math path where supported. The process defaults `FLAGTREE_ASCEND_TLE_MEMORY` and `FLAGTREE_ASCEND_TLE_PRECISE_MATH` are read before JIT specialization. `tle_agent_intrinsics` is scoped to the Agent route. Never send a module containing the private Agent-only intrinsic to the ordinary backend.

### What to inspect

A successful device compilation writes `common.mlir`, `locations.mlir`, `ssa.json`, `trace.json`, `schedule.json`, `schedule.txt`, `verification.json`, C++ source, a build log, build metadata, a shared library, `artifact.json` and `backend.json`. The JIT route also records the raw graph and specialized arguments. The JSON receipts tie the inputs to the approved schedule and the library loaded by that process. Use the independent CPU references, red zones and mutation checks to validate the launch. Compiler verification alone establishes neither numerical equivalence nor speed.

### Precision and memory checks

The AIV path stores BF16 as 16-bit words when the scalar unit cannot convert BF16 directly. The device corpus uses exactly representable FP32 references for those words. Wide integer conversion keeps high-order bits with a sticky bit, rounds through a signed 32-bit conversion and restores a power-of-two scale. The regression cases straddle ties, both sign boundaries and words with nonzero high and low halves. They compare the complete result and the red zones against an integer rounding oracle.

Binary64 arithmetic uses the original 64-bit storage. An all-double `tt.dot` retains its accumulator across K, with a software fused multiply-add on each step. A direct conversion to binary16 rounds once at the destination precision. These paths expand into many scalar operations. The verification budget depends on the tile and any checked indirect accesses. Record an inconclusive attempt even when a smaller specialization succeeds.

For tensor corpus runs, first use `device_tensor_corpus.py --cpu-only` with a matching capture, emitted build directory and a trusted input module. The module supplies `sample` and may supply `cross_check` to compare replay with an independent mathematical reference. Review all indirect data before the device pass. Use the same selection and seeds with the verified native libraries. The device runner rechecks all unchanged lanes and guard words. A successful assertion or an inactive launch alone cannot establish output values.

### Boundaries

The implementation validates particular shapes, strides, data types, scalar bindings and schedules. It does not guarantee all input distributions or all branches of a public operation. Kernels requiring unsupported cross-program ordering, arbitrary pointer tables, an unbounded loop, a larger memory tile or a different target must be partitioned, specialized or rejected. Never change an inconclusive verifier result to a pass. Do not count the native backend, an unexecuted branch or a host result as an Agent launch.
