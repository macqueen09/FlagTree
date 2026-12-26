"""Build fresh per-architecture libraries. Never load another target's npubin."""

import ctypes as ct
import os
import hashlib
from pathlib import Path
import subprocess
import signal
import json
from math import prod


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def compiler_cmd(src, so, kind):
    dev = Path(os.environ["ASCEND_HOME_PATH"]) / "aarch64-linux"
    includes = [
        "include",
        "asc/include",
        "asc/include/basic_api",
        "tikcpp/tikcfw",
        "tikcpp/tikcfw/interface",
        "tikcpp/tikcfw/impl",
    ]
    arch = {"AIV": "dav-c220-vec", "AIC": "dav-c220-cube"}[kind]
    # CANN 9.0.0 lacks the host annotation used by the SDK's scalar helper
    # templates. Keep __aicore__ intact. Do not override other SDK versions.
    compat = ["-D__host__="] if "cann-9.0.0" in str(dev.resolve()) else []
    return [
        "bisheng",
        "-xcce",
        str(src),
        "--cce-aicore-arch=" + arch,
        *compat,
        "-O2",
        "-std=c++17",
        "-fPIC",
        "-shared",
        *["-I" + str(dev / i) for i in includes],
        "-L" + str(dev / "lib64"),
        "-lruntime",
        "-lascendcl",
        "-o",
        str(so),
    ]


def _run_compiler(command, timeout=150):
    """Collect diagnostics and stop both the driver and cc1 on interruption."""
    # On Ascend Linux, killing just the driver leaves optimizer workers
    # orphaned. Only signal the private process group started by this call.
    isolated = os.name == "posix"
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          start_new_session=isolated) as proc:
        try:
            output = proc.communicate(timeout=timeout)[0]
        except BaseException:
            try:
                if isolated:
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
            except ProcessLookupError:
                pass
            proc.wait()
            raise
        return subprocess.CompletedProcess(command, proc.returncode, output)


def compile_lib(src, kind):
    so = src.with_suffix(".so")
    command = compiler_cmd(src, so, kind)
    # Some scalar broadcast loops in CANN 9.0.0 stall inside the unroller.
    # Retry only a timeout, keep -O2, and preserve both command lines.
    retry = kind == "AIV" and "-D__host__=" in command
    history = []
    while True:
        try:
            proc = _run_compiler(command, timeout=45 if retry else 150)
            break
        except subprocess.TimeoutExpired as error:
            suffix = ".timeout.log" if retry else ".build.log"
            src.with_suffix(suffix).write_bytes(error.output or b"")
            if not retry:
                raise
            history.append(dict(command=command, timeout=error.timeout))
            command = [*command, "-fno-unroll-loops"]
            retry = False
    src.with_suffix(".build.log").write_bytes(proc.stdout)
    if proc.returncode:
        log = proc.stdout.decode(errors="replace")
        errors = [s for s in log.splitlines() if "error:" in s]
        raise RuntimeError("bisheng: " + ("\n".join(errors[:4]) or log)[:1400])
    data = dict(command=command, cpp=digest(src.read_bytes()), so=digest(so.read_bytes()), returncode=proc.returncode)
    if history:
        data["timeouts"] = history
    src.with_suffix(".build.json").write_text(json.dumps(data, indent=2))
    return data


def actual_device():
    import torch
    import torch_npu  # noqa: F401 -- register the NPU backend
    import triton
    from triton.experimental.tle import backends
    from triton.backends.ascend.compiler import AscendBackend

    device = torch.npu.current_device()
    name = torch.npu.get_device_name(device)
    target = triton.runtime.driver.active.get_current_target()
    if not (triton.__version__.startswith("3.5.") and backends.BACKEND == "ascend"
            and triton.backends.backends["ascend"].compiler is AscendBackend and target.backend == "npu"
            and target.arch == name and name in ("Ascend910B4-1", "Ascend910_9382")):
        raise RuntimeError(f"unvalidated FlagTree/SoC pair: {triton.__version__} {target} {name}")
    return device, name


class LoopLimitExceeded(RuntimeError):
    """The checked launch restored all outputs before reporting a trip overflow."""


class Launcher:
    """Flat pointer ABI, checked shapes and no input/output storage overlap."""

    def __init__(self, src, build, sched, shapes, *, logical=None, checked=False):
        import torch
        import re

        self.device, self.arch = actual_device()
        self.shapes = tuple(map(tuple, shapes))
        if len(self.shapes) != len(sched.params) or any(
                min(shape) <= 0 or prod(shape) != prod(param.shape)
                for shape, param in zip(self.shapes, sched.params, strict=True)):
            raise ValueError("ABI extents disagree with schedule")
        access = [p.access for p in sched.params]
        if (any(a not in ("r", "rw", "w") for a in access) or access[-1] == "r"
                or access != sorted(access, key=("r", "rw", "w").index)):
            raise ValueError("expected read-only inputs, read-write tensors, then outputs")
        types = {
            "f64": torch.float64, "f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16, "i1": torch.bool,
            "i32": torch.int32, "i16": torch.int16, "i8": torch.int8, "i64": torch.int64
        }
        for key, attr in (("f8E4M3FN", "float8_e4m3fn"), ("f8E5M2", "float8_e5m2")):
            if hasattr(torch, attr):
                types[key] = getattr(torch, attr)
        self.checked = checked
        if checked and (sched.params[-1].name != "address_status" or sched.params[-1].dtype != "i32"
                        or sched.params[-1].access != "w" or self.shapes[-1] != (1, )):
            raise ValueError("invalid address status ABI")
        self.access = tuple(access)
        storage = tuple(p.dtype for p in sched.params)
        logical = storage if logical is None else tuple(logical)
        compatible = {("bf16", "i16"), ("f64", "i64"), ("i1", "i8"), ("f8E4M3FN", "i8"), ("f8E5M2", "i8")}
        if any(t not in types or (t != s and (t, s) not in compatible) for t, s in zip(logical, storage, strict=True)):
            raise ValueError("device storage is not binary-compatible with the pointer ABI")
        self.dtypes = tuple(types[t] for t in logical)
        self.blocks = sched.launch["aiv"] or sched.launch["aic"]
        so = src.with_suffix(".so")
        if digest(so.read_bytes()) != build["so"] or digest(src.read_bytes()) != build["cpp"]:
            raise RuntimeError("source or library hash mismatch")
        self.lib = ct.CDLL(str(so.resolve()))
        pins = re.search(r'cake_target_pins\(\) \{ return "([^"]+)"', src.read_text())
        self.lib.cake_target_pins.restype = ct.c_char_p
        if not pins or self.lib.cake_target_pins().decode() != pins[1]:
            raise RuntimeError("wrong backend target fingerprints")
        self.symbol = "launch_" + sched.name
        self.fn = getattr(self.lib, self.symbol)
        self.fn.argtypes = [ct.c_void_p] * len(self.dtypes) + [ct.c_uint32, ct.c_void_p]
        self.fn.restype = None

    def bind(self, args):
        import torch

        if torch.npu.current_device() != self.device:
            raise RuntimeError("active device changed")
        if self.checked:
            if getattr(torch.npu, "is_current_stream_capturing", lambda: False)():
                raise RuntimeError("synchronous address status is incompatible with graph capture")
            device = args[0].device if args else torch.device("npu", self.device)
            status = torch.empty((1, ), dtype=torch.int32, device=device)
            args = (*args, status)
        ranges = []
        for tensor, shape, dtype in zip(args, self.shapes, self.dtypes, strict=True):
            if (tensor.device.type != "npu" or tensor.device.index != self.device or tuple(tensor.shape) != shape
                    or tensor.dtype != dtype or not tensor.is_contiguous() or not tensor.data_ptr()
                    or tensor.data_ptr() % 32):
                raise ValueError("invalid device, shape, dtype, contiguity or 32-byte alignment")
            lo = tensor.data_ptr()
            ranges.append((lo, lo + tensor.numel() * tensor.element_size()))
        for i, (a, b) in enumerate(ranges):
            for j, (c, d) in enumerate(ranges[i + 1:], i + 1):
                if self.access[i] == self.access[j] == "r":
                    continue
                if a < d and c < b:
                    raise ValueError("overlapping operands")
        stream = torch.npu.current_stream()
        argv = tuple(x[0] for x in ranges) + (self.blocks, int(stream.npu_stream))

        def invoke():
            # Strong references to tensors and the stream for the bound call.
            _ = (args, stream)
            self.fn(*argv)
            if self.checked:
                error = int(status.item())
                if error & 1:
                    raise IndexError("indirect address outside tensor storage")
                if error & 2:
                    raise ValueError("conflicting non-atomic store to tensor storage")
                if error & 8:
                    raise IndexError("conditional device trap, original outputs restored")
                if error & 4:
                    raise LoopLimitExceeded("dynamic iteration limit exceeded")
                if error:
                    raise RuntimeError(f"unexpected device address status {error}")

        return invoke
