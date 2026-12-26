"""Check the compiler process boundary without requiring CANN."""

import time
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from agent.runtime import _run_compiler, compile_lib


class CompileTests(unittest.TestCase):

    def test_status_and_diagnostics(self):
        cmd = [sys.executable, "-c", "import sys;print(5, file=sys.stderr);sys.exit(7)"]
        result = _run_compiler(cmd)
        self.assertEqual(result.returncode, 7)
        self.assertEqual(result.stdout.strip(), b"5")

    @unittest.skipUnless(sys.platform == "linux", "Linux compiler process group")
    def test_timeout_reaps_compiler_group(self):
        with tempfile.TemporaryDirectory() as path:
            child = Path(path, "child")
            cmd = [
                sys.executable, "-c", "import os,time,sys,pathlib\n"
                "if not os.fork():\n"
                " pathlib.Path(sys.argv[1]).write_text(str(os.getpid()))\n"
                "time.sleep(10)\n",
                str(child)
            ]
            with self.assertRaises(subprocess.TimeoutExpired):
                _run_compiler(cmd, timeout=1)
            pid = int(child.read_text())
            status = Path('/proc', str(pid), "stat")
            for _ in range(50):
                try:
                    if status.read_text().split()[2] == "Z":
                        return
                except (FileNotFoundError, ProcessLookupError):
                    return
                time.sleep(.01)
            self.fail("compiler worker survived the deadline")

    def test_unroll_timeout_only(self):
        command = ["bisheng", "-D__host__=", "-O2", "-o", "test.so"]
        with tempfile.TemporaryDirectory() as path, patch(
                "agent.runtime.compiler_cmd", return_value=command), patch("agent.runtime._run_compiler") as compiler:
            src = Path(path, "test.cpp")
            src.write_bytes(b"cpp")
            src.with_suffix(".so").write_bytes(b"so")
            compiler.side_effect = [
                subprocess.TimeoutExpired(command, 45, output=b"optimizer"),
                subprocess.CompletedProcess(command, 0, b"success"),
            ]
            info = compile_lib(src, "AIV")
            self.assertEqual(compiler.call_count, 2)
            self.assertEqual(info["command"], command + ["-fno-unroll-loops"])
            self.assertEqual(info["timeouts"], [dict(command=command, timeout=45)])
            self.assertEqual(src.with_suffix(".timeout.log").read_bytes(), b"optimizer")
            self.assertEqual(src.with_suffix(".build.log").read_bytes(), b"success")
            compiler.reset_mock()
            compiler.side_effect = [subprocess.CompletedProcess(command, 1, b"error: code")]
            with self.assertRaisesRegex(RuntimeError, "error: code"):
                compile_lib(src, "AIV")
            self.assertEqual(compiler.call_count, 1)

    def test_other_compilers_do_not_retry(self):
        for kind, cmd in [("AIV", ["bisheng"]), ("AIC", ["bisheng", "-D__host__="])]:
            with tempfile.TemporaryDirectory() as path, patch(
                    "agent.runtime.compiler_cmd", return_value=cmd), patch("agent.runtime._run_compiler") as compiler:
                compiler.side_effect = subprocess.TimeoutExpired(cmd, 150)
                with self.assertRaises(subprocess.TimeoutExpired):
                    compile_lib(Path(path, "test.cpp"), kind)
                compiler.assert_called_once_with(cmd, timeout=150)
