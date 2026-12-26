"""A malformed capture should not suppress the other rows in a corpus run."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from device_tensor_corpus import run
from reference import Pointer, ScalarProgram
from tensor_reference import TensorProgram


class TestReplayDiagnostics(unittest.TestCase):

    def test_precise_sqrt_reference(self):
        program = TensorProgram(dict(ops=[], types={}), [], [])
        op = dict(name="tt.precise_sqrt", attrs={}, inputs=["x"], outputs=["y"])
        x = np.array([-0.0, 0.0, 0.25, 2.0, 4.0, np.inf, -1.0, np.nan], dtype=np.float32)
        with np.errstate(invalid="ignore"):
            result = program.apply(op, [x], "tensor<8xf32>")
        self.assertEqual(result.dtype, np.float32)
        expected = np.array([0x80000000, 0, 0x3f000000, 0x3fb504f3, 0x40000000, 0x7f800000], dtype=np.uint32)
        np.testing.assert_array_equal(result[:6].view(np.uint32), expected)
        self.assertTrue(np.isnan(result[6:]).all())

    def test_program_ownership_of_atomic_updates(self):
        mem = np.array([5, 7], dtype=np.int32)
        p = TensorProgram(dict(ops=[], types=dict(prev="i32")), [mem], ["rw"])
        p.grid = (2, 1, 1)
        op = dict(name="tt.atomic_rmw", attrs={"kind": "add"}, outputs=["prev"])

        def update(pid, pos, enabled=True):
            p.pid = pid
            addr = Pointer(0, np.array([pos]))
            p.apply(op, [addr, np.array([2], np.int32), np.array([enabled])], "tensor<1xi32>")

        update(0, 0, False)
        update(0, 1)
        update(1, 0)
        update(1, 0)
        np.testing.assert_array_equal(mem, [9, 9])
        with self.assertRaisesRegex(ValueError, "cross-program"):
            update(1, 1)
        p = TensorProgram(dict(ops=[], types=dict(prev="i32")), [mem], ["rw"])
        p.grid = (2, 1, 1)
        p.pid = 0
        p.access("tt.load", [Pointer(0, np.array([0]))])
        with self.assertRaisesRegex(ValueError, "cross-program"):
            update(1, 0)
        p.pid = 1
        with self.assertRaisesRegex(ValueError, "cross-program"):
            p.apply(op, [Pointer(0, np.array([0, 0])), np.ones(2, dtype=np.int32)], "tensor<2xi32>")
        np.testing.assert_array_equal(mem, [9, 9])

    def test_guarded_position_return(self):
        atomic = dict(name="tt.atomic_rmw", inputs=["counter", "one", "active"], outputs=["pos"], attrs={"kind": "add"})
        cmp = dict(name="arith.cmpi", inputs=["pos", "limit"], outputs=["fits"])
        guard = dict(name="arith.andi", inputs=["fits", "active"], outputs=["valid"])
        add = dict(name="tt.addptr", inputs=["base", "pos"], outputs=["address"])
        store = dict(name="tt.store", inputs=["address", "value", "valid"], outputs=[])
        ops = [atomic, cmp, guard, add, store]
        for op in ops:
            op["block"] = 0
        keys = {k: "" for op in ops for k in op["inputs"] + op["outputs"]}
        counter = np.array([2], dtype=np.int32)
        p = TensorProgram(dict(ops=ops, types=keys), [counter], ["rw"])
        p.grid = (1, 1, 1)
        p.pid = 0
        args = [Pointer(0, np.zeros(2, dtype=np.int32)), np.ones(2, dtype=np.int32), np.array([False, True])]
        self.assertEqual(p.apply(atomic, args, "tensor<2xi32>")[1], 2)
        self.assertEqual(counter[0], 3)
        with self.assertRaisesRegex(ValueError, "order-sensitive"):
            p.apply(atomic, args[:2] + [np.ones(2, bool)], "tensor<2xi32>")
        store["inputs"][2] = "fits"
        with self.assertRaisesRegex(NotImplementedError, "masked atomic"):
            p.apply(atomic, args, "tensor<2xi32>")
        store["inputs"][2] = "valid"
        guard["name"] = "arith.ori"
        with self.assertRaisesRegex(NotImplementedError, "masked atomic"):
            p.apply(atomic, args, "tensor<2xi32>")
        self.assertEqual(counter[0], 3)

    def test_bf16_bitcast_scalar_and_vectors(self):
        g = dict(types=dict(word="i16", f="bf16"), ops=[])
        p = ScalarProgram(g, [], 0)
        for raw in (np.asarray(-32768, np.int16), np.asarray([0, 1, 16256, -32768, -128, 32640], np.int16)):
            src = dict(name="tt.bitcast", inputs=["word"], attrs={})
            dst = dict(name="tt.bitcast", inputs=["f"], attrs={})
            payload = p.apply(src, [raw], "bf16")
            want = raw.view(np.uint16).astype(np.uint32) * np.uint32(65536)
            np.testing.assert_array_equal(payload.view(np.uint32), want)
            np.testing.assert_array_equal(p.apply(dst, [payload], "i16"), raw)
        with self.assertRaisesRegex(ValueError, "16-bit"):
            p.apply(src, [np.asarray(0, np.int32)], "bf16")

    def test_incomplete_capture_and_missing_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = [
                dict(i=23, fn="first", phase="frontend"),
                dict(i=41, fn="second", phase="captured", common="unverified"),
            ]
            (root / "data.json").write_text(json.dumps(records))
            (root / "results.json").write_text("[]")
            args = SimpleNamespace(builds=[root], captures=root, output=root / "result", cpu_only=True,
                                   samples="tensor_reference", select=None, seeds=[42])
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertFalse(run(args))
            rows = json.loads((args.output / "results.json").read_bytes())
            self.assertEqual([(r["i"], r["phase"]) for r in rows], [(23, "integrity"), (41, "integrity")])
            self.assertIn("incomplete capture (frontend)", rows[0]["error"])
            self.assertIn("no successful build", rows[1]["error"])
            self.assertIsNone(rows[0]["common"])
            self.assertFalse(any(r["trials"] for r in rows))
