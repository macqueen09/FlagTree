"""Offline contract tests on captured SSA graphs. No device or triton import."""

import json
import unittest
from dataclasses import replace
from pathlib import Path
try:
    import cake_ir  # noqa: F401
except ModuleNotFoundError as exc:
    if exc.name != "cake_ir":
        raise
    raise unittest.SkipTest("requires the optional FlagEvoCompiler Ascend SDK") from exc

from cake_ir import analyze, eject, format_schedule, from_dict, to_dict, VERSION
from agent.lower import lower
from agent.reader import Unsupported, _project
from agent_fixtures import manual
from agent_fixtures.specs import binary, matrix, mm, reduce, views


def graph(c):
    return json.loads((Path(__file__).parent / "fixtures" / (c.label + ".json")).read_text())


def ops(g, name):
    return [o for o in g["ops"] if o["name"] == name]


def convert(c, g=None):
    return lower(graph(c) if g is None else g, c.shapes, c.blocks)[0]


def mutate(s, edits):
    r = s.roles[0]
    body = tuple(edits.get(i, x) for i, x in enumerate(r.body) if edits.get(i, x) is not None)
    return replace(s, roles=(replace(r, body=body), ))


class LowerTest(unittest.TestCase):

    def test_manual_control_equivalence(self):
        self.assertEqual(manual.canonical(manual.build()), manual.canonical(convert(binary(1024))))

    def test_all_archived_graphs(self):
        self.assertEqual(VERSION, "1.5")
        for c in matrix():
            with self.subTest(c.label):
                g = graph(c)
                s, t = lower(g, c.shapes, c.blocks)
                self.assertEqual(len(t), sum(o["block"] == g["entry"] for o in g["ops"]))
                self.assertEqual([k for r in t for k in r["schedule_sites"]], list(range(len(s.roles[0].body))))
                self.assertEqual(to_dict(s), to_dict(from_dict(to_dict(s))))
                v = analyze(s)
                self.assertEqual(v.status, "valid", v.diagnostics)
                self.assertEqual(v.evidence["static"]["status"], "complete")
                self.assertEqual(v.evidence["bounded_sim"]["verdict"], "no_counterexample")
                self.assertIn("launch_" + s.name, eject(s))

    def test_multi_group_sdk_worker(self):
        from unittest.mock import patch
        from agent.pipeline import PROOF_OPTIONS
        from agent.sdk_worker import needs_worker, verify_and_emit

        schedule = convert(binary(1024, 128))
        with patch("agent.sdk_worker.threading.active_count", return_value=2):
            self.assertTrue(needs_worker(schedule))
            self.assertFalse(needs_worker(convert(binary(128, 128))))
            report, code = verify_and_emit(schedule, PROOF_OPTIONS)
            self.assertEqual(report["status"], "valid")
            self.assertEqual(report["evidence"]["static"]["status"], "complete")
            self.assertEqual(report["evidence"]["bounded_sim"]["verdict"], "no_counterexample")
            self.assertEqual(code, eject(schedule, **PROOF_OPTIONS))

    def test_worker_failure_never_generates_code(self):
        from unittest.mock import patch
        from subprocess import CompletedProcess
        from agent.sdk_worker import verify_and_emit, _worker
        from tempfile import TemporaryDirectory

        schedule = convert(binary(1024, 128))
        with patch("agent.sdk_worker.needs_worker",
                   return_value=True), patch("agent.runtime._run_compiler",
                                             return_value=CompletedProcess([], 1, b"probe failed")):
            with self.assertRaisesRegex(RuntimeError, "probe failed"):
                verify_and_emit(schedule, {})
        with TemporaryDirectory() as path:
            (Path(path) / "input.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "changed Agent IR worker"):
                _worker(Path(path), Path(path), "0" * 64)

    def test_dataflow_not_name(self):
        c = binary()
        g = graph(c)
        g["kernel"] = "unknown_fixture"
        ops(g, "arith.addf")[0]["name"] = "arith.subf"
        self.assertIn("Vector op='sub'", format_schedule(convert(c, g)))
        g["kernel"] = "binary"
        ops(g, "arith.subf")[0]["name"] = "arith.mulf"
        self.assertIn("Vector op='mul'", format_schedule(convert(c, g)))

    def test_reverse_noncommuting_operands(self):
        c = binary(op=1)
        g = graph(c)
        ops(g, "arith.subf")[0]["inputs"].reverse()
        v1 = convert(c).roles[0].body[4]
        v2 = convert(c, g).roles[0].body[4]
        self.assertNotEqual(v1.args, v2.args)
        self.assertEqual(v1.args, tuple(reversed(v2.args)))

    def test_extent_and_offset(self):
        c = binary(128, 64)
        self.assertEqual(convert(c).launch["aiv"], 2)
        a = convert(binary(128, 128, 0, 8))
        self.assertIn("128) + 8", format_schedule(a))
        self.assertEqual(a.params[0].shape, (136, ))

    def test_nonmultiple_uses_exact_live_bytes(self):
        for n in [1, 127, 129, 513]:
            s = convert(binary(n))
            self.assertEqual(analyze(s).evidence["perf_hints"]["summary"]["gm_rw_bytes"], 3 * n * 4)
            self.assertEqual(format_schedule(s).count("kind='pad'"), 3)
            self.assertIn("DataCopyPad", eject(s))
        self.assertNotIn("DataCopyPad", eject(convert(binary())))

    def test_single_owner_views(self):
        s = convert(views())
        self.assertEqual(len(s.buffers), 2)
        a, b = s.roles[0].body[:2]
        self.assertEqual(a.dst.base, b.dst.base)
        self.assertNotEqual(a.dst.origin, b.dst.origin)
        self.assertEqual(a.dst.shape, b.dst.shape)

    def test_sum_writes_four_bytes_by_dma(self):
        s = convert(reduce(8, 128))
        self.assertIn("V_MTE3", eject(s))
        self.assertIn("DataCopyPad", eject(s))
        self.assertNotIn(".SetValue(", eject(s))
        self.assertEqual(analyze(s).evidence["perf_hints"]["summary"]["gm_rw_bytes"], 8 * 129 * 4)

    def test_mm_chain(self):
        s = convert(mm(16, 32, 32))
        dots = [x for x in s.roles[0].body if type(x).__name__ == "Mmad"]
        self.assertEqual([x.init for x in dots], [True, False])
        self.assertIn("F322F16", format_schedule(s))
        self.assertNotIn("F322F16", format_schedule(convert(mm(fp32=True))))

    def test_missing_wait_is_rejected_downstream(self):
        broken = mutate(convert(binary()), {3: None})
        v = analyze(broken)
        self.assertEqual(v.status, "counterexample")
        self.assertEqual(v.diagnostics[0]["rule"], "R1")

    def test_event_credit_overflow(self):
        s = convert(mm(16, 32, 32))
        edits = {}
        for i, x in enumerate(s.roles[0].body):
            if getattr(x, "channel", ()) == ("local", "MTE2", "MTE1", 1):
                edits[i] = replace(x, channel=("local", "MTE2", "MTE1", 0))
        self.assertEqual(len(edits), 2)
        self.assertEqual(analyze(mutate(s, edits)).diagnostics[0]["rule"], "R2")


class RejectTest(unittest.TestCase):

    def test_unsupported_attributes(self):
        for source in [
                "%0 = tt.get_program_id w : i32",
                "%7 = tt.load %p volatile : !tt.ptr<f32>",
                '%a = "tt.reduce"(%x) <{axis = abc : i32}> ({',
                "%c = arith.constant dense<[0,1,2]> : tensor<3xi32>",
                "%a = tile.alloc {space = 7 : i64} : <[128], f32, ub>",
        ]:
            with self.subTest(source=source), self.assertRaises(Unsupported):
                _project(source)

    def test_carrying_scope_and_async(self):
        g = json.loads((Path(__file__).parent / "fixtures/scope_scan.json").read_bytes())
        s, trace = lower(g, [(16, ), (16, ), (1, )], 1)
        self.assertEqual(analyze(s).status, "valid")
        self.assertTrue(any(row.get("async") is True for row in trace))
        self.assertTrue(any(loop.get("core") == "VECTOR" for row in trace for loop in row.get("loops", ())))
        ops(g, "scope.scope")[0]["attrs"]["core"] = "CUBE"
        with self.assertRaises(Unsupported):
            lower(g, [(16, ), (16, ), (1, )], 1)

    def test_writable_tile_view(self):
        text = "%3 = tile.to_tensor %0 {writable} : <[8], i32, ub> -> tensor<8xi32>"
        self.assertEqual(_project(text)["tile.to_tensor"][0][1], {"writable": True})
        self.assertEqual(_project(text.replace(" {writable}", ""))["tile.to_tensor"][0][1], {})
        for bad in ("writable = false", "writable, extra", "writable} {alias"):
            with self.assertRaises(Unsupported):
                _project(text.replace("writable", bad))

    def test_load_hints(self):
        text = ("%0 = tt.load %p {boundaryCheck = array<i32: 0, 1>, padding = 1 : i32, "
                "tt.load.async = true} : !tt.ptr<tensor<16x16xi32>>")
        self.assertEqual(_project(text)["tt.load"][0][1], {"async": True, "boundary": [0, 1], "padding": "zero"})
        for bad in ("tt.load.async = 1", "tt.load.async = true, tt.load.async = true",
                    "tt.load.async = true, hidden = false"):
            with self.assertRaises(Unsupported):
                _project(text.replace("tt.load.async = true", bad))
        with self.assertRaises(Unsupported):
            _project(text.replace("tt.load %p", "tt.store %p, %v"))

    def test_checked_trap(self):
        g = json.loads((Path(__file__).parent / "fixtures/trap_store.json").read_bytes())
        with self.assertRaises(Unsupported):
            lower(g, [(32, ), (32, )], 1)
        s, trace = lower(g, [(32, ), (32, )], 1, checked_indices=True)
        self.assertEqual(analyze(s).status, "valid")
        self.assertTrue(any(row.get("trap_if") for row in trace))
        self.assertEqual(s.params[-1].name, "address_status")
        self.assertEqual(s.params[-2].access, "rw")
        ops(g, "agent.trap_if")[0]["attrs"] = {}
        with self.assertRaises(Unsupported):
            lower(g, [(32, ), (32, )], 1, checked_indices=True)

    def test_scalar_trap_status_only(self):
        from agent.abi import specialize

        g = dict(
            schema=1, entry=0, args=["v0"], blocks=[["v0"]], types={"v0": "i32", "v1": "i32"}, ops=[
                dict(name="agent.trap_if", line=3, inputs=["v0"], outputs=["v1"], attrs=dict(trap_if=True), regions=[],
                     block=0),
                dict(name="tt.return", line=4, inputs=[], outputs=[], attrs={}, regions=[], block=0),
            ])
        for cond in (0, 1):
            bound, _ = specialize(g, {0: cond})
            schedule, _ = lower(bound, [], 1, checked_indices=True)
            self.assertEqual([p.name for p in schedule.params], ["address_status"])
            self.assertEqual(analyze(schedule).status, "valid")

    def test_vector_extended_product(self):
        g = json.loads((Path(__file__).parent / "fixtures/matrix_ext.json").read_bytes())
        s, _ = lower(g, [(192, ), (2048, ), (96, )], 3)
        self.assertEqual(analyze(s).status, "valid")
        self.assertIn("Vector op='cast'", format_schedule(s))
        self.assertIn("Vector op='mul'", format_schedule(s))
        self.assertIn("launch_" + s.name, eject(s))

    def test_unaligned_gm(self):
        c = binary(128, 128, 0, 8)
        g = graph(c)
        for op in ops(g, "arith.constant"):
            if op["attrs"]["value"] == 8:
                op["attrs"]["value"] = 1
        with self.assertRaisesRegex(Unsupported, "32-byte"):
            convert(c, g)

    def test_pointer_width(self):
        c = binary()
        g = graph(c)
        g["types"][ops(g, "tile.copy")[0]["inputs"][0]] = "tensor<64x!tt.ptr<f32>>"
        with self.assertRaisesRegex(Unsupported, "lanes"):
            convert(c, g)

    def test_reshaped_tile(self):
        c = binary()
        g = graph(c)
        g["types"][ops(g, "tile.to_tensor")[0]["outputs"][0]] = "tensor<2x64xf32>"
        with self.assertRaisesRegex(Unsupported, "reshape"):
            convert(c, g)

    def test_bad_zero_fill(self):
        c = binary(513)
        g = graph(c)
        ops(g, "arith.constant")[0]["attrs"]["value"] = 1.0
        with self.assertRaisesRegex(Unsupported, "zero"):
            convert(c, g)

    def test_unused_computation_cannot_mask_bypass(self):
        c = binary()
        g = graph(c)
        copies = ops(g, "tile.copy")
        copies[-1]["inputs"][0] = copies[0]["inputs"][1]
        with self.assertRaisesRegex(Unsupported, "output"):
            convert(c, g)

    def test_output_must_cover_extent(self):
        with self.assertRaisesRegex(Unsupported, "coverage"):
            convert(replace(binary(), shapes=((128, ), (128, ), (136, ))))

    def test_unsupported_recipe_and_launch(self):
        c = binary()
        with self.assertRaisesRegex(Unsupported, "recipe"):
            lower(graph(c), c.shapes, c.blocks, "unknown")
        for grid in [0, 49, True]:
            with self.subTest(grid=grid), self.assertRaisesRegex(Unsupported, "launch"):
                lower(graph(c), c.shapes, grid)

    def test_unknown_operation(self):
        c = binary()
        g = graph(c)
        ops(g, "arith.addf")[0]["name"] = "custom.wrong"
        with self.assertRaisesRegex(Unsupported, "line .*custom.wrong"):
            convert(c, g)

    def test_missing_tail(self):
        c = binary(513)
        g = graph(c)
        ops(g, "tt.store")[0]["inputs"].pop()
        with self.assertRaisesRegex(Unsupported, "mask"):
            convert(c, g)

    def test_non_prefix_mask(self):
        c = binary(513)
        g = graph(c)
        ops(g, "arith.cmpi")[0]["attrs"]["predicate"] = "sle"
        with self.assertRaisesRegex(Unsupported, "less-than"):
            convert(c, g)

    def test_wrong_grid(self):
        with self.assertRaisesRegex(Unsupported, "masked extent"):
            convert(replace(binary(513), blocks=4))

    def test_undersized_input(self):
        with self.assertRaisesRegex(Unsupported, "exceeds"):
            convert(replace(binary(), shapes=((127, ), (128, ), (128, ))))

    def test_mask_beyond_output(self):
        c = binary(513)
        g = graph(c)
        for o in ops(g, "arith.constant"):
            if o["attrs"]["value"] == 513:
                o["attrs"]["value"] = 514
        with self.assertRaisesRegex(Unsupported, "exceeds"):
            convert(c, g)

    def test_wrong_output_arg(self):
        c = binary()
        g = graph(c)
        ops(g, "tt.splat")[-1]["inputs"] = [g["args"][0]]
        with self.assertRaisesRegex(Unsupported, "no-alias"):
            convert(c, g)

    def test_bad_reduction_region(self):
        c = reduce(8, 128)
        g = graph(c)
        ops(g, "arith.addf")[0]["name"] = "arith.mulf"
        with self.assertRaisesRegex(Unsupported, "combiner"):
            convert(c, g)

    def test_incorrect_reduction_axis(self):
        c = reduce(8, 128)
        g = graph(c)
        ops(g, "tt.reduce")[0]["attrs"]["axis"] = 1
        with self.assertRaisesRegex(Unsupported, "reduction rank"):
            convert(c, g)

    def test_strided_view(self):
        c = views()
        g = graph(c)
        ops(g, "tile.subview")[0]["attrs"]["stride"] = 2
        with self.assertRaisesRegex(Unsupported, "overlapping live UB views"):
            convert(c, g)

    def test_overlap(self):
        c = views()
        g = graph(c)
        v = ops(g, "tile.subview")
        v[1]["inputs"][1] = v[0]["inputs"][1]
        with self.assertRaisesRegex(Unsupported, "overlap"):
            convert(c, g)

    def test_bad_pitch(self):
        c = mm(16, 32, 32)
        g = graph(c)
        vals = ops(g, "tt.make_tensor_ptr")[0]["inputs"]
        vals[3] = vals[4]
        with self.assertRaisesRegex(Unsupported, "stride"):
            convert(c, g)

    def test_misaligned_block_pointer(self):
        c = mm()
        g = graph(c)
        vals = ops(g, "tt.make_tensor_ptr")[0]["inputs"]
        vals[-1] = vals[4]
        with self.assertRaisesRegex(Unsupported, "panel exceeds"):
            convert(c, g)

    def test_lost_k_tile(self):
        c = mm(16, 32, 32)
        g = graph(c)
        dots = ops(g, "tt.dot")
        dots[1]["inputs"][-1] = dots[0]["inputs"][-1]
        with self.assertRaisesRegex(Unsupported, "accumulation"):
            convert(c, g)


if __name__ == "__main__":
    unittest.main()
