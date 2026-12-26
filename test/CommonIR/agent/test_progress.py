"""Proofs for packed proposals, uniform branches and staged stores."""

import json
from pathlib import Path
import unittest

from agent.merge_bounds import MergeBounds
from agent.reader import Unsupported


def graph(label):
    return json.loads((Path(__file__).parent / "fixtures" / (label + ".json")).read_bytes())


class TestMergeProgress(unittest.TestCase):

    def setUp(self):
        self.known = {"ways": 4, "k": 8, "zero": 0, "maximum": (1 << 31) - 1}
        self.types = {x: "i32" for x in self.known}
        self.progress = MergeBounds(self.known, self.types)
        self.run_lengths("a", [8, 8, 8, 8])
        self.run_lengths("b", [8, 7, 0, 1])

    def run_lengths(self, name, lengths):
        self.known["ways"] = sum(n > 0 for n in lengths)
        sizes = [name + str(i) for i in range(4)]
        self.known.update(zip(sizes, lengths))
        self.progress.observe("hivm.hir.custom", dict(kind="merge_exhaust_sort4", inputs=10),
                              ["src", "ways", *["zero"] * 4, *sizes, "pairs", "out"], ["pairs_" + name, name])
        for i in range(4):
            self.known["index"] = i
            key = name + "_count" + str(i)
            self.types[key] = "i32"
            self.progress.observe("tensor.extract", {}, [name, "index"], [key])

    def add(self, x, y, dst):
        self.types[dst] = "i32"
        self.progress.observe("arith.addi", {}, [x, y], [dst])
        return dst

    def smaller(self, src, result):
        self.types[result] = "i1"
        self.progress.observe("arith.cmpi", dict(predicate="slt"), [src, "k"], [result])
        return self.known.get(result)

    def test_full_consumption_sum(self):
        x = self.add("a_count2", "a_count0", "x")
        y = self.add("a_count1", "a_count3", "y")
        s = self.add(x, y, "total")
        self.assertEqual(self.progress.interval(s), (8, 32))
        self.assertIs(self.smaller(s, "cond"), False)
        self.assertIsNone(self.smaller(x, "partial"))
        x = self.add("b_count0", "b_count1", "z")
        self.assertEqual(self.progress.interval(self.add("b_count3", x, "short")), (1, 16))
        self.assertIsNone(self.smaller("short", "unknown"))

    def test_no_forged_progress(self):
        x = self.add("a_count0", "a_count1", "x")
        y = self.add(x, "a_count2", "y")
        for i, count in enumerate(("a_count0", "b_count3")):
            s = self.add(y, count, f"s{i}")
            self.assertIsNone(self.smaller(s, f"test{i}"))
        z = self.add("maximum", "a_count0", "overflow")
        self.assertIsNone(self.progress.interval(z))

    def test_bad_ways_not_admitted(self):
        self.known["ways"] = 3
        self.progress.observe("hivm.hir.custom", dict(kind="merge_exhaust_sort4", inputs=10),
                              ["src", "ways", *["zero"] * 4, *["k"] * 4, "pairs", "out"], ["p", "c"])
        self.assertNotIn("c", self.progress.lengths)


class TestLaunchProofs(unittest.TestCase):

    def setUp(self):
        try:
            import cake_ir
        except ModuleNotFoundError as exc:
            if exc.name != "cake_ir":
                raise
            self.skipTest("requires the optional FlagEvoCompiler Ascend SDK")
        self.sdk = cake_ir

    def test_uniform_branch_reaches_checked_proposal_sort(self):
        from agent.abi import bind_grid, specialize
        from agent.lower import lower

        raw = graph("sort_grid")
        spec, order = bind_grid(*specialize(raw, {}), 4)
        self.assertEqual(order, (0, 1))
        self.assertEqual(sum(op["name"] == "hivm.hir.custom" for op in spec["ops"]), 1)
        schedule, _ = lower(spec, [(32, ), (64, )], 4)
        self.assertEqual(self.sdk.analyze(schedule).status, "valid")
        # Only the first four programs enter the branch on this launch.
        # A custom operation cannot be speculated outside the guard.
        with self.assertRaisesRegex(Unsupported, "conditional (protocol|DMA)"):
            bind_grid(*specialize(graph("sort_grid"), {}), 5)

    def test_underallocated_proposal_output_rejected(self):
        from agent.abi import bind_grid, specialize
        from agent.lower import lower

        spec, _ = bind_grid(*specialize(graph("sort_grid"), {}), 4)
        with self.assertRaises(Unsupported):
            lower(spec, [(32, ), (63, )], 4)

    def test_pointer_selection_is_bound_to_the_launch(self):
        from agent.abi import bind_grid, specialize
        from agent.lower import lower

        grid = (1, 8, 1)
        src = graph("copy_group")
        sizes = [(8, )] * 16
        with self.assertRaisesRegex(Unsupported, "unresolved GM store pointer"):
            specialize(src, {16: 7})
        selected, order = specialize(src, {16: 7}, grid=grid)
        self.assertEqual(order, tuple(range(16)))
        self.assertEqual(selected["inouts"], 8)
        schedule, trace = lower(selected, sizes, grid)
        self.assertEqual(self.sdk.analyze(schedule).status, "valid")
        self.assertEqual(schedule.launch["aiv"], 1)
        self.assertTrue(all(row.get("serial_programs") == 8 for row in trace))
        with self.assertRaisesRegex(Unsupported, "pointer proof grid mismatch"):
            bind_grid(selected, order, (1, 7))
        with self.assertRaisesRegex(Unsupported, "pointer proof grid mismatch"):
            lower(selected, sizes, (1, 7))
        # Only slot zero is live and its original output is pointer 8.
        one, single = specialize(src, {16: 8}, grid=1)
        self.assertEqual(single, (0, 8))
        self.assertEqual(len(one["args"]), 2)
        # The ninth program wraps to buffer zero, colliding with program 0.
        overlap, _ = specialize(src, {16: 8}, grid=(1, 9))
        with self.assertRaisesRegex(Unsupported, "different programs write"):
            lower(overlap, sizes, (1, 9))

    def streaming(self, *, width=128, stride=64, twice=False):
        from agent.tensor import StaticTensor

        # Change the last UB-to-GM copy in the captured add into a direct
        # tile write. Exercise the same path as a large weight pack without
        # needing a 200 KiB fixture in the SDK unit-test suite.
        src = graph("add_128_64_0")
        for op in src["ops"]:
            if op["name"] == "tt.get_program_id":
                op["attrs"]["axis"] = 0
            if op["outputs"] == ["v3"]:
                op["attrs"]["value"] = stride
            if op["inputs"] == ["v15", "v20"]:
                op.update(name="tt.store", inputs=["v20", "v18"])
        if twice:
            src["ops"].insert(-1, dict(src["ops"][-2]))
        program = StaticTensor(src, [(128, ), (128, ), (width, )], 2, "dav-2201")
        program.logical_grid = (2, 1, 1)
        program.stream_output = True
        return program

    def test_streamed_rows(self):
        from agent.tensor import _stream_ranges

        def spans(f, shape=(4, 32), size=256):
            return _stream_ranges(f, shape, 2, size)

        def even_half(i):
            return (i // 32) * 64 + i % 32

        self.assertEqual(spans(lambda i: i), [range(128)])
        self.assertEqual(spans(even_half), [range(j, j + 32) for j in range(0, 256, 64)])
        self.assertEqual(spans(lambda i: even_half(i) + 32), [range(j, j + 32) for j in range(32, 256, 64)])
        # An aligned reversed order can start near the end of the output.
        self.assertEqual(spans(lambda i: 192 - (i // 32) * 64 + i % 32)[-1], range(32))
        with self.assertRaisesRegex(Unsupported, "streamed row origin"):
            spans(even_half, size=223)
        with self.assertRaisesRegex(Unsupported, "streamed row origin"):
            spans(lambda i: even_half(i) + int(i >= 32))
        with self.assertRaisesRegex(Unsupported, "noncontiguous streamed row"):
            spans(lambda i: even_half(i) + int(i == 39))
        with self.assertRaisesRegex(Unsupported, "noncontiguous streamed store"):
            spans(lambda i: 2 * i, (8, 8))
        with self.assertRaisesRegex(Unsupported, "noncontiguous streamed store"):
            spans(lambda i: 2 * i, (128, ))

    def test_streaming_guards(self):
        good = self.streaming()
        schedule = good.run()
        self.assertEqual(self.sdk.analyze(schedule).status, "valid")
        self.assertEqual(good.trace[-1]["streamed_outputs"], [2])
        with self.assertRaisesRegex(Unsupported, "overlapping streamed"):
            self.streaming(twice=True).run()
        with self.assertRaisesRegex(Unsupported, "streamed output origin"):
            self.streaming(width=127).run()
        with self.assertRaisesRegex(Unsupported, "coverage is incomplete"):
            self.streaming(width=136).run()


if __name__ == "__main__":
    unittest.main()
