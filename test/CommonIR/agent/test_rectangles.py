"""Prove unrolled matrix layouts without referring to a kernel name."""
import unittest

try:
    import cake_ir
except ModuleNotFoundError as exc:
    if exc.name != "cake_ir":
        raise
    raise unittest.SkipTest("requires the optional FlagEvoCompiler Ascend SDK") from exc

from agent.interleave import Interleave, geometry, mapping_for
from agent.lower import lower
from agent.reader import Unsupported
from agent.strips import Strips, plan

F16 = "tensor<16x16xf16>"
ADDR = "tensor<16x16x!tt.ptr<f16>>"
I32 = "tensor<16x16xi32>"


def layout(programs=1, halo=False):
    names = ["a", "out"] if halo else ["a", "b", "out"]
    types = {key: "!tt.ptr<f16>" for key in names}
    ops = []

    def add(name, inputs="", key=None, ty=None, **attrs):
        args = inputs.split()
        ops.append(
            dict(name=name, line=len(ops) + 1, block=0, inputs=args, outputs=[key] if key else [], attrs=attrs,
                 regions=[]))
        if key:
            types[key] = ty

    add("tt.make_range", "", "range", "tensor<16xi32>", start=0, end=16)
    add("tt.expand_dims", "range", "y", "tensor<16x1xi32>", axis=1)
    add("tt.expand_dims", "range", "x", "tensor<1x16xi32>", axis=0)
    add("tt.broadcast", "y", "rows", I32)
    add("tt.broadcast", "x", "cols", I32)
    add("arith.constant", "", "n", I32, value=16)
    add("arith.muli", "rows n", "origin", I32)
    add("arith.addi", "origin cols", "indices", I32)
    for key in names[:-1]:
        add("tt.splat", key, key + "_base", ADDR)
        add("tt.addptr", key + "_base indices", key + "_ptr", ADDR)
        add("tt.load", key + "_ptr", key + "_value", F16)
    add("tt.trans", ("a" if halo else "b") + "_value", "rhs", F16, order=[1, 0])
    add("tt.splat", "out", "output", ADDR)
    if halo:
        # A 4x4 image in each of sixteen input channels. Top and
        # left halos are separate zero stores, pitch includes one spare column.
        add("arith.constant", "", "zero", F16, value=0.0)
        add("arith.constant", "", "four", I32, value=4)
        add("arith.constant", "", "pitch", I32, value=96)
        add("arith.constant", "", "one", I32, value=1)
        add("arith.constant", "", "top", I32, value=80)
        add("arith.cmpi", "indices top", "up", "tensor<16x16xi1>", predicate="slt")
        add("tt.addptr", "output indices", "first", ADDR)
        add("tt.store", "first zero up")
        add("arith.divsi", "rows four", "r", I32)
        add("arith.remsi", "rows four", "c", I32)
        add("arith.addi", "r one", "iy", I32)
        add("arith.muli", "iy pitch", "start", I32)
        add("arith.addi", "start cols", "left", I32)
        add("tt.addptr", "output left", "side", ADDR)
        add("arith.cmpi", "c one", "edge", "tensor<16x16xi1>", predicate="slt")
        add("tt.store", "side zero edge")
        add("arith.addi", "c one", "ix", I32)
        add("arith.muli", "ix n", "step", I32)
        add("arith.addi", "left step", "write", I32)
        add("tt.addptr", "output write", "final", ADDR)
        add("tt.store", "final rhs")
    else:
        acc = "tensor<16x16xf32>"
        add("arith.constant", "", "zero", acc, value=0.0)
        add("tt.get_program_id", "", "pid", "i32", axis=0)
        add("tt.splat", "pid", "owner", I32)
        add("arith.constant", "", "pitch", I32, value=32 * programs)
        add("arith.constant", "", "step", I32, value=32)
        add("arith.muli", "owner step", "offset", I32)
        add("arith.muli", "rows pitch", "start", I32)
        add("arith.addi", "start cols", "local", I32)
        add("arith.addi", "offset local", "pos", I32)
        add("arith.addi", "pos n", "nextpos", I32)
        for i, idx in enumerate(("pos", "nextpos")):
            tag = str(i)
            add("tt.dot", "a_value rhs zero", "result" + tag, acc)
            add("arith.truncf", "result" + tag, "narrow" + tag, F16)
            add("tt.addptr", "output " + idx, "dst" + tag, ADDR)
            add("tt.store", f"dst{tag} narrow{tag}")
    add("tt.return")
    return dict(schema=1, args=names, entry=0, blocks=[names], ops=ops, types=types, inouts=0)


def op(graph, key):
    return next(o for o in graph["ops"] if o["outputs"] == [key])


class RectangleChecks(unittest.TestCase):

    def test_independent_outputs_and_shared_transpose(self):
        graph = layout(2)
        schedule, trace = lower(graph, [(256, ), (256, ), (1024, )], (2, 1, 1))
        self.assertEqual(schedule.launch["aic"], 2)
        self.assertTrue(all(r["matrix_strips"] == 2 for r in trace))
        reads = [r for r in trace if r["op"] == "tt.load"]
        self.assertEqual([len(r["schedule_sites"]) for r in reads], [2, 2])
        self.assertEqual(cake_ir.analyze(schedule).status, "valid")

    def test_two_rounds_cover_even_large_grids(self):
        launch = Strips(layout(26), [(256, ), (256, ), (512 * 26, )], 26, "dav-2201")
        self.assertEqual((launch.grid, launch.rounds), (13, 2))
        with self.assertRaises(Unsupported):
            Strips(layout(25), [(256, ), (256, ), (512 * 25, )], 25, "dav-2201")

    def test_aliasing_undercoverage_and_reads(self):
        for sizes in ((255, 256, 512), (256, 256, 513), (256, 256, 496)):
            with self.assertRaises(Unsupported):
                plan(layout(), sizes, 1)
        graph = layout()
        op(graph, "dst1")["inputs"][-1] = "pos"
        with self.assertRaisesRegex(Unsupported, "overlapping"):
            plan(graph, [256, 256, 512], 1)
        graph = layout(2)
        op(graph, "step")["attrs"]["value"] = 0
        with self.assertRaisesRegex(Unsupported, "overlapping"):
            plan(graph, [256, 256, 1024], 2)

    def test_numerical_and_hardware_preconditions(self):
        for key, attrs in (("rhs", {"order":
                                    [0, 1]}), ("zero", {"value":
                                                        1.0}), ("a_value", {"volatile":
                                                                            True}), ("result0", {"fastmath": True})):
            graph = layout()
            op(graph, key)["attrs"].update(attrs)
            with self.assertRaises(Unsupported):
                plan(graph, [256, 256, 512], 1)

    def test_interleaved_row_padding(self):
        g = layout(halo=True)
        words = mapping_for(g, 1, 256, 576)
        self.assertEqual(geometry(words, 256), (4, 4, 16, 96))
        self.assertEqual(list(words[80:96]), [-2] * 16)
        self.assertEqual(list(words[96:112]), [-1] * 16)
        self.assertEqual(list(words[112:128]), list(range(0, 256, 16)))
        recipe = Interleave(g, [(256, ), (576, )], 1, "dav-2201").run()
        self.assertEqual(cake_ir.analyze(recipe).status, "valid")
        for word in (0, 80, 96, 151, 575):
            bad = words[:]
            bad[word] = 255
            with self.assertRaises(Unsupported):
                geometry(bad, 256)

    def test_inactive_lane_cannot_authorize_a_read(self):
        g = layout(halo=True)
        with self.assertRaisesRegex(Unsupported, "out-of-range input"):
            mapping_for(g, 1, 255, 576)
        with self.assertRaisesRegex(Unsupported, "overlapping"):
            mapping_for(g, 2, 256, 576)
        op(g, "zero")["attrs"]["value"] = -0.0
        with self.assertRaises(Unsupported):
            mapping_for(g, 1, 256, 576)
