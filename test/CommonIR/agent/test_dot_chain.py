"""Check layout, single-use and address proofs for translated dot windows."""
import unittest

try:
    import cake_ir
except ModuleNotFoundError as exc:
    if exc.name != "cake_ir":
        raise
    raise unittest.SkipTest("requires the optional FlagEvoCompiler Ascend SDK") from exc

from agent.dot_chain import candidate, translation
from agent.lower import lower
from agent.reader import Unsupported


def example(k=16, terms=2):
    fp = "tensor<16x16xf16>"
    ptr = "tensor<16x16x!tt.ptr<f16>>"
    acc = "tensor<16x16xf32>"
    index = "tensor<16x16xi32>"
    types = {"x": "!tt.ptr<f16>", "y": "!tt.ptr<f16>"}
    ops = []

    def add(name, inputs="", key=None, ty=None, **attrs):
        if key is not None:
            types[key] = ty
        ops.append(
            dict(name=name, block=0, regions=[], inputs=inputs.split(), outputs=[key] if key else [], attrs=attrs,
                 line=len(ops) + 1))

    add("tt.get_program_id", "", "pid", "i32", axis=0)
    add("tt.make_range", "", "i", "tensor<16xi32>", start=0, end=16)
    add("tt.expand_dims", "i", "row", "tensor<16x1xi32>", axis=1)
    add("tt.expand_dims", "i", "col", "tensor<1x16xi32>", axis=0)
    add("tt.broadcast", "row", "rows", index)
    add("tt.broadcast", "col", "cols", index)
    add("arith.constant", "", "a", f"tensor<16x{k}xf16>", value=0.5)
    add("arith.constant", "", "zero", acc, value=0.0)
    add("arith.constant", "", "n", index, value=16)
    add("arith.constant", "", "pitch", index, value=32)
    addresses = f"tensor<{k}x16xi32>"
    xptr = f"tensor<{k}x16x!tt.ptr<f16>>"
    add("tt.make_range", "", "read", f"tensor<{k * 16}xi32>", start=0, end=k * 16)
    add("tt.reshape", "read", "first", addresses)
    add("arith.constant", "", "delta", addresses, value=16)
    add("arith.addi", "first delta", "second", addresses)
    add("tt.splat", "x", "src", xptr)
    prev = "zero"
    for window in ("first", "second"):
        add("tt.addptr", "src " + window, window + "_ptr", xptr)
        add("tt.load", window + "_ptr", window + "_b", f"tensor<{k}x16xf16>")
        add("tt.dot", "a " + window + "_b " + prev, window + "_acc", acc)
        prev = window + "_acc"
    for term in range(2, terms):
        key = "extra" + str(term)
        add("tt.dot", "a second_b " + prev, key, acc)
        prev = key
    add("arith.truncf", prev, "out", fp)
    # Each actor owns a distinct half of every physical row.
    add("tt.splat", "pid", "batch", index)
    add("arith.muli", "batch n", "shift", index)
    add("arith.muli", "rows pitch", "start", index)
    add("arith.addi", "start cols", "offset", index)
    add("arith.addi", "shift offset", "position", index)
    add("tt.splat", "y", "dest", ptr)
    add("tt.addptr", "dest position", "address", ptr)
    add("tt.store", "address out")
    add("tt.return")
    return dict(schema=1, args=["x", "y"], entry=0, blocks=[["x", "y"]], ops=ops, types=types, inouts=0)


class DotChainTests(unittest.TestCase):

    def test_transposed_rhs(self):
        g = example()
        for op in list(g["ops"]):
            if op["name"] != "tt.dot":
                continue
            key = op["inputs"][1]
            view = key + "_t"
            g["types"][view] = g["types"][key]
            g["ops"].insert(
                g["ops"].index(op),
                dict(name="tt.trans", block=0, regions=[], inputs=[key], outputs=[view], attrs=dict(order=[1, 0]),
                     line=op["line"]))
            op["inputs"][1] = view
        program, trace = lower(g, [(272, ), (512, )], 2)
        self.assertEqual(trace[-1]["reused_dot_buffers"], 1)
        self.assertEqual(len(program.roles), 1)
        # A different second window is not a translation of the first.
        rhs = [op for op in g["ops"] if op["name"] == "tt.dot"][-1]
        rhs["inputs"][1] = "second_b"
        g.pop("inouts")
        with self.assertRaises(Unsupported):
            lower(g, [(272, ), (512, )], 2)

    def test_translation(self):
        self.assertEqual(translation([1, 3], [0, 2], 4), -1)
        self.assertEqual(translation([0, 2], [1, 3], 4), 1)
        for current in ([0], [2, 2], [-1, 1], [2, 4], [0.0, 2], [False, 2]):
            with self.assertRaises(Unsupported):
                translation([0, 2], current, 4)
        with self.assertRaises(Unsupported):
            translation([0], [1 << 24], 1 << 25)

    def test_live_accumulator(self):
        g = example()
        self.assertTrue(candidate(g, 2))
        self.assertFalse(candidate(g, 0))
        self.assertTrue(candidate(g, 1))
        self.assertFalse(candidate(dict(g, inouts=1), 2))
        g["ops"][-2]["inputs"].append("first_acc")
        self.assertFalse(candidate(g, 2))
        g = example()
        g["ops"][-3]["inputs"].append("first_acc")
        self.assertFalse(candidate(g, 2))
        g = example()
        next(op for op in g["ops"] if op["name"] == "tt.load")["attrs"]["volatile"] = True
        self.assertFalse(candidate(g, 2))
        g = example()
        g["ops"][-3]["guard"] = "pid"
        self.assertFalse(candidate(g, 2))

    def test_grouped_rows_never_reuse_an_event_generation(self):
        program, trace = lower(example(k=64, terms=16), [(1040, ), (512, )], 2)
        self.assertEqual(trace[-1]["reused_dot_buffers"], 15)
        generations = {}
        for op in cake_ir.to_dict(program)["roles"][0]["body"]:
            if op["class"] == "SetFlag":
                channel = tuple(op["channel"])
                expected = generations.get(channel, 0)
                self.assertEqual(op["gen"]["args"], [expected])
                generations[channel] = expected + 1
        self.assertGreater(max(generations.values()), 1)

    def test_streamed_result(self):
        schedule, trace = lower(example(), [(272, ), (512, )], 2)
        self.assertEqual(trace[-1]["reused_dot_buffers"], 1)
        self.assertEqual(trace[-1]["streamed_outputs"], [1])
        self.assertEqual(cake_ir.eject(schedule).count("Gather("), 2)

    def test_out_of_range_input(self):
        with self.assertRaisesRegex(Unsupported, "outside input"):
            lower(example(), [(271, ), (512, )], 2)
