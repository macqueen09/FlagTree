"""Exhaustively check the compact address expression against the input map."""

import unittest

try:
    from cake_ir import eject
except ModuleNotFoundError as exc:
    if exc.name != "cake_ir":
        raise
    raise unittest.SkipTest("requires the optional FlagEvoCompiler Ascend SDK") from exc

from agent.lower import lower
from agent.repartition import Repartition, row_formula
from agent.reader import Unsupported


def crop(n):
    # Two interleaved programs, each reading alternate elements. The
    # per-program output cannot be sent to GM as one ordinary DMA tile.
    ptr = f"tensor<{n}x!tt.ptr<f16>>"
    integers = f"tensor<{n}xi32>"
    types = {"x": "!tt.ptr<f16>", "y": "!tt.ptr<f16>"}
    ops = []

    def add(name, inputs="", key=None, ty=integers, **attrs):
        if key is not None:
            types[key] = ty
        ops.append(
            dict(name=name, block=0, regions=[], inputs=inputs.split(), outputs=[key] if key else [], attrs=attrs,
                 line=len(ops) + 1))

    add("tt.get_program_id", "", "pid", "i32", axis=0)
    add("tt.make_range", "", "i", start=0, end=n)
    add("arith.constant", "", "two", value=2)
    add("arith.constant", "", "four", value=4)
    add("arith.muli", "i two", "even")
    add("tt.splat", "pid", "parity")
    add("arith.addi", "even parity", "dest")
    add("arith.divsi", "dest four", "row")
    add("arith.addi", "dest row", "source")
    add("tt.splat", "x", "base", ptr)
    add("tt.addptr", "base source", "addr", ptr)
    add("tt.load", "addr", "value", f"tensor<{n}xf16>")
    add("tt.splat", "y", "target", ptr)
    add("tt.addptr", "target dest", "out", ptr)
    add("tt.store", "out value")
    add("tt.return")
    return dict(schema=1, args=["x", "y"], entry=0, blocks=[["x", "y"]], ops=ops, types=types, inouts=0)


class RepartitionTests(unittest.TestCase):

    def test_panel_skip(self):
        for width, pitch, skip, start in ((29, 32, 96, 24), (7, 16, 2, 1), (3, 4, 1, 2)):
            mapping = [
                5 + y * pitch + x + ((y + width - start) // width) * skip
                for y in range(width * 5)
                for x in range(width)
            ]
            formula = row_formula(mapping)
            self.assertEqual(mapping, [formula(i) for i in range(len(mapping))])
            for lane in (1, len(mapping) // 2, len(mapping) - 1):
                invalid = mapping.copy()
                invalid[lane] = invalid[lane - 1]
                with self.assertRaises(Unsupported):
                    row_formula(invalid)
        for invalid in ([], [0], [None, 1], [1, 2, 1, 2], [-1, 0], [1, 1 << 24]):
            with self.assertRaises(Unsupported):
                row_formula(invalid)

    def test_emitted_layout(self):
        program, trace = lower(crop(4096), [(10240, ), (8192, )], 2)
        self.assertEqual([r["repartitioned_words"] for r in trace if r["op"] == "tt.store"], [8192])
        self.assertEqual(len(program.roles), 1)
        small = Repartition(crop(16), [(39, ), (32, )], 2, "dav-2201")
        small.logical_grid = (2, 1, 1)
        self.assertIn("p0", eject(small.run()))

    def test_rejects_bad_origin_and_races(self):
        for mode in ("overrun", "repeated", "hole", "volatile", "constant"):
            g = crop(16)
            shapes = [(39, ), (32, )]
            if mode == "overrun":
                shapes[0] = (38, )
            elif mode == "hole":
                shapes[1] = (33, )
            elif mode == "repeated":
                g["ops"][-3]["inputs"][1] = "even"
            elif mode == "volatile":
                g["ops"][-5]["attrs"]["volatile"] = True
            elif mode == "constant":
                g["ops"][-2]["inputs"][1] = "four"
            candidate = Repartition(g, shapes, 2, "dav-2201")
            candidate.logical_grid = (2, 1, 1)
            with self.subTest(mode=mode), self.assertRaises(Unsupported):
                candidate.run()
