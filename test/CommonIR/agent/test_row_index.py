"""Prove pitched UB scans across masks, partial programs and word widths."""

import unittest

try:
    from cake_ir.expr import evaluate
except ModuleNotFoundError as exc:
    if exc.name != "cake_ir":
        raise
    raise unittest.SkipTest("requires the optional FlagEvoCompiler Ascend SDK") from exc

from agent.bounds import Bounds
from agent.indexing import Value
from agent.tensor import StaticTensor


class RowIndexTests(unittest.TestCase):

    def pattern(self, pitch=67, rows=5, count=64, origin=0, limit=5, lower=0, mask="active", tile=0, tail=None,
                column=None, bits=64):

        def operation(name, *inputs, **attrs):
            return dict(name=name, inputs=inputs, attrs=attrs)

        short = (2, 1)
        full = (2, 32)
        dtype = f"i{bits}"
        producers = dict(
            ptr=operation("tt.addptr", "base", "offset"),
            offset=operation("arith.addi", "indices", "column"),
            indices=operation("tt.broadcast", "scaled"),
            scaled=operation("arith.muli", "row", "pitch"),
            row=operation("tt.load", "input"),
            active=operation("tt.broadcast", "guard"),
            guard=operation("arith.andi", "lo", "hi"),
            lo=operation("arith.cmpi", "row", "min", predicate="sge"),
            hi=operation("arith.cmpi", "row", "max", predicate="slt"),
        )
        types = {k: "tensor<2x1x" + dtype + ">" for k in ("row", "pitch", "scaled", "min", "max")}
        types.update(lo="tensor<2x1xi1>", hi="tensor<2x1xi1>", guard="tensor<2x1xi1>", active="tensor<2x32xi1>",
                     indices=f"tensor<2x32x{dtype}>", offset=f"tensor<2x32x{dtype}>")
        values = dict(
            min=Value(short, dtype, lambda i: lower, True),
            max=Value(short, dtype, lambda i: limit, True),
            pitch=Value(short, dtype, lambda i: pitch if i == 0 or tail is None else tail, True),
            column=Value(full, dtype, column or (lambda i: (tile * 32 + i % 32) % pitch), True),
            base=Value(full, "f32", lambda i: origin, True, 0),
        )
        return Bounds(types, producers, values).row_pattern("ptr", mask, count, pitch * rows)

    def test_complete_candidates(self):
        for pitch in (31, 32, 33, 67):
            for tile in range((pitch + 31) // 32):
                pattern = self.pattern(pitch=pitch, tile=tile)
                self.assertEqual(pattern[0], pitch)
                for i in range(64):
                    candidates = [evaluate(StaticTensor.candidate(pattern, i, j), {}) for j in range(5)]
                    col = (tile * 32 + i % 32) % pitch
                    self.assertEqual(candidates, list(range(col, pitch * 5, pitch)))

    def test_requires_no_wrap(self):
        for options in [dict(limit=6), dict(lower=-1), dict(mask=None), dict(rows=40000000, bits=32)]:
            self.assertIsNone(self.pattern(**options))
        self.assertIsNotNone(self.pattern(mask=None, pitch=64))

    def test_excludes_mixed_pitch_and_unbounded_padding(self):
        for options in [dict(origin=1), dict(tail=66), dict(column=lambda i: i + 4), dict(column=lambda i: i - 1)]:
            self.assertIsNone(self.pattern(**options))
