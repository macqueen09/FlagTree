"""Prove that a dot tail can only disappear when every memory user allows it."""
import copy
import unittest

try:
    import cake_ir  # noqa: F401
except ModuleNotFoundError as exc:
    if exc.name != "cake_ir":
        raise
    raise unittest.SkipTest("requires the optional FlagEvoCompiler Ascend SDK") from exc

from agent.columns import compact_columns


def _example():
    ops = []
    ty = dict(x="!tt.ptr<f16>", y="!tt.ptr<f32>")

    def op(name, args, key=None, dtype=None, **attrs):
        if key:
            ty[key] = dtype
        ops.append(
            dict(name=name, inputs=args.split(), outputs=[key] if key else [], attrs=attrs, line=len(ops) + 1, block=0,
                 regions=[]))

    for key, value, dtype in (("n", 8, "i64"), ("m", 16, "i64"), ("stride", 1, "i64"), ("start", 0, "i32"), ("next", 32,
                                                                                                             "i32")):
        op("arith.constant", "", key, dtype, value=value)
    op("tt.make_range", "", "j", "tensor<32xi32>", start=0, end=32)
    op("tt.expand_dims", "j", "column", "tensor<1x32xi32>", axis=0)
    op("arith.constant", "", "bound", "tensor<1x32xi32>", value=8)
    op("arith.cmpi", "column bound", "valid", "tensor<1x32xi1>", predicate="slt")
    op("tt.broadcast", "valid", "mask", "tensor<16x32xi1>")
    op("tt.splat", "x", "src", "tensor<16x32x!tt.ptr<f16>>")
    op("tt.load", "src mask", "value", "tensor<16x32xf16>")
    op("tile.alloc", "", "ub", "!tile.buf<[16, 32], f16, ub>", space="ub")
    op("tile.store_tensor", "value ub")
    op("tile.to_tensor", "ub", "b", "tensor<16x32xf16>")
    op("arith.constant", "", "a", "tensor<16x16xf16>", value=1.0)
    op("arith.constant", "", "c", "tensor<16x32xf32>", value=0.0)
    op("tt.dot", "a b c", "out", "tensor<16x32xf32>")
    for offset in ("start", "next"):
        op("tt.make_tensor_ptr", "y m n n stride start " + offset, offset + "_dst", "!tt.ptr<tensor<16x32xf32>>",
           order=[1, 0])
        op("tt.store", offset + "_dst out", boundary=[0, 1])
    op("tt.return", "")
    return dict(args=["x", "y"], inouts=0, types=ty, ops=ops, entry=0, blocks=[["x", "y"]])


def _find(graph, name):
    return next(op for op in graph["ops"] if op["name"] == name)


class ColumnTests(unittest.TestCase):

    def test_compact_rewrites_only_final_axis(self):
        graph = _example()
        old = copy.deepcopy(graph)
        result = compact_columns(graph)
        self.assertEqual(graph, old)
        self.assertIsNot(graph, result)
        self.assertEqual(result["column_prefix"]["scheduled"], 8)
        self.assertEqual(result["types"]["a"], graph["types"]["a"])
        self.assertEqual(result["types"]["ub"], "!tile.buf<[16, 8], f16, ub>")
        self.assertEqual(result["types"]["b"], "tensor<16x8xf16>")
        self.assertEqual(result["types"]["start_dst"], "!tt.ptr<tensor<16x8xf32>>")
        self.assertEqual(_find(result, "tt.make_range")["attrs"]["end"], 8)
        self.assertEqual([op["inputs"][0] for op in result["ops"] if op["name"] == "tt.store"], ["start_dst"])

    def test_unproven_bounds(self):
        for op, field, replacement in (
            ("tt.store", "attrs", {"boundary": [0]}),
            ("tt.make_range", "attrs", {"start": -1, "end": 31}),
            ("tt.load", "inputs", ["src"]),
            ("tt.load", "attrs", {"volatile": True}),
            ("arith.cmpi", "attrs", {"predicate": "sle"}),
            ("arith.cmpi", "inputs", ["bound", "column"]),
            ("tt.expand_dims", "attrs", {"axis": 1}),
            ("tt.dot", "inputs", ["b", "a", "c"]),
            ("tile.to_tensor", "attrs", {"writable": True}),
            ("tt.broadcast", "name", "tt.trans"),
        ):
            with self.subTest(op=op, field=field):
                g = _example()
                _find(g, op)[field] = replacement
                self.assertIs(compact_columns(g), g)

    def test_alias_and_live_tail(self):
        for key, value in (("n", 32), ("bound", 9), ("start", -1), ("n", 7)):
            g = _example()
            next(o for o in g["ops"] if o["outputs"] == [key])["attrs"]["value"] = value
            self.assertIs(compact_columns(g), g)
        g = _example()
        g["ops"].insert(-1, _find(g, "tile.store_tensor"))
        self.assertIs(compact_columns(g), g)
        g = _example()
        g["inouts"] = 1
        self.assertIs(compact_columns(g), g)
