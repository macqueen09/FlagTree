"""Direct, sparse and padded views read from verified Common IR."""

import copy
import unittest

from agent.abi import specialize
from agent.native_views import expand_views
from agent.reader import Unsupported, _project

BASE = "!tv.tensor_view<?x?xf32, strides=[?, ?]>"
DENSE = BASE[:-1] + ", #tv.partition_view<tile = [2, 4], dim_map = [0, 1], padding_value = zero>>"
SPARSE = BASE[:-1] + ", #tv.gather_scatter_view<tile = [2, 4], sparse_dim = [0], padding_value = zero, bounds_check = true>>"


def fixture(sparse=False):
    types = dict(x="!tt.ptr<f32>", y="!tt.ptr<f32>")
    ops = []

    def op(name, args, out=None, ty=None, **attrs):
        if out:
            types[out] = ty
        ops.append(
            dict(name=name, inputs=args, outputs=[out] if out else [], line=len(ops) + 1, block=0, regions=[],
                 attrs=attrs))

    for i in range(5):
        op("arith.constant", [], f"c{i}", "index", value=i)
    op("tv.make_tensor_view", ["x", "c2", "c3", "c4", "c1"], "xbase", BASE)
    if sparse:
        op("tv.make_gather_scatter_view", ["xbase"], "xview", SPARSE)
        op("tt.make_range", [], "rows", "tensor<2xi32>", start=0, end=2)
    else:
        op("tv.make_partition_view", ["xbase"], "xview", DENSE)
    op("tile.load", ["xview", "rows" if sparse else "c0", "c0"], "t", "tensor<2x4xf32>", space="ub")
    op("tv.make_tensor_view", ["y", "c2", "c3", "c3", "c1"], "ybase", BASE)
    op("tv.make_partition_view", ["ybase"], "yview", DENSE)
    op("tile.store", ["t", "yview", "c0", "c0"], space="ub")
    op("tt.return", [])
    return dict(schema=1, source_sha256="f" * 64, types=types, ops=ops, args=["x", "y"], entry=0, blocks=[["x", "y"]])


class TestNativeViews(unittest.TestCase):

    def test_spaces(self):
        for name, field in (("tile.load", "dst_space"), ("tile.store", "src_space")):
            text = name + " %x [%i] {" + field + " = 5 : i64} : " + DENSE
            self.assertEqual(_project(text)[name][0][1], {"space": "ub"})
            for invalid in (text.replace("5 :", "1 :"), text.replace("}", ", other}"), text.replace(field, "engine")):
                with self.assertRaises(Unsupported):
                    _project(invalid)

    def test_projected_masks_and_aliases(self):
        for sparse in (False, True):
            graph = fixture(sparse)
            snapshot = copy.deepcopy(graph)
            result = expand_views(graph)
            self.assertEqual(snapshot, graph)
            self.assertEqual(result["tensor_views"][0]["sparse"], 0 if sparse else None)
            writes = [op for op in result["ops"] if op["name"] == "tt.store"]
            reads = [op for op in result["ops"] if op["name"] == "tt.load"]
            self.assertEqual(len(writes), 1)
            self.assertEqual(len(reads), 1)
            self.assertEqual(result["types"][writes[0]["inputs"][2]], "tensor<2x4xi1>")
            self.assertEqual(result["types"][reads[0]["inputs"][1]], "tensor<2x4xi1>")
            self.assertEqual(specialize(result, {})[1], (0, 1))

    def test_padded_storage_and_actual_extent(self):
        try:
            from cake_ir import analyze
        except ModuleNotFoundError as exc:
            if exc.name != "cake_ir":
                raise
            self.skipTest("requires the optional FlagEvoCompiler Ascend SDK")
        from agent.lower import lower
        for sparse in (False, True):
            selected, _ = specialize(expand_views(fixture(sparse)), {})
            # The second row starts at element four. Three columns are
            # valid and the fourth lane must be masked on both sides.
            plan, _ = lower(selected, [(8, ), (6, )], 1)
            self.assertEqual(analyze(plan).status, "valid")
            with self.assertRaisesRegex(Unsupported, "outside input extent"):
                lower(selected, [(6, ), (6, )], 1)

    def test_refuse_incompatible_views(self):
        for key, wrong in (("x", "!tt.ptr<i32>"), ("rows", "tensor<4xi32>"), ("t", "tensor<8xf32>"),
                           ("xview", SPARSE.replace("true", "false")), ("xview", SPARSE.replace("[0]", "[2]")),
                           ("yview", DENSE.replace("zero", "nan")), ("yview", DENSE.replace("[0, 1]", "[1, 0]"))):
            graph = fixture(True)
            graph["types"][key] = wrong
            with self.subTest(wrong=wrong), self.assertRaises(Unsupported):
                expand_views(graph)
