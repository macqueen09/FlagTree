"""Direct-list ABI coverage and rejection of raw device address arithmetic."""
import copy
import unittest

from agent.abi import specialize
from agent.descriptors import expand_table, expanded_names
from agent.reader import Unsupported


def copy_graph():
    types = {"table": "!tt.ptr<i64>", "out": "!tt.ptr<f32>"}
    ops = []

    def add(tag, args, name=None, ty=None, **attrs):
        if name is not None:
            types[name] = ty
        ops.append(dict(name=tag, block=0, inputs=args, outputs=[name] if name else [], regions=[], attrs=attrs,
                        line=1))

    add("tt.get_program_id", [], "row", "i32", axis=1)
    add("arith.extsi", ["row"], "wide", "i64")
    add("tt.addptr", ["table", "wide"], "cell", "!tt.ptr<i64>")
    add("tt.load", ["cell"], "data", "i64")
    add("tt.int_to_ptr", ["data"], "where", "!tt.ptr<f32>")
    add("tt.load", ["where"], "x", "f32")
    add("tt.store", ["out", "x"])
    add("tt.return", [])
    return dict(args=["table", "out"], entry=0, blocks=[["table", "out"]], ops=ops, types=types)


class TestDescriptor(unittest.TestCase):

    def setUp(self):
        self.graph = copy_graph()
        self.desc = dict(index=0, fields=[None, "source"], row=(1, 1, 2))

    def test_projection_preserves_row_and_effects(self):
        before = copy.deepcopy(self.graph)
        bound, order = specialize(self.graph, {}, descriptor=self.desc, grid=(2, 1, 1))
        self.assertEqual(self.graph, before)
        self.assertEqual(bound["args"], ["source", "out"])
        self.assertEqual(bound["ops"][0]["attrs"]["value"], 1)
        self.assertEqual(order, (0, 1))
        self.assertEqual([op["inputs"] for op in bound["ops"] if op["name"] == "tt.load"], [["source"]])
        self.assertFalse(any(op["name"] == "tt.int_to_ptr" for op in bound["ops"]))
        self.assertEqual(expanded_names(["a", "table", "c"], 1, [7, "x", "y", None]), ["a", "x", "c", "y"])

    def test_malformed_descriptor(self):
        for patch in (dict(fields=[None]), dict(fields=[None, None]), dict(fields=[None, 0xDEAD]),
                      dict(fields=[None, "out"]), dict(fields=["source", "source"]), dict(fields=[None, "row"]),
                      dict(fields=[None, "source", "unused"]), dict(row=(1, 2, 2)), dict(index=1)):
            with self.subTest(patch=patch), self.assertRaises(Unsupported):
                expand_table(self.graph, {**self.desc, **patch}, (1, 1, 1))
        with self.assertRaisesRegex(Unsupported, "row"):
            expand_table(self.graph, self.desc, (1, 2, 1))

    def test_no_integer_escape_or_dynamic_address(self):
        graph = copy.deepcopy(self.graph)
        graph["ops"][3]["attrs"]["volatile"] = True
        with self.assertRaisesRegex(Unsupported, "unmasked"):
            expand_table(graph, self.desc, (1, ))
        graph = copy.deepcopy(self.graph)
        graph["ops"][2]["inputs"][1] = "out"
        with self.assertRaisesRegex(Unsupported, "not static"):
            expand_table(graph, self.desc, (1, ))
        graph = copy.deepcopy(self.graph)
        graph["ops"][6]["inputs"][1] = "data"
        with self.assertRaisesRegex(Unsupported, "escaped"):
            expand_table(graph, self.desc, (1, ))

    def test_descriptor_signed_index(self):
        graph = self.graph
        graph["types"].update(n="i32", d="i32", q="i32", rem="i32", idx="i32")
        for tag, key, operands, attrs in [
            ("arith.constant", "n", [], {"value": -5}),
            ("arith.constant", "d", [], {"value": -2}),
            ("arith.divsi", "q", ["n", "d"], {}),
            ("arith.remsi", "rem", ["n", "d"], {}),
            ("arith.addi", "idx", ["q", "rem"], {}),
        ]:
            graph["ops"].insert(
                -7, dict(name=tag, block=0, inputs=operands, outputs=[key], regions=[], attrs=attrs, line=1))
        graph["ops"][6]["inputs"] = ["idx"]
        parsed = expand_table(graph, self.desc, (1, ))
        self.assertIn(["source"], [op["inputs"] for op in parsed["ops"]])
        for a, b in ((7, 0), (-(1 << 31), -1)):
            graph["ops"][1]["attrs"]["value"] = a
            graph["ops"][2]["attrs"]["value"] = b
            with self.assertRaisesRegex(Unsupported, "invalid signed descriptor division"):
                expand_table(graph, self.desc, (1, ))


def packed_choice():
    ptr = "!tt.ptr<f32>"
    ops = []
    types = dict(a=ptr, b=ptr, c=ptr)

    def add(tag, inputs, key=None, ty=None, **attrs):
        if key:
            types[key] = ty
        ops.append(dict(name=tag, block=0, inputs=inputs, outputs=[key] if key else [], regions=[], attrs=attrs,
                        line=1))

    add("tt.get_program_id", [], "pid", "i32", axis=0)
    for arg in ("a", "b", "c"):
        add("tt.ptr_to_int", [arg], arg + "_bits", "i64")
    add("arith.constant", [], "one", "i32", value=1)
    add("arith.constant", [], "two", "i32", value=2)
    add("arith.cmpi", ["pid", "one"], "p", "i1", predicate="eq")
    add("arith.select", ["p", "b_bits", "a_bits"], "ab", "i64")
    add("arith.cmpi", ["pid", "two"], "q", "i1", predicate="eq")
    add("arith.select", ["q", "c_bits", "ab"], "abc", "i64")
    add("tt.int_to_ptr", ["abc"], "dst", ptr)
    add("tt.load", ["dst"], "val", "f32")
    add("tt.store", ["dst", "val"])
    add("tt.return", [])
    args = ["a", "b", "c"]
    return dict(args=args, entry=0, blocks=[args], ops=ops, types=types)


class TestPointerChoices(unittest.TestCase):

    def test_grid_proof_after_direct_list_recovery(self):
        from agent.reader import fold_pointer_identities

        original = packed_choice()
        snapshot = copy.deepcopy(original)
        graph = fold_pointer_identities(original)
        self.assertEqual(original, snapshot)
        self.assertEqual(graph["types"]["abc"], "!tt.ptr<f32>")
        self.assertFalse({"tt.int_to_ptr", "tt.ptr_to_int"}.intersection(op["name"] for op in graph["ops"]))
        with self.assertRaisesRegex(Unsupported, "unresolved GM store pointer"):
            specialize(graph, {})
        specialized, order = specialize(graph, {}, grid=(1, ))
        self.assertEqual(order, (0, ))
        self.assertEqual(specialized["inouts"], 1)

    def test_mixed_types_or_integer_use_keeps_unresolved_address(self):
        from agent.reader import fold_pointer_identities

        for why in ("mixed", "arithmetic", "escape", "other_target"):
            graph = packed_choice()
            if why == "mixed":
                graph["types"]["c"] = "!tt.ptr<i32>"
            elif why == "arithmetic":
                graph["ops"][2].update(name="arith.addi", inputs=["a_bits", "a_bits"])
            elif why == "escape":
                graph["ops"][-1]["inputs"] = ["ab"]
            else:
                graph["types"]["dst"] = "!tt.ptr<f16>"
            with self.subTest(why=why):
                self.assertEqual(fold_pointer_identities(graph), graph)
