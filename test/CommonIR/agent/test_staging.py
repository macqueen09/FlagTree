"""Conditions for moving complete synchronous DMA snapshots into branches."""
import unittest

from agent.predicate import isolate_staging


class TestStaging(unittest.TestCase):

    def setUp(self):
        self.types = {"a": "!tt.ptr<tensor<8xf32>>", "b": "!tt.ptr<tensor<8xf32>>", "tmp": "!tile.buf<[8], f32, ub>"}
        self.alloc = dict(name="tile.alloc", inputs=[], outputs=["tmp"], block=0, attrs=dict(space="ub"))
        self.region = {0: [self.alloc]}
        for i, key in enumerate(("a", "b"), start=1):
            self.region[i] = [
                dict(name="tile.copy", inputs=[key, "tmp"], outputs=[], block=i, attrs=dict(inter_no_alias=True)),
                dict(name="tile.to_tensor", inputs=["tmp"], outputs=[f"t{i}"], block=i, attrs={}),
            ]

    def test_independent_snapshots(self):
        isolate_staging(self.region, self.types)
        self.assertEqual(self.region[0], [])
        for i in (1, 2):
            ops = self.region[i]
            self.assertEqual([op["name"] for op in ops], ["tile.alloc", "tile.copy", "tile.to_tensor"])
            self.assertTrue(ops[0]["private_staging"])
            self.assertEqual(ops[0]["block"], i)

    def retained(self):
        isolate_staging(self.region, self.types)
        self.assertIs(self.region[0][0], self.alloc)
        self.assertFalse(any(row.get("private_staging") for ops in self.region.values() for row in ops))

    def test_no_movement_across_external_read(self):
        self.region[0].append(dict(name="tile.to_tensor", inputs=["tmp"]))
        self.retained()

    def test_read_before_write(self):
        self.region[1].reverse()
        self.retained()

    def test_async(self):
        self.region[1][0]["attrs"]["async"] = True
        self.retained()

    def test_subview(self):
        self.region[1].append(dict(name="tile.subview", inputs=["tmp"]))
        self.retained()

    def test_conditional_store_reads_an_outer_ub_tile(self):
        from agent.predicate import Predicates
        from agent.reader import Unsupported

        def guard(src, dst, local=(), **attrs):
            op = dict(name="tile.copy", attrs=attrs)
            return Predicates(self.types, None, None).protect(op, 0, (), "p", [src, dst], set(local))

        stmt, inputs = guard("tmp", "b")
        self.assertEqual(stmt["guard"], "p")
        self.assertEqual(inputs, ["tmp", "b"])
        self.assertEqual(guard("a", "tmp", ["tmp"])[0]["guard"], "p")
        self.types["outer"] = "!tile.buf<[8], f32, l1>"
        for src, dst in (("a", "tmp"), ("outer", "a"), ("a", "b"), ("tmp", "outer")):
            with self.assertRaisesRegex(Unsupported, "conditional DMA"):
                guard(src, dst)
        with self.assertRaisesRegex(Unsupported, "synchronous"):
            guard("tmp", "a", **{"async": True})

    def test_reverse_direction(self):
        self.region[2][0]["inputs"].reverse()
        self.retained()

    def test_ambiguous_update(self):
        self.region[2].append(dict(name="tile.store_tensor", inputs=["t2", "tmp"]))
        self.retained()


if __name__ == "__main__":
    unittest.main()
