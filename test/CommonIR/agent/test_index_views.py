"""Contracts for loop seeds, checked pointer casts and AIV dot tiling."""
import json
from pathlib import Path
import unittest

try:
    from cake_ir import analyze, eject, format_schedule
except ModuleNotFoundError as exc:
    if exc.name != "cake_ir":
        raise
    raise unittest.SkipTest("requires the optional FlagEvoCompiler Ascend SDK") from exc

from agent.indexing import Value, index_math, transform
from agent.lower import lower
from agent.reader import Unsupported
from agent.structured import expand


def fixture(name):
    return json.loads((Path(__file__).parent / "fixtures" / (name + ".json")).read_bytes())


def op(name, inputs, outputs):
    return dict(name=name, inputs=inputs, outputs=outputs, block=0, attrs={}, regions=[], line=0)


class TestWordViews(unittest.TestCase):

    def test_concatenated_store(self):
        from agent.abi import specialize

        g = fixture("add_127_128_0")
        g.update(args=["a", "b"], blocks=[["a", "b"]], ops=[], types={"a": "!tt.ptr<i32>", "b": "!tt.ptr<i32>"})

        def emit(name, inputs, key, ty, **attrs):
            item = op(name, inputs, [key] if key else [])
            item.update(attrs=attrs, line=len(g["ops"]) + 1)
            g["ops"].append(item)
            if key:
                g["types"][key] = ty

        emit("tt.make_range", [], "i", "tensor<4xi32>", start=0, end=4)
        for name in ("a", "b"):
            emit("tt.splat", [name], name + "v", "tensor<4x!tt.ptr<i32>>")
            emit("tt.addptr", [name + "v", "i"], name + "p", "tensor<4x!tt.ptr<i32>>")
        emit("tt.cat", ["ap", "bp"], "dst", "tensor<8x!tt.ptr<i32>>")
        emit("tt.make_range", [], "val", "tensor<8xi32>", start=0, end=8)
        emit("arith.constant", [], "n", "tensor<8xi32>", value=6)
        emit("arith.cmpi", ["val", "n"], "mask", "tensor<8xi1>", predicate="slt")
        emit("tt.store", ["dst", "val", "mask"], None, None)
        emit("tt.return", [], None, None)
        bound, order = specialize(g, {})
        self.assertEqual(order, (0, 1))
        slices = [s for s in bound["ops"] if s["name"] == "tensor.extract_slice"]
        self.assertEqual([(s["inputs"][0], s["attrs"]["offsets"][0]) for s in slices], [("val", 0), ("mask", 0),
                                                                                        ("val", 4), ("mask", 4)])
        sched, _ = lower(bound, [(4, ), (4, )], 1)
        self.assertEqual(analyze(sched).status, "valid")
        self.assertIn(sched.name, eject(sched))
        self.assertEqual(sum(s["name"] == "tt.store" for s in g["ops"]), 1)
        with self.assertRaisesRegex(Unsupported, "distinct buffers"):
            specialize(g, {}, aliases=(0, 0))
        g["ops"].insert(-1, g["ops"][-2])
        with self.assertRaisesRegex(Unsupported, "concatenated pointer use"):
            specialize(g, {})

    def test_unsplat_preserves_value_and_requires_a_single_lane(self):
        first = Value((1, 1), "f32", lambda i: 7 + i, True)
        scalar = transform("tt.unsplat", {}, first, ())
        self.assertEqual(scalar.shape, ())
        self.assertEqual(scalar.get(0), 7)
        for src, dst in [((2, ), ()), ((), ()), ((1, ), (1, ))]:
            with self.subTest(src=src, dst=dst), self.assertRaises(Unsupported):
                transform("tt.unsplat", {}, Value(src, "f32", lambda i: i, True), dst)

    def test_preserve_owner_and_dynamic_offsets(self):
        for src, dst in (("f32", "i32"), ("i32", "f32"), ("i1", "i8"), ("f16", "i16"), ("bf16", "i16"), ("i16",
                                                                                                         "bf16")):
            for ty in (src, f"!tt.ptr<{src}>"):
                original = Value((4, ), ty, lambda i: i - 2, False, 3)
                cast = index_math({"name": "tt.bitcast"}, [original], (4, ), f"tensor<4x!tt.ptr<{dst}>>")
                self.assertEqual(cast.pointer, 3)
                self.assertFalse(cast.pure)
                self.assertEqual(cast.ty, dst)
                self.assertEqual([cast.get(i) for i in range(4)], [-2, -1, 0, 1])
                with self.assertRaisesRegex(Unsupported, "pointer used as a data value"):
                    cast.item(0)

    def test_reject_rescaling_and_rank_change(self):
        original = Value((4, ), "f32", lambda i: i, True, 2)
        for shape, target in [((2, 2), "tensor<2x2x!tt.ptr<i32>>"), ((4, ), "tensor<4x!tt.ptr<i16>>"),
                              ((4, ), "tensor<4xi32>"), ((4, ), "tensor<4x!tt.ptr<i32>")]:
            with self.assertRaises(Unsupported):
                index_math({"name": "tt.bitcast"}, [original], shape, target)

    def test_bitcast_scatter_retains_range_check(self):
        graph = fixture("scatter")
        old = graph["ops"][-2]
        graph["ops"][-2:-2] = [op("tt.bitcast", ["v24"], ["p"]), op("tt.bitcast", ["v20"], ["x"])]
        graph["types"].update(p="tensor<32x!tt.ptr<i32>>", x="tensor<32xi32>", v25="tensor<32xi32>")
        old["inputs"][:2] = ["p", "x"]
        old["attrs"]["kind"] = "xchg"
        s, _ = lower(graph, [(32, ), (32, ), (20, )], 1)
        self.assertEqual(s.params[-1].dtype, "f32")
        self.assertEqual(s.params[-1].access, "rw")
        self.assertEqual(analyze(s).status, "valid")
        self.assertIn(s.name, eject(s))
        with self.assertRaisesRegex(Unsupported, "range guard"):
            lower(graph, [(32, ), (32, ), (19, )], 1)

    def test_reflection_index(self):
        for ty, minimum in (("i32", -(1 << 31)), ("i64", -(1 << 63))):

            def absolute(x):
                return index_math(dict(name="math.absi"), [Value((), ty, lambda _: x, True)], (), ty).get(0)

            self.assertEqual(absolute(-3), 3)
            self.assertEqual(absolute(0), 0)
            with self.assertRaisesRegex(Unsupported, "overflow in abs"):
                absolute(minimum)


class TestStorageContract(unittest.TestCase):

    @staticmethod
    def probe(**sizes):
        from agent.probe import binding
        profile = dict(signature=dict(data="*fp32", indices="*i32", output="*fp32"), scalars={}, storage_elements=sizes)
        return binding(fixture("gather"), dict(profile=profile, permutation=[0, 1, 2]), checked_elements=64)

    def test_smaller_storage_installs_guard(self):
        graph, shapes = self.probe(data=14)
        self.assertEqual(shapes, [(14, ), (32, ), (32, )])
        self.assertEqual(graph["checked_fixture"], {"0": 14})
        sched, _ = lower(graph, shapes, 1, checked_indices=True)
        self.assertEqual(sched.params[-1].name, "address_status")
        self.assertEqual(analyze(sched).status, "valid")

    def test_explicit_span(self):
        graph, shapes = self.probe(data=23, indices=64)
        self.assertEqual(shapes, [(23, ), (64, ), (32, )])
        self.assertNotIn("checked_fixture", graph)
        with self.assertRaisesRegex(Unsupported, "direct access"):
            self.probe(indices=31)
        for invalid in (dict(unknown=5), dict(data=True), dict(data=0), dict(indices=1 << 31)):
            with self.assertRaisesRegex(Unsupported, "invalid launch storage"):
                self.probe(**invalid)

    def test_single_program_sync(self):
        graph = fixture("gather")
        sync = op("hivm.hir.sync_block", [], [])
        sync["attrs"] = dict(all_pipes=True)
        graph["ops"].insert(9, sync)
        _, trace = lower(graph, [(20, ), (32, ), (32, )], 1)
        self.assertEqual(sum(t["op"] == sync["name"] for t in trace), 1)
        with self.assertRaisesRegex(Unsupported, "cross-program synchronization"):
            lower(graph, [(20, ), (32, ), (32, )], 2)
        sync["attrs"] = {}
        with self.assertRaises(Unsupported):
            lower(graph, [(20, ), (32, ), (32, )], 1)

    def test_repeated_read(self):
        graph = fixture("gather")
        sizes = [(20, ), (32, ), (32, )]
        read = graph["ops"][8]
        read["attrs"]["volatile"] = True
        with self.assertRaisesRegex(Unsupported, "volatile"):
            lower(graph, sizes, 1)
        graph["types"]["first"] = graph["types"]["v11"]
        graph["ops"].insert(8, op("tt.load", ["v10"], ["first"]))
        schedule, trace = lower(graph, sizes, 1)
        self.assertTrue(any(t.get("volatile") for t in trace))
        self.assertEqual(analyze(schedule).status, "valid")
        self.assertIn(schedule.name, eject(schedule))
        with self.assertRaisesRegex(Unsupported, "exactly once"):
            lower(graph, [(20, ), (40, ), (32, )], 1)


class TestMixedControl(unittest.TestCase):

    @staticmethod
    def graph(scalar_first=False, trips=3):
        # Recur (x, t) -> (x + t, t + 1) and store both final results.
        graph = fixture("predicated")
        ptr, vector = graph["types"]["v0"], graph["types"]["v9"]
        graph["types"] = {k: v for k, v in graph["types"].items() if int(k[1:]) <= 9}
        graph["types"].update(dst=ptr, start="i32", stop="i32", step="i32", iv="i32", one="f32", t="f32", x=vector,
                              tile=vector, y=vector, u="f32", values=vector, final="f32", base=graph["types"]["v7"],
                              out=graph["types"]["v8"])
        graph["args"] = ["v0", "v1", "dst"]

        def order(a, b):
            return [b, a] if scalar_first else [a, b]

        graph["blocks"] = [graph["args"], ["iv", *order("x", "t")]]

        def child(name, inputs, outputs):
            return dict(op(name, inputs, outputs), block=1)

        literals = [
            dict(op("arith.constant", [], [k]), attrs=dict(value=x))
            for k, x in (("start", 0), ("stop", trips), ("step", 1), ("one", 1.0))
        ]
        graph["ops"] = graph["ops"][4:8] + literals + [
            child("tt.splat", ["t"], ["tile"]),
            child("arith.addf", ["x", "tile"], ["y"]),
            child("arith.addf", ["t", "one"], ["u"]),
            child("scf.yield", order("y", "u"), []),
            dict(op("scf.for", ["start", "stop", "step", *order("v9", "one")], order("values", "final")), regions=[1]),
            op("tt.splat", ["v1"], ["base"]),
            op("tt.addptr", ["base", "v6"], ["out"]),
            op("tt.store", ["out", "values"], []),
            op("tt.store", ["dst", "final"], []),
            op("tt.return", [], [])
        ]
        return graph

    def test_scalar_and_tensor_recurrence(self):
        for first in (False, True):
            for trips in (0, 3):
                with self.subTest(scalar_first=first, trips=trips):
                    plan, _ = lower(self.graph(first, trips), [(32, ), (32, ), (1, )], 1)
                    self.assertEqual(analyze(plan).status, "valid")
                    self.assertIn(plan.name, eject(plan))

    def test_no_tensor_to_scalar_carry(self):
        for invalid in ("seed", "body", "yield", "shape"):
            with self.subTest(invalid=invalid):
                graph = self.graph()
                if invalid == "seed":
                    graph["ops"][12]["inputs"][-1] = "v9"
                elif invalid == "body":
                    graph["ops"][10]["inputs"][0] = "x"
                elif invalid == "yield":
                    graph["ops"][11]["inputs"][-1] = "y"
                else:
                    graph["types"]["final"] = "tensor<16xf32>"
                with self.assertRaises(Unsupported):
                    lower(graph, [(32, ), (32, ), (1, )], 1)


class TestLoopSeeds(unittest.TestCase):

    @staticmethod
    def loop(trips, carried):
        graph = fixture("dynamic_for")
        graph["ops"][2] = op("ub.poison", [], ["v6"])
        graph["ops"][3] = dict(op("arith.constant", [], ["v7"]), attrs={"value": trips})
        if not carried:
            graph["ops"][6]["inputs"][0] = "v11"
        return expand(graph, (1, 1, 1))

    def test_only_unused_seed_removed(self):
        result = self.loop(2, False)
        self.assertFalse(any(o["name"] == "ub.poison" for o in result["ops"]))
        self.assertEqual(sum(o["name"] == "arith.addf" for o in result["ops"]), 2)
        for trips, carried in ((0, False), (1, True), (3, True)):
            with self.assertRaisesRegex(Unsupported, "live poison"):
                self.loop(trips, carried)

    def test_dot_vector_path(self):
        graph = fixture("mm_16_16_16_16_f32")
        graph["ops"][6:12] = [op("tt.load", ["v7"], ["v11"]), op("tt.load", ["v8"], ["v12"])]
        for k in ("v9", "v10"):
            del graph["types"][k]
        s, _ = lower(graph, [(256, )] * 3, 1)
        text = format_schedule(s)
        self.assertIn("Vector op='mul'", text)
        self.assertIn("Vector op='add'", text)
        self.assertEqual(analyze(s).status, "valid")
        self.assertIn(s.name, eject(s))


class CheckedWindows(unittest.TestCase):

    def test_tensor_pointer_owner(self):
        from agent.scalar import const

        test = Value((2, ), "bool", lambda i: i == 1, False)
        a = Value((2, ), "f16", lambda i: 11 + i, True, 7)
        b = Value((2, ), "f16", lambda i: i, True, 7)
        ty = "tensor<2x!tt.ptr<f16>>"

        def choose(predicate, right):
            return index_math(dict(name="arith.select"), [predicate, a, right], (2, ), ty)

        out = choose(test, b)
        self.assertEqual(out.pointer, 7)
        self.assertFalse(out.pure)
        self.assertEqual([out.get(i) for i in range(2)], [0, 12])
        expr = choose(Value((), "bool", lambda _: const(True, "bool")), b)
        self.assertEqual(expr.get(1).dtype, "i64")
        for v in (Value((2, ), "f16", a.at, True, 8), Value((2, ), "f32", a.at, True,
                                                            7), Value((4, ), "f16", a.at, True, 7)):
            with self.assertRaisesRegex(Unsupported, "common owner"):
                choose(test, v)

    def test_checked_window(self):
        from agent.scalar import const
        from agent.views import Window

        def integer(x):
            return Value((), "i32", lambda _: x, True)

        def block(extent=2, stride=4, origin=None):
            origin = origin or Value((), "i32", lambda _: const(-1, "i32"))
            args = [
                Value((), "f16", lambda _: 0, True, 0),
                integer(extent),
                integer(4),
                integer(stride),
                integer(1), origin,
                integer(0)
            ]
            return Window.create(args, "!tt.ptr<tensor<2x4xf16>>", (1, 0))

        w = block()
        self.assertTrue(w.dynamic)
        w.prove_geometry()
        ptr, mask = w.resolve((0, 1))
        self.assertFalse(ptr.pure)
        self.assertEqual(ptr.get(0).dtype, "i64")
        self.assertEqual(mask.get(0).dtype, "bool")
        with self.assertRaisesRegex(Unsupported, "all boundary axes"):
            w.resolve((1, ))
        with self.assertRaisesRegex(Unsupported, "overflow proof"):
            w.advance([integer(0), integer(1)])
        for desc in (block(0), block(2**31), block(stride=-1)):
            with self.assertRaisesRegex(Unsupported, "geometry"):
                desc.prove_geometry()
        with self.assertRaisesRegex(Unsupported, "i32 scalars"):
            block(origin=Value((), "i64", lambda _: const(2, "i64")))
