"""Replay the checked address and masking contracts on captured Ascend SSA."""

import json
from pathlib import Path
import unittest

try:
    from cake_ir import analyze, eject, from_dict, to_dict
except ModuleNotFoundError as exc:
    if exc.name != "cake_ir":
        raise
    raise unittest.SkipTest("requires the optional FlagEvoCompiler Ascend SDK") from exc

from agent.indexing import _cast_index, _shift
from agent.lower import lower
from agent.prefix import compact
from agent.reader import Unsupported
from agent.structured import expand
from cake_ir.expr import evaluate
from agent.scalar import const


def graph(label):
    file = Path(__file__).parent / "fixtures" / (label + ".json")
    return json.loads(file.read_bytes())


def schedule(label):
    extents = dict(scatter=[32, 32, 21], gather=[21, 32, 32], predicated=[64, 64], ordered=[32, 32], persistent=[65])
    return lower(graph(label), [(n, ) for n in extents[label]], 1)


class TestBounds(unittest.TestCase):

    def test_matrix_page_uses_only_proven_low_bits(self):
        from agent.bounds import Bounds
        from agent.indexing import Value

        dims = (16, 8)
        types = dict(ids="i64", pitch="i64", product="i64", base="tensor<16x8xi64>", lanes="tensor<16x8xi64>",
                     offset="tensor<16x8xi64>", src="tensor<16x8x!tt.ptr<i8>>", addr="tensor<16x8x!tt.ptr<i8>>")
        ops = {
            "product": dict(name="arith.muli", inputs=["ids", "pitch"]), "base":
            dict(name="tt.splat", attrs={}, inputs=["product"]), "offset":
            dict(name="arith.addi", inputs=["base", "lanes"]), "addr": dict(name="tt.addptr", inputs=["src", "offset"])
        }
        values = dict(src=Value(dims, "i8", lambda i: 0, True, 0))
        proof = Bounds(types, ops, values)
        for step, axis in ((16, 0), (8, 1)):
            values["pitch"] = Value((), "i64", lambda i, s=step: s, True)
            values["lanes"] = Value(dims, "i64", lambda i, a=axis: (i // 8 if a == 0 else i % 8) + 32, True)
            self.assertEqual(proof.matrix_axis_page("addr", 128, 512), (step, axis))
            self.assertIsNone(proof.matrix_axis_page("addr", 127, 512))
            self.assertIsNone(proof.matrix_axis_page("addr", 128, 511))
            values["pitch"] = Value((), "i64", lambda i: 17, True)
            self.assertIsNone(proof.matrix_axis_page("addr", 128, 512))
        values["pitch"] = Value((), "i64", lambda i: 16, True)
        values["lanes"] = Value(dims, "i64", lambda i: 0 if i == 127 else i // 8, True)
        self.assertIsNone(proof.matrix_axis_page("addr", 128, 512))

    @staticmethod
    def panels(k=32, stride=16, label="panel_assert"):
        from agent.abi import bind_grid, specialize

        scalars = {3: 16, 4: 16, 5: k}
        if label == "panel_assert":
            scalars.update({6: stride, 7: 1})
        g, perm = bind_grid(*specialize(graph(label), scalars), 1)
        assert perm == (0, 1, 2)
        return g, [(16 * k, ), (16 * k, ), (16 * 16, )]

    def test_indirect_page_residues(self):
        from agent.bounds import Bounds
        from agent.indexing import Value

        types = dict(ids="i64", width="i64", origin="i64", base="tensor<16xi64>", lanes="tensor<16xi64>",
                     off="tensor<16xi64>", src="tensor<16x!tt.ptr<f32>>", addr="tensor<16x!tt.ptr<f32>>")
        ops = {
            "origin": dict(name="arith.muli",
                           inputs=["ids", "width"]), "base": dict(name="tt.splat", attrs={}, inputs=["origin"]), "off":
            dict(name="arith.addi", inputs=["base", "lanes"]), "addr": dict(name="tt.addptr", inputs=["src", "off"])
        }
        values = {
            "src": Value((16, ), "f32", lambda i: 0, True, 0), "width": Value((), "i64", lambda i: 128, True), "lanes":
            Value((16, ), "i64", lambda i: 91 + 2 * i, True)
        }
        proof = Bounds(types, ops, values)
        self.assertEqual(proof.pattern("addr", 16, 128), (91, 2))
        self.assertIsNone(proof.pattern("addr", 16, 256))
        with self.assertRaises(Unsupported):
            proof.pattern("addr", 16, 127)
        values["width"] = Value((), "i64", lambda i: 127, True)
        self.assertIsNone(proof.pattern("addr", 16, 128))
        values["width"] = Value((), "i64", lambda i: 512, True)
        for pattern in (lambda i: 3 + (i if i != 15 else 0), lambda i: 120 + i, lambda i: 4):
            values["lanes"] = Value((16, ), "i64", pattern, True)
            self.assertIsNone(proof.pattern("addr", 16, 128))

    def test_whole_page_requires_one_uniform_origin(self):
        from agent.bounds import Bounds
        from agent.indexing import Value

        n = 256
        types = dict(page="i64", width="i64", origin="i64", base="tensor<256xi64>", lanes="tensor<256xi64>",
                     off="tensor<256xi64>", src="tensor<256x!tt.ptr<f32>>", addr="tensor<256x!tt.ptr<f32>>")
        ops = {
            "origin": dict(name="arith.muli",
                           inputs=["page", "width"]), "base": dict(name="tt.splat", attrs={}, inputs=["origin"]), "off":
            dict(name="arith.addi", inputs=["base", "lanes"]), "addr": dict(name="tt.addptr", inputs=["src", "off"])
        }
        values = {
            "src": Value((n, ), "f32", lambda i: 0, True, 0), "width": Value((), "i64", lambda i: n, True), "lanes":
            Value((n, ), "i64", lambda i: i, True)
        }
        proof = Bounds(types, ops, values)
        self.assertTrue(proof.aligned_page("addr", n))
        self.assertFalse(proof.aligned_page("addr", n - 1))
        for pattern in (lambda i: i + 1, lambda i: 0 if i == n - 1 else i, lambda i: i ^ 1):
            values["lanes"] = Value((n, ), "i64", pattern, True)
            self.assertFalse(proof.aligned_page("addr", n))
        values["lanes"] = Value((n, ), "i64", lambda i: i, True)
        values["width"] = Value((), "i64", lambda i: n - 1, True)
        self.assertFalse(proof.aligned_page("addr", n))
        values["width"] = Value((), "i64", lambda i: n, True)
        ops["base"] = dict(name="arith.muli", inputs=["page", "width"])
        self.assertFalse(proof.aligned_page("addr", n))

    def test_simd_projection_and_row_layout(self):
        from agent.reader import _project
        from agent.rows import expand_rows

        line = ("    %s = ascend.index_select_simd %src, %i, 0, [%n, %w], [%c-1, %c0], [-1, 8] : "
                "!tt.ptr<f32>, tensor<4xi32> -> tensor<4x8xf32>")
        fields = _project(line)
        attrs = fields["ascend.index_select_simd"].popleft()[1]
        ty = dict(src="!tt.ptr<f32>", i="tensor<4xi32>", s="tensor<4x8xf32>")
        ops = []
        for k, v in (("n", 2), ("w", 8), ("r", -1), ("c", 0)):
            ty[k] = "index"
            ops.append(dict(name="arith.constant", outputs=[k], attrs=dict(value=v)))
        gather = dict(name="ascend.index_select_simd", regions=[], inputs=list("sinwrc"), outputs=["s"], attrs=attrs)
        gather["inputs"][0] = "src"
        ops.append(gather)
        g = dict(types=ty, ops=ops)
        result = expand_rows(g)
        names = [o["name"] for o in result["ops"]]
        self.assertEqual(names[-1], "tt.load")
        self.assertLess(names.index("tt.assert"), names.index("arith.muli"))
        self.assertIn("arith.select", names)
        for invalid in (line.replace(", 0, [", ", 1, ["), line.replace("[-1, 8]", "[2, 8]")):
            with self.assertRaises(Unsupported):
                _project(invalid)
        for i, invalid in enumerate((0, 7, 0, 1)):
            old = ops[i]["attrs"]["value"]
            ops[i]["attrs"]["value"] = invalid
            with self.assertRaises(Unsupported):
                expand_rows(g)
            ops[i]["attrs"]["value"] = old

    def test_private_element_offsets(self):
        from agent.private import classify

        scalar = "!tt.ptr<i32, 3>"
        vector = "tensor<8x!tt.ptr<i32, 3>>"
        types = dict(base="!ttg.memdesc<4xi32, #shared, #smem, mutable>", ptr=scalar, ptrs=vector, dst=vector,
                     origin="i32", indices="tensor<8xi32>", values="tensor<8xi32>", mask="tensor<8xi1>")

        def stmt(name, args, key=None, **attrs):
            return dict(name=name, inputs=args, outputs=[key] if key else [], attrs=attrs, regions=[])

        ops = [
            stmt("ttg.local_alloc", [], "base", shape=[4], dtype="i32"),
            stmt("arith.constant", [], "origin", value=0),
            stmt("tle.local_pointers", ["base", "origin"], "ptr"),
            stmt("tt.splat", ["ptr"], "ptrs"),
            stmt("tt.addptr", ["ptrs", "indices"], "dst"),
            stmt("tt.store", ["dst", "values", "mask"]),
        ]
        lowered = classify(dict(ops=ops, types=types))["ops"]
        self.assertEqual(lowered[-2]["name"], "tle.local_pointers")
        self.assertEqual(lowered[-2]["inputs"], ["base", "indices"])
        self.assertEqual(lowered[-1]["name"], "agent.local_store")
        self.assertEqual(lowered[-1]["inputs"], ["dst", "values", "mask"])
        with self.assertRaisesRegex(Unsupported, "unsupported shared pointer"):
            classify(dict(ops=ops + [stmt("tt.load", ["ptrs"], "other")], types=types))
        ops[1]["attrs"]["value"] = 1
        with self.assertRaisesRegex(Unsupported, "unsupported shared pointer"):
            classify(dict(ops=ops, types=types))

    def test_local_coordinates_preserve_order(self):
        from agent.abi import bind_grid, specialize

        src = graph("local_trsm")
        g, perm = bind_grid(*specialize(src, {2: 4, 3: 4, 4: 4, 5: 4}), 1)
        self.assertEqual(perm, (0, 1))
        s, trace = lower(g, [(16, ), (16, )], 1, checked_indices=True)
        self.assertEqual(analyze(s).status, "valid")
        self.assertIn(s.name, eject(s))
        self.assertEqual(sum(r["op"] == "agent.local_store" for r in trace), 6)
        first = next(op for op in g["ops"] if op["name"] == "agent.local_store")
        g["ops"].remove(first)
        with self.assertRaisesRegex(Unsupported, "uninitialized CTA read"):
            lower(g, [(16, ), (16, )], 1, checked_indices=True)

    def test_local_writer_collision_is_rejected(self):
        from agent.abi import bind_grid, specialize

        src = graph("local_trsm")
        g, _ = bind_grid(*specialize(src, {2: 4, 3: 4, 4: 4, 5: 4}), 1)
        ptr = next(o for o in g["ops"] if o["name"] == "tle.local_pointers")
        ptr["inputs"][2] = ptr["inputs"][1]
        with self.assertRaisesRegex(Unsupported, "duplicate CTA writer"):
            lower(g, [(16, ), (16, )], 1, checked_indices=True)

    def test_dma_idle_program_and_negative_base(self):
        from agent.abi import bind_grid, specialize

        g, order = bind_grid(*specialize(graph("guarded_dma"), {2: 0.5}), 3)
        self.assertEqual(order, (1, 0))
        self.assertEqual(sum(op["name"] == "tile.copy" and "guard" in op for op in g["ops"]), 3)
        s, _ = lower(g, [(16, ), (16, )], 3, checked_indices=True)
        self.assertEqual(analyze(s).status, "valid")
        for dims in ([(15, ), (16, )], [(16, ), (15, )]):
            with self.assertRaisesRegex(Unsupported, "outside input extent"):
                lower(g, dims, 3, checked_indices=True)
        first = next(op for op in g["ops"] if op["name"] == "tile.copy")
        del first["guard"]
        with self.assertRaisesRegex(Unsupported, "outside input extent"):
            lower(g, [(16, ), (16, )], 3, checked_indices=True)

    def test_interleaved_ub_writes(self):
        # Two disjoint, stride-two 4x4 subviews cover the same 8x4 parent.
        g = graph("ub_stitch")
        sizes = [(16, ), (16, ), (32, )]
        s, _ = lower(g, sizes, 1)
        self.assertEqual(analyze(s).status, "valid")
        views = [op["outputs"][0] for op in g["ops"] if op["name"] == "tile.subview"]
        stores = [o for o in g["ops"] if o["name"] == "tile.store_tensor" and any(v in views for v in o["inputs"])]
        self.assertEqual(len(stores), 2)
        g["ops"].remove(stores[-1])
        with self.assertRaisesRegex(Unsupported, "uninitialized UB lanes"):
            lower(g, sizes, 1)

    def test_dense_panels_and_accumulation(self):
        for k in (16, 32):
            for label in ("panel_assert", "panel_mkn"):
                with self.subTest(k=k, label=label):
                    g, shapes = self.panels(k=k, label=label)
                    s, trace = lower(g, shapes, 1, checked_indices=True)
                    self.assertEqual(trace[0]["panel_shapes"], ((16, k), (k, 16), (16, 16)))
                    checked = [r for r in trace if r["op"] == "tt.assert"]
                    if label == "panel_assert":
                        self.assertTrue(checked)
                    self.assertTrue(all(r["assertion"] == "all_lanes_proven" for r in checked))
                    self.assertEqual(sum(r["op"] == "tt.dot" for r in trace), k // 16)
                    self.assertEqual(analyze(s).status, "valid")
                    self.assertEqual(to_dict(from_dict(to_dict(s))), to_dict(s))
                    self.assertIn(s.name, eject(s))

    def test_aic_rejects_bad_stride_or_assertion(self):
        from agent.panels import DensePanels, restage

        g, sizes = self.panels(stride=15)
        with self.assertRaisesRegex(Unsupported, "non-contiguous"):
            DensePanels(g, sizes, 1, "dav-2201").run()
        g, sizes = self.panels()
        flag = next(o for o in g["ops"] if o["name"] == "tt.assert")["inputs"][0]
        next(o for o in g["ops"] if flag in o["outputs"])["attrs"]["value"] = False
        with self.assertRaisesRegex(Unsupported, "unproven Cube assertion"):
            DensePanels(g, sizes, 1, "dav-2201").run()
        staged = restage(g)
        slots = staged["restaged_l1"]
        self.assertTrue(slots)
        self.assertTrue(all(staged["types"][v].endswith(", ub>") for v in slots))
        self.assertTrue(all(g["types"][v].endswith(", l1>") for v in slots))
        transfer = next(o for o in g["ops"] if o["name"] == "tile.copy")
        transfer["attrs"]["async"] = True
        with self.assertRaisesRegex(Unsupported, "explicit memory protocol"):
            restage(g)
        transfer["attrs"].pop("async")
        transfer["inputs"].reverse()
        with self.assertRaisesRegex(Unsupported, "non-private"):
            restage(g)

    def test_scale_derived_bounds_are_exact(self):
        from agent.structured import _exact_scalar

        multiply = {"name": "arith.mulf", "attrs": {}}
        inputs = ["scale", "support"]
        self.assertEqual(_exact_scalar(multiply, inputs, "f32", dict(scale=1.5, support=2.0)), 3.0)
        self.assertIsNone(_exact_scalar(multiply, inputs, "f32", dict(scale=1.0 + 2.0**-23, support=1.0 + 2.0**-23)))
        self.assertIsNone(_exact_scalar(multiply, inputs, "f32", dict(scale=0.5, support=2.0**-126)))

    def test_device_assert_requires_a_status_word(self):
        from agent.abi import specialize

        g, perm = specialize(graph("device_assert"), {})
        self.assertEqual(tuple(perm), (0, ))
        with self.assertRaisesRegex(Unsupported, "checked launcher"):
            lower(g, [(1, )], 1)
        sched, trace = lower(g, [(1, )], 1, checked_indices=True)
        self.assertEqual([p.access for p in sched.params], ["r", "w"])
        self.assertEqual(sched.params[-1].name, "address_status")
        self.assertIn("tt.assert", {r["op"] for r in trace})
        self.assertEqual(analyze(sched).status, "valid")
        self.assertIn(sched.name, eject(sched))

    def test_offline_grid_union(self):
        from agent.probe import binding

        for axis in range(3):
            g = graph("add_129_128_0")
            for op in g["ops"]:
                if op["name"] == "tt.get_program_id":
                    op["attrs"]["axis"] = axis
            grid = [1, 1, 1]
            record = dict(permutation=[0, 1, 2], profile=dict(scalars={}, grid=grid))
            self.assertEqual(binding(g, record)[1], [(128, )] * 3)
            grid[axis] = 2
            bound, shapes = binding(g, record)
            self.assertEqual(shapes, [(129, )] * 3)
            self.assertEqual(analyze(lower(bound, shapes, grid)[0]).status, "valid")
            for bad in (0, -1, 33, True, 2.5):
                grid[axis] = bad
                with self.assertRaisesRegex(Unsupported, "compile-only grid"):
                    binding(g, record)

    def test_verified_footprints(self):
        for label in ("scatter", "gather", "predicated", "ordered", "persistent"):
            with self.subTest(label):
                sched, trace = schedule(label)
                report = analyze(sched)
                self.assertEqual(report.status, "valid", report.diagnostics[:1])
                self.assertEqual(to_dict(sched), to_dict(from_dict(to_dict(sched))))
                self.assertIn(sched.name, eject(sched))
                if label in ("predicated", "scatter"):
                    self.assertEqual(sched.params[-1].access, "rw")
                if label == "persistent":
                    self.assertEqual(trace[0]["lane_prefix"], dict(source=8192, scheduled=65, programs=1))

    def test_incomplete_guard(self):
        for label in ("gather", "scatter"):
            for predicate in ("sge", "slt"):
                with self.subTest(label, predicate=predicate):
                    g = graph(label)
                    cmp = next(s for s in g["ops"] if s["attrs"].get("predicate") == predicate)
                    cmp["attrs"]["predicate"] = "ne"
                    sizes = [21, 32, 32] if label == "gather" else [32, 32, 21]
                    with self.assertRaisesRegex(Unsupported, "range guard"):
                        lower(g, [(n, ) for n in sizes], 1)

    def test_last_address_is_inclusive(self):
        # 1 + 3 * 6 = 19 is the highest enabled address.
        lower(graph("gather"), [(20, ), (32, ), (32, )], 1)
        with self.assertRaisesRegex(Unsupported, "range guard"):
            lower(graph("gather"), [(19, ), (32, ), (32, )], 1)

    def test_payload_mask_cannot_prove_memory_safe(self):
        with self.assertRaisesRegex(Unsupported, "outside input extent"):
            lower(graph("predicated"), [(63, ), (64, )], 1)

    def test_cannot_elide_an_unmasked_access(self):
        grid = (1, 1, 1)
        g = expand(graph("persistent"), grid)
        store = next(s for s in g["ops"] if s["name"] == "tt.store")
        store["inputs"] = store["inputs"][:2]
        self.assertIs(compact(g, grid), g)

    def test_inter_program_races_are_not_ordered_stores(self):
        with self.assertRaisesRegex(Unsupported, "different programs write"):
            lower(graph("ordered"), [(32, ), (32, )], 2)

    def test_index_cast_and_shift(self):
        for op, src, dst, values in (("arith.extui", "i8", "i32", (-128, -1, 0, 127)), ("arith.extsi", "bool", "i32",
                                                                                        (False, True)),
                                     ("arith.trunci", "i64", "i32", (-(2**55), 2**31, 2**32 - 1, 0, -4, 2**46)),
                                     ("arith.trunci", "i32", "bool", (0, 1, 2, -1))):
            for x in values:
                concrete = _cast_index(op, x, src, dst)
                symbolic = _cast_index(op, const(x, src), src, dst)
                self.assertEqual(evaluate(symbolic), concrete)
        for kind in ("arith.shli", "arith.shrsi", "arith.shrui"):
            for x in (-2**31, -8, -1, 0, 17):
                for shift in (0, 1, 17, 31):
                    concrete = _shift(kind, x, shift, "i32")
                    symbolic = _shift(kind, const(x, "i32"), const(shift, "i32"), "i32")
                    self.assertEqual(evaluate(symbolic), concrete)

    def test_view_origin_preserves_pointer_effects(self):
        from agent.abi import specialize

        source = graph("ordered")
        raw = json.dumps(source)
        g, indices = specialize(source, {}, storage_offsets=[3, 5])
        self.assertEqual(indices, (0, 1))
        self.assertEqual(json.dumps(source), raw)
        self.assertEqual(g["storage_offsets"], [3, 5])
        sched, _ = lower(g, [(35, ), (37, )], 1, checked_indices=True)
        self.assertEqual(analyze(sched).status, "valid")
        self.assertEqual([p.access for p in sched.params[:2]], ["r", "rw"])
        with self.assertRaises(Unsupported):
            lower(g, [(32, ), (32, )], 1)
        for invalid in [[], [0], [1, 2, 3], [False, 3], [0, -1], [0, 2**31], {0: 1, 1: 2}]:
            with self.subTest(invalid=invalid), self.assertRaisesRegex(Unsupported, "invalid storage offset"):
                specialize(source, {}, storage_offsets=invalid)

    def test_identical_arguments_share_one_rw_operand(self):
        from agent.abi import specialize

        g = graph("ordered")
        for aliases, expected in ((None, (0, 1)), ((0, 1), (0, 1)), ((0, 0), (0, ))):
            bound, indices = specialize(g, {}, aliases=aliases)
            self.assertEqual(indices, expected)
            sched, _ = lower(bound, [(32, )] * len(indices), 1)
            self.assertEqual(analyze(sched).status, "valid")
            self.assertEqual([x.access for x in sched.params], ["rw"] if len(expected) == 1 else ["r", "w"])
        for invalid in ((), (0, ), (1, 1), (0, 2), (0, -1), (False, 0)):
            with self.assertRaises(Unsupported):
                specialize(g, {}, aliases=invalid)
        with self.assertRaisesRegex(Unsupported, "changes element type"):
            specialize(graph("gather"), {}, aliases=(0, 0, 2))

    def test_device_checks_have_an_explicit_status_operand(self):
        for case, sizes in (("gather", (21, 32, 32)), ("scatter", (32, 32, 21)), ("write", (32, 32, 21))):
            with self.subTest(case):
                g = graph("scatter" if case == "write" else case)
                for op in g["ops"]:
                    if op["attrs"].get("predicate") == "slt":
                        op["attrs"]["predicate"] = "ne"
                    if case == "write" and op["name"] == "tt.atomic_rmw":
                        op.update(name="tt.store", outputs=[], attrs={})
                shapes = [(n, ) for n in sizes]
                with self.assertRaises(Unsupported):
                    lower(g, shapes, 1)
                sched, trace = lower(g, shapes, 1, checked_indices=True)
                self.assertEqual([x.access for x in sched.params], ["r", "r", "rw", "w"])
                self.assertEqual(sched.params[-1].name, "address_status")
                self.assertTrue(all(s["checked_addresses"] for s in trace))
                report = analyze(sched)
                self.assertEqual(report.status, "valid", report.diagnostics[:1])
                self.assertEqual(to_dict(from_dict(to_dict(sched))), to_dict(sched))
                self.assertIn(sched.name, eject(sched))

    def test_nonnull_applies_only_to_complete_base_pointers(self):
        from agent.abi import specialize

        g = graph("ordered")
        x, _ = g["args"]
        g["types"].update(test_addr="i64", test_cmp="i1", test_zero="i64")
        raw = [
            ("tt.ptr_to_int", [x], ["test_addr"], {}),
            ("arith.constant", [], ["test_zero"], {"value": 0}),
            ("arith.cmpi", ["test_zero", "test_addr"], ["test_cmp"], {"predicate": "ne"}),
        ]
        g["ops"][:0] = [
            dict(name=name, inputs=inputs, outputs=outputs, attrs=attrs, block=g["entry"], line=0, regions=[])
            for name, inputs, outputs, attrs in raw
        ]
        bound, _ = specialize(g, {})
        self.assertEqual(bound["checked_nonnull"], [x])
        ops = {v: op for op in bound["ops"] for v in op["outputs"]}
        self.assertNotIn("test_addr", ops)
        self.assertIs(ops["test_cmp"]["attrs"]["value"], True)
        g["ops"][1]["attrs"]["value"] = 4
        bound, _ = specialize(g, {})
        self.assertNotIn("checked_nonnull", bound)

    def test_device_condition_guards_each_store(self):
        from agent.abi import bind_grid

        for label in ("dynamic_branch", "dynamic_early"):
            with self.subTest(label):
                g, order = bind_grid(graph(label), tuple(range(4)), 1)
                self.assertEqual(order, (0, 1, 2, 3))
                sched, trace = lower(g, [(32, ), (1, ), (32, ), (32, )], 1)
                self.assertTrue(any(r.get("guard") for r in trace if r["op"] == "tt.store"))
                self.assertTrue(all(r.get("preserve_unwritten") for r in trace))
                self.assertEqual(analyze(sched).status, "valid")
                self.assertEqual(to_dict(from_dict(to_dict(sched))), to_dict(sched))

    def test_counted_and_predicate_loop_limits_are_independent(self):
        from agent.abi import bind_grid
        from agent.bounded import iteration_limits

        limits = {"for": 1, "while": 4}
        self.assertEqual(iteration_limits(3), (3, 3))
        self.assertEqual(iteration_limits(limits), (1, 4))
        invalid = [
            {"for": 1},
            {"for": 1, "while": 9},
            {"for": True, "while": 2},
            {"for": 0, "while": 4},
            {"for": 1, "while": 1, "extra": 2},
        ]
        for bad in invalid:
            with self.assertRaises(Unsupported):
                iteration_limits(bad, minimum=1, maximum=8)
        for name, limit in limits.items():
            g, _ = bind_grid(graph("dynamic_" + name), (0, 1, 2, 3), 1, dynamic_iterations=limits)
            self.assertEqual([entry["limit"] for entry in g["bounded_loops"]], [limit])
            self.assertEqual([op["attrs"]["limit"] for op in g["ops"] if op["name"] == "agent.loop_limit"], [limit])
            sched, trace = lower(g, [(4, ), (1, ), (4, ), (1, )], 1, checked_indices=True)
            self.assertEqual(sched.params[-1].name, "address_status")
            self.assertEqual(sum(row["op"] == "agent.loop_limit" for row in trace), 1)
            self.assertEqual(analyze(sched).status, "valid")

    def test_dynamic_trip_counts_cannot_silently_truncate(self):
        from agent.abi import bind_grid

        for label in ("dynamic_for", "dynamic_while"):
            with self.subTest(label):
                raw = graph(label)
                args = (0, 1, 2, 3)
                for bound in (0, -1, 257, True, 1.5):
                    with self.assertRaises(Unsupported):
                        bind_grid(raw, args, 1, dynamic_iterations=bound)
                g, order = bind_grid(raw, args, 1, dynamic_iterations=4)
                self.assertEqual(order, args)
                self.assertEqual([s["limit"] for s in g["bounded_loops"]], [4])
                shapes = [(4, ), (1, ), (4, ), (1, )]
                with self.assertRaisesRegex(Unsupported, "unverified dynamic loop"):
                    lower(g, shapes, 1)
                sched, trace = lower(g, shapes, 1, checked_indices=True)
                self.assertEqual([x.access for x in sched.params], ["r", "r", "rw", "rw", "w"])
                self.assertEqual(sched.params[-1].name, "address_status")
                self.assertEqual(sum(r["op"] == "agent.loop_limit" for r in trace), 1)
                self.assertTrue(all(r.get("checked_addresses") for r in trace))
                self.assertEqual(analyze(sched).status, "valid")
                self.assertIn(sched.name, eject(sched))
