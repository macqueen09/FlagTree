"""Unit checks for SDK diffs, independent of NPU and SDK availability."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import unittest

from agent.compat import _usage, compare, lock


def example():
    return {
        "version": "test", "schema": "a", "sources": "b", "manifest": "c", "features":
        {"VECTOR_OPS.add": True, "order.Copy": ["dst", "src"]}, "cases": {
            "add": {
                "phase": "ok", "ssa": "d", "schedule": "e", "cpp": "f", "uses": ["VECTOR_OPS.add", "order.Copy"],
                "sites": {"VECTOR_OPS.add": ["tile.store_tensor"], "order.Copy": ["tile.copy"]}
            }
        }
    }


class TestCompatibility(unittest.TestCase):

    def test_manifest_hashes(self):
        base = Path(__file__).parent
        entries = json.loads((base / "compat_cases.json").read_bytes())
        self.assertGreater(len(entries), 0)
        for case in entries.values():
            path = (base / case["file"]).resolve()
            self.assertTrue(path.is_relative_to(base.resolve()))
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), case["sha256"])

    def test_same_sdk(self):
        result = compare(example(), example())
        self.assertEqual(result["changes"], [])
        self.assertTrue(result["clean"])
        self.assertEqual(result["tests"][0]["status"], "passed")

    def test_changed_schema_or_intrinsic(self):
        orig = example()
        new = deepcopy(orig)
        del new["features"]["VECTOR_OPS.add"]
        new["features"]["field.Copy.l2_hint"] = {"default": "None"}
        new["features"]["VECTOR_OPS.mla"] = True
        new["cases"]["add"]["phase"] = "verify"
        new["schema"] = "changed"
        result = compare(orig, new)
        changes = {r["feature"]: r for r in result["changes"]}
        self.assertEqual(changes["VECTOR_OPS.add"]["baseline_uses"]["add"], ["tile.store_tensor"])
        self.assertEqual(changes["field.Copy.l2_hint"]["baseline_uses"]["add"], ["tile.copy"])
        self.assertEqual(changes["VECTOR_OPS.mla"]["review"]["candidates"], [])
        self.assertFalse(result["same_schema"])
        self.assertFalse(result["clean"])
        self.assertEqual(result["tests"][0]["status"], "regression")
        self.assertNotEqual(lock(orig), lock(new))
        usage = _usage({"class": "Expr", "op": "call", "args": ["cast_bits", 1]})
        self.assertIn("SCALAR_CALL.cast_bits", usage)

    def test_different_input_is_not_a_regression(self):
        sample = example()
        sample["cases"]["add"]["ssa"] = "different"
        with self.assertRaisesRegex(ValueError, "fixture"):
            compare(example(), sample)

    def test_unstable_codegen_is_visible(self):
        current = example()
        current["cases"]["add"]["cpp"] = "different"
        result = compare(example(), current)
        self.assertTrue(result["tests"][0]["cpp_changed"])
        self.assertFalse(result["tests"][0]["schedule_changed"])
