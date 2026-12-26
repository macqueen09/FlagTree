"""Test builder migration with declared, reordered and ambiguous parameters."""

import ast
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from adapt_builder import ROOT, exercise, rewrite, signature, suite, verify

OLD = "(self, op, dst, src, axis, valid=None, scratch=None)"
NEW = "(self, op, dst, src, axis, valid=None, scratch=None, group=None)"
CALL = "self.b.reduce('sum', out[0], array, 0, width, buf)"


def migrate(text=CALL, after=NEW):
    return rewrite(text, {"reduce": (signature(OLD), signature(after))})


class BuilderMigration(unittest.TestCase):

    def test_extension_preserves_expression_order(self):
        result, changes = migrate()
        self.assertEqual(result, "self.b.reduce('sum', out[0], array, axis=0, valid=width, scratch=buf)")
        self.assertFalse(changes[0]["binding_would_change"])
        self.assertEqual(migrate(result), (result, []))

    def test_reordered_keywords(self):
        target = "(self, op, dst, src, axis, scratch=None, valid=None)"
        result, sites = migrate(after=target)
        self.assertTrue(sites[0]["binding_would_change"])
        fn = ast.parse(result).body[0].value
        mapped = signature(target).bind(*(ast.unparse(x) for x in fn.args),
                                        **{kw.arg: ast.unparse(kw.value)
                                           for kw in fn.keywords})
        self.assertEqual(mapped.arguments["scratch"], "buf")
        self.assertEqual(mapped.arguments["valid"], "width")
        broken = signature(target).bind("sum", "out", "array", 0, "width", "buf")
        self.assertEqual(broken.arguments["scratch"], "width")

    def test_keyword_only(self):
        target = "(self, op, dst, src, *, axis, valid=None, scratch=None)"
        text, changes = migrate(CALL.replace(", buf)", ", scratch=buf)"), target)
        self.assertTrue(changes[0]["binding_would_change"])
        self.assertIn("axis=0, valid=width, scratch=buf", text)

    def test_foreign_receiver_and_comments(self):
        text = CALL.replace("self.b.", "self.") + "  # not a builder\n"
        self.assertEqual(migrate(text), (text, []))
        text = "title='测试'; " + CALL + "  # comment\n"
        output, _ = migrate(text)
        self.assertEqual(output, "title='测试'; " + migrate()[0] + "  # comment\n")

    def test_unsafe_contracts(self):
        for candidate in (OLD.replace("valid", "count"), OLD.replace("valid=None", "valid=0"),
                          OLD.replace("dst, src", "src, dst"), OLD.replace("valid=None", "valid"),
                          OLD.replace("scratch=None",
                                      "scratch=make()"), OLD[:-1] + ", unit=1)", OLD[:-1] + ", *extra)"):
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                migrate(after=candidate)
        with self.assertRaises(ValueError):
            migrate("b.reduce('x', o, a, *others)")

    def test_copy_and_matrix(self):
        text = "b.copy(d, s, kind='pack')\nself.b.mmad(c, a, b, (m,n,k), init=True)\n"
        result, edits = rewrite(
            text,
            dict(
                copy=(signature("(self, dst, src, kind='plain')"),
                      signature("(self, dst, src, kind='plain', l2_hint=None)")),
                mmad=(signature("(self, c, a, b, valid_mnk, init=True)"),
                      signature("(self, c, a, b, valid_mnk, init=True, bias=None)"))))
        self.assertEqual(result, text.replace("(m,n,k)", "valid_mnk=(m,n,k)"))
        self.assertEqual(len(edits), 1)

    def test_no_silent_replay_change(self):
        data = dict(version="v", schema="a", sources="b", features={}, manifest="c",
                    cases={"x": dict(ssa="a", common="b", phase="ok", cpp="c", schedule="d")})
        self.assertEqual(verify(data, data)["passed"], 1)
        for key in ("ssa", "common", "phase", "cpp", "schedule"):
            edited = deepcopy(data)
            edited["cases"]["x"][key] = "changed"
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify(data, edited)
        edited = deepcopy(data)
        edited["cases"]["x"].update(phase="lower", error="unexpected keyword")
        self.assertEqual(verify(edited, data, accept_repairs=True)["repaired"], ["x"])
        with self.assertRaises(ValueError):
            verify(edited, edited, accept_repairs=True)

    def test_suite_integrity_and_duplicate_scenarios(self):
        with tempfile.TemporaryDirectory() as name:
            data = Path(name)
            paths = [ROOT / "compat_cases.json", ROOT / "builder_cases.json"]
            manifest = suite(paths, data / "collected")
            entries = json.loads(manifest.read_bytes())
            names = {k for f in paths for k in json.loads(f.read_bytes())}
            self.assertEqual(set(entries), names)
            self.assertTrue({"external_cube", "dense_max", "window_dot"} <= names)
            selected = next(iter(entries.values()))
            (manifest.parent / selected["file"]).write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                suite([manifest], data / "copy")

    def test_uncovered_edit_is_not_released(self):
        _, edits = migrate()
        edits[0].update(file="example.py")
        self.assertFalse(exercise(edits, [["example.py", 1, "reduce"]], []))
        self.assertTrue(exercise(edits, [], [["example.py", 1, "reduce"]]))

    def test_positions_survive_wrapping_and_non_ascii(self):
        big = CALL.replace("array", "array_" + "x" * 70)
        text, changes = migrate(big + "\n" + CALL)
        self.assertEqual(changes[-1]["candidate_line"], 3)
        self.assertEqual(text.count("scratch=buf"), 2)
        self.assertEqual(migrate(text), (text, []))
