"""Scalar UB ownership transfers across functional slice updates."""

from dataclasses import replace
import unittest

try:
    from cake_ir import ir
except ModuleNotFoundError as exc:
    if exc.name != "cake_ir":
        raise
    raise unittest.SkipTest("requires the optional FlagEvoCompiler Ascend SDK") from exc

from agent.liveness import fold_slice_copies


def _integer(n):
    return ir.Expr("literal", "i32", (n, ))


def _store(name):
    return ir.Write(ir.View(name, origin=(_integer(0), ), shape=()), ir.Expr("literal", "f32", (0.0, )), "f32")


def _copy(src, dst):
    var = ir.Expr("ref", "i32", ("i", ))
    x = ir.Read("x", ir.View(src, origin=(var, ), shape=()), "f32")
    y = ir.Write(ir.View(dst, origin=(var, ), shape=()), ir.Expr("ref", "f32", ("x", )), "f32")
    return ir.For("i", _integer(0), _integer(8), _integer(1), (x, y))


def _setup():
    buffers = tuple(ir.Buffer(name, "UB", "f32", (8, ), owner="AIV") for name in ("a", "b", "c"))
    body = (_store("a"), _copy("a", "b"), _store("b"), _copy("b", "c"), _store("c"))
    role = ir.Role("AIV", (0, ), body)
    schedule = ir.Schedule("example", "dav-2201", (), buffers, dict(aic=0, aiv=1), (role, ))
    trace = [dict(op="tensor.insert_slice", schedule_sites=[i, i + 1]) for i in (1, 3)]
    return schedule, trace


class SliceTests(unittest.TestCase):

    def test_forward_chain(self):
        s, trace = _setup()
        folded = fold_slice_copies(s, {"a", "b", "c"}, trace)
        self.assertEqual([b.name for b in folded.buffers], ["a"])
        self.assertEqual([node.at.base for node in folded.roles[0].body], ["a"] * 3)
        self.assertEqual([row["schedule_sites"] for row in trace], [[1], [2]])
        self.assertTrue(all(r["reused_ub"] for r in trace))

    def test_live_old_version(self):
        s, trace = _setup()
        role, = s.roles
        read = ir.Read("saved", ir.View("a", origin=(_integer(3), ), shape=()), "f32")
        s = replace(s, roles=(replace(role, body=role.body + (read, )), ))
        folded = fold_slice_copies(s, {"a", "b", "c"}, trace)
        self.assertEqual([b.name for b in folded.buffers], ["a", "b"])
        self.assertEqual(folded.roles[0].body[-1], read)
        self.assertNotIn("reused_ub", trace[0])
        self.assertEqual(trace[1]["schedule_sites"], [3])

    def test_preserve_nonidentity_or_conditional_copies(self):
        s, trace = _setup()
        role, = s.roles
        op = role.body[1]
        read, write = op.body
        for other in (replace(op, stop=_integer(4)), replace(op,
                                                             step=_integer(2)), replace(op, body=(read, _store("b"))),
                      replace(op, body=(replace(read, at=replace(read.at, slot=1)), write))):
            changed = replace(s, roles=(replace(role, body=(role.body[0], other, *role.body[2:])), ))
            self.assertIs(fold_slice_copies(changed, {"a", "b"}, trace), changed)
        for flag in ("guard", "serial_programs"):
            marked = [dict(row, **{flag: 1}) for row in trace]
            self.assertIs(fold_slice_copies(s, {"a", "b", "c"}, marked), s)
