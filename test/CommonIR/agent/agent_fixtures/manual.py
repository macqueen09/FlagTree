"""Independent Builder baseline for one FP32 addition. Never used by the importer."""

from cake_ir import local, schedule, to_dict


def build():
    b = schedule("reference_add_1024", "dav-2201", aic=0, aiv=8)
    x = b.param("x", "f32", (1024, ))
    y = b.param("y", "f32", (1024, ))
    z = b.param("z", "f32", (1024, ), access="w")
    with b.role("AIV") as r:
        a = b.buffer("u", "UB", "f32", (128, ))
        other = b.buffer("v", "UB", "f32", (128, ))
        out = b.buffer("result", "UB", "f32", (128, ))
        start = r.block * 128
        b.copy(a, x.rows(start, 128))
        b.copy(other, y.rows(start, 128))
        b.link(local("MTE2", "V", 0), 0)
        b.vec("add", out, a, other)
        b.link(local("V", "MTE3", 0), 0)
        b.copy(z.rows(start, 128), out)
    return b.finish()


def canonical(sched):
    """Compare the full schedule modulo kernel, parameter and allocation names."""
    raw = to_dict(sched)
    renames = {raw["name"]: "kernel"}
    for kind in ("params", "buffers"):
        renames.update({obj["name"]: f"{kind}{i}" for i, obj in enumerate(raw[kind])})

    def visit(obj):
        if isinstance(obj, dict):
            return {k: renames.get(x, x) if k in ("name", "base") else visit(x) for k, x in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [visit(x) for x in obj]
        return obj

    return visit(raw)
