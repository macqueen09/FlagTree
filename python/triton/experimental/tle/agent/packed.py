"""FlagTree Ascend proposal operations expressed in typed Agent IR.

Each proposal occupies two f32 words. Index bits may represent denormal f32
numbers, so never use floating-point arithmetic on the second word.
"""

from cake_ir import make

from .indexing import shape_of
from .reader import require
from .scalar import const, dtype, select


def _rank(t, value):
    # Ordered signed key. A sign-flipped NaN sorts below -inf, as required
    # by the Ascend frontend's ascending and tail-padding convention.
    bits = t.scalar.save(t.scalar.bits(value, "i32"))
    return t.scalar.save(select(bits < 0, bits.bit_xor(0x7fffffff), bits))


def _fixed(t, arg, ty="i32"):
    require(not arg.shape and arg.pure and arg.ty == ty, "expected specialized sort parameter")
    prev = t.active
    try:
        t.active = 0
        value = arg.get(0)
        for t.active in range(1, t.grid):
            require(arg.get(0) == value, "sort parameter varies between programs")
        return value
    finally:
        t.active = prev


def _vector(t, key, ty):
    shape = shape_of(t.types[key])
    require(len(shape) == 1 and dtype(t.types[key]) == ty, "expected rank-one sort buffer")
    return shape[0]


def _pack(t, args, outputs):
    src, scratch, order, count, offset, impl = args
    n, = src.shape
    k = _fixed(t, count)
    desc = _fixed(t, order, "bool")
    key, = outputs
    require(n > 0 and n & (n - 1) == 0 and 0 < k <= n, "invalid packed extent")
    require(_fixed(t, impl) in (0, 1, 2), "unknown packed sort implementation")
    require(offset.ty == "i32" and not offset.shape, "expected i32 index base")
    require(scratch.ty == "f32" and len(scratch.shape) == 1, "expected sort scratch")
    require(_vector(t, key, "f32") == 2 * k, "incorrect packed destination capacity")
    values = t.reserve(n, "f32")
    indices = t.reserve(n, "i32")
    with t.loop(n) as i:
        x = src.item(i)
        if not desc:
            # In the packed ABI the sign is restored by the last consumer.
            bits = t.scalar.bits(x, "i32").bit_xor(const(-(1 << 31), "i32"))
            x = t.scalar.bits(bits, "f32")
        t.b.write(values[i], x)
        t.b.write(indices[i], i + offset.item(0))
    for depth in range(1, n.bit_length()):
        for shift in reversed(range(depth)):
            stride = 1 << shift
            with t.loop(n // 2, "pair") as pair:
                i = pair // stride * (2 * stride) + pair % stride
                j = i + stride
                a = t.b.read(t.unique("lhs"), values[i])
                b = t.b.read(t.unique("rhs"), values[j])
                ia = t.b.read(t.unique("il"), indices[i])
                ib = t.b.read(t.unique("ir"), indices[j])
                ka, kb = _rank(t, a), _rank(t, b)
                before = make("or", ka > kb, make("and", ka == kb, ia < ib))
                forward = i.bit_and(1 << depth) == 0
                swap = t.scalar.save(select(forward, make("not", before), before))
                t.b.write(values[i], select(swap, b, a))
                t.b.write(values[j], select(swap, a, b))
                t.b.write(indices[i], select(swap, ib, ia))
                t.b.write(indices[j], select(swap, ia, ib))
    dst = t.buffer(key)
    with t.loop(k) as i:
        t.b.write(dst[2 * i], t.b.read(t.unique("value"), values[i]))
        idx = t.b.read(t.unique("index"), indices[i])
        t.b.write(dst[2 * i + 1], t.scalar.bits(idx, "f32"))


def _unpack(t, args, outputs):
    src, count = args
    values, indices = outputs
    k = _fixed(t, count)
    require(0 < k <= src.shape[0] // 2 and _vector(t, values, "f32") == k and _vector(t, indices, "i32") == k,
            "invalid unpacked extent")
    dst, idx = t.buffer(values), t.buffer(indices)
    with t.loop(k) as i:
        t.b.write(dst[i], src.item(i * 2))
        t.b.write(idx[i], t.scalar.bits(src.item(i * 2 + 1), "i32"))


def _front(t, src, cursor, start, length):
    # The cursor depends on payload values. Use a bounded selection so no
    # payload-dependent address ever reaches GM or the SDK bounds checker.
    score = t.scalar.save(const(0.0, "f32"))
    index = t.scalar.save(const(0, "i32"))
    with t.loop(length, "head") as j:
        pos = (j + start) * 2
        t.b.assign(score, select(j == cursor, src.item(pos), score))
        t.b.assign(index, select(j == cursor, t.scalar.bits(src.item(pos + 1), "i32"), index))
    return score, index


def _merge(t, args, outputs, prior):
    src, ways, *metadata = args
    size = _vector(t, outputs[0], "f32")
    require(_vector(t, outputs[1], "i32") == 4 and size % 2 == 0, "invalid merge outputs")
    bases, lengths = metadata[:4], metadata[4:]
    runs = []
    for slot, (base, count) in enumerate(zip(bases, lengths, strict=True)):
        p, n = _fixed(t, base), _fixed(t, count)
        require(n >= 0 and (not n or 0 <= p and 2 * (p + n) <= src.shape[0]), "invalid merge run")
        if n:
            runs.append((slot, p, n))
    require(_fixed(t, ways) == len(runs), "active merge run count mismatch")
    limit = sum(n for _, _, n in runs)
    require(2 * limit <= size, "truncated merge buffer")
    dest, counts = [t.buffer(k) for k in outputs]
    with t.loop(size) as i:
        t.b.write(dest[i], prior.item(i) if prior is not None else const(0.0, "f32"))
    cursors = [t.scalar.save(const(0, "i32")) for _ in range(4)]
    if runs:
        with t.loop(limit, "take") as row:
            live = const(True, "bool")
            best = None
            for slot, start, n in runs:
                cursor = cursors[slot]
                live = make("and", live, cursor < n)
                value, index = _front(t, src, cursor, start, n)
                if best is None:
                    best, chosen, which = value, index, const(slot, "i32")
                else:
                    use = t.scalar.save(_rank(t, value) > _rank(t, best))
                    best = t.scalar.save(select(use, value, best))
                    chosen = t.scalar.save(select(use, index, chosen))
                    which = t.scalar.save(select(use, slot, which))
            enabled = t.scalar.save(live)
            for i, item in enumerate((best, t.scalar.bits(chosen, "f32"))):
                address = dest[row * 2 + i]
                old = t.b.read(t.unique("old"), address)
                t.b.write(address, select(enabled, item, old))
            for slot, _, _ in runs:
                cursor = cursors[slot]
                advance = make("and", enabled, which == slot)
                t.b.assign(cursor, select(advance, cursor + 1, cursor))
    for slot, used in enumerate(cursors):
        t.b.write(counts[slot], used)


def custom(t, op, args):
    keys = op["outputs"]
    n = op["attrs"]["inputs"]
    kind = op["attrs"]["kind"]
    src = args[0]
    require(src.ty == "f32" and len(src.shape) == 1 and len(args) == n + len(keys), "invalid proposal interface")
    if kind == "sort_1d_pack":
        _pack(t, args[:n], keys)
    elif kind == "unpack_sort":
        _unpack(t, args[:n], keys)
    else:
        require(kind == "merge_exhaust_sort4", "unrecognized vector operation")
        _merge(t, args[:n], keys, args[n])
    # Common IR may refer to a destination via the original tile.to_tensor
    # value after the call. A dense zero constant may be shared by unrelated
    # operations and must never be rebound.
    for target, key in zip(op["inputs"][n:], keys, strict=True):
        origin = t.producers[target]
        if origin["name"] == "tile.to_tensor":
            slot, = origin["inputs"]
            t.bind_slot(t.values[key], slot)
            t.values[target] = t.values[key]
            t.consumed.add(slot)
