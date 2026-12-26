"""Checked Ascend intrinsic specializations for the opt-in Agent IR frontend.

These JIT definitions produce ordinary typed SSA operations. No arbitrary
custom symbol or bitcode is forwarded to the Agent runtime. Destination
operands declare result shapes and types, as for al.custom.
"""
import triton
import triton.language as tl
from triton.language.core import _unwrap_if_constexpr as _unwrap


@triton.jit
def _read_index(src, index, pad, bound: tl.constexpr):
    return tl.load(src + index, (index >= 0) & (index < bound), other=pad)


@triton.jit
def _diagonal(src, step, count, pitch, rows, blocks: tl.constexpr, words: tl.constexpr):
    # copy_gm_to_ubuf_align places each single-element burst at the
    # start of its own 32-byte slot. Inactive slots do not access GM.
    i = tl.arange(0, blocks)[:, None].to(tl.int64)
    col = tl.arange(0, words)[None, :]
    stride = tl.maximum(count, 1)
    delta = (i // stride) * pitch + (i % stride) * step
    return tl.load(src + delta + col, (i < rows * count) & (col == 0), other=0)


@triton.jit
def _compare(keys, threshold, mode: tl.constexpr, width: tl.constexpr):
    v = keys.to(tl.float32)
    if mode == 1:
        selected = v > threshold
    elif mode == 2:
        selected = v == threshold
    else:
        tl.static_assert(mode == 4)
        selected = v >= threshold
    shift = tl.arange(0, width) % 16
    bits = selected.to(tl.int32) << shift
    return tl.sum(tl.reshape(bits, (width // 16, 16)), axis=1).to(tl.uint16)


@triton.jit
def _compact(values, mask, width: tl.constexpr):
    # Locate the first inclusive prefix strictly larger than each output
    # ordinal. The Agent gather accepts the original integer widths.
    bit = tl.arange(0, 16)
    take = ((mask[:, None].to(tl.int32) >> bit[None, :]) & 1)
    flags = tl.reshape(take, (width, ))
    prefix = tl.cumsum(flags, axis=0)
    count = tl.sum(flags, axis=0)
    lane = tl.arange(0, width)
    pos = tl.full((width, ), 0, tl.int32)
    for step in tl.static_range(tl.standard._log2(width)):
        mid = pos + (width >> (step + 1))
        before = tl.gather(prefix, mid - 1, axis=0)
        pos = tl.where(before <= lane, mid, pos)
    # Move *bits*, including FP16 NaN payloads used as unsigned indices.
    payload = values.to(tl.uint16, bitcast=True)
    chosen = tl.gather(payload, pos, axis=0)
    padded = tl.where(lane < count, chosen, 0).to(tl.uint16)
    return padded.to(tl.float16, bitcast=True), tl.full((1, ), 0, tl.int64) + count


@triton.jit
def _ordered(keys, ids, group: tl.constexpr, run: tl.constexpr):
    """Stable descending bitonic order in independent aligned groups."""
    width: tl.constexpr = keys.shape[0]
    lane = tl.arange(0, width)
    ordinal = lane
    ids = ids.to(tl.int32, bitcast=True)
    for stage in tl.static_range(tl.standard._log2(run) + 1, tl.standard._log2(group) + 1):
        for step in tl.static_range(stage):
            # Merge descending runs in place. The first comparison of a
            # merge flips all stage bits to mirror the upper input. All
            # following comparisons operate within descending half-runs.
            if run > 1 and step == 0:
                peer = lane ^ ((1 << stage) - 1)
            else:
                peer = lane ^ (1 << (stage - 1 - step))
            other = tl.gather(keys, peer, axis=0)
            other_id = tl.gather(ids, peer, axis=0)
            other_rank = tl.gather(ordinal, peer, axis=0)
            equal = (keys == other) | ((keys != keys) & (other != other))
            before = (keys > other) | ((keys != keys) & (other == other)) | (equal & (ordinal < other_rank))
            if run > 1:
                first = lane < peer
            else:
                first = (((lane % group) & (1 << stage)) == 0) == (lane < peer)
            keep = first == before
            keys = tl.where(keep, keys, other)
            ordinal = tl.where(keep, ordinal, other_rank)
            ids = tl.where(keep, ids, other_id)
    return tl.interleave(keys, ids.to(tl.float32, bitcast=True))


@triton.jit
def _sort32(keys, ids):
    return _ordered(keys, ids.to(tl.float32, bitcast=True), 32, 1)


@triton.jit
def _merge(pairs, group: tl.constexpr, run: tl.constexpr):
    k, v = tl.split(tl.reshape(pairs, (pairs.shape[0] // 2, 2)))
    return _ordered(k, v, group, run)


def _check(condition, detail):
    if not condition:
        raise ValueError("unsupported Agent IR intrinsic contract: " + detail)


def _literal(x):
    x = _unwrap(x)
    if isinstance(x, (tuple, list, tl.core.tuple)):
        return tuple(_literal(v) for v in x)
    _check(type(x) in (int, bool), "expected an integer or bool constant")
    return x


def _shape(value, dtype=None):
    _check(isinstance(value, tl.tensor) and (dtype is None or value.dtype == dtype), "tensor dtype")
    return tuple(_literal(q) for q in value.shape)


def _width(n):
    _check(type(n) is int and 0 < n <= (1 << 20) and n & (n - 1) == 0, "power-of-two extent")
    return n


def resolve(args, kws):
    """Translate only explicit ABIs present in the 3.5.x Ascend call sites."""
    if not args:
        return None
    name = _unwrap(args[0])
    if type(name) is not str or name not in (
            "__builtin_gather_load",
            "flag_gems_diagonal_copy_strided_dma",
            "compare_scalar",
            "gather_mask_custom_pattern",
            "sort32",
            "mrgsort",
    ):
        return None
    attrs = dict(kws)
    _check("out" in attrs, "missing destination")
    out = attrs.pop("out")
    operands = args[1:]
    if name == "__builtin_gather_load":
        src, index = operands
        _check(not _shape(src) and src.dtype.is_ptr() and index.dtype in (tl.int32, tl.int64), "gather operands")
        dims = _shape(index)
        _check(len(dims) == 1 and dims == _shape(out, src.dtype.element_ty), "gather destination")
        bound = _literal(attrs.pop("bound", None))
        _check(type(bound) is int and bound > 0, "gather bound")
        _check({k: _literal(v)
                for k, v in attrs.items()} == dict(dim=0, src_stride=(1, ), index_shape=dims, offsets=(0, )),
               "gather layout")
        return _read_index, [src, index, out, tl.constexpr(bound)]
    _check(not attrs, "unexpected options")
    if name == "flag_gems_diagonal_copy_strided_dma":
        src, step, count, pitch, rows = operands
        _check(not _shape(src) and src.dtype.is_ptr(), "DMA source")
        dtype = src.dtype.element_ty
        blocks, words = _shape(out, dtype)
        _check(dtype.primitive_bitwidth in (16, 32) and words * dtype.primitive_bitwidth == 256, "DMA slot")
        _check(all(not _shape(x, tl.int64) for x in (step, count, pitch, rows)), "DMA indices")
        return _diagonal, [*operands, tl.constexpr(_width(blocks)), tl.constexpr(words)]
    if name == "compare_scalar":
        keys, value, mode, width = operands
        n = _width(_literal(width))
        _check(_literal(mode) in (1, 2, 4) and type(_literal(mode)) is int, "comparison mode")
        _check(
            n >= 16 and _shape(keys, tl.float16) == (n, ) and not _shape(value, tl.float32)
            and _shape(out, tl.uint16) == (n // 16, ), "comparison layout")
        return _compare, list(operands)
    if name == "gather_mask_custom_pattern":
        values, mask, *settings = operands
        n, = _shape(values, tl.float16)
        _check(
            _width(n) >= 16 and tuple(map(_literal, settings)) == (True, n, 1, 1, 8, 1)
            and _literal(settings[0]) is True and _shape(mask, tl.uint16) == (n // 16, ), "mask layout")
        result, count = out
        _check(_shape(result, tl.float16) == (n, ) and _shape(count, tl.int64) == (1, ), "mask outputs")
        return _compact, [values, mask, tl.constexpr(n)]
    if name == "sort32":
        keys, ids, repeats = operands
        n, = _shape(keys, tl.float32)
        _check(
            _width(n) == 32 * _literal(repeats) and _shape(ids, tl.uint32) == (n, )
            and _shape(out, tl.float32) == (2 * n, ), "sort32 layout")
        return _sort32, [keys, ids]
    pairs, *params = operands
    setup = tuple(map(_literal, params))
    a, b, c, d, na, nb, nc, nd, suspend, valid, repeat = setup
    lanes = 4 if valid == 15 else 2
    w = _width(na)
    width = _width(lanes * w * repeat)
    offsets = (0, w, 2 * w, 3 * w) if lanes == 4 else (0, w, 0, 0)
    _check(
        suspend is False and valid in (3, 15) and (a, b, c, d) == offsets
        and (na, nb, nc, nd) == (w, ) * lanes + (0, ) * (4 - lanes), "merge runs")
    _check(_shape(pairs, tl.float32) == _shape(out, tl.float32) == (2 * width, ), "merge destination")
    _check(w >= 2, "merge run length")
    return _merge, [pairs, tl.constexpr(lanes * w), tl.constexpr(w)]
