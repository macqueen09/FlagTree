from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    label: str
    kernel: str
    signature: dict
    constants: dict
    shapes: tuple
    blocks: int

    def module(self):
        from triton.experimental.tle.agent import kernels
        from triton.experimental.tle.agent.front import compile_module

        return compile_module(getattr(kernels, self.kernel), self.signature, self.constants)


def binary(n=128, block=128, op=0, shift=0):
    assert op in (0, 1, 2)
    return Case(
        f"{('add', 'sub', 'mul')[op]}_{n}_{block}_{shift}",
        "binary",
        dict(x="*fp32", y="*fp32", z="*fp32"),
        dict(N=n, B=block, OP=op, SHIFT=shift),
        ((n + shift, ), (n, ), (n, )),
        (n + block - 1) // block,
    )


def reduce(rows, width):
    return Case(
        f"sum_{rows}_{width}",
        "row_sum",
        dict(x="*fp32", z="*fp32"),
        dict(B=width),
        ((rows, width), (rows, )),
        rows,
    )


def mm(m=16, n=16, k=16, fp32=False, bk=16):
    return Case(
        f"mm_{m}_{n}_{k}_{bk}_{'f32' if fp32 else 'f16'}",
        "matmul",
        dict(a="*fp16", b="*fp16", c="*fp32" if fp32 else "*fp16"),
        dict(M=m, N=n, K=k, BK=bk),
        ((m, k), (k, n), (m, n)),
        1,
    )


def matrix():
    return (
        [binary(n) for n in (128, 1024, 1, 127, 129, 513)] +
        [reduce(1, 16), reduce(8, 128), mm(fp32=True),
         mm(), mm(16, 32, 32)] +
        [binary(128, 64), binary(op=1), binary(op=2),
         binary(128, 128, 0, 8), views()])


def views(width=128, offset=128):
    return Case(
        f"view_{width}_{offset}",
        "shared_views",
        dict(x="*fp32", y="*fp32", z="*fp32"),
        dict(B=width, Y_OFFSET=offset),
        ((width, ), (width, ), (width, )),
        1,
    )
