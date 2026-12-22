"""Exercise the production Blood ABI and graph capture against stock GPU code."""
import ctypes as c
import os
from gpu import GPU, P, Z, U, call, handle, relu, matrices, verify
from routing import route
from norm import norms
from dedup import dedup
from expert import experts
from w2 import project
import numpy as np

B = c.CDLL("build/libbf.so")
B.bf_launch.argtypes = [Z, U, U, c.POINTER(Z), Z, Z]
B.bf_open.argtypes = [c.POINTER(Z),Z]


def check(rc):
    if rc or B.blood_last_trap_code():
        raise RuntimeError((rc,B.blood_last_trap_code()))


class Embedded(GPU):
    def __init__(self):
        super().__init__()
        check(B.blood_thread_enter())
        table = (Z*17)()
        check(B.bf_open(table,len(table)))
        self.blood = dict(zip(["bf_route","bf_relu8",*(f"bf_mx_bf16_{i}" for i in range(1,5)),
                               "bf_rms_768","bf_wide_single_1","bf_wide_single_2","bf_wide_add_1","bf_wide_add_2",
                               "bf_dedup","bf_w1","bf_w1_grouped","bf_w2_8","bf_round_latent"], table[1:], strict=True))
        if not all(self.blood.values()):
            raise ValueError("uninitialized table")
        self.used = set()

    def fn(self, name, source="kernels"):
        if name in self.blood and source == "kernels":
            return name
        return super().fn(name,source)

    def job(self, fn, grid, block, *values, gy=1, shared=0):
        if not isinstance(fn,str):
            return super().job(fn,grid,block,*values,gy=gy,shared=shared)
        assert gy == 1 and shared == 0
        args = (Z * len(values))()
        for i,v in enumerate(values):
            if isinstance(v,int):
                args[i] = v
            else:
                args[i] = int.from_bytes(bytes(v),"little")
        def dispatch():
            self.used.add(fn)
            check(B.bf_launch(self.blood[fn],grid,block,args,len(args),self.stream.value))
        return dispatch

    def pair(self, label, a, b, iters, trials=17):
        # Verify graph capture & replay, timing is in the isolated suites.
        with self.graph(b, 2) as run:
            run()

    def close(self):
        print("Blood ABI checked:", sorted(self.used), flush=True)
        B.blood_thread_leave()
        super().close()


def cast(g):
    rng = np.random.default_rng(3801)
    ref = g.fn("f32_to_bf16_kernelE","moe_kernels")
    for t in (2,3,4,8,16,32):
        with g.scope():
            x = rng.integers(2**32,size=t*768,dtype="u4")
            x[:10] = [0,0x80000000,0x7f800000,0xff800000,0x7fffffff,0xffffffff,
                      0x3f7f8000,0x3f808000,0x00008000,0x12345678]
            src = g.put(x)
            out = np.full(x.size+16,0xcafe,dtype="u2")
            a,b = g.put(out),g.put(out)
            original = g.job(ref,t*3,256,src,a,Z(x.size))
            test = g.job(g.fn("bf_round_latent"),t,192,src,b)
            original()
            test()
            expected = g.get(a,out)
            assert (expected[-16:] == 0xcafe).all()
            verify(f"cast/{t}",expected,g.get(b,out))
            g.pair("cast",original,test,2)


if __name__ == "__main__":
    g = Embedded()
    try:
        relu(g)
        route(g)
        norms(g)
        matrices(g)
        dedup(g)
        experts(g)
        project(g)
        cast(g)
        assert set(g.blood) == g.used
    finally:
        g.close()
