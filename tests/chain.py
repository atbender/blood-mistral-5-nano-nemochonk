"""Replay the actual Blood four-kernel submission and a graph of Mia launches.

All expert contributions for each row are identical and power-of-two scaled.
This removes the effect of atomic addition order on the final tensor.
"""
import ctypes as c
import numpy as np
from gpu import GPU, P, F, Z, U, verify
from embedded import B, check

B.bf_moe.argtypes = [c.POINTER(Z),Z,c.POINTER(Z),Z,U,Z]


def chain(g):
    check(B.blood_thread_enter())
    handles = (Z*17)()
    check(B.bf_open(handles,len(handles)))
    try:
        with g.scope():
            moe = "moe_kernels"
            w1 = g.put(np.full((10,4096,384),0x22,"u1"))
            sc = g.put(np.full((10,4096,24),127,"u1"))
            w2 = g.put(np.full((10,128,3,4352),0x7f,"u1"))
            for n in [2,4,5,8,16,17,32]:
                with g.scope():
                    slots = n*10
                    x = np.zeros((n,768),dtype="u2")
                    x[:,0] = np.where(np.arange(n)%3==1,0xbf80,0x3f80)
                    xdev = g.put(x)
                    ids = g.put(np.tile(np.arange(10,dtype="i4"),n))
                    weights = g.put(np.full(slots,1/16,"f4"))
                    work = [g.put(np.zeros(slots,dtype="i4")) for _ in range(6)]
                    accum = g.put(np.ones((n,768),dtype="f4"))
                    temp = g.put(np.zeros((slots,4096),dtype="u2"))
                    mask = g.put(np.zeros((slots,512),dtype="u1"))
                    sent = np.full((n+1,768),0x7fc1,"u2")
                    ya,yb = g.put(sent),g.put(sent)
                    cap = 4 if n<=4 else 16 if n<=16 else 32
                    original = [
                        g.job(g.fn("moe_dedup_small_batch_kernelE",moe),1,256,ids,weights,
                              *work,accum,P(),n,10,512,768),
                        g.job(g.fn("moe_grouped_mxfp4_w1_dedup_kernelE",moe),512,256,
                              xdev,*work[:5],w1,sc,temp,4096,768,F(16),F(1/16),mask,
                              gy=slots,shared=1536*min(n,16)),
                        g.job(g.fn(f"moe_w2_kmajor_sparse_dedup_kernelILi{cap}EE",moe),12,256,
                              temp,mask,*work,w2,accum,4096,768,4,gy=slots),
                        g.job(g.fn("f32_to_bf16_kernelE",moe),3*n,256,accum,ya,Z(n*768))]
                    args = (Z*17)(*(v.value or 0 for v in
                                   [ids,weights,*work,accum,P(),xdev,w1,sc,temp,mask,w2,yb]))
                    def run():
                        check(B.bf_moe(handles,len(handles),args,len(args),n,g.stream.value))
                    with g.graph(lambda: [op() for op in original],2) as stock:
                        stock()
                    with g.graph(run,2) as blood:
                        blood()
                    expected = g.get(ya,sent)
                    assert (expected[-1]==0x7fc1).all() and not (expected[:-1]==0x7fc1).any()
                    assert not expected[1].any() and expected[0].all()
                    verify(f"expert-chain/{n}",expected,g.get(yb,sent))
    finally:
        B.blood_thread_leave()


if __name__=="__main__":
    gpu=GPU()
    try:
        chain(gpu)
    finally:
        gpu.close()
