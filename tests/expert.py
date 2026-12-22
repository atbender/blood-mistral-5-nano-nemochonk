"""MXFP4 E2M1 fused expert projection vs the deployed GB10 W1 cubin."""
import numpy as np

from gpu import GPU, F, P, verify


def data(rng, t, mode, experts):
    if mode == "hot":
        match = np.tile(rng.choice(experts,10,replace=False),(t,1))
    elif mode == "cold":
        match = rng.choice(experts,(t,10),replace=False)
    else:
        match = np.array([np.concatenate(([0,1,2],1+2+rng.choice(experts-3,7,replace=False)))
                          for _ in range(t)])
    groups, counts = np.unique(match,return_counts=True)
    ids = np.argsort(match.ravel())//10
    offsets = counts.cumsum()-counts
    assert counts.max() <= 32
    x = rng.normal(0,.15,size=(t,768)).astype("f4")
    if mode=="zero":
        x[:]=0
    # Preserve BF16 payloads without a float16 conversion.
    x = (x.view("u4") >> 16).astype("u2")
    return [x,np.array([len(groups)],"i4"),groups.astype("i4"),offsets.astype("i4"),
            counts.astype("i4"),ids.astype("i4")]


def experts(g):
    rng = np.random.default_rng(20261222)
    ref = g.fn("moe_grouped_mxfp4_w1_dedup_kernelE","moe_kernels")
    fn = g.fn("bf_w1")
    capacity = 176
    with g.scope():
        w = g.put(rng.integers(256,size=(capacity,4096,384),dtype="u1"))
        scale = g.put(rng.integers(114,130,size=(capacity,4096,24),dtype="u1"))
        for count in [1,2,3,4,6,8]:
            with g.scope():
                n = 128
                ids = rng.choice(capacity,n,replace=False).astype("i4")
                slots = n*count
                x = (rng.normal(0,.15,size=(slots,768)).astype("f4").view("u4") >> 16).astype("u2")
                data_dev = [g.put(v) for v in (x,np.array([n],"i4"),ids,
                            np.arange(n,dtype="i4")*count,np.full(n,count,dtype="i4"))]
                out = np.full((slots+1,4096),0x7fff,dtype="u2")
                ya,yb = g.put(out),g.put(out)
                small = g.fn("moe_grouped_mxfp4_w1_small_dev_kernelE","moe_kernels")
                a = g.job(small,1024,128,*data_dev,w,scale,ya,4096,768,F(16),F(1/16),gy=n+12)
                b = g.job(g.fn("bf_w1_grouped"),512*(n+12),256,*data_dev,P(),w,scale,yb,P())
                a()
                b()
                actual = g.get(ya,out)
                assert (actual[-1]==0x7fff).all() and not (actual[:-1]==0x7fff).any()
                tag = f"w1prefill/{count}/unique{n}"
                verify(tag,actual,g.get(yb,out))
                g.pair(tag,a,b,3)
        cases = [(3,"zero"),(2,"hot"),(4,"cold"),(16,"hot"),(17,"hot"),(32,"hot")]
        cases.extend((t,"mixed") for t in [2,3,4,6,8,12,16,24,32])
        for t,mode in cases:
            with g.scope():
                host = data(rng,t,mode,capacity)
                inputs = [g.put(x) for x in host]+[w,scale]
                tag = f"w1/{t}/{mode}/unique{len(host[2])}"
                slots = t*10
                out = np.full((slots+1,4096),0x7fff,dtype="u2")
                mask = np.full((slots+1,512),0x55,dtype="u1")
                ya,ma = g.put(out),g.put(mask)
                yb,mb = g.put(out),g.put(mask)
                a = g.job(ref,512,256,*inputs,ya,4096,768,F(16),F(1/16),ma,
                          gy=slots,shared=1536*min(t,16))
                b = g.job(fn,512*slots,256,*inputs,yb,mb)
                a()
                b()
                real = g.get(ya,out)
                expected = g.get(ma,mask)
                assert np.array_equal(real[-1],out[-1]) and np.array_equal(expected[-1],mask[-1])
                assert not (real[:-1] == 0x7fff).any()
                refmask = np.packbits((real[:-1] & 32767)!=0,axis=1,bitorder="little")
                assert np.array_equal(refmask,expected[:-1])
                verify(tag+"/bf16",real,g.get(yb,out))
                verify(tag+"/mask",expected,g.get(mb,mask))
                if mode!="zero":
                    g.pair(tag,a,b,8 if t<=8 else 3)


if __name__ == "__main__":
    gpu = GPU()
    try:
        experts(gpu)
    finally:
        gpu.close()
