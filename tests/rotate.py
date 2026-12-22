"""Matrix comparisons with a different weight buffer for each node of a graph."""
from gpu import GPU, verify
import numpy as np


def rotate(g):
    rng = np.random.default_rng(0xA17)
    for n, k in [(3072,1536),(4096,3072),(4608,3072),(3072,4096),(18432,3072),(3072,12288),(12288,3072)]:
        with g.scope():
            count = max(4, (128*1024*1024 + n*k-1)//(n*k))
            layers = []
            for j in range(count):
                x = (rng.normal(size=(4,k)).astype("f4").view("u4") >> 16).astype("u2")
                w = rng.integers(0,256,size=(n,k),dtype="u1")
                for chunk in np.array_split(w,16):
                    chunk[(chunk & 127) == 127] = 0
                sc = rng.integers(112,129,size=(n,k//32),dtype="u1")
                layers.append((g.put(x),g.put(w),g.put(sc)))
            for m in (1,2,3,4):
                name = f"rotate/{m}x{n}x{k}/layers{count}"
                y = np.full(m*n,0xc0de,dtype="u2")
                ya, yb = g.put(y),g.put(y ^ 1)
                fa = g.fn(f"gemv_mxfp8_kernelILi{1 if m==1 else 4}ELb0ELb0E", "quant_gemm")
                fb = g.fn(f"bf_mx_bf16_{m}")
                jobs = [(g.job(fa,n//4,128,*args,ya,m,n,k), g.job(fb,n//4,128,*args,yb,n,k)) for args in layers]
                for a,b in jobs:
                    a()
                    b()
                    verify(name, g.get(ya,y),g.get(yb,y))
                def replay(index):
                    for pair in jobs:
                        pair[index]()
                g.pair(name, lambda:replay(0), lambda:replay(1), 3)


if __name__ == "__main__":
    gpu = GPU()
    try:
        rotate(gpu)
    finally:
        gpu.close()
