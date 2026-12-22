"""Validate RMS and the in-place three-stream residual path."""
from gpu import GPU, F, P, verify
import numpy as np

def norms(g):
    rng = np.random.default_rng(7654)
    def data(count):
        return (rng.normal(size=count).astype("f4").view("u4") >> 16).astype("u2")
    def rand(count):
        return g.put(data(count))
    for t in [1,4,16,32,257,4096]:
        for d in [768,3072]:
            with g.scope():
                x, weight = rand(t*d), rand(d)
                y = np.zeros(t*d, "u2")
                ya, yb = g.put(y), g.put(y ^ 1)
                block = 128 if d == 768 else 256
                fn = g.fn(f"14rmsnorm_kernelILi{block}ELb0E", "wide_residual")
                a = g.job(fn, t, block, x, P(), weight, ya, t, d, F(1e-5))
                b = g.job(g.fn(f"bf_rms_{d}"), t, block, x, weight, yb, F(1e-5))
                a()
                b()
                name = f"rms/{d}/{t}"
                verify(name, g.get(ya,y), g.get(yb,y))
                g.pair(name, a, b, max(8,min(512,32768//t)))
        for extra in (False,True):
            for reads in (1,2):
                with g.scope():
                    d = 3072
                    x = data(t*3*d)
                    xa, xb = g.put(x),g.put(x)
                    stem = [rand(t*d),rand(t*d) if extra else P(),rand(3),rand(3),F(0.1)]
                    read0 = [rand(3),rand(d)]
                    read1 = [rand(3),rand(d)] if reads==2 else [P(),P()]
                    y = np.full(t*d,0xaaaa,dtype="u2")
                    a0,b0 = g.put(y),g.put(y^1)
                    a1,b1 = (g.put(y),g.put(y^1)) if reads==2 else (P(),P())
                    fn = g.fn(f"wide_write_dual_read_rmsnorm_kernelILi256ELb1ELb{int(extra)}ELb1ELb{reads-1}E", "wide_residual")
                    name = f"bf_wide_{'add' if extra else 'single'}_{reads}"
                    a = g.job(fn,t,256,xa,*stem,*read0,a0,*read1,a1,t,d,3,F(1e-5))
                    b = g.job(g.fn(name),t,256,xb,*stem,*read0,b0,*read1,b1,F(1e-5))
                    a()
                    b()
                    case = f"{name}/{t}"
                    verify(case+"/state",g.get(xa,x),g.get(xb,x))
                    verify(case+"/read0",g.get(a0,y),g.get(b0,y))
                    if reads==2:
                        verify(case+"/read1",g.get(a1,y),g.get(b1,y))
                    g.pair(case,a,b,max(4,min(256,16384//t)))


if __name__ == "__main__":
    gpu = GPU()
    try:
        norms(gpu)
    finally:
        gpu.close()
