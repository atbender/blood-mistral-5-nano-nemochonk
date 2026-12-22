"""Compare each independent split-K contribution before unordered atomic adds."""
import numpy as np
from gpu import GPU, verify
from expert import data


def project(g):
    rng = np.random.default_rng(4522)
    n_experts = 88
    with g.scope():
        # K-major FP4x2 codes followed by 256 per-channel exponent bytes.
        packed = rng.integers(256,size=(n_experts,128,3,4352),dtype="u1")
        packed[:,:,:,4096:] = rng.integers(115,130,size=(n_experts,128,3,256),dtype="u1")
        w = g.put(packed)
        for n,mode,density in [(2,"mixed",.00),(4,"cold",.01),(4,"hot",1.),(3,"hot",.15),
                               (2,"mixed",.10),(3,"mixed",.12),(4,"mixed",.08),
                               (4,"mixed",.16),(4,"mixed",.30),(4,"mixed",.5),
                               (5,"mixed",.10),(8,"mixed",.13),(12,"mixed",.10),
                               (16,"mixed",.10),(17,"hot",.05),(24,"mixed",.10),(32,"mixed",.08)]:
            cap = 4 if n<=4 else 16 if n<=16 else 32
            baseline = g.fn(f"moe_w2_kmajor_sparse_dedup_kernelILi{cap}EE","moe_kernels")
            with g.scope():
                _,nu,groups,offsets,counts,tok = data(rng,n,mode,n_experts)
                slots = n*10
                desc = [g.put(f) for f in (nu,groups,offsets,counts)]
                f = g.put(rng.uniform(.15,.6,slots).astype("f4"))
                tag = f"w2/{n}/{mode}/{density}"
                x = (np.abs(rng.normal(0,.15,(slots,4096))).astype("f4").view("u4")>>16).astype("u2")
                x[rng.uniform(size=x.shape)>=density] = 0
                if density == .01:
                    x[:,::1024] = 0x3f80
                    x[:,1023::1024] = 0x3f80
                if n==5:
                    x[:4] = 0  # empty first tile with live survivors at the end
                for which in [0,1,2,3,None]:
                    if which is None and density in (0,1):
                        continue
                    with g.scope():
                        live = x.copy()
                        # Unique destination rows and one active 1024-column
                        # split remove the legal nondeterminism of atomic sums.
                        positions = tok if which is None else np.arange(slots,dtype="i4")
                        if which is not None:
                            live[:,:which*1024] = 0
                            live[:,(which+1)*1024:] = 0
                        mask = np.packbits(live!=0,axis=1,bitorder="little")
                        arg = [g.put(live),g.put(mask),*desc,g.put(positions),f,w]
                        out = np.zeros((slots+1,768),dtype="f4")
                        out[-1] = 235
                        ya = g.put(out)
                        a = g.job(baseline,12,256,*arg,ya,4096,768,4,gy=slots)
                        a()
                        expected = g.get(ya,out)
                        assert (expected[-1]==235).all() and np.isfinite(expected).all()
                        if density:
                            assert expected[:-1].any()
                        yb = g.put(out)
                        fn = g.fn("bf_w2_8")
                        b = g.job(fn,12*slots,128,*arg,yb)
                        b()
                        actual = g.get(yb,out)
                        case = tag
                        if which is None:
                            np.testing.assert_allclose(actual,expected,rtol=1.e-5,atol=3e-5)
                            g.pair(case,a,b,12)
                        else:
                            verify(f"{case}/split{which}",expected.view("u4"),actual.view("u4"))


if __name__=="__main__":
    gpu = GPU()
    try:
        project(gpu)
    finally:
        gpu.close()
