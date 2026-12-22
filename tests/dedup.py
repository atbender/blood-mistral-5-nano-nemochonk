"""Validate the GPU scatter as sets of (expert, token, weight bits).

The original atomic scatter may permute entries belonging to a single expert.
Every destination slot must be written exactly once by its source expert.
"""
import numpy as np

from gpu import GPU, P, verify


def assignments(rng, rows, mode):
    if mode == "hot":
        ids = np.tile(np.array([511,0,18,255,256,430,72,125,64,63]),(rows,1))
    elif mode == "distinct":
        ids = rng.choice(512,(rows,10),replace=False)
    elif mode == "invalid":
        ids = rng.choice([-10,512,0,7,256,511],(rows,10))
    else:
        # Several popular experts are shared, with a varying long tail.
        ids = np.array([rng.choice(512,10,replace=False) for _ in range(rows)])
        for i in range(rows):
            if i%3 != 2:
                ids[i,:3] = [4,6,300]
    return ids.astype("i4").ravel()


def dedup(g):
    rng = np.random.default_rng(1222)
    ref = g.fn("moe_dedup_small_batch_kernelE", "moe_kernels")
    test = g.fn("bf_dedup")
    cases = [(2,"hot"),(3,"distinct"),(4,"hot"),(17,"invalid"),(32,"distinct"),(32,"hot")]
    cases.extend((n,"mixed") for n in [2,3,4,5,8,12,16,24,25,26,31,32])
    for n,mode in cases:
        with g.scope():
            tag = f"dedup/{n}/{mode}"
            ids = assignments(rng,n,mode)
            weights = rng.normal(size=ids.size).astype("f4").view("i4")
            inputs = g.put(ids),g.put(weights)
            ok = (ids>=0) & (ids<512)
            unique, counts = np.unique(ids[ok],return_counts=True)
            offsets = counts.cumsum()-counts
            tokens = np.arange(len(ids))//10
            eligible = np.stack((ids[ok],tokens[ok],weights[ok]),axis=1)
            def sort(x):
                return x[np.lexsort(x.T[::-1])]
            expected = sort(eligible)
            def arm(fn,name):
                sent = np.full(len(ids)+8,-1,dtype="i4")
                acc = np.full(768*n+8,0x11223344,dtype="i4")
                counter = np.array([123,32],dtype="i4")
                grp = [g.put(sent) for _ in range(6)]
                out = g.put(acc)
                monitor = g.put(counter) if mode!="hot" else P()
                extra = [n] if name=="blood" else [n,10,512,768]
                job = g.job(fn,1,256,*inputs,*grp,out,monitor,*extra)
                job()
                def prefix(buf,expect):
                    x = g.get(buf,sent)
                    assert np.array_equal(x[:len(expect)],expect) and (x[len(expect):]==-1).all(), tag
                for buf,expect in zip(grp[:4],[[len(unique)],unique,offsets,counts]):
                    prefix(buf,expect)
                if monitor:
                    assert np.array_equal(g.get(monitor,counter),counter+[len(unique),0])
                zeros = g.get(out,acc)
                assert not zeros[:-8].any() and (zeros[-8:]==0x11223344).all()
                actual = [g.get(addr,sent) for addr in grp[4:]]
                assert all((x[len(expected):]==-1).all() for x in actual)
                data = np.stack([np.repeat(unique,counts),*(x[:len(expected)] for x in actual)],axis=1)
                verify(tag+"/"+name,expected,sort(data))
                return job
            a = arm(ref,"mia")
            b = arm(test,"blood")
            if mode=="mixed":
                g.pair(tag,a,b,512)


if __name__ == "__main__":
    gpu = GPU()
    try:
        dedup(gpu)
    finally:
        gpu.close()
