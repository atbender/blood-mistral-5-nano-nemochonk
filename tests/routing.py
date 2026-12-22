"""Compare token routing, tie order and every FP32 weight bit."""
from gpu import GPU, F, verify
import numpy as np


def route(g):
    rng = np.random.default_rng(1222)
    reference = g.fn("sigmoid_bias_topk_kernelE", "moe_kernels")
    candidate = g.fn("bf_route")
    for t, mode in [(3, "ties"), (8, "zeros"), (33, "negative"), (129, "ties_mixed"),
                    (1, "rand"), (2, "rand"), (4, "rand"), (8, "rand"), (16, "rand"),
                    (32, "rand"), (128, "rand"), (512, "rand"), (4096, "rand")]:
        with g.scope():
            bias = rng.uniform(-.35,.35,512).astype("f4")
            logits = rng.normal(0,3,size=(t,512)).astype("f4")
            if mode == "ties":
                logits.fill(0)
                bias.fill(0)
            elif mode == "zeros":
                logits.fill(-150)
            elif mode == "negative":
                bias -= 2
            elif mode == "ties_mixed":
                logits = rng.integers(-2,3,(t,512)).astype("f4")
                bias.fill(0)
            args = (g.put(logits), g.put(bias))
            buf = np.full(t*10+16, 0xfeedface, dtype="u4")
            ai, aw = g.put(buf), g.put(buf)
            bi, bw = g.put(buf ^ 1), g.put(buf ^ 1)
            a = g.job(reference, t, 128, *args, ai, aw, t, 512, 10, F(3.16))
            a()
            expected = [g.get(addr,buf) for addr in (ai,aw)]
            assert all((x[-16:] == buf[-16:]).all() for x in expected)
            if mode == "ties":
                np.testing.assert_array_equal(expected[0][:-16], np.tile(np.arange(10),t))
            for warps in ([1,4] if t<8 else [4]):
                b = g.job(candidate, (t+warps-1)//warps, warps*32, *args, bi, bw, t, F(3.16))
                b()
                case = f"route/{mode}/{t}/w{warps}"
                for typ, orig, dev in zip(["ids","weights"], expected, [bi,bw]):
                    actual = g.get(dev,buf)
                    assert (actual[-16:] == (buf[-16:] ^ 1)).all()
                    verify(f"{case}/{typ}",orig[:-16],actual[:-16])
                if mode == "rand":
                    g.pair(case, a, b, min(512, max(8, 32768//t)))


if __name__ == "__main__":
    gpu = GPU()
    try:
        route(gpu)
    finally:
        gpu.close()
