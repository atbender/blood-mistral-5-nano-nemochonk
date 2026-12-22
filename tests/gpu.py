"""Independent on-device validation. Reference symbols come from Mia's built cubins."""
import contextlib
import ctypes as c
import hashlib
import json
import os
from pathlib import Path
import re
import statistics as stat
import subprocess
import numpy as np

P, U, Z, F, ref = c.c_void_p, c.c_uint, c.c_size_t, c.c_float, c.byref
lib = c.CDLL("libcuda.so.1")


def call(name, *args):
    rc = getattr(lib, "cu" + name)(*args)
    if rc:
        why = c.c_char_p()
        lib.cuGetErrorString(rc, ref(why))
        raise RuntimeError(f"cu{name} returned {rc} ({why.value})")


def handle(name, *args):
    x = P()
    call(name, ref(x), *args)
    return x


class GPU:
    def __init__(self):
        call("Init", 0)
        self.ctx = handle("DevicePrimaryCtxRetain", 0)
        call("CtxSetCurrent", self.ctx)
        self.stream = handle("StreamCreate", 1)
        self.start = handle("EventCreate", 0)
        self.stop = handle("EventCreate", 0)
        self.modules = {}
        self.fns = {}
        self.allocations = []

    def close(self):
        call("CtxSynchronize")
        for mod in self.modules.values():
            call("ModuleUnload", mod)
        for evt in [self.start, self.stop]:
            call("EventDestroy_v2", evt)
        call("StreamDestroy_v2", self.stream)
        call("DevicePrimaryCtxRelease_v2", 0)

    def fn(self, name, source="kernels"):
        key = (source, name)
        if key not in self.fns:
            if source == "kernels":
                path = Path(os.environ.get("BF_PTX","build/kernels.ptx"))
                sym = name
            else:
                path, = Path("build").glob(f"k_{source}.*.sm_121a.cubin")
                table = subprocess.check_output(["readelf", "-sW", path], text=True)
                syms = {ln.split()[-1] for ln in table.splitlines() if " FUNC " in ln and name in ln.split()[-1]}
                if len(syms) != 1:
                    raise RuntimeError(f"ambiguous or missing {name}: {syms}")
                sym, = syms
            if source not in self.modules:
                self.modules[source] = handle("ModuleLoad", os.fsencode(path))
                print(json.dumps(dict(module=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())), flush=True)
            self.fns[key] = handle("ModuleGetFunction", self.modules[source], sym.encode())
        return self.fns[key]

    @contextlib.contextmanager
    def scope(self):
        n = len(self.allocations)
        try:
            yield
        finally:
            call("StreamSynchronize", self.stream)
            while len(self.allocations) > n:
                call("MemFree_v2", self.allocations.pop())

    def put(self, x):
        assert x.flags.c_contiguous
        addr = handle("MemAlloc_v2", Z(x.nbytes))
        self.allocations.append(addr)
        call("MemcpyHtoD_v2", addr, P(x.ctypes.data), Z(x.nbytes))
        return addr

    def get(self, addr, like):
        x = np.empty_like(like)
        call("StreamSynchronize", self.stream)
        call("MemcpyDtoH_v2", P(x.ctypes.data), addr, Z(x.nbytes))
        return x

    def job(self, fn, grid, block, *values, gy=1, shared=0):
        slots = [U(v) if isinstance(v, int) else v for v in values]
        params = (P * len(slots))(*(c.addressof(v) for v in slots))
        def run():
            # The arguments must stay alive until launch.
            assert slots
            call("LaunchKernel", fn, grid, gy, 1, block, 1, 1, shared, self.stream, params, None)
        return run

    @contextlib.contextmanager
    def graph(self, run, iters):
        run()
        call("StreamSynchronize", self.stream)
        call("StreamBeginCapture_v2", self.stream, 0)
        for _ in range(iters):
            run()
        graph = P()
        call("StreamEndCapture", self.stream, ref(graph))
        exe = handle("GraphInstantiateWithFlags", graph, Z(0))
        try:
            def measure():
                call("EventRecord", self.start, self.stream)
                call("GraphLaunch", exe, self.stream)
                call("EventRecord", self.stop, self.stream)
                call("EventSynchronize", self.stop)
                ms = F()
                call("EventElapsedTime", ref(ms), self.start, self.stop)
                return 1000 * ms.value / iters
            yield measure
        finally:
            call("GraphExecDestroy", exe)
            call("GraphDestroy", graph)

    def pair(self, label, a, b, iters, trials=17):
        if os.getenv("CHECK_ONLY"):
            return
        with self.graph(a, iters) as ma, self.graph(b, iters) as mb:
            for _ in range(5):
                ma()
                mb()
            rows = [([ma(), mb()] if i % 2 == 0 else [mb(), ma()][::-1]) for i in range(trials)]
            ratios = [x / y for x, y in rows]
            print(json.dumps(dict(case=label, launches=iters, pairs_us=rows,
                                  mia_us=stat.median(x for x, _ in rows), blood_us=stat.median(y for _, y in rows),
                                  speedup=stat.median(ratios), wins=sum(v > 1 for v in ratios))), flush=True)


def verify(case, expected, actual):
    count = int(np.count_nonzero(expected != actual))
    print(json.dumps(dict(check=case, elements=expected.size, mismatches=count)), flush=True)
    if count:
        sample = np.flatnonzero(expected != actual)[:10]
        raise AssertionError((case, sample, expected.ravel()[sample], actual.ravel()[sample]))


def relu(g):
    ref_fn = g.fn("clamped_relu2_kernelE", "wide_residual")
    for n in [1, 257, 4096, 12288, 49152, 65536, 4096 * 4096, 4096 * 12288]:
        with g.scope():
            x = np.arange(n + 16, dtype=np.uint16)
            if n != 65536:
                x ^= np.uint16(0x3f80)
            src = g.put(x)
            sentinel = np.full_like(x, 0xbeef)
            dest = g.put(sentinel)
            a = g.job(ref_fn, (n + 255)//256, 256, src, dest, Z(n), F(16), F(1/16))
            a()
            expected = g.get(dest, x)
            assert (expected[n:] == 0xbeef).all()
            for width, name in [(1, "bf_relu"), (8, "bf_relu8")]:
                if n % width:
                    continue
                out = g.put(sentinel)
                fn = g.fn(name)
                grid = (n//width + 255)//256
                b = g.job(fn, grid, 256, src, out, Z(n))
                b()
                verify(f"{name}/{n}", expected, g.get(out, x))
                inplace = g.put(x)
                g.job(fn, grid, 256, inplace, inplace, Z(n))()
                check = g.get(inplace, x)
                verify(f"{name}/{n}/in_place", expected[:n], check[:n])
                assert np.array_equal(x[n:], check[n:])
                if n >= 4096:
                    g.pair(f"{name}/{n}", a, b, 512 if n < 100000 else 16)


def matrices(g, full=False):
    rng = np.random.default_rng(20261222)
    # Include partial last warps, odd output counts, and the actual GB10 shapes.
    cases = [(17, 96, "f32"), (513, 768, "bf16"), (3072, 1536, "bf16"),
             (4096, 3072, "bf16"), (3072, 4096, "bf16"), (18432, 3072, "bf16"),
             (32768, 3072, "f32")]
    if full:
        cases.extend([(4608, 3072, "bf16"), (3072, 12288, "bf16"),
                      (12288, 3072, "bf16"), (262144, 3072, "f32")])
    for n, k, kind in cases:
        with g.scope():
            x = (rng.normal(size=(4,k)).astype("f4").view("u4") >> 16).astype("u2")
            w = rng.integers(0, 256, size=(n,k), dtype="u1")
            for chunk in np.array_split(w, 32):
                chunk[(chunk & 127) == 127] = 0
            sc = rng.integers(112, 129, size=(n,k//32), dtype="u1")
            sc[::7, ::5] = 0
            dx, dw, ds = g.put(x), g.put(w), g.put(sc)
            for m in (1,2,3,4):
                name = f"mx/{kind}/{m}x{n}x{k}"
                y = np.full(m*n+16, 0xdead, dtype="u2" if kind=="bf16" else "u4")
                ya, yb = g.put(y), g.put(y ^ 1)
                fn = g.fn(f"gemv_mxfp8_kernelILi{1 if m==1 else 4}ELb0ELb{int(kind=='f32')}E", "quant_gemm")
                warps = 1 if n<=192 else 2 if n<=512 else 4
                a = g.job(fn, (n+warps-1)//warps, warps*32, dx, dw, ds, ya, m, n, k)
                b = g.job(g.fn(f"bf_mx_{kind}_{m}"), (n+3)//4, 128, dx, dw, ds, yb, n, k)
                a()
                b()
                original, actual = g.get(ya, y), g.get(yb, y)
                assert (original[-16:] == 0xdead).all() and (actual[-16:] == 0xdeac).all()
                verify(name, original[:-16], actual[:-16])
                if n >= 3072:
                    g.pair(name, a, b, max(2,min(128,200_000_000//(n*k))), 13)


if __name__ == "__main__":
    import sys
    gpu = GPU()
    try:
        if len(sys.argv) == 1 or "relu" in sys.argv:
            relu(gpu)
        if len(sys.argv) == 1 or "mx" in sys.argv:
            matrices(gpu, "--full" in sys.argv)
    finally:
        gpu.close()
