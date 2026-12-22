"""Build a benchmark-only scheduler copy. Source tree and shipped objects stay untouched."""
import os
from pathlib import Path
import subprocess

mia = Path(os.environ.get("MIA", Path.home() / "recipes/mia-nano"))
cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
if subprocess.check_output(["git","rev-parse","HEAD"], cwd=mia,text=True).strip() not in (
    "efa3b08b9a69af79c89508030a7cbe919a9b8fa6", "dc9bb1f8208bc5c551d983d369578bd1d08f376c"
):
    raise ValueError("unverified engine version")
subprocess.run(["git","diff","--exit-code","HEAD","--","include","src"],cwd=mia,check=True)
src = (mia/"src/engine.cu").read_text()
src = '// Modified by atbender for benchmark selection and graph separation. Original engine Copyright 2026 MiaAI-Lab, Apache-2.0.\nextern "C" int bf_select();\nextern "C" int bf_current();\n' + src
# Use the same weights, numerical flags and scheduling code. Separate captures
# so switching implementations can never silently replay the previous arm.
for var in ["gkey","ckey","mkey","ekey"]:
    token = f"uint64_t {var} = "
    assert src.count(token)==1
    src = src.replace(token, token + "(static_cast<uint64_t>(bf_current()) << 63) | ")
token = "auto sess = std::make_unique<ActiveSession>();"
assert src.count(token)==1
src = src.replace(token, """
                // Never reuse a prefix from an earlier trial. Each arm processes the entire prompt.
                best_len = 0;
                best_global_idx = -1;
                best_slot = -1;
                bool bf_busy = false;
                for (const auto& live : active) if (live) bf_busy = true;
                const int previous_arm = bf_current();
                const int new_arm = bf_select();
                if (bf_busy && new_arm != previous_arm) std::abort();
                """ + token)
Path("build/ab_engine.cu").write_text(src)
Path("build/ab_host.cpp").write_text(Path("integration/adapter.cpp").read_text() + r"""
extern "C" int bf_current() { return enabled; }
extern "C" int bf_select() {
    const char* path = std::getenv("BF_TEST_MODE");
    if (!path) std::abort();
    FILE* f = std::fopen(path, "r");
    if (!f) std::abort();
    int mode = std::fgetc(f);
    std::fclose(f);
    if (mode != 'A' && mode != 'B') std::abort();
    enabled = mode == 'B';
    std::fprintf(stderr, "AB arm=%c\n", mode);
    return enabled;
}
""")
inc = ["-I"+str(mia/"include"),"-I"+str(cuda/"include")]
def run(*args):
    subprocess.run(args,check=True)
run(cuda/"bin/nvcc","-O3","-std=c++17","-gencode","arch=compute_121a,code=sm_121a","--use_fast_math",*inc,"-Xcompiler","-pthread","-c","build/ab_engine.cu","-o","build/ab.o")
run("objcopy","--redefine-syms=build/symbols.txt","build/ab.o","build/ab_redirected.o")
run("g++","-std=c++17","-O3","-Wall","-Wextra","-Ibuild",*inc,"-c","build/ab_host.cpp","-o","build/ab_host.o")
objects = ["k_wide_residual","k_quant_gemm","k_gdp_kernels","k_lm_head_mtp","k_sparse_mqa_kernels","k_vision_kernels","weight_loader","shm_ring","main"]
run("g++","-o","build/ab-engine",*(mia/"build"/(obj+".o") for obj in objects),
    "build/ab_redirected.o","build/ab_host.o","build/moe_hooked.o","-Wl,--wrap=main","-Lbuild","-Wl,-rpath,$ORIGIN","-lbf",
    "-L"+str(cuda/"lib64"),"-lcudart_static","-lcublasLt","-lcublas","-lcuda","-lpthread","-ldl","-lrt")
