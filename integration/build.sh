#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mia=${MIA:-$HOME/recipes/mia-nano}
cuda=${CUDA_HOME:-/usr/local/cuda}
export PATH="$cuda/bin:$PATH"
if [[ -x .local/toolchain/blood ]]; then
    export PATH="$PWD/.local/toolchain:$PATH"
fi
if [[ -x .local/clang/usr/bin/clang-18 ]]; then
    export BLOOD_CC="$PWD/.local/clang/usr/bin/clang-18"
    export LD_LIBRARY_PATH="$PWD/.local/clang/usr/lib/aarch64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
mkdir -p build results
blood --version
blood pkg fetch
blood check
blood test
blood lint
blood build -o build/nemochonk
build/nemochonk emit > build/kernels.ptx
blood build nemochonk --emit cdylib --emit-header build/bf.h -o build/libbf.so
b="$mia/build"
revision=$(git -C "$mia" rev-parse HEAD)
if [[ "$revision" != efa3b08b9a69af79c89508030a7cbe919a9b8fa6 &&
      "$revision" != dc9bb1f8208bc5c551d983d369578bd1d08f376c ]]; then
    echo "Unverified engine ABI $revision" >&2
    exit 1
fi
git -C "$mia" diff --exit-code HEAD -- include src Makefile
(
    cd build
    for obj in wide_residual moe_kernels quant_gemm; do
        cuobjdump -xelf all "$b/k_$obj.o"
    done
)
# Only redirect references in a new copy of the existing engine object.
: > build/symbols.txt
redirect() {
    local name=$1 target=$2 from
    from=$(nm -u "$b/engine.o" | awk -v s="^_ZN2nc${#name}${name}E" '$NF ~ s {print $NF}')
    [[ -n "$from" && "$from" != *$'\n'* ]] || { echo "Expected one reference to $name" >&2; exit 1; }
    printf '%s %s\n' "$from" "$target" >> build/symbols.txt
}
redirect launch_linear bf_linear_wrap
redirect launch_rmsnorm bf_rms_wrap
redirect launch_wide_write_dual_read_rmsnorm bf_wide_wrap
redirect launch_clamped_relu2 bf_relu_wrap
redirect launch_sigmoid_bias_topk bf_route_wrap
objcopy --redefine-syms=build/symbols.txt "$b/engine.o" build/engine.o
g++ -std=c++17 -O3 -Wall -Wextra -Ibuild -I"$mia/include" -I"$cuda/include" -c integration/adapter.cpp -o build/adapter.o
python3 integration/moe_build.py
objects=("$b"/k_{wide_residual,quant_gemm,gdp_kernels,lm_head_mtp,sparse_mqa_kernels,vision_kernels}.o build/moe_hooked.o "$b"/{weight_loader,shm_ring}.o build/engine.o build/adapter.o)
g++ -o build/flow-engine "${objects[@]}" "$b/main.o" -Wl,--wrap=main -Lbuild -Wl,-rpath,'$ORIGIN' -lbf -L"$cuda/lib64" -lcudart_static -lcublasLt -lcublas -lcuda -lpthread -ldl -lrt
sha256sum build/flow-engine build/libbf.so build/kernels.ptx "$b/nemochonk_engine" "$b/engine.o" > results/build.sha256
build/flow-engine --help 2>&1 | head -30
