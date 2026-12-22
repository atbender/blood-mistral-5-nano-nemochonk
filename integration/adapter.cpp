// Host ABI adapter only. All replacement kernels and launches live in Blood.
// Only the isolated copies of engine.o and the MoE host dispatch use these functions.
#include "bf.h"
#include "nc_kernels.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

namespace {
using BF = __nv_bfloat16;
using Word = uint64_t;
Word handles[17]{};
bool enabled = false;
Word ptr(const void* p) { return reinterpret_cast<Word>(p); }
Word bits(float x) {
    uint32_t b;
    std::memcpy(&b, &x, sizeof b);
    return b;
}
void checked(const char* op, int rc) {
    if (rc || blood_last_trap_code()) {
        std::fprintf(stderr, "Blood %s: rc=%d trap=%d\n", op, rc, blood_last_trap_code());
        std::exit(71);
    }
}
void run(unsigned slot, unsigned grid, unsigned threads, cudaStream_t s,
         std::initializer_list<Word> args) {
    static thread_local bool seen[17]{};
    if (!seen[slot]) {
        seen[slot] = true;
        std::fprintf(stderr,"Blood first dispatch slot=%u grid=%u threads=%u\n", slot, grid, threads);
    }
    checked("dispatch", bf_launch(handles[slot], grid, threads, args.begin(), args.size(), ptr(s)));
}
}

extern "C" int __real_main(int, char**);
extern "C" int __wrap_main(int argc, char** argv) {
    bool loaded = !std::getenv("BF_DISABLE");
    if (loaded) {
        if (cudaSetDevice(0) != cudaSuccess) return 70;
        checked("thread", blood_thread_enter());
        checked("open", bf_open(handles, sizeof handles / sizeof *handles));
        enabled = true;
        std::fprintf(stderr, "Blood loaded for GB10, dispatch active.\n");
    }
    int status = __real_main(argc, argv);
    if (loaded) blood_thread_leave();
    return status;
}

extern "C" void bf_route_wrap(const float* logits, const float* bias, int32_t* ids,
    float* weights, int t, int n, int k, float scale, cudaStream_t stream) {
    if (!enabled || n != 512 || k != 10 || t <= 0 || t > 4096)
        return nc::launch_sigmoid_bias_topk(logits,bias,ids,weights,t,n,k,scale,stream);
    unsigned warps = t <= 4 ? 1 : 4;
    run(1, (t + warps - 1)/warps, warps*32, stream,
        {ptr(logits),ptr(bias),ptr(ids),ptr(weights),Word(t),bits(scale)});
}

extern "C" void bf_relu_wrap(const BF* x, BF* y, int64_t count, float scale, cudaStream_t stream) {
    if (!enabled || count < 16777216 || count > 50331648 || count % 8 ||
        scale != 16.f || ((ptr(x)|ptr(y)) & 15))
        return nc::launch_clamped_relu2(x,y,count,scale,stream);
    run(2, (count+2047)/2048, 256, stream, {ptr(x),ptr(y),Word(count)});
}

extern "C" void bf_linear_wrap(cublasLtHandle_t lt, const BF* x, const nc::LinearWeight& w,
    BF* y, BF* scratch, size_t scratch_bytes, int m, bool add, cudaStream_t stream) {
    bool shape = (w.N == 3072 && (w.K == 1536 || w.K == 4096 || w.K == 12288)) ||
                 ((w.N == 4096 || w.N == 4608) && w.K == 3072);
    if (!enabled || add || m < 3 || m > 4 || !shape || w.mode != nc::WeightQuantMode::MXFP8 ||
        ((ptr(w.data)|ptr(x)) & 15))
        return nc::launch_linear(lt,x,w,y,scratch,scratch_bytes,m,add,stream);
    run(2+m, w.N/4, 128, stream, {ptr(x),ptr(w.data),ptr(w.scale),ptr(y),Word(w.N),Word(w.K)});
}

extern "C" void bf_rms_wrap(const BF* x, const BF* weight, BF* y,
    int t, int d, float eps, cudaStream_t stream) {
    if (!enabled || d != 768 || t <= 0 || t > 4096)
        return nc::launch_rmsnorm(x,weight,y,t,d,eps,stream);
    run(7, t, 128, stream, {ptr(x),ptr(weight),ptr(y),bits(eps)});
}

extern "C" void bf_wide_wrap(BF* state, const BF* update, const BF* extra, const BF* write,
    const BF* retain, float forget, const BF* r0, const BF* n0, BF* o0, const BF* r1, const BF* n1,
    BF* o1, int t, int d, int streams, float eps, cudaStream_t stream) {
    if (!enabled || d != 3072 || streams != 3 || t <= 0 || t > 256 || !r0)
        return nc::launch_wide_write_dual_read_rmsnorm(state,update,extra,write,retain,forget,
                                                    r0,n0,o0,r1,n1,o1,t,d,streams,eps,stream);
    run(8 + (extra ? 2 : 0) + (r1 ? 1 : 0), t, 256, stream,
        {ptr(state),ptr(update),ptr(extra),ptr(write),ptr(retain),bits(forget),
         ptr(r0),ptr(n0),ptr(o0),ptr(r1),ptr(n1),ptr(o1),bits(eps)});
}

// Callers supply existing tensor storage, including all dedup scratch space.
// The Blood entry point owns the complete four-kernel decode sequence.
extern "C" bool bf_latent(const int32_t* ids, const float* weights,
    int32_t* unique, int32_t* grouped, int32_t* offsets, int32_t* counts,
    int32_t* tokens, float* factors, float* accum, int32_t* telemetry,
    const BF* x, const void* w1, const void* scales, BF* intermediate,
    void* mask, const void* w2, BF* out, int rows, cudaStream_t stream) {
    if (!enabled || rows < 2 || rows > 32 || !mask || !w2 ||
        ((ptr(accum)|ptr(x)|ptr(w1)|ptr(w2)) & 15) || (ptr(out) & 7)) return false;
    const Word tensors[] = {ptr(ids),ptr(weights),ptr(unique),ptr(grouped),
        ptr(offsets),ptr(counts),ptr(tokens),ptr(factors),ptr(accum),ptr(telemetry),
        ptr(x),ptr(w1),ptr(scales),ptr(intermediate),ptr(mask),ptr(w2),ptr(out)};
    checked("expert sequence", bf_moe(handles, sizeof handles/sizeof *handles, tensors,
                                     sizeof tensors/sizeof *tensors, rows, ptr(stream)));
    static thread_local bool seen = false;
    if (!seen) {
        std::fprintf(stderr, "Blood expert sequence slots=12,13,15,16 rows=%d\n", rows);
        seen = true;
    }
    return true;
}

extern "C" bool bf_grouped_w1(const void* x, const int32_t* total, const int32_t* ids,
    const int32_t* offsets, const int32_t* counts, const void* w, const void* scale,
    void* y, int capacity, cudaStream_t stream) {
    if (!enabled || capacity < 1 || capacity > 512 || ((ptr(x)|ptr(w)) & 15)) return false;
    run(14, capacity*512, 256, stream, {ptr(x),ptr(total),ptr(ids),ptr(offsets),
        ptr(counts),0,ptr(w),ptr(scale),ptr(y),0});
    return true;
}
