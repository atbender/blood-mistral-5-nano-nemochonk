"""Generate host dispatch hooks in the build tree for kernels private to the MoE TU.

The A arm and unsupported shapes still invoke the original launches. This
script doesn't edit the reference checkout or replace any GPU function body.
"""
import os
from pathlib import Path
import subprocess

mia = Path(os.environ.get("MIA",Path.home()/"recipes/mia-nano"))
cuda = Path(os.environ.get("CUDA_HOME","/usr/local/cuda"))
source = mia/"src/kernels/moe_kernels.cu"
if subprocess.check_output(["git","rev-parse","HEAD"],cwd=mia,text=True).strip() not in (
    "efa3b08b9a69af79c89508030a7cbe919a9b8fa6", "dc9bb1f8208bc5c551d983d369578bd1d08f376c"
):
    raise ValueError("unverified engine version")
subprocess.run(["git","diff","--exit-code","HEAD","--","src","include","Makefile"],cwd=mia,check=True)
src = "// Modified by atbender for Blood expert dispatch. Original CUDA code Copyright 2026 MiaAI-Lab, Apache-2.0.\n" + source.read_text()
decl = """
extern "C" bool bf_latent(const int32_t*,const float*,int32_t*,int32_t*,int32_t*,int32_t*,int32_t*,
    float*,float*,int32_t*,const __nv_bfloat16*,const void*,const void*,__nv_bfloat16*,
    void*,const void*,__nv_bfloat16*,int,cudaStream_t);
extern "C" bool bf_grouped_w1(const void*,const int32_t*,const int32_t*,const int32_t*,
    const int32_t*,const void*,const void*,void*,int,cudaStream_t);
"""
src = src.replace("namespace nc {",decl+"\nnamespace nc {",1)


def wrap(symbol,expr):
    global src
    token = symbol + "<<<"
    if src.count(token)!=1:
        raise ValueError(f"ambiguous launch: {symbol}")
    pos = src.index(token)
    end = src.index(");",pos)+2
    indent = src[src.rindex("\n",0,pos)+1:pos]
    if indent.strip():
        raise ValueError("expected independent kernel launch")
    src = src[:pos] + "if (!(" + expr + ")) {\n"+indent+"    " + src[pos:end] + "\n"+indent+"}"+src[end:]


start_decode = "        moe_dedup_small_batch_kernel<<<"
if src.count(start_decode) != 1:
    raise ValueError("expected one small-batch launch")
src = src.replace(start_decode,"""
        if (use_kmajor && experts.num_experts == 512 && experts.hidden_dim == 4096 &&
            experts.latent_dim == 768 && clamp_scale == 16.f &&
            bf_latent(topk_ids,topk_weights,g_dedup.d_num_uniq,g_dedup.d_ids,g_dedup.d_offs,
                      g_dedup.d_cnts,gtok,gwt,out_accum_f32,g_moe_small_uniq_counter,x_latent,
                      experts.w1_data,experts.w1_scale,inter_scratch,act_mask_u8,
                      experts.w2_kmajor,out_latent,T,stream)) return;
""" + start_decode)
# Several legacy dispatch paths exist. Only wrap the active compact path.
start = src.index("void dispatch_moe_prefill_v4_impl(")
end = src.index("static int32_t* g_moe_small_uniq_counter",start)
prefix,src,suffix = src[:start],src[start:end],src[end:]
wrap("moe_grouped_mxfp4_w1_small_dev_kernel","""H==4096 && L==768 && clamp_scale==16.f &&
                bf_grouped_w1(x_grouped_scratch,g_cbuf.d_counts,g_cbuf.d_small_ids,
                    g_cbuf.d_small_offs,g_cbuf.d_small_cnts,experts.w1_data,experts.w1_scale,
                    inter_scratch,max_small,stream)""")
src = prefix + src + suffix
Path("build/moe_hooked.cu").write_text(src)
subprocess.run([cuda/"bin/nvcc","-O3","-std=c++17","-gencode","arch=compute_121a,code=sm_121a",
                "--use_fast_math","-I"+str(mia/"include"),"-I"+str(cuda/"include"),
                "-Xcompiler","-pthread","-c","build/moe_hooked.cu","-o","build/moe_hooked.o"],check=True)
