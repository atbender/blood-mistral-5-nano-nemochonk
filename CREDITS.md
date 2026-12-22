# Credits and provenance

**Mia / [@MiaAI_lab](https://x.com/MiaAI_lab) · [MiaAI-Lab](https://github.com/MiaAI-Lab/NemoChonk-Nano-Mistral-5-Nano-DGX-RTX-Spark#credits)** created the NemoChonk C++/CUDA engine and the custom SM120/SM121 kernels. This recipe reimplements selected operations in Blood-generated PTX. It preserves Mia’s tensor layouts, routing conventions, activation masks, K-major W2 stripes and engine ABI. It also uses Mia’s compiled kernels as the numerical baseline.

| Upstream source by MiaAI-Lab | Blood implementation in this recipe |
| --- | --- |
| [MoE routing and grouping](https://github.com/MiaAI-Lab/NemoChonk-Nano-Mistral-5-Nano-DGX-RTX-Spark/blob/dc9bb1f8208bc5c551d983d369578bd1d08f376c/src/kernels/moe_kernels.cu#L441) | [Top-10 routing](route.blood) and [assignment grouping](dedup.blood) |
| [Grouped MXFP4 W1](https://github.com/MiaAI-Lab/NemoChonk-Nano-Mistral-5-Nano-DGX-RTX-Spark/blob/dc9bb1f8208bc5c551d983d369578bd1d08f376c/src/kernels/moe_kernels.cu#L516) and [small prefill](https://github.com/MiaAI-Lab/NemoChonk-Nano-Mistral-5-Nano-DGX-RTX-Spark/blob/dc9bb1f8208bc5c551d983d369578bd1d08f376c/src/kernels/moe_kernels.cu#L807) | [Projection, clamped squared ReLU and masks](expert.blood) |
| [Sparse K-major W2](https://github.com/MiaAI-Lab/NemoChonk-Nano-Mistral-5-Nano-DGX-RTX-Spark/blob/dc9bb1f8208bc5c551d983d369578bd1d08f376c/src/kernels/moe_kernels.cu#L2776) | [Sparse projection](sparse.blood) and [expert dispatch](moe.blood) |
| [Quantized linear layers](https://github.com/MiaAI-Lab/NemoChonk-Nano-Mistral-5-Nano-DGX-RTX-Spark/blob/dc9bb1f8208bc5c551d983d369578bd1d08f376c/src/kernels/quant_gemm.cu#L2518) | [Small MXFP8 products](matrix.blood) |
| [Wide residual, RMSNorm and clamped activation](https://github.com/MiaAI-Lab/NemoChonk-Nano-Mistral-5-Nano-DGX-RTX-Spark/blob/dc9bb1f8208bc5c551d983d369578bd1d08f376c/src/kernels/wide_residual.cu#L573) | [Normalization and readouts](norm.blood) and [BF16 activation](ptx.blood) |

The full-model run still uses Mia’s loader, scheduler, attention, speculative decoding, KV cache, PCA sidecar and fallback kernels. [Mia credits](https://github.com/MiaAI-Lab/NemoChonk-Nano-Mistral-5-Nano-DGX-RTX-Spark/blob/dc9bb1f8208bc5c551d983d369578bd1d08f376c/README.md#credits) **Ash Hart / [TensorFold](https://github.com/ashhart/TensorFold)** for the multi-stream draft-depth allocation idea used in [the upstream scheduler](https://github.com/MiaAI-Lab/NemoChonk-Nano-Mistral-5-Nano-DGX-RTX-Spark/blob/dc9bb1f8208bc5c551d983d369578bd1d08f376c/src/engine.cu#L2983).

**[Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)** created NemoChonk Nano and the [mistral-common](https://github.com/mistralai/mistral-common) tokenizer tooling. The [model license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md) carries the attribution “2026 - Mistral”. We do not distribute model files or the tokenizer.

**[Anomaly](https://github.com/anomalyco/blood)** created Blood. **[NVIDIA](https://docs.nvidia.com/cuda/)** provides PTX, the CUDA Driver API and tools. The [blood-kernels](https://github.com/atbender/blood-kernels) packages provide the reusable PTX helpers and host runtime extracted from this experiment.

**[atbender](https://github.com/atbender)** developed the Blood implementation with OpenAI Codex, including the PTX generators, launch adapter, tests and measurements. This is an independent experiment.

## Source versions

The measurements used [`efa3b08`](https://github.com/MiaAI-Lab/NemoChonk-Nano-Mistral-5-Nano-DGX-RTX-Spark/commit/efa3b08b9a69af79c89508030a7cbe919a9b8fa6). The public [`dc9bb1f`](https://github.com/MiaAI-Lab/NemoChonk-Nano-Mistral-5-Nano-DGX-RTX-Spark/commit/dc9bb1f8208bc5c551d983d369578bd1d08f376c) has identical `src`, `include`, `Makefile` and `LICENSE` objects. Only `server/http_server.py` differs between those two snapshots. The benchmark communicates directly with the engine socket. The build scripts accept either revision and check for local changes.

[Apache 2.0](LICENSE) · [Notices](NOTICE) · [Framework MIT license](licenses/blood-kernels-MIT.txt) · [Blood MIT license](licenses/Blood-MIT.txt)
