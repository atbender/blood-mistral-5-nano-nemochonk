# GB10 full-model measurements

On the 95B model the regular Mia + Blood executable won **38 of 39** multiple-stream comparisons by overall throughput. In the main eight-stream test, median aggregate throughput went from **220.76 to 253.23 tokens/s**. The median paired change was **+15.6%**. Time to first token improved in **113 of 113** scored batches across both sets.

The gain was clearest under concurrency. At eight streams the separate temperature-1 test improved from 192.40 to 224.00 tokens/s and won all five pairs. With one stream, greedy prose split the eight comparisons evenly. Median paired throughput rose only 0.4%, with a 0.7% decode-only slowdown. Short prompts still got a faster first token.

These results measure the original Mia executable against a separate hybrid built from the same engine and weights. All experimental GPU code was generated and submitted in Blood. The original service was restored after each measurement window. See [the chart](benchmark.html) for the main prose and prompt-length results.

## Normal executables

The main panel used eight distinct inputs per configuration. Greedy prose generated 192 tokens with one stream or 128 per request under concurrency. The short list used 64 tokens, code 192 and sampled prose 160. Greedy decoding used temperature 0. Sampling used temperature 1, top-p 1 and min-p 0.005.

| Workload | Streams | Mia tok/s | Mia + Blood tok/s | Change | Wins | Decode change | First token, ms | Same digest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy prose | 1 | 64.06 | 64.99 | +0.4% | 4/8 | -0.7% | 149.7 → 119.7 | 0/8 |
| Greedy prose | 2 | 101.52 | 107.64 | +5.9% | 8/8 | +4.2% | 189.5 → 143.1 | 5/16 |
| Greedy prose | 4 | 158.31 | 168.72 | +7.2% | 7/8 | +5.7% | 222.3 → 165.5 | 13/32 |
| Greedy prose | 8 | 220.76 | 253.23 | +15.6% | 8/8 | +15.0% | 248.1 → 194.4 | 22/64 |
| Short list | 1 | 70.14 | 74.34 | +3.3% | 8/8 | +0.1% | 147.1 → 117.5 | 5/8 |
| Greedy code | 1 | 66.00 | 65.89 | +0.8% | 5/8 | -0.3% | 156.3 → 123.2 | 2/8 |
| Sampled prose | 1 | 62.08 | 64.96 | +4.3% | 8/8 | +3.3% | 149.7 → 119.6 | 0/8 |

In this table and the holdout table, the throughput columns include the full prompt. **Change** and **Wins** compare that throughput within pairs. **Decode change** excludes time to the first token. **Same digest** counts individual requests that generated an identical sequence of token IDs.

### Document processing

These single-stream tests generated 16 tokens per request. The primary metric is first-token latency. The document length includes the chat template.

| Input tokens | Mia, ms | Mia + Blood, ms | Change | Faster first token | Same digest |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 191.23 | 150.95 | -21.1% | 8/8 | 8/8 |
| 512 | 290.40 | 240.90 | -17.1% | 8/8 | 7/8 |
| 1,024 | 406.96 | 360.30 | -11.5% | 8/8 | 8/8 |
| 4,096 | 1158.59 | 1111.48 | -4.2% | 8/8 | 8/8 |

### Separate prompts

Each workload has five repetitions on fresh inputs. The generation tasks used 160 output tokens per request. The 512-token document used 16.

| Workload | Streams | Mia tok/s | Mia + Blood tok/s | Change | Wins | Decode change | First token, ms | Same digest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy prose | 1 | 64.98 | 68.96 | +0.3% | 3/5 | -1.1% | 150.0 → 119.7 | 2/5 |
| Greedy code | 4 | 156.70 | 168.20 | +7.5% | 5/5 | +6.2% | 228.3 → 170.0 | 4/20 |
| Greedy prose | 8 | 216.35 | 241.45 | +11.6% | 5/5 | +11.0% | 249.4 → 193.9 | 14/40 |
| Sampled prose | 8 | 192.40 | 224.00 | +15.5% | 5/5 | +15.1% | 248.3 → 194.6 | 0/40 |
| Document, 512 tokens | 1 | 34.99 | 39.18 | +12.1% | 5/5 | -0.9% | 291.5 → 241.6 | 5/5 |

The two sets together generated **36,592 scored tokens per executable**. The four answer probes tested addition, a capital city, letter reversal and Python list length. Both versions answered all four correctly with identical final-answer hashes. Full data are in [the release records](evidence/release/).

## What was measured

All full-model runs used one NVIDIA GB10 on the same Spark, NemoChonk-Nano-95B-A7B-Preview, MXFP8 GDP, trunk and language head, the model's MXFP4 experts, the existing PCA-256 sidecar, MTP depth 3, eight available slots and a maximum sequence length of 524,288. Vision remained loaded. The model files stayed in place. No draft was accepted without the regular engine verification.

The benchmark uses the engine's Unix socket. Input preparation, tokenization, model loading and HTTP handling are outside the stopwatch. The driver sends the exact same request bytes to both implementations, including prompt, temperature, seed and token limit. Requests in a batch start at a barrier. A batch's wall throughput counts every generated token from the earliest send until the last completion, including prompt processing. Decode-only throughput subtracts one token per request and starts at the first observed token in the batch. TTFT measures time to the first token. For several streams the batch TTFT is the median of individual TTFTs.

Every workload reports its two medians and the median **within-pair** percentage change. In general the median of ratios differs from the ratio of medians. A win is strictly higher throughput or strictly shorter latency as indicated. Every measured output reached its requested length and generation counters were checked. Warmups are excluded. The sample sizes are small, so the measured changes apply to these prompts and settings.

### Why there are several comparisons

1. The initial five-kernel integration was roughly tied with the production engine under temperature-1 sampling. A fixed seed did not guarantee the same stream of tokens.
2. The paired runner recompiled a private scheduler copy, separated the CUDA graph caches by arm and disabled cross-trial prefix reuse. It changed which arm went first on successive trials. It also repeated stock Mia on every single-stream input. The first version won seven of eight four-stream pairs by a median 1.1%, with a small single-stream loss.
3. Adding parallel grouping and MXFP4 W1 improved the paired eight-stream result from 224.38 to 257.45 tokens/s. This version won eight of eight pairs by a median 14.8%. It won 88 of 88 first-token comparisons. The 32 short document outputs matched exactly. On single-stream prose, the token digest matched in only one of eight comparisons both for Mia against Mia + Blood and for Mia against itself. On code it was zero of eight in both comparisons.
4. The release adds sparse W2 and the rounded output to a single Blood submission. The original stock service ran the full holdout and main panel first. The separate, ordinary Mia + Blood executable then ran both sets in that order, with no benchmark-mode hooks. They ran sequentially because the two resident models do not fit together. Each program had its own warmups, normal CUDA graph caching and normal prefix behavior. The counters recorded zero cached prompt tokens for all scored requests. These are distinct runs with fresh prompts. Time, thermal and clock variation could affect the sequential comparison.

### Correctness limits

Speculative acceptance, expert choices and subsequent tokens can differ. A faster completion with a different digest can include a different amount of work. The paired controls quantify this effect but cannot prove that every difference has the same cause. Final answers from the four small checks were tested against known answers. They are a smoke test and do not establish broad model quality or identical output distributions.

The kernel suite compares against compiled functions from the original objects, using deterministic synthetic tensors. The router tests include ties and negative bias. Activation tests include all 65,536 BF16 bit patterns. The matrix tests include a rotating set of weight buffers larger than the GPU's cache. Grouping checks associations after sorting because the reference scatter may reorder entries within each expert. The sparse projection tests compare independent K splits bit for bit, then allow 0.00003 absolute and 0.00001 relative tolerance for combined FP32 atomic sums. The integrated four-kernel test uses exactly representable contributions to check the final BF16 values after CUDA graph capture and replay.

### Isolated GPU results

The shipped PTX passed 610 recorded comparisons across 171 timed cases, plus 308 checks through the shared library and seven full expert-chain graph comparisons. The latter sets intentionally overlap some inputs. NVIDIA Compute Sanitizer reported no errors in memory, initialization and synchronization checks and no race hazards on the standalone example. Memory and synchronization checks also passed on the chained graph suite at 2, 4, 5, 8, 16, 17 and 32 rows.

An initial kernel run overlapped new traffic after the service was restored. The archived isolated timings were collected again, with the service idle and identical health counters before and after each suite. Each line below represents one configuration. Times are CUDA-event microseconds per launch or per sequence of launches for the rotating matrix test. Speedups use the median of paired ratios.

| Case | Mia, µs | Mia + Blood, µs | Speedup |
| --- | ---: | ---: | ---: |
| Top 10 of 512, four rows | 6.525 | 1.885 | 3.46× |
| Expert grouping, four mixed rows | 14.261 | 1.526 | 9.35× |
| Prefill W1, 128 experts with four rows each | 3,082.059 | 1,164.149 | 2.65× |
| Decode W1, 16 mixed rows | 948.320 | 661.184 | 1.43× |
| Sparse W2, four mixed rows at 16% density | 83.763 | 45.792 | 1.83× |
| Four rotating 3072 by 12288 MXFP8 projections, four rows | 710.752 | 630.549 | 1.12× |
| Vector activation, 50,331,648 values | 810.558 | 813.034 | 0.997× |

The large activation was effectively tied and slightly slower in this run. Several other shape candidates lost to stock and use the fallback dispatch. These per-operation ratios cannot be added or extrapolated to whole-model speedups. All timed configurations and individual samples are available under [GPU data](evidence/gpu/).

## Reproduction

The archived measurements can be verified without interrupting any service.

```sh
python3 tests/verify.py
python3 tests/summary.py evidence/gpu/*.jsonl
python3 tests/compare.py evidence/release/panel-stock.jsonl evidence/release/panel.jsonl
python3 tests/compare.py evidence/release/holdout-stock.jsonl evidence/release/experimental.jsonl
```

To collect a new comparison, use the build instructions in [README.md](README.md). These commands assume the existing Spark layout, the stock `mia-nano` user service, its socket in the user runtime directory, and a local HTTP health endpoint. The first two tests occupy the existing server. Only run them during an idle period.

```sh
make paired
py="$HOME/recipes/mia-nano/.venv/bin/python"
out=$(mktemp -d "$PWD/results/repeat-XXXXXXXX")
"$py" tests/holdout.py --checks "$out/holdout-answers.jsonl" > "$out/holdout-stock.jsonl"
"$py" tests/regular.py > "$out/panel-stock.jsonl"
```

**The next command temporarily stops the stock service.** Set `HEALTH_URL` to the HTTP health endpoint of your local stock service first. Only run it in an authorized maintenance window. It requires a fresh output directory, checks the artifact digests, rejects concurrent runs, and checks for activity before stopping Mia. These checks cannot prevent a new external request from arriving after the final check. The experimental socket stays separate. The exit handler stops the isolated process, starts the original service and checks its health. The transient systemd unit keeps this cleanup independent of an SSH connection.

```sh
systemd-run --user --collect --wait --working-directory="$PWD" \
    --setenv=ALLOW_IDLE_SWAP=yes --setenv=SUITE=holdout --setenv=HEALTH_URL="$HEALTH_URL" \
    --setenv=MIA="$MIA" --setenv=MODEL="$MODEL" \
    --property=TimeoutStopSec=30min \
    /bin/bash "$PWD/integration/window.sh" "$out/flow"
curl -fsS "$HEALTH_URL"
python3 tests/compare.py "$out/panel-stock.jsonl" "$out/flow/panel.jsonl"
python3 tests/compare.py "$out/holdout-stock.jsonl" "$out/flow/experimental.jsonl"
```

For the alternating experiment, the same runner accepts `--setenv=BF_PAIRED=1 --setenv=SUITE=expanded` in place of `--setenv=SUITE=holdout`, with a fresh destination. Then run `python3 tests/audit.py` on that destination. That mode compares both paths in the newly built version. The historical source revisions are recorded in [the evidence index](evidence/README.md).
