# Measurement records

These files contain hardware timings, synthetic request lengths, protocol hashes, GPU symbol checks and aggregate service health counters. No model weight files, live conversations, generated reasoning, or per-user logs are included.

| Directory | Revision | Description |
| --- | --- | --- |
| [initial](initial/) | `f0fad7a` kernel set | Original service and first integrated binary, sampling at temperature 1, separate processes |
| [paired-1](paired-1/) | `f0fad7a` | Five replacements in an instrumented engine, separate graph caches and cross-trial prefix reuse disabled |
| [paired-2](paired-2/) | `d648bc9` | Added expert grouping and W1, same alternating method and an expanded panel |
| [release](release/) | `7dd2a33` | Complete decode expert sequence, original service compared with the normal Mia + Blood executable, default cache behavior |
| [gpu](gpu/) | `7dd2a33` | On-device kernel comparisons plus the embedded ABI and chained expert checks |

In the two paired directories, A is the original kernel path, B selects Blood, and A2 repeats A. The execution order is in `sequence.jsonl`. The first line of each request log is a pre-test health record. Each later line represents a single timed batch. Warmup lines are retained and excluded from summaries. Times in each request are local monotonic timestamps in seconds, usable for intervals within that request.

In the release directory, `panel-stock.jsonl` and `panel.jsonl` are the main panel. `holdout-stock.jsonl` and `experimental.jsonl` are the separate five-repeat set. The answer checks compare short synthetic tasks and store only target answers and output hashes. The stock binary and object paths use the alias `MIA` in the engine checksum record. Raw GPU timing pairs are ordered as original and Blood, in microseconds, irrespective of launch order.

From the project root, `python3 tests/verify.py` validates the manifest, replays the analysis, checks the relationships among the test drivers, binary manifests and PTX, and verifies the chart. It requires no external packages or GPU.

The short revisions identify local experiment snapshots before publication. For public release we normalized the experimental program label in text logs and removed ephemeral socket lines. Timing JSONL, test drivers, token hashes and binary digests are unchanged. The packaged source uses the extracted framework. Rebuilds should reproduce the recorded PTX digest, while host binaries can differ.
