# Target-only generation on Jetson AGX Thor

This test asks how many tokens two locally available checkpoints can generate under one serving configuration. The [December 20 chat runs](THOR-RESULTS.md) used speculation and variable output lengths. The published NemoClaw numbers used vLLM. Neither series enters this comparison.

## December 20, 2026

Qwen4 delivered 1.74×, 1.56× and 1.76× the aggregate throughput of Qwen3.8 at concurrency one, two and four respectively. Each checkpoint completed 42 timed requests and 14 warm-ups. SHA-256 hashes of the ordered input token IDs match across all 24 paired batches, including warm-ups. Every request reported zero cached tokens. We ran Qwen3.8 first and Qwen4 second, with one measured server start each.

| Checkpoint | Concurrent requests | Aggregate tok/s | Batch range tok/s | Median first token ms | p95 first token ms |
|---|---:|---:|---:|---:|---:|
| Qwen3.8 | 1 | 22.12 | 21.00–24.44 | 382.3 | 390.1 |
| Qwen4 | 1 | 38.46 | 38.38–38.60 | 156.8 | 159.3 |
| Qwen3.8 | 2 | 43.65 | 43.40–44.27 | 540.3 | 583.5 |
| Qwen4 | 2 | 68.09 | 67.63–68.88 | 297.7 | 308.4 |
| Qwen3.8 | 4 | 65.74 | 65.43–66.32 | 928.7 | 1,155.5 |
| Qwen4 | 4 | 115.73 | 114.49–117.14 | 497.4 | 598.2 |

[Qwen3.8 observations](analysis-assets/matched/q38.jsonl) and [Qwen4 observations](analysis-assets/matched/q4.jsonl) include all batches. Exclude rows with `warmup` set. For each concurrency C divide `6 × C × 256` by the sum of the six `wall` values. For p95 sort the individual `ttft_generation_s` observations and take rank `ceil(0.95 × 6 × C)`. The C1 p95 is the maximum of only six requests.

A preliminary Qwen3.8 launch with FlashInfer autotuning enabled crossed a 5 GiB memory guard before any measured request. Both final launches used autotuning off, a smaller context and a 4 GiB guard. We cleared the driver's cached allocations before each start. No OOM kill occurred.

## Server

Both launches used the same SGLang image by digest, the same seven overlaid source files, 120 W mode, BF16 KV and Mamba state, Triton attention, FlashInfer CUTLASS, pinned PLE offload, four request slots, a context limit of 1,024 and a shared 4,096-token pool. Both disabled FlashInfer autotuning, radix caching, prefill graphs and speculative decoding. Decode graphs covered batches through four. The checkpoints retain different architectures, precision mixes and tokenizers.

* Download [RadixArk Qwen4 NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/7d83fac3c8f038eebf69d6373e332853fb5001a7) and mount its source directory read-only at `/target`.
* For [NVIDIA Qwen3.8 Flash Next FP4 Local](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local/tree/b9ce18a6887e18c089fdea8509a33e63429a3300) use the [text checkpoint preparation](https://github.com/1eedaegon/qwen3.8-vs-glm5.3/blob/b0a7e9c1782e8311910848a28fa342b4667fb556/thorbench/container_bootstrap.py). Mount its parent at `/target` to preserve links from `text` into `source`. The generated config and tensor index SHA-256 values are `7fa24d037ab557823f5a65f4e5d9034305053340626f0e8f04459110a17f46a9` and `6f58461833ac2d5de7dbebc8836d36463bade563f824961f01acffe5ebf26ab8`.

See [launch.json](analysis-assets/matched/launch.json) for the exact image, environment, arguments and overlaid file hashes. Apply [the compatibility patch](analysis-assets/matched/sglang.patch) with `patch -p1` at the image's `/sgl-workspace/sglang` root or mount the resulting files there read-only. This ports the [Round 7 loader and deferred CUTLASS scale allocation](https://github.com/1eedaegon/qwen3.8-vs-glm5.3/tree/b0a7e9c1782e8311910848a28fa342b4667fb556/runs/round7-20261109-radixark/runtime) to the newer [SGLang](https://github.com/sgl-project/sglang) tree. Qwen3.8 needs support for its compressed scales and packed PLE. Use this patch only for this target-only experiment.

Run one server at a time with the NVIDIA container runtime, host IPC and host networking. Use the launch environment, a writable cache volume at `/root/.cache` and `python3 -m sglang.launch_server` followed by the selected argv. Mount a private one-line `server.yaml` containing the api-key field at `/bench.yaml` read-only. Keep it outside the checkout. Wait for loopback health and run `python -m thorbench.matched q38 > q38.jsonl` or `python -m thorbench.matched q4 > q4.jsonl` from the directory containing that file, with this package on PYTHONPATH.

## Client

The [client](../thorbench/matched.py) sends concurrent streaming requests to the local completions endpoint. It tokenizes the same seeded synthetic records through each server before timing, takes the first 512 tokens and requests exactly 256 more with temperature zero and EOS ignored. It checks server-reported usage, a length finish, complete streams and zero cached tokens. Request bodies and generated text stay out of the results.

Each concurrency level runs two excluded warm-up batches followed by six measured batches. Batch time runs from concurrent dispatch through the last stream closing. Throughput divides all measured output tokens by the sum of batch wall times. Median first-token latency uses individual streams. Batches share one model start, so the range across batches cannot estimate variability across restarts. This synthetic test measures generation speed only.
