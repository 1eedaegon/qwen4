# Qwen4-35B-A3B on Thor, December 20, 2026

For a direct comparison with Qwen3.8, see the [same-runtime fixed-length run](MATCHED.md). The rest of this page covers separate DFlash2 experiments.

I ran Qwen4 NVFP4 with DFlash2 block 8 on one Jetson AGX Thor. The server had four request slots and a shared budget of 139,264 tokens. The [protocol](THOR-COMPARISON-PLAN.md) lists the settings and workload revisions. The [measurements](analysis-assets/20261220-thor.json) include individual timings for the restart and llama-benchy tests.

## Concurrent chat requests

| Server setting | Concurrent requests | Output tok/s | Completed | Hit output cap | No final text |
|---|---:|---:|---:|---:|---:|
| Default | 1 | 72.83 | 2/10 | 8 | 6 |
| Default | 2 | 114.31 | 7/20 | 13 | 9 |
| Default | 4 | 186.45 | 14/40 | 26 | 17 |
| Thinking off | 1 | 109.81 | 6/10 | 4 | 0 |
| Thinking off | 2 | 148.84 | 8/20 | 12 | 0 |
| Thinking off | 4 | 227.16 | 18/40 | 22 | 0 |
| Thinking off, repeat | 1 | 83.68 | 6/10 | 4 | 0 |
| Thinking off, repeat | 2 | 139.14 | 8/20 | 12 | 0 |
| Thinking off, repeat | 4 | 226.60 | 18/40 | 22 | 0 |

A completed request returned text and stopped before its output cap. Some truncated replies contained only reasoning. Those replies count toward throughput and appear in both of the last two columns. No grader checked the answers. C1 uses category-specific caps, and the prompt mix expands with concurrency.

[NemoClaw-Thor](https://github.com/pastoriomarco/NemoClaw-Thor/blob/a3b90206d48b566d868dc7d36a2d2cf95d038e5c/serving/docs/QWEN38-FLASH-NEXT-FP4-LOCAL-THOR.md) reports 64.5, 83.7 and 125.8 tok/s for Qwen3.8 R8b at C1, C2 and C4. The models, serving stacks and timing methods differ. The comparison shows which tests both systems ran.

The [repeat](analysis-assets/20261220-repeat.json) used a fourth fresh start, the same prompt file, two passes and the same caps. It produced 7,179, 7,094 and 13,870 output tokens respectively. C1 dropped from 109.81 to 83.68 tok/s while C4 changed by less than 1 tok/s. The two C1 runs alone differ by 24%. Comparing either run directly with R8b would conflate runtime, model and speculation effects.

## Exact input lengths

| Input tokens | Time to first token | Estimated decode tok/s | End-to-end tok/s |
|---:|---:|---:|---:|
| 32,768 | 7.10 s | 64.52 | 14.11 |
| 65,536 | 21.69 s | 60.45 | 5.38 |
| 131,072 | 38.19 s | 59.45 | 3.17 |

Each synthetic input ran once with zero cached tokens and 128 output tokens. At 131,072 tokens, the wait for the first token accounted for 38.19 of 40.33 seconds. This test checks whether the server can process a full input. Retrieval accuracy remains untested.

## llama-benchy 0.4.0

| Depth before pp2048 | Prefill tok/s | tg128 tok/s | Time to first token |
|---:|---:|---:|---:|
| 0 | 4,386 | 30.74 | 0.47 s |
| 32,768 | 4,532 | 45.68 | 7.69 s |
| 65,536 | 4,419 | 44.03 | 15.30 s |
| 131,072 | 4,201 | 48.56 | 31.69 s |

Each row averages three single-client runs on book text. The server processed the full depth and the added prompt each time. The streaming API rejected requests for per-token IDs. I disabled that option, used stream usage counts and excluded the rejected runs. Generation varied from 29.40 to 52.93 tok/s at depth 65,536.

## Tool Eval

| Scenarios | Pass | Partial | Fail | Points |
|---|---:|---:|---:|---:|
| All 88 | 71 | 10 | 7 | 152/176 |
| Hard Mode subset | 13 | 1 | 5 | 27/38 |

Tool Eval reported **86/100** in one run with thinking disabled. Five of the seven failures came from the 19 Hard Mode scenarios. The tests used simulated tools. The Qwen3.8 R8b reference reports 92 and 91 on the same benchmark revision.

## Independent starts

With 512 input and 256 output tokens, the median end-to-end rates were **47.80, 93.99 and 65.30 tok/s**. Their equal-weight mean was 69.03 tok/s. Each start had two warmups and three measured requests.

The default sgbench run used the first start and the first thinking-off run used the second. The fourth start returned **78.21 tok/s** on the fixed probe, with median first-token latency of 0.210 s. The original three-start mean above excludes this follow-up. The experiment cannot separate the effect of thinking from variation between starts.
