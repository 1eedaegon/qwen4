# Qwen4 on Jetson AGX Thor

This follow-up uses the workloads in [NemoClaw-Thor’s Qwen3.8 study](https://github.com/pastoriomarco/NemoClaw-Thor/blob/a3b90206d48b566d868dc7d36a2d2cf95d038e5c/serving/docs/QWEN38-FLASH-NEXT-FP4-LOCAL-THOR.md). The model, server settings and timing clients differ, so these measurements cannot isolate a speedup over that system.

## Server

Start with the DFlash2 arguments, environment, image and model revisions in [the December 7 settings](analysis-assets/20261207-qwen4/settings.json). Keep block size 8, BF16 KV, 8,192-token prefill chunks and radix caching disabled. Change five arguments.

| Argument | Value |
|---|---:|
| `--context-length` | 139264 |
| `--max-total-tokens` | 139264 |
| `--max-running-requests` | 4 |
| `--max-mamba-cache-size` | 8 |
| `--cuda-graph-max-bs-decode` | 4 |

The extra space above 131,072 accommodates prompt formatting and generation. The concurrent requests use short prompts and share the total token budget.

## Workloads

1. For each of three fresh server processes, use [the fixed probe](../thorbench/qwen4_bench.py) at 512 input and 256 output tokens. Use seeds and salts from the December run. Discard two warmups and take the median end-to-end rate of three trials. Give each start equal weight.
2. Call [forum](../thorbench/aligned_bench.py) with [sgbench prompts](https://github.com/azampatti/GB10-3.8-Flash-Next/tree/2dee9f3ba6ef00d5b46411ba5cb1fae047d77015), temperature zero and two passes at each concurrency. Use the first C prompts in each pool and C independent HTTP connections. Run the server default on start 1 and set `enable_thinking=false` on start 2. At C1 the Q&A, Code, JSON, Math and LongCode caps are 256, 512, 1,024, 64 and 2,048. At C2 and C4 each request gets 512. Divide all generated tokens, including reasoning, by the sum of ten batch durations. Score completion separately from correctness.
3. On start 1, concatenate distinct 8,192-token blocks from [prompt_tokens](../thorbench/aligned_suite.py) with salts `long-{K}-{j}`, where K is 32, 64 or 128 and j starts at zero. Use the completions endpoint with temperature zero, seed 20261104 and EOS ignored. Verify exact API usage and zero cached tokens. Measure one request per length. Estimate decode rate from 127 tokens divided by the time from the first to last streamed text chunk. Speculative decoding can send several tokens together.
4. Run [llama-benchy](https://pypi.org/project/llama-benchy/0.4.0/) on start 1 using the model tokenizer and default book corpus. Use `--pp 2048 --tg 128 --exact-tg --depth 0 32768 65536 131072 --runs 3 --concurrency 1 --no-cache` and `--extra-body 'return_token_ids=false,chat_template_kwargs={"enable_thinking":false}'`. Check for rejected requests even on a successful process exit.
5. Run [Tool Eval](https://github.com/SeraphimSerapis/tool-eval-bench/tree/6be685f0e6b9e0df05ed024848cf7fe1eca48752) on start 1 with simulated tools. Use `run --model qwen --backend sglang --format openai --no-probe-engine --no-think --hardmode --temperature 0 --seed 42 --timeout 300`. Require all 88 scenario outcomes.

The [sgbench parser](../thorbench/sgbench.py) reads the shell script as data. The script used here has SHA-256 `5328e80dd3f8a7115b8732ce313a93faf3078438949085e3b086a83c183d9eaa`.
