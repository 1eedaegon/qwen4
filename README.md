# Qwen4-35B-A3B on Jetson AGX Thor

## At a glance

One Jetson AGX Thor, one request at a time. Each request reads 512 tokens and generates 256 with speculative decoding off.

| Model | Weights | First token | Full reply | Output speed |
|---|---:|---:|---:|---:|
| Qwen4-35B-A3B NVFP4 | 46.88 GB | **157 ms** | **6.67 s** | **38.46 tok/s** |
| Qwen3.8 Flash Next FP4 Local | 102.19 GB | 382 ms | 11.99 s | 22.12 tok/s |

**Coding accuracy** on HumanEval+ was 144/164 (87.8%) for Qwen4 without drafting and 146/164 (89.0%) with DFlash2. Qwen3.8 with MTP3 scored 153/164 (93.3%). These are separate coding runs. For classification and image decisions see [decision-on-thor](https://github.com/1eedaegon/decision-on-thor).

## December 20, 2026

**This repository became public on December 20, 2026 (KST).** The first measurements come from [the December 7 comparison](https://github.com/1eedaegon/qwen3.8-vs-glm5.3/tree/b0a7e9c1782e8311910848a28fa342b4667fb556). See [CONTEXT.md](CONTEXT.md) for the setup and open questions.

### Same-runtime generation

On one Thor, Qwen4 generated **38.46 tok/s** at concurrency one and **115.73 tok/s** at concurrency four. Both checkpoints ran on the same patched SGLang image with speculation off. All 24 paired batches had identical input token IDs. Each request used 512 input tokens and generated 256.

| Model | C1 tok/s | C2 tok/s | C4 tok/s |
|---|---:|---:|---:|
| Qwen4-35B-A3B NVFP4 | 38.46 | 68.09 | 115.73 |
| Qwen3.8 Flash Next FP4 Local | 22.12 | 43.65 | 65.74 |

The [matched protocol, batch ranges and first-token times](docs/MATCHED.md) cover one start per model. These figures describe the two checkpoints in this configuration. The variable-length chat runs below use a different protocol.

The summary uses median time to first generated token and median end-to-end time for six single-request batches. Output speed divides total generated tokens by total batch time. Weight size sums the 11 Qwen4 or 21 Qwen3.8 safetensors files in decimal GB, excluding runtime buffers, caches and draft models. The optional DFlash2 weights add 0.79 GB.

### DFlash2 chat and tools

Qwen4 DFlash2 processed 131,072 input tokens on one Thor. The first token took 38.19 seconds and the full 128-token reply took 40.33 seconds. Tool Eval scored **86/100** across 88 scenarios, including 27/38 points on Hard Mode.

| sgbench setting | C1 tok/s | C2 tok/s | C4 tok/s | Completed replies |
|---|---:|---:|---:|---:|
| Server default | 72.83 | 114.31 | 186.45 | 23/70 |
| Thinking off, first run | 109.81 | 148.84 | 227.16 | 32/70 |
| Thinking off, fresh start | 83.68 | 139.14 | 226.60 | 32/70 |

The default run spent the entire output budget on reasoning in 32 requests. In each thinking-off run all 70 returned text, but 38 hit the cap. Each row used a separate server start. The same fixed probe varied across starts, so the speed difference cannot be attributed to thinking alone.

See [Thor results](docs/THOR-RESULTS.md) for llama-benchy, response times and restart variation, or [the protocol](docs/THOR-COMPARISON-PLAN.md) for settings and prompt sources.

## December 7, 2026

Qwen4 with DFlash2 finished the three local coding tasks in 28.17–29.61 seconds. Qwen3.8 took 38.52–38.93 seconds and solved seven more problems on HumanEval+.

| Configuration | 512 input | 4,096 input | 16,384 input | HumanEval+ | Generation time for 164 answers |
|---|---:|---:|---:|---:|---:|
| Qwen4 without drafting | 34.59 | 30.82 | 25.26 | 144/164 | 1,538.18 s |
| Qwen4 MTP | 41.82 | 37.20 | 26.88 | 141/164 | 956.59 s |
| Qwen4 DFlash2, block 8 | 88.51 | 52.18 | 31.79 | 146/164 | 473.54 s |
| Qwen3.8 MTP3 | 51.00 | 43.68 | 28.06 | 153/164 | 655.76 s |

The three input columns show end-to-end tokens per second, including the wait for the first token. Each request generated 256 tokens. The server context limit was 32,768 tokens. HumanEval+ used one attempt per problem with thinking disabled and a 2,048-token output cap.

![Latency and throughput by input length](docs/analysis-assets/20261207-qwen4/fixed.png)

- [Performance study](docs/QWEN4-BENCHMARK-RESULTS.md) and [test plan](docs/QWEN4-BENCHMARK-PLAN.md)
- [HumanEval+ results](docs/QWEN4-ACCURACY-RESULTS.md) and [scoring protocol](docs/QWEN4-ACCURACY-PLAN.md)

## Run the checks

From the repository root on Thor, run `nix develop --command python -m pytest -q --cov`. For a Python environment without Nix, use a virtual environment with Python 3.11 or later.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q --cov
```

Coverage measures the six benchmark and evaluation modules listed in [pyproject.toml](pyproject.toml). The tests use fixtures and require no model server.

## Measure an existing server

Start a compatible server separately. The example assumes Qwen4 with DFlash2 is already serving `qwen` on loopback and supports `/tokenize` and streaming `/v1/completions`. The variant label records your configuration. It does not change the server.

```sh
python -m thorbench.qwen4_bench \
  --url http://127.0.0.1:18284 --model qwen \
  --key-file "$HOME/.config/qwen4/api-key" \
  --variant qwen4-sglang-nvfp4-dflash2 \
  --mode fixed --out "runs/fixed-$(date -u +%Y%m%dT%H%M%SZ)"
```

Omit `--key-file` for a server without authentication. Coding tasks require the pinned Docker sandbox. The archived reports include commands from the original machine. Its launch scripts, weights, raw responses, credentials and EvalPlus environment are outside this repository.
