# Qwen4 experiment notes

## December 20

The [matched experiment](docs/MATCHED.md) runs both target models on the same SGLang image with identical input token IDs and without speculative decoding.

The repository became public on December 20 in Korea. The [thinking-off repeat](docs/analysis-assets/20261220-repeat.json) used a fourth Qwen4 DFlash2 start. The [decision model comparison](https://github.com/1eedaegon/decision-on-thor) has its own repository.

The [Thor follow-up](docs/THOR-RESULTS.md) covers concurrent chat, exact inputs through 131,072 tokens, llama-benchy, Tool Eval and three fresh starts of Qwen4 DFlash2. The [protocol](docs/THOR-COMPARISON-PLAN.md) records how to change the December 7 launch arguments. Only the fixed 512-input, 256-output probe ran on all three starts. Each thinking setting ran on a separate start, so timing differences between them can include startup variation.

## December 7

The [original settings](docs/analysis-assets/20261207-qwen4/settings.json) specify the weights, image and arguments. Replace path placeholders before launching. The servers handled one text request at a time with a 32,768-token context, BF16 KV and Mamba state, and prefix and radix caching disabled.

Each start included two warmups and three measurements at each of 512, 4,096 and 16,384 input tokens with 256 generated tokens. Qwen4 MTP ran once. Qwen4 without drafting, Qwen4 DFlash2 and Qwen3.8 MTP3 each ran twice. That gave 42 warmups and 63 measurements. Each start contributed equally to the reported results.

At 16,384 tokens the first token arrived after 3.47 s with DFlash2 and 5.50 s with Qwen3.8. The respective estimated decode rates were 55.95 and 68.54 tok/s. A shorter wait can outweigh slower generation on short replies.

## Open questions

- Repeat Qwen4 MTP to match the other December 7 configurations. Keep the launch arguments, input hashes, first-token times, elapsed times and output hashes for each start.
- With identical inputs and seeds, output hashes matched across starts in zero of nine pairs for both Qwen4 without drafting and DFlash2. Qwen3.8 matched in three pairs. The cause remains unknown.
- Before rescoring HumanEval+, check the dataset hash and run all 164 reference solutions under Python 3.11. The [scoring notes](docs/QWEN4-ACCURACY-RESULTS.md) describe the numerical difference on problem 32 under Python 3.12.

## December 7 files

| Data | Files |
|---|---|
| Performance | [comparison.json](docs/analysis-assets/20261207-qwen4/comparison.json), [validation.json](docs/analysis-assets/20261207-qwen4/validation.json) |
| Accuracy | [summary.json](docs/analysis-assets/20261207-qwen4-accuracy/summary.json), [validation.json](docs/analysis-assets/20261207-qwen4-accuracy/validation.json) |
| Benchmark and report | [qwen4_bench.py](thorbench/qwen4_bench.py), [qwen4_report.py](thorbench/qwen4_report.py) |
| Generation and scoring | [accuracy_generate.py](thorbench/accuracy_generate.py), [public_code_eval.py](thorbench/public_code_eval.py), [accuracy_report.py](thorbench/accuracy_report.py) |
| Fixed coding tasks | [Round 5 harness](runs/round5-20261108-independent/coding-agent/coding_agent) |

The archived reports refer to local run directories. Use a new directory for each experiment and keep raw responses outside Git. Reviewed summaries go under `docs/analysis-assets/`.
