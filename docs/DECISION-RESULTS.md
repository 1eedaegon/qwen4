# Local decision models on Jetson AGX Thor

December 20, 2026 · one NVIDIA Jetson AGX Thor · one question at a time · no hosted inference

**Qwen4 NVFP4 answered 200 of 231 public items correctly.** It led the five tested configurations by 18 answers over Jez-large. Intern-Decision-0.8B had the lowest median latency at 56.2 ms. All five got every easy item right. These results measure fixed-option decisions. For chat throughput see the [separate DFlash2 repeat](THOR-RESULTS.md).

## Public text items

Each model received the same state, question and candidate descriptions. The renderers format options differently. A correct decision picks the gold label, including the exact level for a rating. All 231 items count equally. The times include preprocessing and scoring after one excluded warm-up.

| Model | Easy | Original | Hard | Total | Accuracy | Median ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B NVFP4 | 48/48 | 69/72 | 83/111 | 200/231 | 86.58% | 145.7 | 650.0 |
| Jez-large-1.0.0 (Gemma 4 E4B) | 48/48 | 70/72 | 64/111 | 182/231 | 78.79% | 175.7 | 1936.3 |
| Kev-4B | 48/48 | 67/72 | 57/111 | 172/231 | 74.46% | 180.8 | 1375.4 |
| Intern-Decision-0.8B | 48/48 | 58/72 | 63/111 | 169/231 | 73.16% | 56.2 | 456.2 |
| Luddite Phi-4-mini | 48/48 | 62/72 | 51/111 | 161/231 | 69.70% | 79.9 | 510.0 |

### Correct answers by question type

| Model | Choice | Yes/no | Rating |
|---|---:|---:|---:|
| Qwen4-35B-A3B NVFP4 | 121/139 | 64/74 | 15/18 |
| Jez-large-1.0.0 (Gemma 4 E4B) | 110/139 | 58/74 | 14/18 |
| Kev-4B | 107/139 | 51/74 | 14/18 |
| Intern-Decision-0.8B | 103/139 | 52/74 | 14/18 |
| Luddite Phi-4-mini | 99/139 | 50/74 | 12/18 |

[Per-item hits and wall times](analysis-assets/20261220-text.csv) follow the file order in the [public JevBench snapshot](https://github.com/fstandhartinger/jevbench/tree/609a664e81f46e03731600bd7bd9f1b7a61257c5/datasets/public). Rows 1–48 are easy, 49–120 original and 121–231 hard. There are 139 choices, 74 yes/no questions and 18 ratings. The data are public and may have appeared in training. Each CSV column ending in `_correct` records 1 for a hit and 0 for a miss. The column prefixes `q4`, `kev`, `intern`, `phi` and `jez` identify the five models. This single run does not measure probability calibration.

Qwen4 got 36 items right that Kev missed. Kev got eight right that Qwen4 missed. Both missed 23. Qwen4's lead was largest on hard items, where it got 26 more answers right.

The Qwen4 timer includes a loopback HTTP request. The other models ran in process with a separate local model service resident again. The runs used different runtimes, precision and background loads. Compare latency as observed for each configuration. Kev and Intern-Decision used PyTorch fallbacks for causal convolution and gated delta updates. Optimized kernels could change their timing.

## What the Qwen4 result measures

[Novyn's decision head](https://huggingface.co/novyn/Qwen4-35B-A3B-Decision-Model/tree/9f47c59895bd247ca46c11e4d66fb43c5a17c075) copies rows from Qwen4's output layer. The first ten rows correspond to digits. All public items had two to six options, so the Thor run could use the native logits for those digits. Novyn reports 202/231 with a BF16 backbone and FP32 head in its [evaluation record](https://huggingface.co/novyn/Qwen4-35B-A3B-Decision-Model/blob/9f47c59895bd247ca46c11e4d66fb43c5a17c075/evaluation.json). The two runs differ in precision, tokenizer path and inference engine. The two-answer gap cannot be attributed to quantization alone.

[Cloudflare Clef-2](https://huggingface.co/Cloudflare/clef-2/tree/0fe0dd34811ce7402715d7f37ea48ae3147394df) also uses Qwen4-35B-A3B. Its release includes a vision encoder and a trained joint head that scores multiple typed questions over text, JSON, images or video. The Thor run above used the text-only server. It did not load Clef-2.

## Image ablation

Adding the image raised Intern-Decision-0.8B's accuracy by **33 percentage points**. With only the description, it picked the first option, left, every time. With the photo it corrected 79 right-side items and missed 13 left-side items it had previously answered correctly.

| Input | Correct | Accuracy | Left targets | Right targets | Median ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| Description and photo | 172/200 | 86.00% | 93/106 | 79/94 | 114.7 | 133.0 |
| Description alone | 106/200 | 53.00% | 106/106 | 0/94 | 46.5 | 47.8 |

We used all 200 COCO photos in the [public ImageJev box data](https://github.com/fstandhartinger/jevbench/tree/609a664e81f46e03731600bd7bd9f1b7a61257c5/datasets/imagejev-box-v0.1), checked each image against its supplied SHA-256 and kept the original order. [Individual outcomes](analysis-assets/20261220-image.csv) use the source groups. This adaptation measures left/right localization. It does not score bounding-box overlap or reproduce the ImageJevBench leaderboard.

For each row the state contained only the target description from `instructions`. The question was “Which half of the photo contains the center of the bounding box for the target?” The options were “Left half” and “Right half” in that order. A box counted as left if its normalized left and right coordinates summed to less than one. We ran the full set with the image and then repeated the same prompts without it. No coordinates or category metadata entered the prompt.

## Other public results

These published figures use different samples and metrics. They are separate from the Thor accuracy and latency measurements.

* [JevBench v1.8.47](https://benchmarkheaven.com/jev-models) lists capability scores of 79.6 for Decisio v0.8.0 on Gemma 4 31B, 78.9 for Kev-27B, 73.9 for Clef-2 and 61.5 for Kev-9B v2. Capability averages intelligence and calibration. The board combines measurement rounds and converts newer scores to its reference scale.
* [ImageJevBench v0.3.0](https://benchmarkheaven.com/image-jev-bench) reports image capability of 68.0 for Imajev-4B, 66.2 for H2O-Lightning-4B v1.4.1 and 58.1 for the original Clef. The last score belongs to the older model.
* [Pinkmeme's GPT-OSS-20B decision model](https://huggingface.co/pinkmeme/gpt-oss-20b-decision/blob/36f0cbb309e1327b8472b729e401cff91a280119/reports/phase5b_g1_and_soup_eval.md) uses OpenAI's open weights. Its authors report 75.64% on 2,352 OpenDecisions slots and 89.27% on 1,938 JevBench slots across three seeds. We did not run that checkpoint locally. Its JevBench denominator differs from the 231 items above.

## Reproduction notes

Use the pinned datasets above, one question named `answer` per request and no gold fields. Preserve the dataset's label order when building the choice dictionary. Use no/yes for the false/true criteria and zero-based indices for ordered levels. Take the highest score within each option set, breaking ties by lexicographically smallest label. Repeat the first item as a warm-up before timing each workload. Report the median and the nearest-rank 95th percentile of elapsed milliseconds.

* **Qwen4** used the [DFlash2 server settings](THOR-COMPARISON-PLAN.md) on the fourth start after sgbench. Use the system message and numbered JSON layout from [Novyn's renderer](https://huggingface.co/novyn/Qwen4-35B-A3B-Decision-Model/blob/9f47c59895bd247ca46c11e4d66fb43c5a17c075/decision_head.py). Render with Qwen4ChatEncoder, reasoning off, a generation prompt and the checkpoint's compatibility tokenizer. Append the prefix `{"label": "`. Request one token from SGLang's `/generate` with temperature zero, `return_logprob` enabled and `token_ids_logprob` set to `list(range(15, 15 + n))` for n options. Check for a finite log probability per option. Rank those values directly.
* **[Kev-4B](https://huggingface.co/jaredpalmer/kev-4b/tree/6cfce5c2fa4b4bd64026336ab649c5ca78857d52)** used the v1.0 adapter, Qwen3.5-4B-Base at `1001bb4` and the [Kev model code](https://github.com/jaredpalmer/kev/blob/2074cc44256200bb37540103fa4572901faa10f3/kev/model.py). Convert with `to_record`, use strict `admit` and call `model.probs` with BF16, SDPA, no fused layers or CUDA graphs.
* **[Intern-Decision-0.8B](https://huggingface.co/internlm/Intern-Decision-0.8B/tree/42457fafd13d10d0b0d9be46cb30a23caa409994)** used the bundled `DecisionEngine.predict` with BF16 and SDPA for both text and photos. The container used PyTorch 2.14.1 and Transformers 5.19.0.
* **[Luddite Decisions](https://huggingface.co/TechLuddite/Luddite-Decisions-Phi-4-mini/tree/916836425c00fe41c1ea0140de19be6eb8c83920)** is a community fine-tune of Microsoft's Phi-4-mini-instruct. Use its BF16 letter scorer with option descriptions in label order and temperature 1.1. Raise the input limit to 8,192 and check that every prompt fits.
* **[Jez-large-1.0.0](https://huggingface.co/pragmaticfrontier/jez-large-1.0.0/tree/c6f511cf031cdcf8119fd67954e2fcbc6d3f2dbf)** is a community fine-tune of Google's Gemma 4 E4B. Use the [Torch backend](https://github.com/pragmaticfrontier/jez/tree/bf7c158169e5ff1db75a4b3ef3e1161cd5f50e91/jez) with BF16, SDPA, no shared state and the checkpoint calibration file. The default decider averages log probabilities over the original and reversed orders.

Kev, Luddite and Jez used PyTorch 2.9.0 and Transformers 5.21.1.
