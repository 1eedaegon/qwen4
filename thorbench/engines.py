"""vLLM / SGLang in pinned containers, measured with the same protocol as llama.cpp.

Prompts are exact token IDs from the checkpoint's tokenizer.json, sent to the
OpenAI-compatible /v1/completions; token counts come from the server's usage.
Each engine is probed on this Thor first (CUDA arch, versions); the probe result
is stored as engine.json next to the stage and becomes per-run factors.
"""
import asyncio
import hashlib
import json
import sys
import time
from pathlib import Path

import httpx

from .client import events, synthetic_text
from .config import GIB
from .metrics import summarize

# Pinned tags (resolved to image IDs at pull time and recorded per run).
# NemoClaw-Thor (pastoriomarco/NemoClaw-Thor serving/docker/NOTES.md): these CUTLASS
# FP8/INT8 kernels trigger an SM110 Xid 43 GPU crash; every vLLM engine disables them.
SM110_SAFE = ["VLLM_DISABLED_KERNELS=CutlassFP8ScaledMMLinearKernel,CutlassInt8ScaledMMLinearKernel,"
              "CutlassFp8BlockScaledMMKernel"]
# NemoClaw-Thor Qwen3.8-Flash-Next fast-v3 recipe (pinned dd07dcc, start-qwen38-flash-next-fast.sh).
NEMOCLAW_SPLIT_OPS = ('["vllm::unified_attention_with_output","vllm::unified_mla_attention_with_output",'
                      '"vllm::mamba_mixer2","vllm::mamba_mixer","vllm::short_conv",'
                      '"vllm::qwen3_8_flash_next_ple_short_conv","vllm::qwen3_8_flash_next_qsa_with_output",'
                      '"vllm::linear_attention","vllm::qwen_gdn_attention_core",'
                      '"vllm::qwen_gdn_attention_core_fused_norm_packed","vllm::sparse_attn_indexer",'
                      '"vllm::ple_mmap_lookup"]')
NEMOCLAW_ENV = ["HF_HUB_OFFLINE=1", "VLLM_DISABLE_COMPILE_CACHE=1", "VLLM_USE_AOT_COMPILE=1",
                "CUTE_DSL_ARCH=sm_110a", "TORCH_CUDA_ARCH_LIST=11.0a", "VLLM_PLE_MMAP=1",
                "VLLM_PLE_MMAP_WORKERS=14", "VLLM_PLE_MMAP_PREWARM=0", "VLLM_PLE_MMAP_MADV_RANDOM=1",
                "VLLM_PLE_MMAP_FAST_ROWS=0", "VLLM_PLE_MMAP_PREFETCH=1", "VLLM_PLE_MMAP_PREFETCH_MIN_ROWS=512",
                "VLLM_QSA_DET_TOPK=1", "VLLM_QSA_DET_LIB=/opt/llm/kernel-det/_C_det.so", "VLLM_QSA_EXACT_TOPK=0",
                "VLLM_USE_FLASHINFER_SAMPLER=1", "VLLM_GDN_DECODE_KERNEL=cuda",
                "VLLM_MTP_DRAFT_VOCAB=/opt/llm/draft_vocab_code_47149.npy"]
NEMOCLAW_ARGS = ["--load-format", "safetensors", "--enable-prefix-caching", "--enable-chunked-prefill",
                 "--max-num-batched-tokens", "8192", "-cc.cudagraph_mode=PIECEWISE",
                 f"-cc.splitting_ops={NEMOCLAW_SPLIT_OPS}", "--no-enable-flashinfer-autotune",
                 "--moe-backend", "flashinfer_cutlass", "--mamba-ssm-cache-dtype", "bfloat16"]
ENGINES = {
    "vllm": {"image": "vllm/vllm-openai:nightly-dev-arm64-cu130-3af35c1", "kind": "vllm", "env": SM110_SAFE},
    # Local image built by NemoClaw-Thor's pinned build script (no registry pull).
    "vllm-nemoclaw": {"image": "nemoclaw-thor/qwen38-flash-next-vllm:sm110-fast-v3", "kind": "vllm",
                      "local": True, "env": SM110_SAFE + NEMOCLAW_ENV, "args": NEMOCLAW_ARGS},
    # Community build that NVIDIA's FP4-Local card prescribes for DGX Spark; PLE on disk.
    # CuTe DSL kernels are JIT-compiled, so they are pointed at Thor (sm_110a).
    "vllm-b12x": {"image": "eugr/spark-vllm-b12x:nightly-20261102", "kind": "vllm",
                  "env": SM110_SAFE + ["VLLM_PLE_TABLE_MEMORY=disk", "B12X_DISK_BACKEND=io_uring", "CUTE_DSL_ARCH=sm_110a",
                          "SAFETENSORS_FAST_GPU=1", "VLLM_WORKER_MULTIPROC_METHOD=spawn",
                          "VLLM_SSM_CONV_STATE_LAYOUT=DS", "VLLM_USE_V2_MODEL_RUNNER=1",
                          "B12X_POLICY_MODE=auto"]},
    "sglang": {"image": "lmsysorg/sglang:nightly-dev-cu13-20261103-797af717", "kind": "sglang", "env": []},
}
PROBE = ("import json,torch;d=torch.cuda.get_device_properties(0);x=torch.ones(1024,device='cuda')*2;"
         "torch.cuda.synchronize();out={'torch':torch.__version__,'cuda':torch.version.cuda,"
         "'capability':list(torch.cuda.get_device_capability()),'arch_list':torch.cuda.get_arch_list(),"
         "'kernel_ok':float(x.sum())==2048.0,'name':d.name}\n"
         "for m in ('vllm','sglang','flashinfer'):\n"
         "  try:\n    out[m]=__import__(m).__version__\n  except Exception as e:\n    out[m]=None\n"
         "print('PROBE '+json.dumps(out))")
ENGINE_OPTIONS = {"baseline": {}, "kv-fp8": {"kv": "fp8"}, "mtp3": {"mtp": 3}}
# NemoClaw recipe default first, then one factor changed at a time.
# Tuning around the recipe: only the MTP draft length changes (acceptance was 3.3-3.6 of 4).
# mtp5 verified unsupported in this build (2026-11-06): engine init asserts
# "QSA ring capacity 12 must divide the attention block size 848" (deterministic, all 3 tries).
NEMOCLAW_TUNING = {f"recipe-mtp{n}": {"mtp": n, "artifact": "fp8hybrid"} for n in (2, 4)}
# vLLM pads a verify batch of mtp+1 tokens up to the next captured CUDA graph size
# ([1,2,4,8] by default): mtp2 (3 tokens) runs as 4, mtp4 (5 tokens) as 8. Hypothesis
# from the tuning runs (mtp2 and mtp3 have the same step time, mtp4 jumps); these cases
# capture the exact verify size to test it.
NEMOCLAW_CUDAGRAPH = {
    "recipe-mtp2-cg3": {"mtp": 2, "artifact": "fp8hybrid", "server_args": ["-cc.cudagraph_capture_sizes=[1,2,3,4]"]},
    "recipe-mtp4-cg5": {"mtp": 4, "artifact": "fp8hybrid", "server_args": ["-cc.cudagraph_capture_sizes=[1,2,4,5,8]"]},
}
# Step-cost study: same prompts per repeat, per-request spec counters (step_ms, accept_len).
# Replaces comparing e2e alone, which content-dependent acceptance makes too noisy at 3 requests.
NEMOCLAW_STEP_STUDY = {
    "recipe-mtp0": {"mtp": 0, "artifact": "fp8hybrid"},
    "recipe-mtp2": {"mtp": 2, "artifact": "fp8hybrid"},
    "recipe": {"mtp": 3, "artifact": "fp8hybrid"},
    "recipe-mtp4": {"mtp": 4, "artifact": "fp8hybrid"},
    **NEMOCLAW_CUDAGRAPH,
}
NEMOCLAW_OPTIONS = {"recipe": {"mtp": 3, "artifact": "fp8hybrid"},
                    "recipe-mtp0": {"mtp": 0, "artifact": "fp8hybrid"},
                    "original-mtp3": {"mtp": 3, "artifact": "original"}}


def launcher(image, store, cache, env=(), entrypoint=None):
    command = [sys.executable, "-m", "thorbench.containers", "--image", image, "--store", str(store),
               "--engine", "--cache", str(cache)]
    for pair in env:
        command += ["--env", pair]
    return command + (["--entrypoint", entrypoint] if entrypoint else []) + ["--"]


def engine_cases(engine, model, artifact, prefix, resident_gib, options=None):
    base = {"model": model, "artifact": artifact, "engine": engine, "kv": "auto", "mtp": 0,
            "resident_gib": resident_gib}
    options = options or (NEMOCLAW_OPTIONS if engine == "vllm-nemoclaw" else ENGINE_OPTIONS)
    return [{**base, **changes, "id": f"{prefix}-{engine}-{name}"} for name, changes in options.items()]


def checkpoint_files(path):
    root = Path(path).resolve()
    if not (root / "config.json").is_file() or not (root / "tokenizer.json").is_file():
        raise ValueError(f"missing config.json/tokenizer.json in {path}")
    indexes = sorted(root.glob("*.safetensors.index.json"))
    if len(indexes) > 1:
        raise ValueError(f"multiple safetensors indexes in {path}")
    names = index_shard_names(indexes[0]) if indexes else [p.name for p in root.glob("*.safetensors")]
    if not names:
        raise ValueError(f"no safetensors in {path}")
    return [checkpoint_shard(root, name) for name in sorted(set(names))]


def index_shard_names(index):
    try:
        data = json.loads(index.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"unreadable safetensors index {index}: {exc}") from exc
    mapping = data.get("weight_map") if isinstance(data, dict) else None
    if not isinstance(mapping, dict) or not mapping or not all(
        isinstance(name, str) and name for name in mapping.values()
    ):
        raise ValueError(f"invalid weight_map in safetensors index {index}")
    return list(mapping.values())


def checkpoint_shard(root, name):
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts or relative.suffix != ".safetensors":
        raise ValueError(f"unsafe checkpoint shard path: {name}")
    shard = root / relative
    target = shard.resolve()
    # Hub snapshots legitimately link to the same repository's blobs directory.
    # Permit that specific cache layout, never arbitrary external symlinks.
    blobs = root.parent.parent / "blobs"
    hub_blob = root.parent.name == "snapshots" and target.is_relative_to(blobs)
    if not target.is_relative_to(root) and not hub_blob:
        raise ValueError(f"unsafe checkpoint shard target: {name}")
    if not shard.is_file():
        raise ValueError(f"missing checkpoint shard: {name}")
    if shard.stat().st_size == 0:
        raise ValueError(f"empty checkpoint shard: {name}")
    return shard


def preflight(case, path, available, reserve_gib):
    try:
        shards = checkpoint_files(path)
    except (OSError, ValueError) as exc:
        return str(exc)
    resident = case.get("resident_gib") or sum(p.stat().st_size for p in shards) / GIB
    if (resident + reserve_gib) * GIB > available:
        return f"memory gate: resident+reserve={resident + reserve_gib:.1f} GiB > available={available / GIB:.1f} GiB"
    return None


def memory_only(case, available, reserve_gib):
    needed = (case["resident_gib"] + reserve_gib) * GIB
    return None if needed <= available else (
        f"memory gate: resident+reserve={needed / GIB:.1f} GiB > available={available / GIB:.1f} GiB")


def memory_fraction(available, total, margin_gib=12, ceiling=0.85, floor=0.3):
    """Fraction of total GPU memory the engine may claim, leaving margin_gib of the
    memory that is actually available on this unified-memory board."""
    return round(max(floor, min(ceiling, (available - margin_gib * GIB) / total)), 3)


def command(spec, case, path, port, context, concurrency, fraction, store, cache):
    model = case["model"]
    if spec["kind"] == "shell":  # Runtime started by its own script/CLI (Edge-LLM, Strata).
        script = spec["serve"].format(path=path, port=port, context=context, model=model)
        return launcher(spec["image"], store, cache, spec.get("env", []), entrypoint="bash") + ["-lc", script]
    if spec["kind"] == "vllm":
        args = ["serve", path, "--served-model-name", model, "--host", "127.0.0.1", "--port", str(port),
                "--max-model-len", str(context), "--max-num-seqs", str(concurrency),
                "--gpu-memory-utilization", str(fraction), "--kv-cache-dtype", case["kv"],
                "--trust-remote-code"] + list(spec.get("args", []))
        if case["mtp"]:
            args += ["--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": case["mtp"]})]
        args += list(case.get("server_args", []))  # Per-case engine flags (recorded in launch.json).
        env = list(spec["env"])
        if case.get("artifact") == "fp8hybrid":  # Recipe: blockwise-FP8 dense side layers, no DeepGEMM on SM110.
            env += ["VLLM_FP8_HYBRID=1", "VLLM_USE_DEEP_GEMM=0"]
        return launcher(spec["image"], store, cache, env, entrypoint="vllm") + args
    args = ["-m", "sglang.launch_server", "--model-path", path, "--served-model-name", model,
            "--host", "127.0.0.1", "--port", str(port), "--context-length", str(context),
            "--max-running-requests", str(concurrency), "--mem-fraction-static", str(fraction),
            "--kv-cache-dtype", "fp8_e4m3" if case["kv"] == "fp8" else "auto", "--trust-remote-code"]
    if case["mtp"]:
        args += ["--speculative-algorithm", "NEXTN", "--speculative-num-steps", str(case["mtp"]),
                 "--speculative-eagle-topk", "1", "--speculative-num-draft-tokens", str(case["mtp"] + 1)]
    return launcher(spec["image"], store, cache, spec["env"], entrypoint="python3") + args


def tokenizer(path):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(Path(path) / "tokenizer.json"))


def token_prompt(tok, count, salt, source_text=None):
    prefix = hashlib.sha256(salt.encode()).hexdigest()
    text = (f"{prefix}\nContinue a detailed technical explanation of memory bandwidth, "
            "latency, cache locality, and matrix multiplication.\n")
    text += source_text if source_text is not None else synthetic_text(count, salt)
    ids = tok.encode(text, add_special_tokens=True).ids
    if len(ids) < count:
        raise ValueError("tokenizer returned too few tokens")
    return ids[:count]


async def generate(client, model, prompt, output, timeout, seed=0, ignore_eos=True):
    body = {"model": model, "prompt": prompt, "max_tokens": output, "stream": True,
            "stream_options": {"include_usage": True}, "temperature": 0, "seed": seed,
            "ignore_eos": ignore_eos}
    start = time.perf_counter()
    stamps, usage, final, text = [], {}, False, []
    async with asyncio.timeout(timeout):
        async with client.stream("POST", "/v1/completions", json=body) as response:
            response.raise_for_status()
            async for event in events(response):
                if event is None:
                    final = True
                    break
                choices = event.get("choices") or []
                piece = choices[0].get("text", "") if choices else ""
                if piece:
                    stamps, text = stamps + [time.perf_counter()], text + [piece]
                usage = event.get("usage") or usage
    elapsed = time.perf_counter() - start
    if not final or not stamps:
        raise ValueError("stream incomplete or empty generation")
    output_tokens, prompt_tokens = usage.get("completion_tokens"), usage.get("prompt_tokens")
    if type(output_tokens) is not int or output_tokens <= 0 or type(prompt_tokens) is not int:
        raise ValueError("missing/invalid authoritative token usage")
    decode = stamps[-1] - stamps[0]
    return {"output_tokens": output_tokens, "prompt_tokens": prompt_tokens, "elapsed_s": elapsed,
            "ttft_s": stamps[0] - start, "server_decode_tps": None, "server_prefill_tps": None,
            "decode_estimate_tps": (output_tokens - 1) / decode if decode > 0 else None,
            "chunk_gaps_s": [b - a for a, b in zip(stamps, stamps[1:])], "stream_chunks": len(stamps),
            "text_sample": "".join(text)[:512],
            "text_sha256": hashlib.sha256("".join(text).encode()).hexdigest()}


async def generate_chat(client, model, prompt, output, timeout, seed=0, ignore_eos=True, decode=None):
    """For servers without a raw /v1/completions (Strata, some Edge-LLM builds): the
    token IDs are decoded back to text; prompt_tokens then includes the chat template
    and is recorded, not required to equal the requested length."""
    body = {"model": model, "messages": [{"role": "user", "content": decode(prompt)}], "max_tokens": output,
            "stream": True, "stream_options": {"include_usage": True}, "temperature": 0, "seed": seed,
            "ignore_eos": ignore_eos}
    start = time.perf_counter()
    stamps, usage, final = [], {}, False
    async with asyncio.timeout(timeout):
        async with client.stream("POST", "/v1/chat/completions", json=body) as response:
            response.raise_for_status()
            async for event in events(response):
                if event is None:
                    final = True
                    break
                choices = event.get("choices") or []
                delta = (choices[0].get("delta") or {}) if choices else {}
                if delta.get("content") or delta.get("reasoning_content"):
                    stamps = stamps + [time.perf_counter()]
                usage = event.get("usage") or usage
    elapsed = time.perf_counter() - start
    if not final or not stamps:
        raise ValueError("stream incomplete or empty generation")
    output_tokens, prompt_tokens = usage.get("completion_tokens"), usage.get("prompt_tokens")
    if type(output_tokens) is not int or output_tokens <= 0:
        raise ValueError("missing/invalid authoritative token usage")
    decode_time = stamps[-1] - stamps[0]
    return {"output_tokens": output_tokens, "prompt_tokens": prompt_tokens, "elapsed_s": elapsed,
            "ttft_s": stamps[0] - start, "server_decode_tps": None, "server_prefill_tps": None,
            "decode_estimate_tps": (output_tokens - 1) / decode_time if decode_time > 0 else None,
            "chunk_gaps_s": [b - a for a, b in zip(stamps, stamps[1:])], "stream_chunks": len(stamps),
            "chat_api": True}


async def spec_counters(client):
    """vLLM speculative-decoding counters (Prometheus text); {} when the server has none.
    Read between sequential requests to get per-request draft steps / accepted tokens."""
    try:
        response = await client.get("/metrics", timeout=10)
        response.raise_for_status()
    except (httpx.HTTPError, OSError):
        return {}
    totals = {}
    for line in response.text.splitlines():
        if line.startswith("vllm:spec_decode_") and "_total" in line.split(" ")[0]:
            name = line.split("{")[0].split(" ")[0]
            try:
                totals[name] = totals.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
            except ValueError:
                continue
    return totals


async def with_spec(client, request):
    """Run one request; attach the change of the spec-decode counters it caused."""
    before = await spec_counters(client)
    row = await request
    after = await spec_counters(client) if before else {}
    if before and after:
        row = {**row, "spec_counters": {k.removeprefix("vllm:spec_decode_"): after[k] - before.get(k, 0.0)
                                        for k in after}}
    return row


async def measure_workload(url, model, path, workload, warmups, requests_per_slot, timeout, seed,
                           source_text=None, api="completions", fresh_connections=False):
    tok = tokenizer(path)
    if api == "chat":
        decode = lambda ids: tok.decode(ids)
        call = lambda client, p, n, t, s: generate_chat(client, model, p, n, t, s, decode=decode)
    else:
        call = lambda client, p, n, t, s: generate(client, model, p, n, t, s)
    concurrency = workload["concurrency"]
    count, warmup_count = concurrency * requests_per_slot, concurrency * warmups
    prompts = [token_prompt(tok, workload["input_tokens"], f"{seed}-{i}", source_text)
               for i in range(count + warmup_count)]
    options = {"limits": httpx.Limits(max_keepalive_connections=0)} if fresh_connections else {}
    async with httpx.AsyncClient(base_url=url, timeout=timeout, trust_env=False, **options) as client:
        # Warm every slot at the offered concurrency before starting the timer.
        for offset in range(0, warmup_count, concurrency):
            await asyncio.gather(*[call(client, p, workload["output_tokens"], timeout, seed)
                                   for p in prompts[offset:offset + concurrency]])
        rows, start = [], time.perf_counter()
        for offset in range(warmup_count, warmup_count + count, concurrency):
            batch = prompts[offset:offset + concurrency]
            if concurrency == 1:  # Per-request spec counters are only attributable sequentially.
                rows = rows + [await with_spec(client, call(client, batch[0], workload["output_tokens"], timeout, seed))]
                continue
            rows = rows + list(await asyncio.gather(*[
                call(client, p, workload["output_tokens"], timeout, seed) for p in batch]))
        wall = time.perf_counter() - start
    summary = summarize(rows, wall, workload["output_tokens"])
    # Chat APIs add the template to the prompt: record it, do not demand equality.
    exact = api == "chat" or all(r["prompt_tokens"] == workload["input_tokens"] for r in rows)
    return {"summary": {**summary, "valid": summary["valid"] and exact, "concurrency": concurrency,
                        "wall_s": wall}, "requests": rows}


async def smoke(url, model, path, timeout, api="completions"):
    tok = tokenizer(path)
    prompt = tok.encode("Question: What is 2+2?\nAnswer:").ids
    async with httpx.AsyncClient(base_url=url, timeout=timeout, trust_env=False) as client:
        if api == "chat":
            return await generate_chat(client, model, prompt, 16, timeout, ignore_eos=False, decode=tok.decode)
        return await generate(client, model, prompt, 16, timeout, ignore_eos=False)
