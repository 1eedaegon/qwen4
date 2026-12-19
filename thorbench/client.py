"""llama.cpp native /completion streaming client with authoritative token counts."""
import asyncio
import hashlib
import json
import random
import time

import httpx

from .metrics import summarize


def synthetic_text(count: int, salt: str) -> str:
    rng = random.Random(salt)
    # Varied records avoid a single repeating sentence dominating speculative
    # acceptance. This is still synthetic and explicitly labelled in the report.
    topics = ("cache", "latency", "bandwidth", "tokens", "memory", "queue")
    return "\n".join(f"sample={i} {rng.choice(topics)}={rng.randrange(100000)} "
                     f"limit={rng.randrange(100000)} observed={rng.randrange(100000)}"
                     for i in range(count // 4 + 16))


async def token_prompt(client, count, salt, source_text=None) -> list[int]:
    # A different prefix per request avoids shared-prefix reuse.
    prefix = hashlib.sha256(salt.encode()).hexdigest()
    text = (f"{prefix}\nContinue a detailed technical explanation of memory bandwidth, "
            "latency, cache locality, and matrix multiplication.\n")
    text += source_text if source_text is not None else synthetic_text(count, salt)
    response = await client.post("/tokenize", json={"content": text, "add_special": True})
    response.raise_for_status()
    tokens = response.json().get("tokens")
    if not isinstance(tokens, list) or not all(type(t) is int and t >= 0 for t in tokens):
        raise ValueError("tokenizer must return integer token IDs; no word-count fallback")
    if len(tokens) < count:
        raise ValueError("tokenizer returned too few tokens")
    return tokens[:count]


def request_body(prompt, output: int, seed: int, ignore_eos: bool) -> dict:
    return {"prompt": prompt, "n_predict": output, "stream": True, "temperature": 0,
            "seed": seed, "ignore_eos": ignore_eos, "cache_prompt": False}


async def events(response):
    data = []
    async for line in response.aiter_lines():
        if line.startswith("data:"):
            data = data + [line[5:].lstrip()]
        elif not line and data:
            value = "\n".join(data)
            data = []
            if value == "[DONE]":
                yield None
                return
            event = json.loads(value)
            if "error" in event:
                raise ValueError(f"server stream error: {event['error']}")
            yield event
    if data:
        raise ValueError("truncated SSE event")


async def generate(client, prompt, output, timeout, seed=0, ignore_eos=True) -> dict:
    body = request_body(prompt, output, seed, ignore_eos)
    start = time.perf_counter()
    chunks, stamps, timing, final = [], [], {}, False
    async with asyncio.timeout(timeout):
        async with client.stream("POST", "/completion", json=body) as response:
            response.raise_for_status()
            async for event in events(response):
                if event is None:
                    final = True
                    break
                content = event.get("content", "")
                if content:
                    chunks, stamps = chunks + [content], stamps + [time.perf_counter()]
                timing = event.get("timings") or timing
                final = final or bool(event.get("stop"))
    return finish_result(chunks, stamps, timing, final, start, time.perf_counter() - start)


def finish_result(chunks, stamps, timing, final, start, elapsed) -> dict:
    if not final or not stamps:
        raise ValueError("stream incomplete or empty generation")
    output = timing.get("predicted_n")
    prompt = timing.get("prompt_n", 0) + timing.get("cache_n", 0)
    if type(output) is not int or output <= 0 or type(prompt) is not int or prompt <= 0:
        raise ValueError("missing/invalid authoritative token usage")
    server_ms = timing.get("predicted_ms", 0)
    decode = stamps[-1] - stamps[0]
    return {"output_tokens": output, "prompt_tokens": prompt, "elapsed_s": elapsed,
        "ttft_s": stamps[0] - start,
        "server_decode_tps": output * 1000 / server_ms if server_ms > 0 else None,
        "decode_estimate_tps": (output - 1) / decode if decode > 0 else None,
        "chunk_gaps_s": [b - a for a, b in zip(stamps, stamps[1:])],
        "stream_chunks": len(chunks), "text_sample": "".join(chunks)[:512],
        "server_prefill_tps": (timing.get("prompt_n", 0) * 1000 / timing["prompt_ms"]
                               if timing.get("prompt_ms", 0) > 0 else None),
        "text_sha256": hashlib.sha256("".join(chunks).encode()).hexdigest(),
        "server_timings": timing}


async def measure_workload(url, workload, warmups, requests_per_slot, timeout, seed,
                           source_text=None) -> dict:
    concurrency = workload["concurrency"]
    async with httpx.AsyncClient(base_url=url, timeout=timeout, trust_env=False) as client:
        count, warmup_count = concurrency * requests_per_slot, concurrency * warmups
        prompts = [await token_prompt(client, workload["input_tokens"], f"{seed}-{i}", source_text)
                   for i in range(count + warmup_count)]
        # Warm every slot at the offered concurrency before starting the timer.
        for offset in range(0, warmup_count, concurrency):
            await run_wave(client, prompts[offset:offset + concurrency],
                           workload["output_tokens"], timeout, seed)
        # Synchronized waves: identical offered concurrency, no unbounded queues.
        rows = []
        start = time.perf_counter()
        for offset in range(warmup_count, warmup_count + count, concurrency):
            rows = rows + await run_wave(client, prompts[offset:offset + concurrency],
                                         workload["output_tokens"], timeout, seed)
        wall = time.perf_counter() - start
    summary = summarize(rows, wall, workload["output_tokens"])
    exact_inputs = all(r["prompt_tokens"] == workload["input_tokens"] for r in rows)
    return {"summary": {**summary, "valid": summary["valid"] and exact_inputs,
                        "concurrency": concurrency, "wall_s": wall}, "requests": rows}


async def run_wave(client, prompts, output, timeout, seed) -> list[dict]:
    tasks = [asyncio.create_task(generate(client, p, output, timeout, seed)) for p in prompts]
    try:
        return await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
