"""Fixed-token and history probes, separate from public sgbench scores."""
import hashlib
import statistics
import asyncio
import time

import httpx

from .aligned_bench import payload, stream_request
from .client import synthetic_text
from .runner import write_json

SEED = 20261104


async def sanity(url, path):
    body = payload('qwen', 'What is 2+2? Reply with only the number.', 64, False)
    async with httpx.AsyncClient(base_url=url, timeout=120, trust_env=False) as client:
        row = await stream_request(client, '/v1/chat/completions', body, 120)
    passed = row['valid'] and (row.get('content') or '').strip().rstrip('.') == '4'
    result = {'passed': passed, 'response': row, 'purpose': 'minimal text readiness, not a quality benchmark'}
    write_json(path, result)
    if not passed:
        raise RuntimeError('text readiness probe failed; inspect saved response')
    return result


async def prompt_tokens(client, count, salt):
    prefix = hashlib.sha256(salt.encode()).hexdigest()
    text = (prefix+'\nContinue a detailed technical explanation of memory bandwidth, '
            'latency, cache locality, and matrix multiplication.\n'+synthetic_text(count, salt))
    response = await client.post('/tokenize', json={
        'model': 'qwen', 'prompt': text, 'add_special_tokens': True})
    response.raise_for_status()
    tokens = response.json().get('tokens')
    if (not isinstance(tokens, list) or len(tokens) < count
            or not all(type(token) is int and token >= 0 for token in tokens)):
        raise ValueError('tokenizer must return sufficient integer IDs')
    return tokens[:count]


def completion_body(tokens, output):
    return {'model': 'qwen', 'prompt': tokens, 'max_tokens': output,
            'temperature': 0, 'seed': SEED, 'ignore_eos': True}


def summary(rows, inputs, outputs):
    valid = bool(rows) and all(row.get('valid') and row['usage']['prompt_tokens'] == inputs
                              and row['usage']['completion_tokens'] == outputs for row in rows)
    return {'valid': valid, 'requests': len(rows),
            'e2e_tps': len(rows)*outputs/sum(row['elapsed_s'] for row in rows) if valid else None,
            'median_ttft_s': statistics.median(row['ttft_generation_s'] for row in rows) if valid else None,
            'max_stream_gap_s': max(row['max_generation_gap_s'] for row in rows) if valid else None}


async def fixed(url, path, timeout=600, *, cache_salt=None):
    rows, warmups = [], []
    async with httpx.AsyncClient(base_url=url, timeout=timeout, trust_env=False,
                                 limits=httpx.Limits(max_keepalive_connections=0)) as client:
        for index in range(8):
            tokens = await prompt_tokens(client, 512, f'{SEED}-{index}')
            body = completion_body(tokens, 256)
            if cache_salt is not None:
                body = {**body, 'cache_salt': cache_salt}
            row = await stream_request(client, '/v1/completions', body, timeout)
            warmups = [*warmups, row] if index < 2 else warmups
            rows = [*rows, row] if index >= 2 else rows
            result = {'protocol': 'synthetic-P512-O256-C1', 'warmups': warmups,
                      'requests': rows, 'summary': summary(rows, 512, 256)}
            write_json(path, result)
            if not row['valid']:
                raise RuntimeError(f'fixed workload failed: {row.get("error")}')
    return result


async def history(url, path, sizes, timeout=600):
    rows = []
    async with httpx.AsyncClient(base_url=url, timeout=timeout, trust_env=False,
                                 limits=httpx.Limits(max_keepalive_connections=0)) as client:
        for size in sizes:
            tokens = await prompt_tokens(client, size, f'aligned-history-{size}')
            suffix = await prompt_tokens(client, 2048, f'aligned-new-suffix-{size}')
            cases = [('first-prefix', tokens), ('repeated-prefix', tokens),
                     ('history-plus-new-2k', tokens+suffix)]
            for phase, prompt in cases:
                row = await stream_request(client, '/v1/completions', completion_body(prompt, 128), timeout)
                cached, ttft = row.get('cached_tokens'), row.get('ttft_generation_s')
                known = type(cached) is int and 0 <= cached <= len(prompt)
                row = {**row, 'input_tokens': len(prompt), 'history_tokens': size, 'phase': phase,
                       'cache_state': 'reported' if known else 'unreported',
                       'uncached_prefill_estimate_tps': (len(prompt)-cached)/ttft if known and ttft else None}
                rows = [*rows, row]
                result = {'protocol': 'synthetic-history-output128', 'requests': rows,
                          'note': 'TTFT includes queue/scheduling; not kernel prefill time. Repetition does not prove cache hit.'}
                write_json(path, result)
                if not row['valid'] or row['usage']['prompt_tokens'] != len(prompt):
                    raise RuntimeError(f'history workload failed at {size}: {row.get("error")}')
    return result


async def chat_probes(url, path, timeout=600, concurrency=1):
    if concurrency not in (1, 2, 4):
        raise ValueError('stream probe concurrency must be 1, 2 or 4')
    rows, waves = [], []
    prompts = ['Explain why memory bandwidth limits large language model decoding.',
               'Explain the difference between prefill and decoding in language models.',
               'Explain how prefix caching reduces repeated prompt processing.',
               'Explain how continuous batching changes language model latency.']
    async with httpx.AsyncClient(base_url=url, timeout=timeout, trust_env=False) as client:
        for thinking in (None, False):
            start = time.perf_counter()
            results = await asyncio.gather(*(stream_request(client, '/v1/chat/completions',
                payload('qwen', prompt, 256, thinking), timeout) for prompt in prompts[:concurrency]))
            wall = time.perf_counter()-start
            valid = all(row['valid'] for row in results)
            rows = [*rows, *[{'thinking': thinking, **row} for row in results]]
            waves = [*waves, {'thinking': thinking, 'wall_s': wall, 'valid': valid,
                'aggregate_tps': sum(row['usage']['completion_tokens'] for row in results)/wall if valid else None}]
            write_json(path, {'concurrency': concurrency, 'requests': rows, 'waves': waves})
            if not valid:
                raise RuntimeError('chat probe failed; see saved response evidence')
    return rows
