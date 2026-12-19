"""Shared Thor performance metrics; keep forum throughput and streaming probes separate."""
import asyncio
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import httpx

from . import sgbench
from .client import events


def validate(concurrency, repeats, timeout, thinking):
    if type(concurrency) is not int or concurrency not in (1, 2, 4, 6, 8):
        raise ValueError('concurrency must be one of 1, 2, 4, 6, 8')
    if type(repeats) is not int or repeats < 1:
        raise ValueError('repeats must be positive')
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('timeout must be positive and finite')
    if thinking is not None and type(thinking) is not bool:
        raise ValueError('thinking must be None or bool')


def payload(model, prompt, cap, thinking):
    body = {'model': model, 'messages': [{'role': 'user', 'content': prompt}],
            'max_tokens': cap, 'temperature': 0.0}
    return body if thinking is None else {**body, 'chat_template_kwargs': {'enable_thinking': thinking}}


def forum_document(metadata, waves):
    rows = [row for wave in waves for row in wave['requests']]
    valid = len(waves) == metadata['repeats'] * 5 and all(row['valid'] for row in rows)
    wall = sum(wave['wall_s'] for wave in waves)
    tokens = sum(row['usage']['completion_tokens'] for row in rows) if valid else None
    return {'metadata': metadata, 'waves': waves, 'requests': rows, 'summary': {
        'valid': valid, 'requests': len(rows), 'completion_tokens': tokens, 'wall_s': wall,
        'aggregate_tps': tokens / wall if valid and wall > 0 else None,
        'length_requests': sum(row.get('finish_reason') == 'length' for row in rows),
        'reasoning_only_requests': sum(bool(row.get('reasoning')) and not row.get('content') for row in rows),
        'complete_answers': sum(row.get('finish_reason') == 'stop' and bool(row.get('content')) for row in rows)}}


async def forum(url, model, script, *, concurrency=1, repeats=2, timeout=600,
                thinking=None, transport=None, on_result=None):
    validate(concurrency, repeats, timeout, thinking)
    if not isinstance(model, str) or not model.strip():
        raise ValueError('model must be nonempty')
    source = Path(script).read_bytes()
    pools = sgbench.parse_pools(source.decode('utf-8'))
    if any(len(pool['prompts']) < concurrency for pool in pools):
        raise ValueError('insufficient unique prompt slots for concurrency')
    target = sgbench.endpoint(url)
    metadata = {'protocol': 'sgbench-public-http', 'concurrency': concurrency, 'repeats': repeats,
                'thinking': thinking, 'source_sha256': hashlib.sha256(source).hexdigest(),
                'source': str(Path(script).resolve()), 'model': model, 'endpoint': target,
                'timing': 'Python HTTP full precision; not shell/curl rounded timing',
                'aggregation': 'sum output tokens / sum wave wall times',
                'parallel_cap': 512, 'semantic_quality_checked': False, 'fresh_connections': True}
    waves = []
    async with httpx.AsyncClient(timeout=timeout, transport=transport, trust_env=False,
                                 limits=httpx.Limits(max_keepalive_connections=0)) as client:
        for repeat in range(1, repeats + 1):
            for pool in pools:
                cap = pool['max_tokens'] if concurrency == 1 else 512
                bodies = [payload(model, prompt, cap, thinking) for prompt in pool['prompts'][:concurrency]]
                start = time.perf_counter()
                rows = await asyncio.gather(*(sgbench.request(client, target, body, timeout) for body in bodies))
                wall = time.perf_counter() - start
                rows = [{**row, 'output_sha256': hashlib.sha256(
                    ((row.get('reasoning') or '') + '\0' + (row.get('content') or '')).encode()).hexdigest()}
                    for row in rows]
                waves = [*waves, {'repeat': repeat, 'category': pool['category'], 'wall_s': wall, 'requests': rows}]
                if on_result:
                    on_result(forum_document(metadata, waves))
    return forum_document(metadata, waves)


def stream_parts(records):
    chunks, reasoning, stamps, body_stamps, usage, finish = [], [], [], [], {}, None
    for stamp, event in records:
        usage = event.get('usage') or usage
        for choice in event.get('choices', []):
            delta = choice.get('delta') or {}
            body = delta.get('content') or choice.get('text') or ''
            thought = delta.get('reasoning_content') or delta.get('reasoning') or ''
            if not isinstance(body, str) or not isinstance(thought, str):
                raise ValueError('non-text stream delta')
            if body or thought:
                stamps = [*stamps, stamp]
            if body:
                chunks, body_stamps = [*chunks, body], [*body_stamps, stamp]
            if thought:
                reasoning = [*reasoning, thought]
            finish = choice.get('finish_reason') or finish
    return ''.join(chunks), ''.join(reasoning), stamps, body_stamps, usage, finish


def stream_result(records, start, end, done):
    content, reasoning, stamps, body_stamps, usage, finish = stream_parts(records)
    if not done or not stamps or finish not in ('stop', 'length'):
        raise ValueError('incomplete/empty stream or missing finish reason')
    if not all(type(usage.get(key)) is int and usage[key] > 0 for key in ('prompt_tokens', 'completion_tokens')):
        raise ValueError('missing authoritative stream usage')
    elapsed = end - start
    if elapsed <= 0:
        raise ValueError('nonpositive measurement duration')
    output = usage['completion_tokens']
    gaps = [b-a for a, b in zip(stamps, stamps[1:])]
    decode = stamps[-1] - stamps[0]
    return {'valid': True, 'content': content, 'reasoning': reasoning, 'usage': usage,
            'finish_reason': finish, 'elapsed_s': elapsed, 'e2e_tps': output / elapsed,
            'ttft_generation_s': stamps[0]-start,
            'ttft_content_s': body_stamps[0]-start if body_stamps else None,
            'max_generation_gap_s': max(gaps, default=0), 'stream_chunks': len(stamps),
            'decode_chunk_estimate_tps': (output-1)/decode if decode > 0 else None,
            'cached_tokens': (usage.get('prompt_tokens_details') or {}).get('cached_tokens'),
            'output_sha256': hashlib.sha256((reasoning+'\0'+content).encode()).hexdigest()}


async def stream_request(client, url, body, timeout):
    request = {**body, 'stream': True, 'stream_options': {'include_usage': True}}
    start, records, done, status = time.perf_counter(), [], False, None
    try:
        async with asyncio.timeout(timeout):
            async with client.stream('POST', url, json=request) as response:
                status = response.status_code
                response.raise_for_status()
                async for event in events(response):
                    if event is None:
                        done = True
                        break
                    records = [*records, (time.perf_counter(), event)]
        result = stream_result(records, start, time.perf_counter(), done)
    except (httpx.HTTPError, TimeoutError, ValueError) as exc:
        result = {'valid': False, 'error': f'{type(exc).__name__}: {exc}',
                  'elapsed_s': time.perf_counter()-start}
    return {**result, 'request_payload': request, 'http_status': status, 'events': records}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--script', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--concurrency', type=int, default=1)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--thinking', choices=('default', 'off', 'on'), default='default')
    args = parser.parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    def save(result):
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    result = asyncio.run(forum(args.url, args.model, args.script, concurrency=args.concurrency,
        repeats=args.repeats, thinking={'default': None, 'off': False, 'on': True}[args.thinking], on_result=save))
    save(result)
    return 0 if result['summary']['valid'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
