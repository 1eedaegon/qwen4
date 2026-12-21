"""Stream equal-length, synchronized batches against one local target-only server."""
import asyncio
import hashlib
import json
from pathlib import Path
import sys
import time

import httpx

from thorbench.aligned_bench import stream_request
from thorbench.aligned_suite import prompt_tokens, completion_body
from thorbench.qwen4_bench import LocalTransport

URL = 'http://127.0.0.1:18284'
FIELDS = ('usage', 'cached_tokens', 'output_sha256', 'elapsed_s', 'ttft_generation_s', 'finish_reason')


def validate(row):
    usage = row.get('usage', {})
    if (not row['valid'] or row.get('cached_tokens') != 0 or row.get('finish_reason') != 'length'
            or usage.get('prompt_tokens') != 512 or usage.get('completion_tokens') != 256):
        raise ValueError('Invalid response, counts or cache status')


async def batch(client, model, concurrency, index):
    prompts = [await prompt_tokens(client, 512, f'thor-20261220-{concurrency}-{index}-{j}')
               for j in range(concurrency)]
    start = time.perf_counter()
    rows = await asyncio.gather(*(stream_request(client, '/v1/completions', completion_body(p, 256), 300)
                                  for p in prompts))
    elapsed = time.perf_counter() - start
    for row in rows:
        validate(row)
    return dict(model=model, c=concurrency, i=index, warmup=index < 2, wall=elapsed,
                requests=[{k: r[k] for k in FIELDS} for r in rows],
                ids_sha256=hashlib.sha256(json.dumps(prompts).encode()).hexdigest())


async def main(model):
    if model not in ('q4', 'q38'):
        raise ValueError('Expected q4 or q38')
    field, key = Path('server.yaml').read_text().split()
    if field != 'api-key:':
        raise ValueError('Expected a single api-key field')
    limits = httpx.Limits(max_connections=4, max_keepalive_connections=0)
    inner = httpx.AsyncHTTPTransport(trust_env=False, limits=limits)
    transport = LocalTransport(URL, key, inner)
    async with httpx.AsyncClient(base_url=URL, transport=transport, timeout=300, trust_env=False) as client:
        for concurrency in (1, 2, 4):
            for index in range(8):
                result = await batch(client, model, concurrency, index)
                print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    asyncio.run(main(sys.argv[1]))
