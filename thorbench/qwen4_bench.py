"""Bounded Qwen4 comparison against an existing loopback inference server."""
import argparse
import asyncio
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import stat
import sys
import time
from urllib.parse import urlsplit

import httpx

from .aligned_bench import stream_request
from .aligned_suite import completion_body, prompt_tokens
from .runtime import available_memory
from .validation.records import atomic_json, digest_files, distribution

ROOT = Path(__file__).resolve().parents[1]
INPUT_LENGTHS = (512, 4096, 16384)
OUTPUT_TOKENS = 256
WARMUPS = 2
REPEATS = 3
SEED = 20261104
MEMORY_FLOOR_BYTES = 8 * 2**30
MEMORY_POLL_SECONDS = 1.0
REQUEST_TIMEOUT_SECONDS = 600
RUN_TIMEOUT_SECONDS = 4 * 3600
SANDBOX_IMAGE = 'sha256:df9f8524fe22ebab73129d3f29314933cdbd25595dacadb5b61eb58ad2e4a6a3'
FROZEN_CODING = ROOT / 'runs/round5-20261108-independent/coding-agent/coding_agent'


def origin(url):
    parsed = urlsplit(url)
    if (parsed.scheme != 'http' or parsed.hostname not in ('127.0.0.1', 'localhost', '::1')
            or parsed.username is not None or parsed.password is not None
            or parsed.query or parsed.fragment or parsed.path not in ('', '/', '/v1', '/v1/')
            or parsed.port is None or not 1 <= parsed.port <= 65535):
        raise ValueError('endpoint must be an explicit loopback HTTP origin')
    return f'http://{parsed.netloc}'


def read_key(path):
    if path is None:
        return ''
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, 'rb') as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ValueError('key file must be regular')
        raw = handle.read(4097)
    if len(raw) > 4096:
        raise ValueError('key file exceeds byte limit')
    key = raw.decode('ascii').rstrip('\r\n')
    if not key or any(ord(char) < 33 or ord(char) > 126 for char in key):
        raise ValueError('key must be a nonempty printable token')
    return key


def redacted(value, key):
    if isinstance(value, str):
        return value.replace(key, '[REDACTED]') if key else value
    if isinstance(value, dict):
        return {redacted(name, key): redacted(item, key) for name, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redacted(item, key) for item in value]
    return value


class LocalTransport(httpx.AsyncBaseTransport):
    """Credentials stay in transport headers and cannot follow another origin."""

    def __init__(self, url, key='', inner=None):
        self.url, self.key = httpx.URL(origin(url)), key
        self.inner = inner or httpx.AsyncHTTPTransport(retries=0, trust_env=False,
            limits=httpx.Limits(max_connections=1, max_keepalive_connections=0))

    async def handle_async_request(self, request):
        expected = (self.url.scheme, self.url.host, self.url.port)
        actual = (request.url.scheme, request.url.host, request.url.port)
        if actual != expected:
            raise ValueError('request origin differs from the approved loopback origin')
        headers = {**dict(request.headers), **({'authorization': 'Bearer ' + self.key} if self.key else {})}
        forwarded = httpx.Request(request.method, request.url, headers=headers,
                                 stream=request.stream, extensions=request.extensions)
        return await self.inner.handle_async_request(forwarded)

    async def aclose(self):
        await self.inner.aclose()


def checked(row, inputs):
    usage, cached = row.get('usage', {}), row.get('cached_tokens')
    cache_state = 'unreported' if cached is None else 'miss' if type(cached) is int and cached == 0 else 'invalid'
    valid = (row.get('valid') is True and row.get('http_status') == 200
             and type(usage.get('prompt_tokens')) is int and usage['prompt_tokens'] == inputs
             and type(usage.get('completion_tokens')) is int and usage['completion_tokens'] == OUTPUT_TOKENS
             and row.get('finish_reason') == 'length' and cache_state != 'invalid')
    return {**row, 'valid': bool(valid), 'cache_state': cache_state,
            'ranking_eligible': bool(valid and cache_state == 'miss'),
            'validation_error': None if valid else row.get('error', 'HTTP/token/finish/cache contract failed')}


def fixed_summary(rows):
    groups = []
    for inputs in INPUT_LENGTHS:
        selected = [row for row in rows if row['input_tokens'] == inputs]
        measured = [row for row in selected if row['phase'] == 'measurement']
        valid = len(selected) == WARMUPS + REPEATS and all(row['valid'] for row in selected)
        eligible = valid and all(row['ranking_eligible'] for row in selected)
        groups = [*groups, {'input_tokens': inputs, 'measured_requests': len(measured),
            'valid': valid, 'ranking_eligible': eligible,
            'cache_unreported_requests': sum(row['cache_state'] == 'unreported' for row in selected),
            'aggregate_e2e_tps': (REPEATS * OUTPUT_TOKENS / sum(row['elapsed_s'] for row in measured))
                if valid else None,
            **{name: distribution([row[name] for row in measured if row['valid'] and row.get(name) is not None])
               for name in ('ttft_generation_s', 'elapsed_s', 'e2e_tps', 'decode_chunk_estimate_tps')}}]
    return {'valid': all(group['valid'] for group in groups),
            'ranking_eligible': all(group['ranking_eligible'] for group in groups), 'groups': groups,
            'cache_evidence_note': 'Unreported cache usage is not proof of a miss; retain server flags/metrics separately.',
            'decode_metric_note': 'Stream chunk estimate; MTP chunks may contain multiple tokens, not kernel timing.',
            'repeat_scope': 'three sequential samples within one server startup; not independent restarts'}


async def fixed(url, out, key='', transport=None):
    rows = []
    async with httpx.AsyncClient(base_url=url, transport=LocalTransport(url, key, transport),
                                 timeout=REQUEST_TIMEOUT_SECONDS, trust_env=False) as client:
        for inputs in INPUT_LENGTHS:
            for index in range(WARMUPS + REPEATS):
                phase = 'warmup' if index < WARMUPS else 'measurement'
                salt = f'qwen4-{SEED}-p{inputs}-{index}'
                async with asyncio.timeout(REQUEST_TIMEOUT_SECONDS):
                    tokens = await prompt_tokens(client, inputs, salt)
                    row = await stream_request(client, '/v1/completions',
                        completion_body(tokens, OUTPUT_TOKENS), REQUEST_TIMEOUT_SECONDS)
                item = {**checked(row, inputs), 'input_tokens': inputs, 'phase': phase,
                        'sample': index if phase == 'warmup' else index - WARMUPS, 'prompt_seed': salt,
                        'token_ids_sha256': hashlib.sha256(json.dumps(tokens).encode()).hexdigest()}
                rows = [*rows, item]
                atomic_json(out / f'p{inputs}' / f'{phase}-{item["sample"]}.json', redacted(item, key))
                atomic_json(out / 'progress.json', redacted(fixed_summary(rows), key))
                if not item['valid']:
                    return fixed_summary(rows)
    result = fixed_summary(rows)
    atomic_json(out / 'summary.json', result)
    return result


def frozen_coding():
    sources = sorted(FROZEN_CODING.glob('*.py'))
    if {path.name for path in sources} != {'__init__.py', '__main__.py', 'evaluator.py',
                                         'fixtures.py', 'safety.py', 'sandbox.py'}:
        raise ValueError('frozen coding harness is incomplete')
    name = '_thorbench_qwen4_frozen_coding'
    spec = importlib.util.spec_from_file_location(name, FROZEN_CODING / '__init__.py',
                                                  submodule_search_locations=[str(FROZEN_CODING)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module, {'source_directory': str(FROZEN_CODING), 'source_sha256': digest_files(sources),
                    'fixture_sha256': module.evaluator.fixtures.digest(), 'sandbox_image': SANDBOX_IMAGE}


def sanitize_coding(directory, key):
    # Frozen evidence stays in the private 0700 run directory; scrub any echoed
    # credential on both success and failure before returning the run artifact.
    for path in directory.rglob('*.json'):
        if path.is_symlink():
            raise ValueError('symlink in coding evidence')
        atomic_json(path, redacted(json.loads(path.read_text()), key))


async def coding(url, model, out, key='', transport=None):
    module, identity = frozen_coding()
    atomic_json(out.parent / 'coding-source.json', identity)
    try:
        result = await module.benchmark(url, model, out=out, sandbox_image=SANDBOX_IMAGE,
            seed=SEED, max_turns=8, timeout=120, transport=LocalTransport(url, key, transport))
        return redacted(result, key)
    finally:
        if out.exists():
            sanitize_coding(out, key)


class MemoryLimit(RuntimeError):
    """Stop this benchmark's requests, without managing the external server."""


def memory_sample():
    available = available_memory()
    if type(available) is not int or available < 0:
        raise MemoryLimit('memory observation is invalid')
    return {'time': time.time(), 'available_bytes': available}


async def watch_memory(out):
    samples = []
    descriptor = os.open(out / 'memory.jsonl', os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, 'w') as handle:
            while True:
                sample = memory_sample()
                samples = [*samples, sample['available_bytes']]
                handle.write(json.dumps(sample) + '\n'); handle.flush()
                if sample['available_bytes'] < MEMORY_FLOOR_BYTES:
                    raise MemoryLimit('available memory fell below the 8 GiB floor')
                await asyncio.sleep(MEMORY_POLL_SECONDS)
    finally:
        atomic_json(out / 'memory-summary.json', {'samples': len(samples),
            'minimum_available_bytes': min(samples) if samples else None,
            'floor_bytes': MEMORY_FLOOR_BYTES})


async def guarded(operation, out):
    monitor = asyncio.create_task(watch_memory(out))
    work = asyncio.create_task(operation)
    try:
        async with asyncio.timeout(RUN_TIMEOUT_SECONDS):
            done, _ = await asyncio.wait((monitor, work), return_when=asyncio.FIRST_COMPLETED)
            if monitor in done:
                await monitor
            return await work
    finally:
        for task in (work, monitor):
            if not task.done():
                task.cancel()
        await asyncio.gather(work, monitor, return_exceptions=True)


async def workloads(url, model, out, mode, key, transport):
    result = {'valid': True}
    if mode in ('fixed', 'all'):
        value = await fixed(url, out / 'fixed', key, transport)
        result = {**result, 'fixed': value, 'valid': value['valid']}
    if result['valid'] and mode in ('coding', 'all'):
        value = await coding(url, model, out / 'coding', key, transport)
        result = {**result, 'coding': value, 'valid': value['summary']['execution_complete']}
    return result


def identity(url, model, variant, mode, authenticated):
    return {'schema': 'thorbench.qwen4-comparison.v1', 'endpoint': url, 'model': model,
        'variant': variant, 'mode': mode, 'authenticated': authenticated, 'concurrency': 1,
        'input_lengths': INPUT_LENGTHS, 'output_tokens': OUTPUT_TOKENS,
        'warmups': WARMUPS, 'repeats': REPEATS, 'seed': SEED,
        'request_timeout_seconds': REQUEST_TIMEOUT_SECONDS, 'run_timeout_seconds': RUN_TIMEOUT_SECONDS,
        'memory_floor_bytes': MEMORY_FLOOR_BYTES,
        'source_sha256': digest_files([Path(__file__), ROOT / 'thorbench/aligned_bench.py',
                                      ROOT / 'thorbench/aligned_suite.py', ROOT / 'thorbench/client.py']),
        'tokenizer_contract': {'route': '/tokenize', 'request': 'model,prompt,add_special_tokens',
                               'response': 'tokens: list[int]; no input_ids or word-count fallback'},
        'input_note': 'Same synthetic-source seeds; each server tokenizes and truncates independently.',
        'server_lifecycle': 'External owner must manage startup, cancellation verification and restoration.'}


async def run(url, model, out, variant, mode, *, key_file=None, transport=None):
    url = origin(url)
    if model != 'qwen' or mode not in ('fixed', 'coding', 'all'):
        raise ValueError('unsupported model alias or mode')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,99}', variant):
        raise ValueError('invalid variant label')
    key, out = read_key(key_file), Path(out)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    metadata = identity(url, model, variant, mode, bool(key))
    atomic_json(out / 'identity.json', metadata)
    started = time.time()
    try:
        before = memory_sample()
        atomic_json(out / 'memory-preflight.json', before)
        if before['available_bytes'] < MEMORY_FLOOR_BYTES:
            raise MemoryLimit('available memory is below the 8 GiB floor')
        result = await guarded(workloads(url, model, out, mode, key, transport), out)
    except (Exception, asyncio.CancelledError) as exc:
        result = {'valid': False, 'error': f'{type(exc).__name__}: {exc}',
                  'request_cancelled_server_cleanup_requires_owner': True}
        if isinstance(exc, asyncio.CancelledError):
            atomic_json(out / 'summary.json', redacted(result, key))
            raise
    memory_path = out / 'memory-summary.json'
    memory = json.loads(memory_path.read_text()) if memory_path.exists() else {'minimum_available_bytes': None}
    document = redacted({**result, 'identity': metadata, 'started_at': started,
                         'finished_at': time.time(), 'memory': memory}, key)
    atomic_json(out / 'summary.json', document)
    return document


async def cli_run(args):
    """Cancel once on TERM/INT, then await the workload's cleanup before exit."""
    loop, task = asyncio.get_running_loop(), asyncio.current_task()
    received = loop.create_future()
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}

    def interrupt(signum):
        if not received.done():
            received.set_result(signum)
            task.cancel()

    try:
        for signum in previous:
            loop.add_signal_handler(signum, interrupt, signum)
        return await run(args.url, args.model, args.out, args.variant, args.mode, key_file=args.key_file)
    except asyncio.CancelledError:
        if not received.done():
            raise
        return {'valid': False, 'interrupted': True, 'signal': received.result()}
    finally:
        for signum, handler in previous.items():
            loop.remove_signal_handler(signum)
            signal.signal(signum, handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', required=True)
    parser.add_argument('--model', choices=('qwen',), default='qwen')
    parser.add_argument('--key-file', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--variant', required=True)
    parser.add_argument('--mode', choices=('fixed', 'coding', 'all'), default='all')
    args = parser.parse_args(argv)
    try:
        result = asyncio.run(cli_run(args))
    except (OSError, ValueError) as exc:
        print(f'Benchmark could not start ({type(exc).__name__}).', file=sys.stderr)
        return 2
    print(f'Benchmark {"completed" if result["valid"] else "failed"}; evidence: {args.out / "summary.json"}')
    if result.get('interrupted'):
        return 128 + result['signal']
    return 0 if result['valid'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
