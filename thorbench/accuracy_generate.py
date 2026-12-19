"""Generate one bounded raw chat solution per pinned HumanEval+ problem."""
import argparse
import ast
import asyncio
import hashlib
import json
import keyword
import os
from pathlib import Path
import re
import signal
import stat
import sys
import tempfile
import time

import httpx

from .aligned_bench import stream_parts, stream_request
from .client import events
from .qwen4_bench import (LocalTransport, MEMORY_FLOOR_BYTES, MemoryLimit,
                          REQUEST_TIMEOUT_SECONDS, ROOT, RUN_TIMEOUT_SECONDS, SEED,
                          guarded, memory_sample, origin, read_key, redacted)
from .validation.records import atomic_json, digest_files

DATASET_SHA256 = '42526ec0e7d5f3ee0b06d6ced98f8c8bae3d76519151bfb3d36f79010645bd7f'
DATASET_MAX_BYTES = 16 * 2**20
RESPONSE_MAX_BYTES = 4 * 2**20
MAX_OUTPUT_TOKENS = 2048
TASK_IDS = tuple(f'HumanEval/{index}' for index in range(164))
INSTRUCTION = ('Please provide a self-contained Python script that solves the following '
               'problem in a markdown code block:')
EVALPLUS_REVISION = '26d6d00bb1fd0fa37f39c99d5290da67891d1c5e'


def no_symlink(path):
    path = Path(path).absolute()
    if any(item.is_symlink() for item in (path, *path.parents)):
        raise ValueError('symlink paths are not allowed')
    return path


def bounded_dataset(path):
    descriptor = os.open(no_symlink(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, 'rb') as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError('dataset must be a regular file')
        if info.st_size > DATASET_MAX_BYTES:
            raise ValueError('dataset exceeds byte limit')
        source = handle.read(DATASET_MAX_BYTES + 1)
    if len(source) > DATASET_MAX_BYTES:
        raise ValueError('dataset exceeds byte limit')
    if hashlib.sha256(source).hexdigest() != DATASET_SHA256:
        raise ValueError('dataset SHA256 differs from the pinned release')
    return source


def problem(row):
    if not isinstance(row, dict) or row.get('task_id') not in TASK_IDS:
        raise ValueError('invalid HumanEval task ID')
    prompt, entry = row.get('prompt'), row.get('entry_point')
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 65536:
        raise ValueError('invalid problem prompt')
    if not isinstance(entry, str) or not entry.isidentifier() or keyword.iskeyword(entry):
        raise ValueError('invalid problem entry point')
    try:
        nodes = ast.parse(prompt).body
    except (SyntaxError, ValueError) as exc:
        raise ValueError('invalid Python prompt') from exc
    if not any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == entry
               for node in nodes):
        raise ValueError('entry point is absent from the prompt')
    # Answer implementations and test inputs never enter the generation records.
    return {'task_id': row['task_id'], 'prompt': prompt, 'entry_point': entry}


def load_dataset(path):
    rows = [problem(json.loads(line)) for line in bounded_dataset(path).decode('utf-8').splitlines()]
    if len(rows) != len(TASK_IDS) or {row['task_id'] for row in rows} != set(TASK_IDS):
        raise ValueError('dataset must contain exactly 164 unique HumanEval/0..163 tasks')
    indexed = {row['task_id']: row for row in rows}
    return [indexed[task_id] for task_id in TASK_IDS]


def selected_problems(rows, task_ids):
    if task_ids is None:
        return rows
    if (not isinstance(task_ids, (list, tuple)) or not task_ids
            or any(not isinstance(item, str) or item not in TASK_IDS for item in task_ids)
            or len(set(task_ids)) != len(task_ids)):
        raise ValueError('task IDs must be a nonempty unique subset of HumanEval/0..163')
    indexed = {row['task_id']: row for row in rows}
    return [indexed[task_id] for task_id in task_ids]


def request_body(model, item):
    return {'model': model, 'messages': [{'role': 'user',
        'content': INSTRUCTION + '\n```python\n' + item['prompt'].strip() + '\n```'}],
        'temperature': 0.0, 'seed': SEED, 'max_tokens': MAX_OUTPUT_TOKENS,
        'chat_template_kwargs': {'enable_thinking': False}}


class ObservedStream(httpx.AsyncByteStream):
    """Keep bounded wire evidence, including the terminal marker on empty replies."""

    def __init__(self, inner):
        self.inner, self.wire = inner, b''

    async def __aiter__(self):
        async for chunk in self.inner:
            if len(self.wire) + len(chunk) > RESPONSE_MAX_BYTES:
                raise ValueError('response exceeds byte limit')
            self.wire = self.wire + chunk
            yield chunk

    async def aclose(self):
        await self.inner.aclose()


class ObservedTransport(httpx.AsyncBaseTransport):
    def __init__(self, inner):
        self.inner, self.response_stream, self.status = inner, None, None

    async def handle_async_request(self, request):
        self.response_stream, self.status = None, None
        response = await self.inner.handle_async_request(request)
        self.status = response.status_code
        self.response_stream = ObservedStream(response.stream)
        return httpx.Response(response.status_code, headers=response.headers,
            stream=self.response_stream, extensions=response.extensions)

    async def aclose(self):
        await self.inner.aclose()

    @property
    def wire(self):
        return self.response_stream.wire if self.response_stream is not None else b''


async def terminal_marker(wire):
    """Use the existing SSE parser; an unterminated empty stream is still invalid."""
    async for event in events(httpx.Response(200, content=wire)):
        if event is None:
            return True
    return False


async def checked(row, wire):
    content, reasoning, _, _, usage, finish = stream_parts(row.get('events', []))
    complete = row.get('valid') is True
    if (not complete and not content and not reasoning and row.get('http_status') == 200
            and row.get('error') == 'ValueError: incomplete/empty stream or missing finish reason'):
        complete = await terminal_marker(wire)
    usage_ok = (isinstance(usage, dict) and type(usage.get('prompt_tokens')) is int
        and usage['prompt_tokens'] > 0 and type(usage.get('completion_tokens')) is int
        and 0 <= usage['completion_tokens'] <= MAX_OUTPUT_TOKENS
        and (usage['completion_tokens'] > 0 or not (content or reasoning)))
    valid = bool(complete and row.get('http_status') == 200 and usage_ok
                 and finish in ('stop', 'length'))
    return {**row, 'valid': valid, 'content': content, 'reasoning': reasoning, 'usage': usage,
        'finish_reason': finish, 'raw_sse': wire.decode('utf-8', errors='replace'),
        'response_sha256': hashlib.sha256(wire).hexdigest(),
        'flags': {'empty': not content.strip(), 'truncated': finish == 'length',
                  'reasoning_leak': bool(reasoning) or '<think>' in content or '</think>' in content},
        'validation_error': None if valid else row.get('error', 'HTTP/SSE/token usage contract failed')}


async def request_one(client, model, item, observed):
    body = request_body(model, item)
    started = time.perf_counter()
    try:
        row = await stream_request(client, '/v1/chat/completions', body, REQUEST_TIMEOUT_SECONDS)
        return await checked(row, observed.wire)
    except (Exception, asyncio.CancelledError) as exc:
        # Preserve malformed wire responses and cancellation without retrying.
        return {'valid': False, 'content': '', 'reasoning': '', 'usage': {},
            'request_payload': {**body, 'stream': True, 'stream_options': {'include_usage': True}},
            'http_status': observed.status, 'raw_sse': observed.wire.decode('utf-8', errors='replace'),
            'error': f'{type(exc).__name__}: {exc}', 'elapsed_s': time.perf_counter() - started,
            'cancelled': isinstance(exc, asyncio.CancelledError),
            'flags': {'empty': True, 'truncated': False, 'reasoning_leak': False}}


def progress(rows, total, partial):
    valid = all(row['valid'] for row in rows)
    complete = valid and len(rows) == total
    return {'valid': valid, 'execution_complete': complete,
        'full_dataset_complete': complete and not partial and total == len(TASK_IDS),
        'requested_tasks': total, 'attempted_tasks': len(rows),
        'completed_tasks': sum(row['valid'] for row in rows),
        'flags': {name: sum(row['flags'][name] for row in rows)
                  for name in ('empty', 'truncated', 'reasoning_leak')},
        'generation_elapsed_s': sum(row.get('elapsed_s', 0) for row in rows)}


def write_samples(path, rows, key):
    descriptor, temporary = tempfile.mkstemp(prefix='.samples-', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w') as handle:
            for row in rows:
                sample = redacted({'task_id': row['task_id'], 'solution': row['content']}, key)
                handle.write(json.dumps(sample, ensure_ascii=False, allow_nan=False) + '\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


async def generate_all(url, model, out, rows, partial, key, transport):
    observed = ObservedTransport(LocalTransport(url, key, transport))
    results = []
    async with httpx.AsyncClient(base_url=url, transport=observed, trust_env=False,
                                 timeout=REQUEST_TIMEOUT_SECONDS, follow_redirects=False) as client:
        for index, item in enumerate(rows):
            row = await request_one(client, model, item, observed)
            result = {**row, 'task_id': item['task_id'],
                      'entry_point': item['entry_point'], 'sample_index': index}
            atomic_json(out / 'raw' / f'{index:03d}.json', redacted(result, key))
            retained = {name: result[name] for name in ('task_id', 'content', 'valid', 'flags', 'elapsed_s')}
            results = [*results, retained]
            atomic_json(out / 'progress.json', progress(results, len(rows), partial))
            if result.get('cancelled'):
                raise asyncio.CancelledError
            if not result['valid']:
                return progress(results, len(rows), partial)
    write_samples(out / 'samples.jsonl', results, key)
    return progress(results, len(rows), partial)


def identity(url, model, variant, dataset, rows, partial, authenticated):
    return {'schema': 'thorbench.accuracy-generation.v1', 'endpoint': url, 'model': model,
        'variant': variant, 'authenticated': authenticated, 'dataset': str(Path(dataset).absolute()),
        'dataset_release': 'HumanEvalPlus-v0.1.10', 'dataset_sha256': DATASET_SHA256,
        'dataset_total': len(TASK_IDS), 'task_ids': [row['task_id'] for row in rows], 'partial': partial,
        'scope_note': 'explicit subset; not a full 164-task score' if partial else 'all 164 tasks; one sample each',
        'prompt_source': f'https://github.com/evalplus/evalplus/blob/{EVALPLUS_REVISION}/evalplus/codegen.py#L222',
        'source_sha256': digest_files([Path(__file__), ROOT / 'thorbench/qwen4_bench.py',
            ROOT / 'thorbench/aligned_bench.py', ROOT / 'thorbench/client.py',
            ROOT / 'thorbench/validation/records.py']),
        'concurrency': 1, 'temperature': 0, 'seed': SEED, 'thinking': False,
        'max_output_tokens': MAX_OUTPUT_TOKENS, 'request_timeout_seconds': REQUEST_TIMEOUT_SECONDS,
        'run_timeout_seconds': RUN_TIMEOUT_SECONDS, 'memory_floor_bytes': MEMORY_FLOOR_BYTES,
        'solution_format': 'raw assistant content; official evaluator sanitizes it',
        'server_lifecycle': 'External owner manages startup, cancellation verification and restoration.'}


async def run(url, model, out, variant, *, dataset, key_file=None, task_ids=None, transport=None):
    url = origin(url)
    if model != 'qwen' or not isinstance(variant, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,99}', variant):
        raise ValueError('invalid model alias or variant label')
    rows = selected_problems(load_dataset(dataset), task_ids)
    key, out, partial = read_key(key_file), no_symlink(out), task_ids is not None
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    metadata = redacted(identity(url, model, variant, dataset, rows, partial, bool(key)), key)
    atomic_json(out / 'identity.json', metadata)
    atomic_json(out / 'progress.json', progress([], len(rows), partial))
    started = time.time()
    try:
        before = memory_sample()
        atomic_json(out / 'memory-preflight.json', before)
        if before['available_bytes'] < MEMORY_FLOOR_BYTES:
            raise MemoryLimit('available memory is below the 8 GiB floor')
        result = await guarded(generate_all(url, model, out, rows, partial, key, transport), out)
    except (Exception, asyncio.CancelledError) as exc:
        previous = json.loads((out / 'progress.json').read_text())
        result = {**previous, 'valid': False, 'execution_complete': False, 'full_dataset_complete': False,
            'error': f'{type(exc).__name__}: {exc}', 'request_cancelled_server_cleanup_requires_owner': True}
        atomic_json(out / 'progress.json', redacted(result, key))
        if isinstance(exc, asyncio.CancelledError):
            atomic_json(out / 'summary.json', redacted({**result, 'identity': metadata}, key))
            raise
    memory_path = out / 'memory-summary.json'
    memory = json.loads(memory_path.read_text()) if memory_path.exists() else {'minimum_available_bytes': None}
    document = redacted({**result, 'identity': metadata, 'started_at': started,
                         'finished_at': time.time(), 'memory': memory}, key)
    atomic_json(out / 'summary.json', document)
    return document


async def cli_run(args):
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
        return await run(args.url, args.model, args.out, args.variant, dataset=args.dataset,
            key_file=args.key_file, task_ids=args.task_ids.split(',') if args.task_ids is not None else None)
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
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--variant', required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--key-file', type=Path)
    parser.add_argument('--task-ids', help='explicit comma-separated HumanEval IDs; marked as a partial evaluation')
    args = parser.parse_args(argv)
    try:
        result = asyncio.run(cli_run(args))
    except (OSError, ValueError) as exc:
        print(f'Generation could not start ({type(exc).__name__}).', file=sys.stderr)
        return 2
    print(f'Generation {"completed" if result["valid"] else "failed"}; evidence: {args.out / "summary.json"}')
    if result.get('interrupted'):
        return 128 + result['signal']
    return 0 if result['valid'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
