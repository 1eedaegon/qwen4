import asyncio
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import httpx
import pytest

from thorbench import accuracy_generate as generate
from thorbench import qwen4_bench


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    rows = [{'task_id': f'HumanEval/{i}', 'prompt': f'def solve_{i}(x):\n    """Return x."""\n',
             'entry_point': f'solve_{i}', 'canonical_solution': 'ANSWER_CANARY',
             'test': 'TEST_CANARY'} for i in range(164)]
    path = tmp_path / 'dataset.jsonl'
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    monkeypatch.setattr(generate, 'DATASET_SHA256', hashlib.sha256(path.read_bytes()).hexdigest())
    monkeypatch.setattr(qwen4_bench, 'available_memory', lambda: 16 * 2**30)
    return path


def response(content='```python\ndef solve(x):\n    return x\n```', *, finish='stop',
             completion=12, done=True, reasoning='', usage=True):
    events = [{'choices': [{'index': 0, 'delta': {'content': content, 'reasoning_content': reasoning},
                           'finish_reason': finish}]}]
    if usage:
        events += [{'choices': [], 'usage': {'prompt_tokens': 80, 'completion_tokens': completion}}]
    wire = ''.join('data: ' + json.dumps(event) + '\n\n' for event in events)
    return httpx.Response(200, text=wire + ('data: [DONE]\n\n' if done else ''))


def execute(tmp_path, dataset, handler, **kwargs):
    return asyncio.run(generate.run('http://localhost:8000', 'qwen', tmp_path / 'run', 'off',
        dataset=dataset, transport=httpx.MockTransport(handler), **kwargs))


def test_full_run_uses_only_prompts_and_keeps_raw_chat_text(tmp_path, dataset):
    seen = []
    def handler(request):
        body = json.loads(request.content)
        seen.append(body)
        assert request.url.path == '/v1/chat/completions'
        assert len(body['messages']) == 1 and body['messages'][0]['role'] == 'user'
        assert 'ANSWER_CANARY' not in request.content.decode()
        assert 'TEST_CANARY' not in request.content.decode()
        assert body['temperature'] == 0 and body['seed'] == 20261104
        assert body['max_tokens'] == 2048 and body['chat_template_kwargs'] == {'enable_thinking': False}
        assert 'ignore_eos' not in body and body['stream_options'] == {'include_usage': True}
        return response()
    result = execute(tmp_path, dataset, handler)
    assert result['valid'] and result['execution_complete'] and result['full_dataset_complete']
    assert result['completed_tasks'] == 164 and len(seen) == 164
    assert seen[0]['messages'][0]['content'] == generate.INSTRUCTION + '\n```python\ndef solve_0(x):\n    """Return x."""\n```'
    samples = [json.loads(line) for line in (tmp_path / 'run/samples.jsonl').read_text().splitlines()]
    assert len(samples) == 164 and samples[0]['solution'].startswith('```python')
    assert set(samples[0]) == {'task_id', 'solution'}
    assert result['identity']['dataset_sha256'] == generate.DATASET_SHA256
    assert result['identity']['source_sha256']
    assert len(list((tmp_path / 'run/raw').glob('*.json'))) == 164
    assert (tmp_path / 'run/samples.jsonl').stat().st_mode & 0o077 == 0


def test_explicit_subset_is_marked_partial_and_preserves_order(tmp_path, dataset):
    result = execute(tmp_path, dataset, lambda _: response(), task_ids=['HumanEval/9', 'HumanEval/2'])
    assert result['valid'] and result['execution_complete'] and not result['full_dataset_complete']
    assert result['identity']['partial'] and result['requested_tasks'] == 2
    assert result['identity']['task_ids'] == ['HumanEval/9', 'HumanEval/2']
    assert 'not a full 164-task score' in result['identity']['scope_note']


@pytest.mark.parametrize('ids', [[], ['HumanEval/0', 'HumanEval/0'], ['HumanEval/164'], ['../bad'], 'HumanEval/0'])
def test_bad_subsets_are_rejected_before_output(tmp_path, dataset, ids):
    with pytest.raises(ValueError):
        execute(tmp_path, dataset, lambda _: response(), task_ids=ids)
    assert not (tmp_path / 'run').exists()


@pytest.mark.parametrize('change', ['duplicate', 'missing', 'entry', 'prompt', 'wrong_function'])
def test_dataset_contract_rejects_malformed_rows(dataset, monkeypatch, change):
    rows = [json.loads(line) for line in dataset.read_text().splitlines()]
    if change == 'duplicate':
        rows[-1] = rows[0]
    elif change == 'missing':
        rows = rows[:-1]
    elif change == 'entry':
        rows[0] = {**rows[0], 'entry_point': 'not valid'}
    elif change == 'prompt':
        rows[0] = {**rows[0], 'prompt': ''}
    else:
        rows[0] = {**rows[0], 'entry_point': 'absent'}
    dataset.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    monkeypatch.setattr(generate, 'DATASET_SHA256', hashlib.sha256(dataset.read_bytes()).hexdigest())
    with pytest.raises(ValueError):
        generate.load_dataset(dataset)


def test_dataset_rejects_hash_mismatch_symlink_fifo_and_oversize(tmp_path, dataset, monkeypatch):
    monkeypatch.setattr(generate, 'DATASET_SHA256', '0' * 64)
    with pytest.raises(ValueError, match='SHA256'):
        generate.load_dataset(dataset)
    link = tmp_path / 'link'; link.symlink_to(dataset)
    with pytest.raises((OSError, ValueError)):
        generate.load_dataset(link)
    fifo = tmp_path / 'fifo'; os.mkfifo(fifo)
    with pytest.raises(ValueError, match='regular'):
        generate.load_dataset(fifo)
    monkeypatch.setattr(generate, 'DATASET_MAX_BYTES', 8)
    with pytest.raises(ValueError, match='limit'):
        generate.load_dataset(dataset)


@pytest.mark.parametrize('kwargs,flag', [({'content': '', 'completion': 0}, 'empty'),
    ({'content': 'I cannot solve this.'}, None), ({'finish': 'length', 'completion': 2048}, 'truncated'),
    ({'reasoning': 'unexpected thoughts'}, 'reasoning_leak')])
def test_empty_refusal_length_and_reasoning_are_retained(tmp_path, dataset, kwargs, flag):
    result = execute(tmp_path, dataset, lambda _: response(**kwargs), task_ids=['HumanEval/0'])
    assert result['valid'] and result['completed_tasks'] == 1
    raw = json.loads((tmp_path / 'run/raw/000.json').read_text())
    assert flag is None or raw['flags'][flag]
    sample = json.loads((tmp_path / 'run/samples.jsonl').read_text())
    assert sample['solution'] == kwargs.get('content', '```python\ndef solve(x):\n    return x\n```')


@pytest.mark.parametrize('kind', ['http', 'done', 'usage', 'too_many_tokens', 'empty_missing_done', 'malformed'])
def test_transport_or_usage_failure_stops_without_retry(tmp_path, dataset, kind):
    seen = []
    def handler(request):
        seen.append(request)
        if kind == 'http':
            return httpx.Response(503)
        if kind == 'malformed':
            return httpx.Response(200, text='data: {bad}\n\n')
        return response(done=kind not in ('done', 'empty_missing_done'), usage=kind != 'usage',
            content='' if kind == 'empty_missing_done' else 'answer',
            completion=2049 if kind == 'too_many_tokens' else 3)
    result = execute(tmp_path, dataset, handler)
    assert not result['valid'] and not result['execution_complete'] and len(seen) == 1
    assert not (tmp_path / 'run/samples.jsonl').exists()
    assert (tmp_path / 'run/raw/000.json').exists()
    assert not json.loads((tmp_path / 'run/progress.json').read_text())['valid']


def test_secret_echo_redacted_in_every_artifact(tmp_path, dataset):
    key = tmp_path / 'key'; key.write_text('test-secret-token')
    def handler(request):
        assert request.headers['Authorization'] == 'Bearer test-secret-token'
        return response(content='test-secret-token')
    result = execute(tmp_path, dataset, handler, key_file=key, task_ids=['HumanEval/0'])
    assert result['valid']
    for path in (tmp_path / 'run').rglob('*'):
        if path.is_file():
            assert 'test-secret-token' not in path.read_text()


def test_memory_preflight_cancels_before_request(tmp_path, dataset, monkeypatch):
    monkeypatch.setattr(qwen4_bench, 'available_memory', lambda: 7 * 2**30)
    result = execute(tmp_path, dataset, lambda _: pytest.fail('memory gate bypassed'))
    assert not result['valid'] and 'memory' in result['error'].lower()


def test_cancel_records_failure_and_closes_transport(tmp_path, dataset):
    closed = []
    class CancelTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            raise asyncio.CancelledError
        async def aclose(self):
            closed.append(True)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(generate.run('http://localhost:8000', 'qwen', tmp_path / 'run', 'off',
            dataset=dataset, transport=CancelTransport()))
    assert closed and not json.loads((tmp_path / 'run/summary.json').read_text())['valid']
    assert json.loads((tmp_path / 'run/raw/000.json').read_text())['cancelled']


@pytest.mark.parametrize('wire', ['data: []\n\n', 'data: {"choices": [{"delta": {"content": 7}}]}\n\n'])
def test_malformed_event_shapes_are_saved_and_stop(tmp_path, dataset, wire):
    result = execute(tmp_path, dataset, lambda _: httpx.Response(200, text=wire))
    assert not result['valid'] and result['attempted_tasks'] == 1
    assert json.loads((tmp_path / 'run/raw/000.json').read_text())['raw_sse'] == wire


def test_response_byte_cap_stops_batch(tmp_path, dataset, monkeypatch):
    monkeypatch.setattr(generate, 'RESPONSE_MAX_BYTES', 32)
    result = execute(tmp_path, dataset, lambda _: response(content='x' * 100))
    assert not result['valid'] and result['attempted_tasks'] == 1


@pytest.mark.parametrize('model,variant', [('other', 'off'), ('qwen', '../escape'), ('qwen', None)])
def test_invalid_model_variant_rejected_before_output(tmp_path, dataset, model, variant):
    with pytest.raises(ValueError):
        asyncio.run(generate.run('http://localhost:8000', model, tmp_path / 'run', variant, dataset=dataset))
    assert not (tmp_path / 'run').exists()


@pytest.mark.parametrize('status,expected', [(True, 0), (False, 1), ('error', 2)])
def test_cli_return_codes_and_subset_forwarding(tmp_path, monkeypatch, capsys, status, expected):
    async def fake(*args, **kwargs):
        assert kwargs['task_ids'] == ['HumanEval/4', 'HumanEval/9']
        if status == 'error':
            raise ValueError('private startup detail')
        return {'valid': status}
    monkeypatch.setattr(generate, 'run', fake)
    result = generate.main(['--url', 'http://localhost:8000', '--out', str(tmp_path / 'out'),
        '--variant', 'off', '--dataset', 'unused', '--task-ids', 'HumanEval/4,HumanEval/9'])
    assert result == expected
    captured = capsys.readouterr()
    assert 'private startup detail' not in captured.out + captured.err


@pytest.mark.parametrize('signum', [signal.SIGTERM, signal.SIGINT])
def test_cli_first_signal_cancels_once_and_waits_for_cleanup(tmp_path, signum):
    program = '''
import asyncio
from pathlib import Path
import signal, sys
from thorbench import accuracy_generate as generate
out = Path(sys.argv[1])
previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
async def fake(*args, **kwargs):
    print('READY', flush=True)
    try:
        await asyncio.sleep(30)
    finally:
        print('CLEANUP', flush=True)
        await asyncio.sleep(.05)
        out.write_text('closed')
generate.run = fake
code = generate.main(['--url','http://localhost:8000','--out',str(out),'--variant','off','--dataset','unused'])
assert all(signal.getsignal(sig) == handler for sig, handler in previous.items())
raise SystemExit(code)
'''
    process = subprocess.Popen([sys.executable, '-c', program, str(tmp_path / 'closed')],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert process.stdout.readline().strip() == 'READY'
        process.send_signal(signum)
        assert process.stdout.readline().strip() == 'CLEANUP'
        process.send_signal(signum)
        _, stderr = process.communicate(timeout=5)
        assert process.returncode == 128 + signum, stderr
        assert (tmp_path / 'closed').read_text() == 'closed'
    finally:
        if process.poll() is None:
            process.kill(); process.communicate(timeout=5)
