import asyncio
import json
from pathlib import Path
import signal
import subprocess
import sys

import httpx
import pytest

from thorbench import qwen4_bench as bench


@pytest.fixture(autouse=True)
def bounded_environment(monkeypatch):
    monkeypatch.setattr(bench, 'available_memory', lambda: 16 * 2**30)


@pytest.mark.parametrize('url', ['https://127.0.0.1:8000', 'http://example.com:8000',
    'http://user:pass@localhost:8000', 'http://localhost', 'http://localhost:8000/a',
    'http://localhost:8000/?x=1', 'http://localhost:8000/#x'])
def test_only_explicit_loopback_origins_are_accepted(url):
    with pytest.raises(ValueError):
        bench.origin(url)


def test_origin_normalizes_v1_and_ipv6():
    assert bench.origin('http://localhost:8000/v1/') == 'http://localhost:8000'
    assert bench.origin('http://[::1]:8000') == 'http://[::1]:8000'


def test_key_file_is_bounded_regular_and_never_part_of_identity(tmp_path):
    key = tmp_path / 'key'
    key.write_text('test-secret\n')
    assert bench.read_key(key) == 'test-secret'
    assert bench.read_key(None) == ''
    link = tmp_path / 'link'
    link.symlink_to(key)
    with pytest.raises((ValueError, OSError)):
        bench.read_key(link)
    key.write_text('x' * 4097)
    with pytest.raises(ValueError):
        bench.read_key(key)
    key.write_text('bad key')
    with pytest.raises(ValueError):
        bench.read_key(key)


def test_transport_adds_auth_only_to_exact_origin():
    seen = []
    def handler(request):
        seen.append(request.headers.get('Authorization'))
        return httpx.Response(200)
    async def check():
        transport = bench.LocalTransport('http://localhost:8000', 'secret', httpx.MockTransport(handler))
        async with httpx.AsyncClient(transport=transport) as client:
            await client.get('http://localhost:8000/health')
            with pytest.raises(ValueError, match='origin'):
                await client.get('http://localhost:8001/health')
    asyncio.run(check())
    assert seen == ['Bearer secret']


def row(cached=0, **changes):
    return {'valid': True, 'http_status': 200, 'usage': {'prompt_tokens': 512, 'completion_tokens': 256},
            'finish_reason': 'length', 'cached_tokens': cached, 'elapsed_s': 2,
            'ttft_generation_s': .1, 'decode_chunk_estimate_tps': 130, **changes}


@pytest.mark.parametrize('change', [{'http_status': 503}, {'finish_reason': 'stop'},
    {'usage': {'prompt_tokens': 511, 'completion_tokens': 256}}, {'cached_tokens': 1},
    {'cached_tokens': False}, {'valid': False}])
def test_fixed_validation_rejects_incomplete_or_cached_samples(change):
    assert not bench.checked(row(**change), 512)['valid']


def test_unreported_cache_is_separate_and_not_rankable():
    value = bench.checked(row(cached=None), 512)
    assert value['valid'] and value['cache_state'] == 'unreported'
    assert not value['ranking_eligible']
    assert bench.checked(row(), 512)['ranking_eligible']


def fixed_handler(request):
    body = json.loads(request.content)
    assert request.headers.get('Authorization') == 'Bearer test-secret'
    if request.url.path == '/tokenize':
        return httpx.Response(200, json={'tokens': [7] * 18000})
    assert request.url.path == '/v1/completions'
    assert body['max_tokens'] == 256 and body['ignore_eos'] and body['temperature'] == 0
    events = [{'choices': [{'text': 'one'}]},
              {'choices': [{'text': ' two', 'finish_reason': 'length'}]},
              {'choices': [], 'usage': {'prompt_tokens': len(body['prompt']), 'completion_tokens': 256,
                                       'prompt_tokens_details': {'cached_tokens': 0}}}]
    data = ''.join('data: ' + json.dumps(event) + '\n\n' for event in events) + 'data: [DONE]\n\n'
    return httpx.Response(200, text=data)


def test_fixed_run_records_fifteen_requests_without_secret(tmp_path):
    key = tmp_path / 'key'
    key.write_text('test-secret')
    out = tmp_path / 'run'
    result = asyncio.run(bench.run('http://localhost:8000', 'qwen', out, 'baseline', 'fixed',
                                  key_file=key, transport=httpx.MockTransport(fixed_handler)))
    assert result['valid'] and result['fixed']['ranking_eligible']
    assert [group['measured_requests'] for group in result['fixed']['groups']] == [3, 3, 3]
    assert len(list((out / 'fixed').glob('p*/*.json'))) == 15
    assert result['memory']['minimum_available_bytes'] == 16 * 2**30
    for path in out.rglob('*.json'):
        assert 'test-secret' not in path.read_text()
    assert (out / 'summary.json').stat().st_mode & 0o077 == 0


@pytest.mark.parametrize('payload', [{'input_ids': [1] * 18000}, {'tokens': [True] * 18000},
                                    {'tokens': [1] * 4}])
def test_unknown_or_invalid_tokenizer_contract_stops_before_generation(tmp_path, payload):
    def handler(request):
        assert request.url.path == '/tokenize'
        body = json.loads(request.content)
        assert body['model'] == 'qwen' and body['add_special_tokens'] is True
        assert isinstance(body['prompt'], str)
        return httpx.Response(200, json=payload)
    result = asyncio.run(bench.run('http://localhost:8000', 'qwen', tmp_path / 'run', 'x', 'fixed',
                                  transport=httpx.MockTransport(handler)))
    assert not result['valid'] and 'tokenizer' in result['error']


def test_sglang_usage_without_cache_report_is_kept_but_not_ranked(tmp_path):
    def handler(request):
        if request.url.path == '/tokenize':
            return httpx.Response(200, json={'tokens': [7] * 18000, 'count': 18000, 'max_model_len': 32768})
        body = json.loads(request.content)
        event = {'choices': [{'text': 'ok', 'finish_reason': 'length'}],
                 'usage': {'prompt_tokens': len(body['prompt']), 'completion_tokens': 256,
                           'prompt_tokens_details': None}}
        return httpx.Response(200, text='data: ' + json.dumps(event) + '\n\ndata: [DONE]\n\n')
    result = asyncio.run(bench.run('http://localhost:8000', 'qwen', tmp_path / 'run', 'sglang', 'fixed',
                                  transport=httpx.MockTransport(handler)))
    assert result['valid'] and not result['fixed']['ranking_eligible']
    assert all(group['cache_unreported_requests'] == 5 for group in result['fixed']['groups'])


def test_preflight_memory_failure_never_calls_model(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, 'available_memory', lambda: 7 * 2**30)
    def forbidden(request):
        pytest.fail('request started below memory floor')
    result = asyncio.run(bench.run('http://localhost:8000', 'qwen', tmp_path / 'run', 'x', 'fixed',
                                  transport=httpx.MockTransport(forbidden)))
    assert not result['valid'] and 'memory' in result['error'].lower()


def test_memory_drop_cancels_pending_work_and_records_failure(tmp_path, monkeypatch):
    values = iter([16 * 2**30, 16 * 2**30, 7 * 2**30])
    monkeypatch.setattr(bench, 'available_memory', lambda: next(values, 7 * 2**30))
    monkeypatch.setattr(bench, 'MEMORY_POLL_SECONDS', .001)
    async def handler(request):
        await asyncio.sleep(10)
        return httpx.Response(200)
    result = asyncio.run(bench.run('http://localhost:8000', 'qwen', tmp_path / 'run', 'x', 'fixed',
                                  transport=httpx.MockTransport(handler)))
    assert not result['valid'] and 'memory' in result['error'].lower()
    assert result['memory']['minimum_available_bytes'] == 7 * 2**30


def test_fixed_failure_stops_before_coding(tmp_path, monkeypatch):
    async def forbidden(*args, **kwargs):
        pytest.fail('coding must not run after fixed failure')
    monkeypatch.setattr(bench, 'coding', forbidden)
    def handler(request):
        if request.url.path == '/tokenize':
            return httpx.Response(200, json={'tokens': [1] * 18000})
        return httpx.Response(503)
    result = asyncio.run(bench.run('http://localhost:8000', 'qwen', tmp_path / 'run', 'x', 'all',
                                  transport=httpx.MockTransport(handler)))
    assert not result['valid'] and 'coding' not in result


def test_output_directory_cannot_be_reused(tmp_path):
    with pytest.raises(FileExistsError):
        asyncio.run(bench.run('http://localhost:8000', 'qwen', tmp_path, 'x', 'fixed'))


def test_timeout_is_bounded_and_recorded(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, 'RUN_TIMEOUT_SECONDS', .005)
    async def handler(request):
        await asyncio.sleep(10)
    result = asyncio.run(bench.run('http://localhost:8000', 'qwen', tmp_path / 'run', 'x', 'fixed',
                                  transport=httpx.MockTransport(handler)))
    assert not result['valid'] and 'TimeoutError' in result['error']


def test_frozen_loader_records_all_sources_and_contract():
    module, identity = bench.frozen_coding()
    assert callable(module.benchmark)
    assert len(identity['source_sha256']) == 6
    assert identity['fixture_sha256'] == module.evaluator.fixtures.digest()
    assert identity['sandbox_image'] == bench.SANDBOX_IMAGE


def test_coding_reuses_frozen_contract_with_auth_and_redacts_evidence(tmp_path, monkeypatch):
    class Module:
        async def benchmark(self, url, model, **kwargs):
            assert kwargs['seed'] == 20261104 and kwargs['max_turns'] == 8
            assert kwargs['timeout'] == 120 and kwargs['sandbox_image'] == bench.SANDBOX_IMAGE
            async with httpx.AsyncClient(transport=kwargs['transport']) as client:
                await client.get(url + '/health')
            kwargs['out'].mkdir()
            (kwargs['out'] / 'completion.json').write_text(json.dumps({'echo': 'test-secret'}))
            return {'summary': {'execution_complete': True, 'quality_passed': False, 'passed_tasks': 2}}
    monkeypatch.setattr(bench, 'frozen_coding', lambda: (Module(), {'fixture_sha256': 'abc'}))
    key = tmp_path / 'key'; key.write_text('test-secret')
    def handler(request):
        assert request.headers['Authorization'] == 'Bearer test-secret'
        return httpx.Response(200)
    result = asyncio.run(bench.run('http://localhost:8000', 'qwen', tmp_path / 'run', 'x', 'coding',
                                  key_file=key, transport=httpx.MockTransport(handler)))
    assert result['valid'] and not result['coding']['summary']['quality_passed']
    assert 'test-secret' not in (tmp_path / 'run/coding/completion.json').read_text()


def test_key_is_redacted_from_error_and_nested_artifacts(tmp_path, monkeypatch):
    key = tmp_path / 'key'; key.write_text('test-secret')
    def handler(request):
        raise ValueError('test-secret from remote')
    result = asyncio.run(bench.run('http://localhost:8000', 'qwen', tmp_path / 'run', 'x', 'fixed',
                                  key_file=key, transport=httpx.MockTransport(handler)))
    assert 'test-secret' not in json.dumps(result)
    assert '[REDACTED]' in result['error']


def test_memory_observation_error_is_fail_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, 'available_memory', lambda: None)
    result = asyncio.run(bench.run('http://localhost:8000', 'qwen', tmp_path / 'run', 'x', 'fixed'))
    assert not result['valid'] and 'memory observation' in result['error']


def test_cancellation_is_not_silently_converted_to_success(tmp_path):
    async def handler(request):
        raise asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(bench.run('http://localhost:8000', 'qwen', tmp_path / 'run', 'x', 'fixed',
                             transport=httpx.MockTransport(handler)))
    assert not json.loads((tmp_path / 'run/summary.json').read_text())['valid']


def test_incomplete_frozen_harness_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, 'FROZEN_CODING', tmp_path)
    with pytest.raises(ValueError, match='incomplete'):
        bench.frozen_coding()


def test_symlink_coding_evidence_is_rejected(tmp_path):
    original = tmp_path / 'original.json'; original.write_text('{}')
    directory = tmp_path / 'coding'; directory.mkdir()
    (directory / 'link.json').symlink_to(original)
    with pytest.raises(ValueError, match='symlink'):
        bench.sanitize_coding(directory, 'secret')


@pytest.mark.parametrize('field,value', [('model', 'other'), ('mode', 'bad'), ('variant', '../x')])
def test_invalid_contract_rejected_before_output(tmp_path, field, value):
    kwargs = {'url': 'http://localhost:8000', 'model': 'qwen', 'out': tmp_path / 'new',
              'variant': 'x', 'mode': 'fixed', field: value}
    with pytest.raises(ValueError):
        asyncio.run(bench.run(**kwargs))
    assert not (tmp_path / 'new').exists()


def test_cli_exit_status_and_no_secrets_on_stdout(tmp_path, monkeypatch, capsys):
    async def fake(*args, **kwargs):
        return {'valid': False, 'error': 'details stay in report'}
    monkeypatch.setattr(bench, 'run', fake)
    assert bench.main(['--url', 'http://localhost:8000', '--model', 'qwen', '--out', str(tmp_path / 'x'),
                       '--variant', 'base', '--mode', 'fixed']) == 1
    assert 'details stay in report' not in capsys.readouterr().out


@pytest.mark.parametrize('signum', [signal.SIGTERM, signal.SIGINT])
def test_cli_signal_waits_for_cleanup_even_after_second_signal(tmp_path, signum):
    program = '''
import asyncio
from pathlib import Path
import signal
import sys
from thorbench import qwen4_bench as bench

out = Path(sys.argv[1])
previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
bench.available_memory = lambda: 16 * 2**30
async def coding(url, model, directory, key, transport):
    directory.mkdir()
    print('READY', flush=True)
    try:
        await asyncio.sleep(30)
    finally:
        print('CLEANUP_STARTED', flush=True)
        await asyncio.sleep(.05)
        (directory / 'cleanup.done').write_text('done')
bench.coding = coding
code = bench.main(['--url', 'http://localhost:8000', '--out', str(out),
                   '--variant', 'signal-test', '--mode', 'coding'])
assert all(signal.getsignal(sig) == handler for sig, handler in previous.items())
raise SystemExit(code)
'''
    process = subprocess.Popen([sys.executable, '-c', program, str(tmp_path / 'run')],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert process.stdout.readline().strip() == 'READY'
        process.send_signal(signum)
        assert process.stdout.readline().strip() == 'CLEANUP_STARTED'
        process.send_signal(signum)
        _, stderr = process.communicate(timeout=5)
        assert process.returncode == 128 + signum, stderr
        assert (tmp_path / 'run/coding/cleanup.done').read_text() == 'done'
        assert not json.loads((tmp_path / 'run/summary.json').read_text())['valid']
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=5)
