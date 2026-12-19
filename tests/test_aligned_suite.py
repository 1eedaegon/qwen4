import asyncio
import json

import httpx
import pytest

from thorbench import aligned_suite as suite


def test_exact_prompt_uses_model_tokenizer_and_rejects_short_output():
    async def run():
        def handler(request):
            data = json.loads(request.content)
            assert data['model'] == 'qwen'
            assert data['add_special_tokens'] is True
            return httpx.Response(200, json={'tokens': [1, 2, 3]})
        async with httpx.AsyncClient(base_url='http://local', transport=httpx.MockTransport(handler)) as client:
            assert await suite.prompt_tokens(client, 2, 'fixed') == [1, 2]
            with pytest.raises(ValueError, match='tokenizer'):
                await suite.prompt_tokens(client, 4, 'fixed')
    asyncio.run(run())


def test_summary_keeps_invalid_requests_out_of_performance_ranking():
    rows = [{'valid': True, 'usage': {'prompt_tokens': 512, 'completion_tokens': 256},
             'elapsed_s': 10, 'ttft_generation_s': 1, 'max_generation_gap_s': .1},
            {'valid': False, 'error': 'failed'}]
    assert suite.summary(rows, 512, 256)['e2e_tps'] is None
    assert not suite.summary(rows[:1], 511, 256)['valid']
    good = suite.summary(rows[:1], 512, 256)
    assert good['valid'] and good['e2e_tps'] == 25.6


def test_fixed_workload_excludes_two_warmups_and_saves_all_evidence(tmp_path, monkeypatch):
    calls = []
    async def tokens(client, count, salt):
        return [1] * count
    async def request(client, url, body, timeout):
        calls.append(body)
        return {'valid': True, 'usage': {'prompt_tokens': len(body['prompt']),
                    'completion_tokens': body['max_tokens']}, 'elapsed_s': 10,
                'ttft_generation_s': 1, 'max_generation_gap_s': .1}
    monkeypatch.setattr(suite, 'prompt_tokens', tokens)
    monkeypatch.setattr(suite, 'stream_request', request)
    result = asyncio.run(suite.fixed('http://local', tmp_path/'fixed.json'))
    assert len(calls) == 8 and len(result['requests']) == 6 and len(result['warmups']) == 2
    assert all(body['ignore_eos'] and body['seed'] == 20261104 for body in calls)
    assert json.loads((tmp_path/'fixed.json').read_text())['summary']['valid']


def test_history_reuses_identical_prefix_but_reports_cache_as_unknown(tmp_path, monkeypatch):
    async def tokens(client, count, salt):
        return [1] * count
    async def request(client, url, body, timeout):
        return {'valid': True, 'usage': {'prompt_tokens': len(body['prompt']), 'completion_tokens': 128},
                'ttft_generation_s': 2, 'elapsed_s': 5, 'cached_tokens': None}
    monkeypatch.setattr(suite, 'prompt_tokens', tokens)
    monkeypatch.setattr(suite, 'stream_request', request)
    result = asyncio.run(suite.history('http://local', tmp_path/'history.json', [2048]))
    assert len(result['requests']) == 3
    assert result['requests'][2]['input_tokens'] == 4096
    assert result['requests'][2]['phase'] == 'history-plus-new-2k'
    assert result['requests'][1]['cache_state'] == 'unreported'
    assert result['requests'][1]['uncached_prefill_estimate_tps'] is None


def test_stream_latency_probes_measure_concurrent_requests(tmp_path, monkeypatch):
    active = 0
    peak = 0
    async def request(client, url, body, timeout):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(.001)
        active -= 1
        return {'valid': True, 'usage': {'completion_tokens': 20}, 'request_payload': body}
    monkeypatch.setattr(suite, 'stream_request', request)
    rows = asyncio.run(suite.chat_probes('http://local', tmp_path/'stream.json', concurrency=4))
    assert len(rows) == 8 and peak == 4
    saved = json.loads((tmp_path/'stream.json').read_text())
    assert len(saved['waves']) == 2
    assert all(wave['aggregate_tps'] > 0 for wave in saved['waves'])


@pytest.mark.parametrize('content,passes', [('4',True), ('4.',True), ('garbled',False)])
def test_readiness_probe_rejects_unusable_text_before_benchmark(tmp_path, monkeypatch, content, passes):
    async def request(*args):
        return {'valid': True, 'content': content, 'finish_reason': 'stop'}
    monkeypatch.setattr(suite, 'stream_request', request)
    if passes:
        assert asyncio.run(suite.sanity('http://local', tmp_path/'sanity.json'))['passed']
    else:
        with pytest.raises(RuntimeError, match='readiness'):
            asyncio.run(suite.sanity('http://local', tmp_path/'sanity.json'))


def test_cpu_comparison_isolates_cache_without_changing_prompt(tmp_path, monkeypatch):
    calls = []
    async def tokens(client, count, salt):
        return list(range(count))
    async def request(client, url, body, timeout):
        calls.append(body)
        return {'valid': True, 'usage': {'prompt_tokens': 512, 'completion_tokens': 256},
                'elapsed_s': 10, 'ttft_generation_s': 1, 'max_generation_gap_s': .1}
    monkeypatch.setattr(suite, 'prompt_tokens', tokens)
    monkeypatch.setattr(suite, 'stream_request', request)
    asyncio.run(suite.fixed('http://local', tmp_path/'a.json', cache_salt='phase-a'))
    asyncio.run(suite.fixed('http://local', tmp_path/'b.json', cache_salt='phase-b'))
    assert all(row['cache_salt'] == 'phase-a' for row in calls[:8])
    assert all(row['cache_salt'] == 'phase-b' for row in calls[8:])
    assert [row['prompt'] for row in calls[:8]] == [row['prompt'] for row in calls[8:]]
