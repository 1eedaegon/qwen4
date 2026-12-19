import asyncio
import json

import httpx
import pytest

from thorbench import aligned_bench as bench


@pytest.fixture
def script(tmp_path):
    path = tmp_path / 'sgbench.sh'
    path.write_text('\n'.join(f'{name}_prompts=(\n"{name} one"\n"{name} two"\n)'
                              for name in ('qa', 'code', 'json', 'math', 'longcode')))
    return path


def response(text='answer', count=8, finish='stop'):
    return {'choices': [{'message': {'content': text}, 'finish_reason': finish}],
            'usage': {'prompt_tokens': 10, 'completion_tokens': count}}


def test_parallel_forum_preserves_prompts_caps_and_overlapping_requests(script):
    active, peak, payloads = 0, 0, []
    async def handler(request):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        payloads.append(json.loads(request.content))
        await asyncio.sleep(.001)
        active -= 1
        return httpx.Response(200, json=response())
    result = asyncio.run(bench.forum('http://localhost:18080', 'qwen', script,
        concurrency=2, repeats=1, thinking=False, transport=httpx.MockTransport(handler)))
    assert peak == 2
    assert len(result['waves']) == 5 and len(result['requests']) == 10
    assert all(p['max_tokens'] == 512 and p['chat_template_kwargs']['enable_thinking'] is False for p in payloads)
    assert [p['messages'][0]['content'] for p in payloads[:2]] == ['qa one', 'qa two']
    assert result['summary']['valid']
    assert result['summary']['aggregate_tps'] == pytest.approx(80 / sum(w['wall_s'] for w in result['waves']))


def test_single_forum_preserves_original_caps_and_no_implicit_thinking(script):
    payloads = []
    def handler(request):
        payloads.append(json.loads(request.content))
        return httpx.Response(200, json=response(finish='length'))
    result = asyncio.run(bench.forum('http://localhost:18080', 'qwen', script,
        repeats=1, transport=httpx.MockTransport(handler)))
    assert [p['max_tokens'] for p in payloads] == [256, 512, 1024, 64, 2048]
    assert all('chat_template_kwargs' not in p for p in payloads)
    assert result['summary']['length_requests'] == 5
    assert result['summary']['complete_answers'] == 0


def test_failed_wave_invalidates_whole_throughput_and_keeps_error(script):
    count = 0
    def handler(request):
        nonlocal count
        count += 1
        return httpx.Response(500, text='server failed') if count == 1 else httpx.Response(200, json=response())
    result = asyncio.run(bench.forum('http://localhost:18080', 'qwen', script,
        repeats=1, transport=httpx.MockTransport(handler)))
    assert result['summary']['aggregate_tps'] is None
    assert not result['summary']['valid']
    assert result['requests'][0]['response_text'] == 'server failed'
    assert len(result['requests']) == 5


@pytest.mark.parametrize('options', [{'concurrency': 0}, {'concurrency': True}, {'repeats': 0},
                                    {'timeout': float('inf')}, {'thinking': 'false'}])
def test_invalid_contract_fails_before_requests(script, options):
    with pytest.raises(ValueError):
        asyncio.run(bench.forum('http://localhost:18080', 'qwen', script, **options))


def test_insufficient_prompt_pool_cannot_silently_duplicate_streams(script):
    with pytest.raises(ValueError, match='prompt'):
        asyncio.run(bench.forum('http://localhost:18080', 'qwen', script, concurrency=4))


def test_stream_metrics_count_reasoning_as_first_generation_and_preserve_content():
    events = [(1., {'choices': [{'delta': {'reasoning': 'think'}}]}),
              (3., {'choices': [{'delta': {'content': 'answer'}}]}),
              (4., {'choices': [{'delta': {}, 'finish_reason': 'stop'}],
                     'usage': {'prompt_tokens': 50, 'completion_tokens': 10,
                               'prompt_tokens_details': {'cached_tokens': 40}}})]
    row = bench.stream_result(events, 0., 5., True)
    assert row['ttft_generation_s'] == 1 and row['ttft_content_s'] == 3
    assert row['max_generation_gap_s'] == 2 and row['e2e_tps'] == 2
    assert row['cached_tokens'] == 40 and row['stream_chunks'] == 2
    assert row['reasoning'] == 'think' and row['content'] == 'answer'
    assert row['decode_chunk_estimate_tps'] == 4.5


@pytest.mark.parametrize('done,usage', [(False, {'prompt_tokens': 2, 'completion_tokens': 3}),
                                     (True, {}), (True, {'prompt_tokens': 2, 'completion_tokens': True})])
def test_stream_rejects_truncation_and_missing_authoritative_usage(done, usage):
    events = [(1., {'choices': [{'delta': {'content': 'x'}, 'finish_reason': 'stop'}], 'usage': usage})]
    with pytest.raises(ValueError):
        bench.stream_result(events, 0., 2., done)


def test_stream_client_keeps_failed_events_and_http_status():
    payload = {'model': 'qwen', 'messages': [{'role': 'user', 'content': 'hello'}], 'max_tokens': 8}
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(503))) as client:
            return await bench.stream_request(client, 'http://localhost/v1/chat/completions', payload, 2)
    row = asyncio.run(run())
    assert not row['valid'] and row['http_status'] == 503 and row['error']


def test_stream_client_preserves_usage_only_event_and_done():
    chunks = [{'choices': [{'delta': {'content': 'hello'}}]},
              {'choices': [{'delta': {}, 'finish_reason': 'stop'}]},
              {'choices': [], 'usage': {'prompt_tokens': 4, 'completion_tokens': 1}}]
    data = ''.join('data: '+json.dumps(c)+'\n\n' for c in chunks)+'data: [DONE]\n\n'
    async def run():
        transport = httpx.MockTransport(lambda req: httpx.Response(200, text=data))
        async with httpx.AsyncClient(transport=transport) as client:
            return await bench.stream_request(client, 'http://localhost/v1/chat/completions', {}, 2)
    row = asyncio.run(run())
    assert row['valid'] and row['content'] == 'hello' and len(row['events']) == 3


def test_completion_api_text_and_no_body_reasoning_are_distinct():
    row = bench.stream_result([(1., {'choices': [{'text': 'hello', 'finish_reason': 'length'}],
        'usage': {'prompt_tokens': 4, 'completion_tokens': 1}})], 0., 2., True)
    assert row['ttft_content_s'] == 1 and row['decode_chunk_estimate_tps'] is None
    thought = bench.stream_result([(1., {'choices': [{'delta': {'reasoning_content': 'x'}, 'finish_reason': 'length'}],
        'usage': {'prompt_tokens': 4, 'completion_tokens': 1}})], 0., 2., True)
    assert thought['ttft_generation_s'] == 1 and thought['ttft_content_s'] is None


def test_cli_saves_progress_and_returns_nonzero_for_invalid_run(script, tmp_path, monkeypatch):
    out = tmp_path / 'result.json'
    async def forum(*args, **kwargs):
        result = {'summary': {'valid': False}}
        kwargs['on_result'](result)
        return result
    monkeypatch.setattr(bench, 'forum', forum)
    assert bench.main(['--url', 'http://localhost', '--model', 'qwen', '--script', str(script),
                       '--out', str(out)]) == 1
    assert not json.loads(out.read_text())['summary']['valid']


def test_nullable_prompt_details_does_not_discard_valid_stream():
    result = bench.stream_result([(1., {'choices': [{'text': 'x', 'finish_reason': 'stop'}],
        'usage': {'prompt_tokens': 4, 'completion_tokens': 1, 'prompt_tokens_details': None}})], 0., 2., True)
    assert result['valid'] and result['cached_tokens'] is None
