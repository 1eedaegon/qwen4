import asyncio
import json
from pathlib import Path

import pytest
from thorbench import matched


def result():
    return dict(valid=True, usage=dict(prompt_tokens=512,completion_tokens=256),
                cached_tokens=0,finish_reason='length',output_sha256='abc',
                elapsed_s=1.0,ttft_generation_s=.1)


@pytest.mark.parametrize('bad', [dict(valid=False),dict(cached_tokens=1),
                                 dict(finish_reason='stop'),dict(usage=dict(prompt_tokens=10))])
def test_rejects_invalid_request(bad):
    with pytest.raises(ValueError):
        matched.validate({**result(),**bad})


def test_batches_use_the_requested_concurrency(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    Path('server.yaml').write_text('api-key: placeholder')
    pending=[]
    concurrency=[]
    async def tokens(client,n,salt):
        assert n==512
        return [12]*n
    async def generate(client,path,body,timeout):
        assert body['max_tokens']==256 and body['ignore_eos']
        pending.append(path)
        await asyncio.sleep(0)
        concurrency.append(len(pending))
        pending.pop()
        return result()
    monkeypatch.setattr(matched,'prompt_tokens',tokens)
    monkeypatch.setattr(matched,'stream_request',generate)
    asyncio.run(matched.main('q4'))
    lines=capsys.readouterr().out
    assert 'placeholder' not in lines
    rows=list(map(json.loads,lines.splitlines()))
    assert [x['c'] for x in rows if not x['warmup']]==[1]*6+[2]*6+[4]*6
    assert max(concurrency)==4
    assert all(len(x['requests'])==x['c'] for x in rows)
