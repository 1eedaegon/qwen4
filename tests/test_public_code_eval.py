import asyncio
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from thorbench import public_code_eval as ev


def test_worker_refuses_host_before_import_or_execution(monkeypatch):
    monkeypatch.delenv('THORBENCH_PUBLIC_EVAL_SANDBOX', raising=False)
    with pytest.raises(RuntimeError, match='Docker'):
        ev.worker_guard()


def test_frozen_sandbox_can_be_loaded_repeatedly():
    assert ev.sandbox_module() is ev.sandbox_module()


def test_samples_require_every_task_once_and_full_solution(tmp_path):
    path = tmp_path / 'samples.jsonl'
    path.write_text('{"task_id":"HumanEval/0","solution":"def f(): pass"}\n')
    assert ev.load_samples(path, {'HumanEval/0'})['HumanEval/0'] == 'def f(): pass'
    for text in ('', '{"task_id":"HumanEval/0","completion":"pass"}\n',
                 path.read_text() * 2):
        path.write_text(text)
        with pytest.raises(ValueError):
            ev.load_samples(path, {'HumanEval/0'})


def test_samples_reject_symlinks_and_oversize(tmp_path, monkeypatch):
    target = tmp_path / 'target'
    target.write_text('12345')
    link = tmp_path / 'link'
    link.symlink_to(target)
    with pytest.raises(ValueError):
        ev.read_bounded(link)
    monkeypatch.setattr(ev, 'MAX_INPUT_BYTES', 4)
    with pytest.raises(ValueError):
        ev.read_bounded(target)


def test_sandbox_argv_enforces_cpu_offline_readonly_and_no_host_secrets(tmp_path):
    paths = {'dataset': tmp_path / 'data', 'source': tmp_path / 'source',
             'deps': tmp_path / 'deps', 'samples': tmp_path / 'samples'}
    for p in paths.values():
        p.mkdir() if p.name in ('source', 'deps') else p.write_text('')
    args = ev.sandbox_argv(ev.SANDBOX_IMAGE, 'thorbench-coding-' + 'a' * 32, paths, False)
    for flag in ('--network=none', '--runtime=runc', '--read-only', '--cap-drop=ALL',
                 '--user=65534:65534', '--cpus=1', '--memory=4g', '--memory-swap=4g'):
        assert flag in args
    assert '-I' in args and '-B' in args and '-S' not in args
    assert not any('EVALPLUS_TIMEOUT_PER_TASK' in arg or 'api-key' in arg for arg in args)
    assert all('readonly' in arg for arg in args if arg.startswith('type=bind'))


def report():
    return {'execution_complete': True, 'task_count': 164,
            'base_passed': 164, 'plus_passed': 164, 'canonical': True,
            'negative_controls_passed': True, 'tasks': [
                {'task_id': f'HumanEval/{i}', 'base_status': 'pass', 'plus_status': 'pass'}
                for i in range(164)]}


def process_result(doc=None, **changes):
    return {'returncode': 0, 'stdout': ev.MARKER + json.dumps(doc or report()) + '\n',
            'stderr': '', 'timed_out': False, 'output_truncated': False, **changes}


def test_report_requires_exact_ids_counts_single_marker_and_success():
    assert ev.parse_report(process_result())['execution_complete']
    for changes in ({'returncode': 1}, {'timed_out': True}, {'output_truncated': True},
                    {'stdout': ''}, {'stdout': process_result()['stdout'] * 2}):
        assert not ev.parse_report(process_result(**changes))['execution_complete']
    bad = report(); bad['tasks'] = bad['tasks'][:-1]
    assert not ev.parse_report(process_result(bad))['execution_complete']


@pytest.mark.parametrize('document', [[], 1, None, {'tasks': [1]},
    {**report(), 'base_passed': True}, {**report(), 'task_count': 164.0},
    {**report(), 'tasks': [None] * 164}])
def test_report_rejects_malformed_shapes_without_raising(document):
    raw = process_result(stdout=ev.MARKER + json.dumps(document))
    assert not ev.parse_report(raw)['valid']


def test_report_separates_wrong_solution_from_infrastructure():
    doc = report(); doc['canonical'] = False; doc['base_passed'] = 163; doc['plus_passed'] = 163
    doc['tasks'][0] = {'task_id': 'HumanEval/0', 'base_status': 'fail', 'plus_status': 'fail'}
    parsed = ev.parse_report(process_result(doc))
    assert parsed['execution_complete'] and parsed['base_passed'] == 163


def test_host_wrapper_always_cleans_up_on_cancel(tmp_path, monkeypatch):
    cleaned = []
    async def process(*args, **kwargs):
        raise asyncio.CancelledError
    async def cleanup(name):
        cleaned.append(name)
        return {'returncode': 0}
    sandbox = SimpleNamespace(process=process, cleanup=cleanup)
    monkeypatch.setattr(ev, 'sandbox_module', lambda: sandbox)
    monkeypatch.setattr(ev, 'process', process)
    monkeypatch.setattr(ev, 'prepare', lambda *args: ({}, {'canonical': True}))
    monkeypatch.setattr(ev, 'sandbox_argv', lambda *args: ['docker'])
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(ev.evaluate_samples(samples_path=None, dataset_path=tmp_path,
            evalplus_root=tmp_path, out=tmp_path / 'out', canonical=True))
    assert len(cleaned) == 1


def test_host_wrapper_writes_complete_evidence(tmp_path, monkeypatch):
    async def process(*args, **kwargs): return process_result()
    async def cleanup(name): return {'returncode': 0}
    monkeypatch.setattr(ev, 'sandbox_module', lambda: SimpleNamespace(process=process, cleanup=cleanup))
    monkeypatch.setattr(ev, 'process', process)
    monkeypatch.setattr(ev, 'prepare', lambda *args: ({}, {'canonical': True}))
    monkeypatch.setattr(ev, 'sandbox_argv', lambda *args: ['docker'])
    out = tmp_path / 'out'
    result = asyncio.run(ev.evaluate_samples(samples_path=None, dataset_path=tmp_path,
        evalplus_root=tmp_path, out=out, canonical=True))
    assert result['execution_complete']
    assert json.loads((out / 'summary.json').read_text())['task_count'] == 164
    assert (out / 'identity.json').exists()


def test_private_generation_file_is_copied_for_unprivileged_worker(tmp_path, monkeypatch):
    sample = tmp_path / 'samples.jsonl'; sample.write_text('sample'); sample.chmod(0o600)
    async def process(*args, **kwargs): return process_result()
    async def cleanup(name): return {'returncode': 0}
    monkeypatch.setattr(ev, 'sandbox_module', lambda: SimpleNamespace(cleanup=cleanup))
    monkeypatch.setattr(ev, 'process', process)
    monkeypatch.setattr(ev, 'prepare', lambda *args: ({'samples': sample}, {'samples_sha256': ev.file_hash(sample)}))
    observed = []
    monkeypatch.setattr(ev, 'sandbox_argv', lambda image, name, paths, canonical: observed.append(paths) or ['docker'])
    out = tmp_path / 'out'
    asyncio.run(ev.evaluate_samples(samples_path=sample, dataset_path=tmp_path, evalplus_root=tmp_path, out=out))
    staged = observed[0]['samples']
    assert staged.parent == out and staged.read_bytes() == sample.read_bytes()
    assert staged.stat().st_mode & 0o777 == 0o644
    assert sample.stat().st_mode & 0o777 == 0o600
    assert out.stat().st_mode & 0o777 == 0o700


def test_prepare_checks_pinned_data_sources_and_dependencies(tmp_path, monkeypatch):
    source = tmp_path / 'source'; source.mkdir()
    deps = tmp_path / 'deps-py311'; deps.mkdir()
    data = tmp_path / 'dataset'; data.write_text('data')
    code = source / 'code.py'; code.write_text('trusted')
    monkeypatch.setattr(ev, 'DATA_SHA256', ev.file_hash(data))
    manifest = {'evaluator': {'commit': ev.REVISION, 'all_git_blob_hashes_verified': True,
        'files': {'code.py': {'sha256': ev.file_hash(code)}}}}
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    (tmp_path / 'deps-py311-manifest.json').write_text('{"packages": []}')
    paths, identity = ev.prepare(None, data, source, True)
    assert paths['deps'] == deps and identity['task_count'] == 164
    extra = source / 'untracked.py'; extra.write_text('extra')
    with pytest.raises(ValueError, match='untracked'):
        ev.prepare(None, data, source, True)
    extra.unlink()
    code.write_text('modified')
    with pytest.raises(ValueError, match='source hash'):
        ev.prepare(None, data, source, True)
    data.write_text('different')
    with pytest.raises(ValueError, match='data hash'):
        ev.prepare(None, data, source, True)


def test_dependency_files_require_hashes_and_no_extras(tmp_path):
    p = tmp_path / 'module.py'; p.write_text('safe')
    manifest = {'packages': [{'files': [{'path': p.name, 'sha256': ev.file_hash(p)}]}]}
    ev.verify_dependencies(tmp_path, manifest)
    extra = tmp_path / 'extra.py'; extra.write_text('extra')
    with pytest.raises(ValueError, match='untracked'):
        ev.verify_dependencies(tmp_path, manifest)
    extra.unlink(); p.write_text('changed')
    with pytest.raises(ValueError, match='hash'):
        ev.verify_dependencies(tmp_path, manifest)


def fake_task(number=0):
    return {'task_id': f'HumanEval/{number}', 'prompt': 'signature', 'canonical_solution': 'body',
            'entry_point': 'f', 'base_input': [[1]], 'plus_input': [[2]], 'atol': 0}


def test_official_calls_receive_expected_inputs_and_time_limits():
    calls = []
    def trusted(*args, **kwargs):
        return [3], [.1]
    def untrusted(*args, **kwargs):
        calls.append((args, kwargs))
        return 'pass', []
    result = ev.grade_task(fake_task(), 'solution', trusted, untrusted)
    assert result['base_status'] == result['plus_status'] == 'pass'
    assert [c[0][2] for c in calls] == [[[1]], [[2]]]
    assert all(c[1]['min_time_limit'] == c[1]['gt_time_limit_factor'] == 4 for c in calls)


def test_negative_controls_require_wrong_and_hanging_rejections(monkeypatch):
    def trusted(*args, **kwargs): return [3], [.1]
    values = iter(('fail', 'timeout'))
    times = iter((0, .1, 1, 5.1))
    monkeypatch.setattr(ev.time, 'monotonic', lambda: next(times))
    def untrusted(*args, **kwargs): return next(values), []
    assert ev.negative_controls(fake_task(), trusted, untrusted)['passed']


def test_supplemental_positive_control_does_not_replace_canonical_results():
    doc = report(); doc['plus_passed'] = 163
    doc['tasks'][32]['plus_status'] = 'fail'
    doc['supplemental_positive_control_passed'] = True
    assert not ev.parse_report(process_result(doc))['canonical_gate_passed']


def test_worker_runs_full_canonical_and_sanitizes_generated_solutions(monkeypatch, capsys):
    tasks = [fake_task(i) for i in range(164)]
    encoded = '\n'.join(json.dumps(t) for t in tasks).encode()
    monkeypatch.setattr(ev, 'DATA_SHA256', ev.hashlib.sha256(encoded).hexdigest())
    monkeypatch.setattr(ev, 'worker_guard', lambda: None)
    monkeypatch.setattr(ev, 'read_bounded', lambda path: encoded)
    monkeypatch.setattr(sys, 'path', list(sys.path))
    monkeypatch.setattr(ev, 'load_samples', lambda path: {t['task_id']: 'raw' for t in tasks})
    monkeypatch.setattr(ev, 'negative_controls', lambda *args: {'passed': True, 'statuses': ['fail', 'timeout']})
    sanitized = []
    def sanitize(code, entrypoint):
        sanitized.append((code, entrypoint)); return 'clean'
    def trusted(*args, **kwargs): return [3], [.1]
    def untrusted(*args, **kwargs): return 'pass', []
    for name, module in {
        'evalplus': SimpleNamespace(), 'evalplus.gen': SimpleNamespace(),
        'evalplus.eval': SimpleNamespace(untrusted_check=untrusted),
        'evalplus.gen.util': SimpleNamespace(trusted_exec=trusted),
        'evalplus.sanitize': SimpleNamespace(sanitize=sanitize)}.items():
        monkeypatch.setitem(sys.modules, name, module)
    ev.worker(True)
    assert not sanitized
    assert ev.parse_report(process_result(stdout=capsys.readouterr().out))['plus_passed'] == 164
    ev.worker(False)
    assert sanitized == [('raw', 'f')] * 164
    assert ev.parse_report(process_result(stdout=capsys.readouterr().out))['valid']


def test_bounded_capture_timeout_and_output_limit(monkeypatch):
    monkeypatch.setattr(ev, 'MAX_OUTPUT_BYTES', 32)
    captured = asyncio.run(ev.process([sys.executable, '-c', 'print("x"*100)'], 2))
    assert captured['output_truncated'] and len(captured['stdout']) == 32
    timed = asyncio.run(ev.process([sys.executable, '-c', 'import time; time.sleep(10)'], .03))
    assert timed['timed_out'] and timed['returncode'] != 0


def test_cli_only_allows_guarded_worker(monkeypatch):
    with pytest.raises(SystemExit):
        ev.main([])
    called = []
    monkeypatch.setattr(ev, 'worker', lambda canonical: called.append(canonical))
    assert ev.main(['--sandbox-worker', '--canonical']) == 0
    assert called == [True]
