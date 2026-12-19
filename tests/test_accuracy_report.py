import hashlib
import json
from pathlib import Path

import pytest

from thorbench import accuracy_generate as generate
from thorbench import accuracy_report as report
from thorbench.public_code_eval import MARKER


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def change(path, update):
    value = json.loads(path.read_text())
    update(value)
    save(path, value)


def fixture_run(root, name, outcomes):
    directory = root / name
    gen = directory / 'generation'
    evaluation = directory / 'evaluation'
    gen.mkdir(parents=True)
    source = {f'/private/source/{name}': 'a' * 64 for name in
        ('accuracy_generate.py', 'qwen4_bench.py', 'aligned_bench.py', 'client.py', 'records.py')}
    identity = {'schema': 'thorbench.accuracy-generation.v1', 'model': 'qwen',
        'variant': 'qwen38-vllm-mtp3' if name == 'baseline' else 'qwen4-sglang-nvfp4-' + name.removeprefix('qwen4-').removesuffix('-r1'),
        'dataset_release': 'HumanEvalPlus-v0.1.10', 'dataset_sha256': generate.DATASET_SHA256,
        'dataset_total': 164, 'task_ids': list(generate.TASK_IDS), 'partial': False,
        'source_sha256': source, 'concurrency': 1, 'temperature': 0, 'seed': generate.SEED,
        'thinking': False, 'max_output_tokens': 2048, 'request_timeout_seconds': 600,
        'run_timeout_seconds': 14400, 'memory_floor_bytes': 8 * 2**30,
        'prompt_source': 'https://github.com/evalplus/evalplus/blob/' + generate.EVALPLUS_REVISION + '/evalplus/codegen.py#L222',
        'dataset': '/private/secret-source', 'api_key': 'PRIVATE_CANARY'}
    samples, tasks = [], []
    for index, task_id in enumerate(generate.TASK_IDS):
        content = f'```python\ndef f{index}(x): return "RAW_CODE_CANARY"\n```'
        problem = {'prompt': f'def f{index}(x):\n    """PROMPT_CANARY"""', 'task_id': task_id}
        body = {**generate.request_body('qwen', problem), 'stream': True,
                'stream_options': {'include_usage': True}}
        save(gen / 'raw' / f'{index:03d}.json', {'valid': True, 'http_status': 200,
            'task_id': task_id, 'sample_index': index, 'content': content, 'reasoning': '',
            'usage': {'prompt_tokens': 80, 'completion_tokens': 20}, 'elapsed_s': 2.0,
            'finish_reason': 'stop', 'request_payload': body,
            'flags': {'empty': False, 'truncated': False, 'reasoning_leak': False},
            'raw_sse': 'RAW_WIRE_CANARY'})
        samples.append({'task_id': task_id, 'solution': content})
        base, plus = outcomes.get(index, ('pass', 'pass'))
        tasks.append({'task_id': task_id, 'base_status': base, 'plus_status': plus,
                      'solution_sha256': '9' * 64})
    (gen / 'samples.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in samples))
    save(gen / 'identity.json', identity)
    server = ({'image_id': 'sha256:a0dfdeea1d42d4201c82d9bb44f2f4bb1ac2ef5aea196e9e0d1007a2834d2f70',
        'image_reference': 'vllm/vllm-openai@sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e',
        'model_revision': 'b9ce18a6887e18c089fdea8509a33e63429a3300'} if name == 'baseline' else {
        'image_id': 'sha256:562da78087e2b2cdd20e57c8129f716f312e404481d5f961564d5b9bbe3f93ec',
        'image_reference': 'lmsysorg/sglang@sha256:ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf',
        'model_revision': '7d83fac3c8f038eebf69d6373e332853fb5001a7'})
    container = hashlib.sha256(name.encode()).hexdigest()
    stamp = '2026-12-07T04:19:25.268443709Z'
    argv = ['--config', '/private/PRIVATE_CANARY']
    if name == 'qwen4-mtp-r1':
        argv += ['--speculative-algorithm', 'NEXTN', '--speculative-num-steps', '3',
                 '--speculative-eagle-topk', '1', '--speculative-num-draft-tokens', '4']
    elif name == 'qwen4-dflash2-r1':
        argv += ['--speculative-algorithm', 'DFLASH', '--speculative-dflash-block-size', '8',
            '--speculative-draft-kv-cache-dtype', 'bf16', '--speculative-use-block-verification',
            '--speculative-draft-attention-backend', 'triton', '--speculative-draft-model-revision',
            'cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7', '--speculative-draft-model-path',
            '/private/qwen4-dflash2-cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7/source']
    save(gen / 'server-identity.json', {**server, 'container_id': container, 'started_at': stamp,
        'server_startup_id': container + ':' + stamp, 'argv': argv,
        'bootstrap_sha256': '1a22fc8adcc009daa79ea2fbcc89a563a8a54b397e6818db62081daafbf423cd'})
    save(gen / 'summary.json', {'valid': True, 'execution_complete': True, 'full_dataset_complete': True,
        'requested_tasks': 164, 'attempted_tasks': 164, 'completed_tasks': 164,
        'generation_elapsed_s': 328.0, 'identity': identity,
        'flags': {'empty': 0, 'truncated': 0, 'reasoning_leak': 0}, 'error': 'PRIVATE_CANARY'})
    eval_identity = {'dataset_sha256': generate.DATASET_SHA256, 'evalplus_revision': generate.EVALPLUS_REVISION,
        'vendor_manifest_sha256': 'b' * 64, 'deps_manifest_sha256': 'c' * 64,
        'samples_sha256': hashlib.sha256((gen / 'samples.jsonl').read_bytes()).hexdigest(),
        'canonical': False, 'task_count': 164, 'cpu': 1, 'memory_bytes': 4 * 2**30,
        'min_time_limit_s': 4, 'gt_time_limit_factor': 4, 'upstream_default_task_timeout_s': 60,
        'timeout_s': 3600, 'worker_source_sha256': 'd' * 64, 'sandbox_image': 'python@sha256:' + 'e' * 64,
        'expected_python_series': '3.11'}
    evaluation_doc = {'execution_complete': True, 'task_count': 164, 'canonical': False,
        'base_passed': sum(row['base_status'] == 'pass' for row in tasks),
        'plus_passed': sum(row['base_status'] == row['plus_status'] == 'pass' for row in tasks),
        'tasks': tasks, 'negative_controls_passed': None, 'python_version': '3.11.18'}
    save(evaluation / 'identity.json', eval_identity)
    save(evaluation / 'summary.json', {**evaluation_doc, 'valid': True, 'infrastructure_failure': None})
    save(evaluation / 'worker.json', {'process': {'returncode': 0, 'timed_out': False,
        'output_truncated': False, 'stdout': MARKER + json.dumps(evaluation_doc) + '\n'},
        'argv': ['PRIVATE_CANARY', '/private/worker'], 'cleanup': {}})
    return directory


@pytest.fixture
def runs(tmp_path):
    directories = [fixture_run(tmp_path, name, outcomes) for name, outcomes in (
        ('baseline', {0: ('fail', 'fail')}),
        ('qwen4-off-r1', {1: ('fail', 'pass'), 32: ('pass', 'fail')}),
        ('qwen4-mtp-r1', {2: ('fail', 'fail'), 32: ('pass', 'pass')}),
        ('qwen4-dflash2-r1', {1: ('fail', 'fail'), 3: ('pass', 'fail'), 32: ('pass', 'fail')}))]
    canonical_dir = tmp_path / 'canonical-evaluator-py311-r1'
    canonical_identity = {**json.loads((directories[0] / 'evaluation/identity.json').read_text()),
                          'canonical': True, 'samples_sha256': None}
    canonical_summary = {'valid': True, 'execution_complete': True, 'canonical': True,
        'canonical_gate_passed': True, 'negative_controls_passed': True,
        'python_version': '3.11.18',
        'task_count': 164, 'base_passed': 164, 'plus_passed': 164,
        'tasks': [{'task_id': task_id, 'base_status': 'pass', 'plus_status': 'pass',
                   'solution_sha256': '9' * 64} for task_id in generate.TASK_IDS]}
    save(canonical_dir / 'identity.json', canonical_identity)
    save(canonical_dir / 'summary.json', canonical_summary)
    save(tmp_path / 'canonical-gate.json', {'passed': True,
        'canonical_summary': canonical_summary, 'canonical_identity': canonical_identity,
        'canonical_summary_sha256': hashlib.sha256((canonical_dir / 'summary.json').read_bytes()).hexdigest(),
        'canonical_identity_sha256': hashlib.sha256((canonical_dir / 'identity.json').read_bytes()).hexdigest(),
        'plan_sha256': 'f' * 64, 'created_at': 100, 'source_directory': canonical_dir.name})
    return directories


def test_scores_use_full_denominators_and_predeclared_sensitivity(runs):
    doc = report.build_report(runs)
    off = doc['runs'][1]
    assert off['scores']['base164'] == {'passed': 163, 'total': 164, 'pass_at_1': 163 / 164}
    assert off['scores']['plus164']['passed'] == 162
    assert off['scores']['plus163'] == {'passed': 162, 'total': 163, 'pass_at_1': 162 / 163}
    assert doc['runs'][2]['scores']['plus163']['passed'] == 162
    assert off['generation']['elapsed_s'] == 328 and off['generation']['completion_tokens'] == 3280
    assert doc['methodology']['sensitivity']['excluded_task_id'] == 'HumanEval/32'
    assert doc['calibration']['base_passed'] == doc['calibration']['plus_passed'] == 164


def test_paired_comparisons_distinguish_gain_loss_and_task32(runs):
    paired = report.build_report(runs)['paired'][0]
    assert paired['candidate'] == 'qwen4-mtp-r1'
    assert paired['metrics']['base164']['gain_ids'] == ['HumanEval/1']
    assert paired['metrics']['base164']['loss_ids'] == ['HumanEval/2']
    assert paired['metrics']['plus164']['gain_ids'] == ['HumanEval/1', 'HumanEval/32']
    assert paired['metrics']['plus163']['gain_ids'] == ['HumanEval/1']
    assert paired['metrics']['plus163']['loss_ids'] == ['HumanEval/2']
    for metric, values in paired['metrics'].items():
        assert sum(values[key] for key in ('gain', 'loss', 'both_correct', 'both_wrong')) == (163 if metric == 'plus163' else 164)


def test_public_document_contains_no_paths_prompts_generated_code_or_secrets(runs, tmp_path):
    text = json.dumps(report.build_report(runs))
    assert all(value not in text for value in ('PRIVATE_CANARY', 'RAW_CODE_CANARY', 'RAW_WIRE_CANARY',
        'PROMPT_CANARY', '/private/', str(tmp_path)))
    assert 'prompt_set_sha256' in text and 'samples_sha256' in text


@pytest.mark.parametrize('field,value', [('partial', True), ('dataset_sha256', 'f' * 64),
    ('seed', 7), ('thinking', True), ('max_output_tokens', 1024), ('concurrency', True)])
def test_generation_contract_mismatch_rejected(runs, field, value):
    for path in (runs[0] / 'generation/identity.json', runs[0] / 'generation/summary.json'):
        change(path, lambda doc: (doc.get('identity', doc)).update({field: value}))
    with pytest.raises(ValueError):
        report.build_report(runs)


@pytest.mark.parametrize('kind', ['partial', 'duplicate_task', 'wrong_total', 'invalid', 'tokens',
    'elapsed', 'flags', 'different_prompt', 'extra_request_option', 'samples', 'sample_hash',
    'evaluator_hash', 'eval_counts', 'eval_status', 'worker_failure', 'missing_raw'])
def test_incomplete_inconsistent_or_mismatched_evidence_fails_closed(runs, kind):
    run = runs[0]
    raw = run / 'generation/raw/000.json'
    if kind == 'partial':
        change(run / 'generation/summary.json', lambda d: d.update(full_dataset_complete=False))
    elif kind == 'duplicate_task':
        change(raw, lambda d: d.update(task_id='HumanEval/1'))
    elif kind == 'wrong_total':
        change(run / 'generation/summary.json', lambda d: d.update(completed_tasks=163))
    elif kind == 'invalid':
        change(raw, lambda d: d.update(valid=False))
    elif kind == 'tokens':
        change(raw, lambda d: d['usage'].update(completion_tokens=2049))
    elif kind == 'elapsed':
        change(run / 'generation/summary.json', lambda d: d.update(generation_elapsed_s=1))
    elif kind == 'flags':
        change(raw, lambda d: d['flags'].update(empty=True))
    elif kind == 'different_prompt':
        change(raw, lambda d: d['request_payload']['messages'][0].update(content=generate.INSTRUCTION + '\n```python\ndef changed(): pass\n```'))
    elif kind == 'extra_request_option':
        change(raw, lambda d: d['request_payload'].update(ignore_eos=True))
    elif kind == 'samples':
        path = run / 'generation/samples.jsonl'; path.write_text(path.read_text().replace('RAW_CODE_CANARY', 'different', 1))
    elif kind == 'sample_hash':
        change(run / 'evaluation/identity.json', lambda d: d.update(samples_sha256='f' * 64))
    elif kind == 'evaluator_hash':
        change(run / 'evaluation/identity.json', lambda d: d.update(deps_manifest_sha256='f' * 64))
    elif kind == 'eval_counts':
        change(run / 'evaluation/summary.json', lambda d: d.update(base_passed=0))
    elif kind == 'eval_status':
        change(run / 'evaluation/summary.json', lambda d: d['tasks'][0].update(base_status='unknown'))
    elif kind == 'worker_failure':
        change(run / 'evaluation/worker.json', lambda d: d['process'].update(returncode=1))
    else:
        raw.unlink()
    with pytest.raises((ValueError, OSError)):
        report.build_report(runs)


def test_requires_all_four_unique_runs(runs):
    with pytest.raises(ValueError):
        report.build_report(runs[:3])
    with pytest.raises(ValueError):
        report.build_report([*runs[:3], runs[0]])


def test_symlink_duplicate_json_and_nonfinite_records_rejected(runs, tmp_path):
    path = runs[0] / 'generation/summary.json'
    original = path.read_text()
    path.unlink(); path.symlink_to(tmp_path / 'unread')
    with pytest.raises((ValueError, OSError)):
        report.build_report(runs)
    path.unlink(); path.write_text('{"valid":true,"valid":false}')
    with pytest.raises(ValueError):
        report.build_report(runs)
    path.write_text(original.replace('328.0', 'NaN'))
    with pytest.raises(ValueError):
        report.build_report(runs)


def test_write_report_is_reproducible_and_contains_no_private_labels(runs, tmp_path):
    first, second = tmp_path / 'output-a', tmp_path / 'output-b'
    report.write_report(runs, first)
    report.write_report(list(reversed(runs)), second)
    for name in ('summary.json', 'scores.svg', 'scores.png', 'generation.svg', 'generation.png', 'paired.svg', 'paired.png'):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    assert 'diagnostic' not in (first / 'scores.svg').read_text()
    assert 'diagnostic' in (first / 'paired.svg').read_text()
    assert 'known reference issue' not in (first / 'scores.svg').read_text()
    assert str(tmp_path) not in (first / 'scores.svg').read_text()
    with pytest.raises(FileExistsError):
        report.write_report(runs, first)


def test_cli_reports_validation_failure_without_raw_exception(tmp_path, monkeypatch, capsys):
    def fail(*args):
        raise ValueError('PRIVATE_CANARY')
    monkeypatch.setattr(report, 'write_report', fail)
    assert report.main(['--runs', str(tmp_path), '--out', str(tmp_path / 'out')]) == 2
    assert 'PRIVATE_CANARY' not in capsys.readouterr().err


@pytest.mark.parametrize('kind', ['not_passed', 'missing', 'image', 'canonical_count', 'sha', 'path'])
def test_calibration_gate_is_required_and_matches_actual_evaluation(runs, kind):
    path = runs[0].parent / 'canonical-gate.json'
    if kind == 'missing':
        path.unlink()
    elif kind == 'not_passed':
        change(path, lambda d: d.update(passed=False))
    elif kind == 'image':
        change(runs[0] / 'evaluation/identity.json', lambda d: d.update(sandbox_image='sha256:' + 'f' * 64))
    elif kind == 'canonical_count':
        change(path, lambda d: d['canonical_summary'].update(plus_passed=163))
    elif kind == 'sha':
        change(path, lambda d: d.update(canonical_summary_sha256='0' * 64))
    else:
        change(path, lambda d: d.update(source_directory='../escape'))
    with pytest.raises((ValueError, OSError)):
        report.build_report(runs)


@pytest.mark.parametrize('kind', ['image_id', 'image_reference', 'model_revision', 'server_startup_id',
                                  'container_id', 'started_at', 'missing'])
def test_model_server_provenance_is_required_and_pinned(runs, kind):
    path = runs[0] / 'generation/server-identity.json'
    if kind == 'missing':
        path.unlink()
    else:
        change(path, lambda d: d.update({kind: 'wrong'}))
    with pytest.raises((ValueError, OSError)):
        report.build_report(runs)


def test_reusing_one_server_start_for_different_variants_is_rejected(runs):
    original = json.loads((runs[1] / 'generation/server-identity.json').read_text())
    change(runs[2] / 'generation/server-identity.json', lambda d: d.update(original))
    with pytest.raises(ValueError):
        report.build_report(runs)


@pytest.mark.parametrize('kind', ['mtp_off', 'mtp_steps', 'off_mtp', 'draft_revision', 'draft_path',
                                  'draft_dtype', 'block_verify', 'duplicate', 'bootstrap'])
def test_decoding_recipe_cannot_be_relabeled(runs, kind):
    index = 0 if kind == 'bootstrap' else 1 if kind == 'off_mtp' else 3 if kind.startswith('draft_') or kind == 'block_verify' else 2
    path = runs[index] / 'generation/server-identity.json'
    def corrupt(doc):
        argv = doc['argv']
        if kind == 'bootstrap':
            doc['bootstrap_sha256'] = '0' * 64
        elif kind == 'mtp_off':
            doc['argv'] = ['--config', '/private/PRIVATE_CANARY']
        elif kind == 'off_mtp':
            doc['argv'] += ['--speculative-algorithm', 'NEXTN']
        elif kind == 'duplicate':
            doc['argv'] += ['--speculative-num-steps', '3']
        elif kind == 'block_verify':
            doc['argv'] = [v for v in argv if v != '--speculative-use-block-verification']
        else:
            option = {'mtp_steps': '--speculative-num-steps', 'draft_revision': '--speculative-draft-model-revision',
                      'draft_path': '--speculative-draft-model-path', 'draft_dtype': '--speculative-draft-kv-cache-dtype'}[kind]
            doc['argv'] = [*argv[:argv.index(option) + 1], 'wrong', *argv[argv.index(option) + 2:]]
    change(path, corrupt)
    with pytest.raises(ValueError):
        report.build_report(runs)
