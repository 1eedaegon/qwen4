"""Validate and publish aggregate HumanEval results without inference or code execution."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import sys

from .accuracy_generate import DATASET_SHA256, EVALPLUS_REVISION, INSTRUCTION, TASK_IDS
from .public_code_eval import parse_report
from .qwen4_report import (integer, invalid_constant, no_symlinks, positive, read_json,
                           save_figure, unique_fields)
from .validation.records import atomic_json, signature

RUNS = ('baseline', 'qwen4-off-r1', 'qwen4-mtp-r1', 'qwen4-dflash2-r1')
LABELS = ('Qwen3.8 MTP3', 'Qwen4 off', 'Qwen4 MTP', 'Qwen4 DFlash2')
VARIANTS = ('qwen38-vllm-mtp3', 'qwen4-sglang-nvfp4-off',
            'qwen4-sglang-nvfp4-mtp', 'qwen4-sglang-nvfp4-dflash2')
SCORES = ('base164', 'plus164', 'plus163')
SOURCE_FILES = {'accuracy_generate.py', 'qwen4_bench.py', 'aligned_bench.py', 'client.py', 'records.py'}
FLAGS = ('empty', 'truncated', 'reasoning_leak')
MAX_SAMPLES_BYTES = 16 * 2**20
BASELINE_BOOTSTRAP_SHA256 = '1a22fc8adcc009daa79ea2fbcc89a563a8a54b397e6818db62081daafbf423cd'
DRAFT_REVISION = 'cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7'
SERVER_PINS = {
    'baseline': {
        'image_id': 'sha256:a0dfdeea1d42d4201c82d9bb44f2f4bb1ac2ef5aea196e9e0d1007a2834d2f70',
        'image_reference': 'vllm/vllm-openai@sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e',
        'model_revision': 'b9ce18a6887e18c089fdea8509a33e63429a3300'},
    'qwen4': {
        'image_id': 'sha256:562da78087e2b2cdd20e57c8129f716f312e404481d5f961564d5b9bbe3f93ec',
        'image_reference': 'lmsysorg/sglang@sha256:ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf',
        'model_revision': '7d83fac3c8f038eebf69d6373e332853fb5001a7'}}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    require(isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value), 'invalid SHA256')
    return value


def speculative_options(argv):
    require(isinstance(argv, list) and 0 < len(argv) <= 256
            and all(isinstance(arg, str) and len(arg) <= 4096 for arg in argv), 'invalid server arguments')
    options = {}
    for index, arg in enumerate(argv):
        if not arg.startswith('--speculative-'):
            continue
        require(arg not in options, 'duplicate speculative option')
        value = argv[index + 1] if index + 1 < len(argv) and not argv[index + 1].startswith('--') else True
        options = {**options, arg: value}
    return options


def decoding_identity(value, name):
    if name == 'baseline':
        require(value.get('bootstrap_sha256') == BASELINE_BOOTSTRAP_SHA256, 'baseline MTP bootstrap differs')
        return {'bootstrap_sha256': BASELINE_BOOTSTRAP_SHA256}
    argv = value.get('argv')
    actual = speculative_options(argv)
    expected = {}
    if name == 'qwen4-mtp-r1':
        expected = {'--speculative-algorithm': 'NEXTN', '--speculative-num-steps': '3',
                    '--speculative-eagle-topk': '1', '--speculative-num-draft-tokens': '4'}
    elif name == 'qwen4-dflash2-r1':
        draft_path = actual.get('--speculative-draft-model-path')
        require(isinstance(draft_path, str) and Path(draft_path).parts[-2:] ==
                (f'qwen4-dflash2-{DRAFT_REVISION}', 'source'), 'draft model path revision differs')
        expected = {'--speculative-algorithm': 'DFLASH', '--speculative-draft-model-path': draft_path,
            '--speculative-draft-model-revision': DRAFT_REVISION, '--speculative-dflash-block-size': '8',
            '--speculative-draft-kv-cache-dtype': 'bf16', '--speculative-use-block-verification': True,
            '--speculative-draft-attention-backend': 'triton'}
    require(actual == expected, 'decoding recipe differs from model variant')
    return {'argv_sha256': signature(argv)}


def server_identity(directory, name):
    value, sidecar_sha = read_json(directory / 'server-identity.json')
    expected = SERVER_PINS['baseline' if name == 'baseline' else 'qwen4']
    require(all(value.get(key) == pinned for key, pinned in expected.items()), 'server image or model revision differs')
    container, started = digest(value.get('container_id')), value.get('started_at')
    require(isinstance(started, str) and len(started) <= 64 and started.endswith('Z'), 'invalid server startup time')
    require(datetime.fromisoformat(started).tzinfo == timezone.utc, 'server startup time must be UTC')
    startup = container + ':' + started
    require(value.get('server_startup_id') == startup, 'server startup identity is inconsistent')
    return {**expected, 'container_id': container, 'started_at': started, 'server_startup_id': startup,
            'sidecar_sha256': sidecar_sha, **decoding_identity(value, name)}


def generation_contract(value):
    require(isinstance(value, dict) and value.get('schema') == 'thorbench.accuracy-generation.v1',
            'unsupported generation identity')
    expected = {'dataset_total': 164, 'concurrency': 1, 'seed': 20261104, 'max_output_tokens': 2048,
                'request_timeout_seconds': 600, 'run_timeout_seconds': 14400, 'memory_floor_bytes': 8 * 2**30}
    require(all(integer(value.get(k)) == v for k, v in expected.items()), 'generation settings differ')
    require(value.get('partial') is False and value.get('thinking') is False
            and type(value.get('temperature')) in (int, float) and value['temperature'] == 0
            and value.get('task_ids') == list(TASK_IDS) and value.get('model') == 'qwen',
            'generation must use the complete fixed contract')
    require(value.get('dataset_sha256') == DATASET_SHA256
            and value.get('dataset_release') == 'HumanEvalPlus-v0.1.10', 'dataset differs')
    source = value.get('source_sha256')
    require(isinstance(source, dict) and len(source) == len(SOURCE_FILES), 'source provenance missing')
    sources = {Path(name).name: digest(sha) for name, sha in source.items()}
    require(set(sources) == SOURCE_FILES, 'generation source names differ')
    prompt_source = f'https://github.com/evalplus/evalplus/blob/{EVALPLUS_REVISION}/evalplus/codegen.py#L222'
    require(value.get('prompt_source') == prompt_source, 'prompt provenance differs')
    return {**expected, 'temperature': 0, 'thinking': False, 'source_sha256': sources,
            'dataset_sha256': DATASET_SHA256, 'prompt_source': prompt_source}


def evaluation_contract(value, *, canonical=False):
    require(value.get('canonical') is canonical and value.get('dataset_sha256') == DATASET_SHA256
            and value.get('evalplus_revision') == EVALPLUS_REVISION, 'evaluator identity differs')
    expected = {'task_count': 164, 'cpu': 1, 'memory_bytes': 4 * 2**30, 'upstream_default_task_timeout_s': 60}
    require(all(integer(value.get(k)) == v for k, v in expected.items()), 'evaluator limits differ')
    require(positive(value.get('min_time_limit_s')) == 4
            and positive(value.get('gt_time_limit_factor')) == 4, 'evaluator time limits differ')
    image = value.get('sandbox_image')
    require(isinstance(image, str) and re.fullmatch(r'(?:[a-z0-9][a-z0-9./_-]{0,200}@)?sha256:[0-9a-f]{64}', image),
            'unpinned evaluator image')
    require(value.get('expected_python_series') == '3.11', 'evaluator Python series differs')
    return {**expected, 'min_time_limit_s': 4, 'gt_time_limit_factor': 4, 'sandbox_image': image,
        'timeout_s': integer(value.get('timeout_s'), low=1, high=3600),
        'evalplus_revision': EVALPLUS_REVISION, 'dataset_sha256': DATASET_SHA256, 'expected_python_series': '3.11',
        **{key: digest(value.get(key)) for key in
           ('vendor_manifest_sha256', 'deps_manifest_sha256', 'worker_source_sha256')}}


def task_outcomes(document, *, canonical=False):
    require(document.get('valid') is True and document.get('execution_complete') is True
            and document.get('canonical') is canonical
            and integer(document.get('task_count')) == 164, 'evaluation is incomplete')
    require(isinstance(document.get('python_version'), str)
            and re.fullmatch(r'3\.11\.\d+', document['python_version']), 'evaluator runtime Python version differs')
    rows = document.get('tasks')
    require(isinstance(rows, list) and len(rows) == 164 and all(isinstance(r, dict) for r in rows),
            'evaluation requires every task')
    require({r.get('task_id') for r in rows} == set(TASK_IDS), 'evaluation task IDs differ')
    for row in rows:
        require(row.get('base_status') in ('pass', 'fail', 'timeout')
                and row.get('plus_status') in ('pass', 'fail', 'timeout'), 'unknown evaluation status')
        digest(row.get('solution_sha256'))  # Sanitized solution hash; never equate it with raw chat hash.
    indexed = {r['task_id']: r for r in rows}
    ordered = [indexed[task_id] for task_id in TASK_IDS]
    base = sum(r['base_status'] == 'pass' for r in ordered)
    plus = sum(r['base_status'] == r['plus_status'] == 'pass' for r in ordered)
    require(integer(document.get('base_passed')) == base and integer(document.get('plus_passed')) == plus,
            'evaluation totals contradict task outcomes')
    return [{'task_id': r['task_id'], 'base_passed': r['base_status'] == 'pass',
             'plus_passed': r['base_status'] == r['plus_status'] == 'pass'} for r in ordered]


def calibration(parent):
    gate, gate_sha = read_json(parent / 'canonical-gate.json')
    require(gate.get('passed') is True, 'canonical calibration did not pass')
    directory = gate.get('source_directory')
    require(isinstance(directory, str) and re.fullmatch('canonical-[A-Za-z0-9._-]+', directory),
            'invalid canonical source directory')
    summary, summary_sha = read_json(parent / directory / 'summary.json')
    identity, identity_sha = read_json(parent / directory / 'identity.json')
    require(summary == gate.get('canonical_summary') and identity == gate.get('canonical_identity')
            and summary_sha == gate.get('canonical_summary_sha256')
            and identity_sha == gate.get('canonical_identity_sha256'), 'canonical gate evidence differs')
    outcomes = task_outcomes(summary, canonical=True)
    require(summary.get('canonical_gate_passed') is True and summary.get('negative_controls_passed') is True
            and all(r['base_passed'] and r['plus_passed'] for r in outcomes), 'canonical tests did not all pass')
    contract = {**evaluation_contract(identity, canonical=True), 'python_version': summary['python_version']}
    return contract, {'passed': True, 'base_passed': 164, 'plus_passed': 164,
        'negative_controls_passed': True, 'sandbox_image': contract['sandbox_image'],
        'python_version': contract['python_version'],
        'gate_sha256': gate_sha, 'summary_sha256': summary_sha, 'identity_sha256': identity_sha,
        'plan_sha256': digest(gate.get('plan_sha256'))}


def read_samples(path):
    no_symlinks(path)
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, 'rb') as handle:
        require(stat.S_ISREG(os.fstat(handle.fileno()).st_mode), 'samples must be a regular file')
        source = handle.read(MAX_SAMPLES_BYTES + 1)
    require(len(source) <= MAX_SAMPLES_BYTES, 'samples exceed byte limit')
    rows = [json.loads(line, parse_constant=invalid_constant, object_pairs_hook=unique_fields)
            for line in source.decode('utf-8').splitlines()]
    require(len(rows) == 164 and all(isinstance(r, dict) and set(r) == {'task_id', 'solution'}
            and isinstance(r['solution'], str) and len(r['solution']) <= 65536 for r in rows), 'invalid samples')
    require([r['task_id'] for r in rows] == list(TASK_IDS), 'sample task IDs differ')
    return {r['task_id']: r['solution'] for r in rows}, hashlib.sha256(source).hexdigest()


def request_contract(value):
    require(isinstance(value, dict) and set(value) == {'model', 'messages', 'temperature', 'seed',
        'max_tokens', 'chat_template_kwargs', 'stream', 'stream_options'}, 'request fields differ')
    require(value.get('model') == 'qwen' and value.get('stream') is True
        and value.get('stream_options') == {'include_usage': True}
        and value.get('chat_template_kwargs') == {'enable_thinking': False}
        and integer(value.get('seed')) == 20261104 and integer(value.get('max_tokens')) == 2048
        and type(value.get('temperature')) in (int, float) and value['temperature'] == 0, 'request settings differ')
    require(value['stream_options']['include_usage'] is True
            and value['chat_template_kwargs']['enable_thinking'] is False, 'request option types differ')
    messages = value.get('messages')
    require(isinstance(messages, list) and len(messages) == 1 and isinstance(messages[0], dict)
            and set(messages[0]) == {'role', 'content'} and messages[0]['role'] == 'user', 'invalid chat prompt')
    text = messages[0]['content']
    require(isinstance(text, str) and len(text) <= 66000
            and text.startswith(INSTRUCTION + '\n```python\n') and text.endswith('\n```'), 'prompt format differs')
    return signature(value), signature(messages)


def raw_record(value, index, solution):
    require(value.get('valid') is True and integer(value.get('http_status')) == 200
            and value.get('task_id') == TASK_IDS[index] and integer(value.get('sample_index')) == index,
            'invalid generation task record')
    content, reasoning = value.get('content'), value.get('reasoning')
    require(content == solution and isinstance(reasoning, str), 'raw content differs from graded samples')
    require(value.get('finish_reason') in ('stop', 'length'), 'invalid generation finish reason')
    usage = value.get('usage')
    require(isinstance(usage, dict), 'missing token usage')
    inputs = integer(usage.get('prompt_tokens'), low=1)
    outputs = integer(usage.get('completion_tokens'), high=2048)
    require(outputs > 0 or not (content or reasoning), 'zero token usage with nonempty output')
    flags = {'empty': not content.strip(), 'truncated': value['finish_reason'] == 'length',
             'reasoning_leak': bool(reasoning) or '<think>' in content or '</think>' in content}
    require(value.get('flags') == flags and all(type(value['flags'][k]) is bool for k in FLAGS),
            'generation flags contradict raw output')
    request_sha, prompt_sha = request_contract(value.get('request_payload'))
    return {'task_id': TASK_IDS[index], 'elapsed_s': positive(value.get('elapsed_s')),
            'prompt_tokens': inputs, 'completion_tokens': outputs, 'flags': flags,
            'request_sha256': request_sha, 'prompt_sha256': prompt_sha}


def generation(directory, variant):
    summary, summary_sha = read_json(directory / 'summary.json')
    identity, identity_sha = read_json(directory / 'identity.json')
    require(summary.get('identity') == identity, 'generation identity sidecar differs')
    contract = generation_contract(identity)
    require(identity.get('variant') == variant, 'model variant differs from run label')
    require(all(summary.get(k) is True for k in ('valid', 'execution_complete', 'full_dataset_complete'))
            and all(integer(summary.get(k)) == 164 for k in ('requested_tasks', 'attempted_tasks', 'completed_tasks')),
            'generation is not a complete 164-task run')
    samples, samples_sha = read_samples(directory / 'samples.jsonl')
    raw_directory = directory / 'raw'
    require({p.name for p in raw_directory.iterdir()} == {f'{i:03d}.json' for i in range(164)}, 'raw tasks differ')
    rows = [raw_record(read_json(raw_directory / f'{i:03d}.json')[0], i, samples[task_id])
            for i, task_id in enumerate(TASK_IDS)]
    elapsed = sum(r['elapsed_s'] for r in rows)
    require(math.isclose(positive(summary.get('generation_elapsed_s')), elapsed, rel_tol=1e-9, abs_tol=1e-9),
            'generation elapsed time contradicts raw measurements')
    flags = {key: sum(r['flags'][key] for r in rows) for key in FLAGS}
    require(summary.get('flags') == flags and all(type(summary['flags'][k]) is int for k in FLAGS),
            'generation flag totals differ')
    metrics = {'elapsed_s': elapsed, 'prompt_tokens': sum(r['prompt_tokens'] for r in rows),
               'completion_tokens': sum(r['completion_tokens'] for r in rows), 'flags': flags}
    provenance = {'summary_sha256': summary_sha, 'identity_sha256': identity_sha, 'samples_sha256': samples_sha,
        'request_set_sha256': signature([r['request_sha256'] for r in rows]),
        'prompt_set_sha256': signature([r['prompt_sha256'] for r in rows])}
    return contract, metrics, provenance


def evaluation(directory, samples_sha):
    summary, summary_sha = read_json(directory / 'summary.json')
    identity, identity_sha = read_json(directory / 'identity.json')
    worker, worker_sha = read_json(directory / 'worker.json')
    contract = {**evaluation_contract(identity), 'python_version': summary.get('python_version')}
    require(identity.get('samples_sha256') == samples_sha, 'evaluator used different samples')
    outcomes = task_outcomes(summary)
    parsed = parse_report(worker.get('process', {}))
    require(parsed.get('valid') is True and all(parsed.get(k) == summary.get(k) for k in
        ('tasks', 'task_count', 'base_passed', 'plus_passed', 'canonical', 'execution_complete', 'python_version')),
        'evaluation summary differs from worker evidence')
    return contract, outcomes, {'summary_sha256': summary_sha, 'identity_sha256': identity_sha,
                               'worker_sha256': worker_sha}


def passed_tasks(outcomes, metric):
    field = 'base_passed' if metric == 'base164' else 'plus_passed'
    return {r['task_id'] for r in outcomes if r[field] and (metric != 'plus163' or r['task_id'] != 'HumanEval/32')}


def scores(outcomes):
    return {key: {'passed': len(passed_tasks(outcomes, key)), 'total': 163 if key == 'plus163' else 164,
                  'pass_at_1': len(passed_tasks(outcomes, key)) / (163 if key == 'plus163' else 164)} for key in SCORES}


def paired(off, candidate):
    metrics = {}
    for metric in SCORES:
        universe = set(TASK_IDS) - ({'HumanEval/32'} if metric == 'plus163' else set())
        left, right = passed_tasks(off['tasks'], metric), passed_tasks(candidate['tasks'], metric)
        groups = {'gain': right - left, 'loss': left - right, 'both_correct': left & right,
                  'both_wrong': universe - left - right}
        metrics = {**metrics, metric: {**{key: len(value) for key, value in groups.items()},
            **{key + '_ids': [task for task in TASK_IDS if task in value] for key, value in groups.items()}}}
    return {'reference': off['run'], 'candidate': candidate['run'], 'metrics': metrics}


def build_report(paths):
    directories = [Path(path).absolute() for path in paths]
    require(len(directories) == 4 and {p.name for p in directories} == set(RUNS)
            and len({p.parent for p in directories}) == 1, 'all four unique runs under one parent are required')
    indexed = {p.name: p for p in directories}
    eval_contract, gate = calibration(directories[0].parent)
    rows, common, request_sha = [], None, None
    for name, label, variant in zip(RUNS, LABELS, VARIANTS):
        directory = indexed[name]
        server = server_identity(directory / 'generation', name)
        require(all(r['server']['server_startup_id'] != server['server_startup_id'] for r in rows),
                'different model variants cannot share one server startup')
        gen_contract, metrics, gen_provenance = generation(directory / 'generation', variant)
        current, outcomes, eval_provenance = evaluation(directory / 'evaluation', gen_provenance['samples_sha256'])
        require(current == eval_contract, 'evaluation does not match calibrated environment')
        require(common is None or common == gen_contract, 'generation source or settings differ between runs')
        require(request_sha is None or request_sha == gen_provenance['request_set_sha256'], 'prompts differ between runs')
        common, request_sha = gen_contract, gen_provenance['request_set_sha256']
        rows = [*rows, {'run': name, 'label': label, 'scores': scores(outcomes), 'tasks': outcomes,
            'server': server, 'generation': metrics,
            'provenance': {'generation': gen_provenance, 'evaluation': eval_provenance}}]
    return {'schema': 'thorbench.accuracy-report.v1', 'calibration': gate, 'generation_contract': common,
        'evaluation_contract': eval_contract, 'runs': rows, 'paired': [paired(rows[1], r) for r in rows[2:]],
        'methodology': {'primary': 'Base and official Plus retain every one of the 164 tasks; Plus requires both base and Plus to pass.',
            'sensitivity': {'excluded_task_id': 'HumanEval/32', 'total': 163,
                'meaning': 'Predeclared diagnostic only; not a replacement for either full 164-task score.'},
            'calibration': 'Published evaluator environment passed all 164 canonical base and Plus tasks plus negative controls.',
            'timing': 'Sum of generation HTTP request times; excludes server startup and evaluator execution. Baseline was already warm; new servers received sanity requests.',
            'flags': 'Empty, truncated and reasoning-leaking responses are retained and graded as produced.',
            'scope': 'One generation per problem. Function synthesis only; no general accuracy, repository-agent, quantization-loss or speculative-exactness claim.',
            'paired': 'Task-level observations; gain/loss does not establish causation or deterministic equivalence.'}}


def score_figure(plt, document, out):
    figure, axis = plt.subplots(figsize=(11, 5))
    descriptions = ('Base / 164', 'Official Plus / 164')
    for offset, (metric, label) in enumerate(zip(SCORES[:2], descriptions)):
        positions = [index + (offset - .5) * .30 for index in range(4)]
        rows = [r['scores'][metric] for r in document['runs']]
        bars = axis.bar(positions, [100 * r['pass_at_1'] for r in rows], width=.30, label=label)
        axis.bar_label(bars, labels=[f'{r["passed"]}/{r["total"]}' for r in rows], fontsize=8, padding=3)
    axis.set_xticks(range(4), LABELS)
    axis.set(ylabel='Passed tasks (%)', ylim=(0, 112), title='HumanEval: one generated solution per task')
    axis.legend(loc='upper center', bbox_to_anchor=(.5, -.12), ncol=2, fontsize=9)
    figure.tight_layout()
    save_figure(figure, out, 'scores')
    plt.close(figure)


def generation_figure(plt, document, out):
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for axis, key, scale, title in zip(axes, ('elapsed_s', 'completion_tokens'), (60, 1),
        ('Generation request time (minutes)', 'Generated output tokens')):
        values = [r['generation'][key] / scale for r in document['runs']]
        bars = axis.barh(range(4), values, color=['C0', 'C1', 'C2', 'C3'])
        axis.set_yticks(range(4), LABELS)
        axis.invert_yaxis()
        axis.set_title(title)
        axis.bar_label(bars, labels=[f'{v:.1f}' if key == 'elapsed_s' else f'{v:.0f}' for v in values], padding=3)
        axis.margins(x=.2)
    figure.text(.5, .015, 'Startup and grading excluded. Different output lengths; time is not decoding speed.', ha='center', fontsize=9)
    figure.tight_layout(rect=(0, .06, 1, 1))
    save_figure(figure, out, 'generation')
    plt.close(figure)


def paired_figure(plt, document, out):
    from matplotlib.ticker import MaxNLocator
    figure, axes = plt.subplots(1, 3, figsize=(12, 4.5), sharey=True)
    extent = max(1, max(row['metrics'][key][kind] for row in document['paired']
                        for key in SCORES for kind in ('gain', 'loss'))) + 1
    for axis, metric, title in zip(axes, SCORES, ('Base / 164', 'Plus / 164', 'Plus / 163 (diagnostic)')):
        rows = [p['metrics'][metric] for p in document['paired']]
        positive_bars = axis.barh(range(2), [r['gain'] for r in rows], color='#337a49', label='Candidate only correct')
        negative_bars = axis.barh(range(2), [-r['loss'] for r in rows], color='#b55a4a', label='Off only correct')
        axis.bar_label(positive_bars, padding=3)
        axis.bar_label(negative_bars, labels=[str(r['loss']) for r in rows], padding=3)
        axis.set_yticks(range(2), ('MTP vs off', 'DFlash2 vs off'))
        axis.set(title=title, xlim=(-extent, extent), xlabel='Task count')
        axis.axvline(0, color='black', linewidth=.7)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc='lower center', ncol=2, fontsize=9)
    figure.tight_layout(rect=(0, .09, 1, 1))
    save_figure(figure, out, 'paired')
    plt.close(figure)


def write_report(runs, out):
    document = build_report(runs)
    out = Path(out).absolute()
    no_symlinks(out)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    with plt.rc_context({'svg.hashsalt': 'thorbench-accuracy-report-v1', 'svg.fonttype': 'none',
                         'font.family': 'DejaVu Sans'}):
        score_figure(plt, document, out)
        generation_figure(plt, document, out)
        paired_figure(plt, document, out)
    atomic_json(out / 'summary.json', document)
    return document


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        write_report(args.runs, args.out)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f'Accuracy report failed ({type(exc).__name__}); check private input evidence.', file=sys.stderr)
        return 2
    print(f'Accuracy report written: {args.out / "summary.json"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
