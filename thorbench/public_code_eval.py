"""Evaluate pinned HumanEval+ solutions only inside an offline CPU container."""
import argparse
import asyncio
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import uuid

LEGACY_SANDBOX_IMAGE = 'sha256:df9f8524fe22ebab73129d3f29314933cdbd25595dacadb5b61eb58ad2e4a6a3'
SANDBOX_IMAGE = 'python@sha256:0c62af2243181e03e0725d7e69b09e5509fdf843d7d84d88b53b4617945ab02a'
REVISION = '26d6d00bb1fd0fa37f39c99d5290da67891d1c5e'
DATA_SHA256 = '42526ec0e7d5f3ee0b06d6ced98f8c8bae3d76519151bfb3d36f79010645bd7f'
TASK_IDS = frozenset(f'HumanEval/{i}' for i in range(164))
MAX_INPUT_BYTES = 16 * 2**20
MAX_OUTPUT_BYTES = 256 * 2**10
MARKER = 'THORBENCH_PUBLIC_EVAL_RESULT='


def read_bounded(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_INPUT_BYTES:
        raise ValueError('input must be a bounded regular file without symlinks')
    with path.open('rb') as handle:
        data = handle.read(MAX_INPUT_BYTES + 1)
    if len(data) > MAX_INPUT_BYTES:
        raise ValueError('input exceeds limit')
    return data


def load_samples(path, expected=TASK_IDS):
    rows = [json.loads(line) for line in read_bounded(path).decode().splitlines() if line.strip()]
    if (len(rows) != len(expected) or any(not isinstance(r, dict) or set(r) != {'task_id', 'solution'}
            or not isinstance(r['task_id'], str) or not isinstance(r['solution'], str)
            or len(r['solution']) > 65536 for r in rows)):
        raise ValueError('one bounded full solution is required for every task')
    samples = {r['task_id']: r['solution'] for r in rows}
    if set(samples) != set(expected) or len(samples) != len(rows):
        raise ValueError('task IDs are missing, duplicated or unexpected')
    return samples


def file_hash(path):
    return hashlib.sha256(read_bounded(path)).hexdigest()


def verify_dependencies(root, manifest):
    paths = set()
    for package in manifest['packages']:
        for item in package['files']:
            path = root / item['path']
            if path.is_symlink() or not path.resolve().is_relative_to(root) or not path.is_file():
                raise ValueError('invalid dependency file')
            with path.open('rb') as handle:
                digest = hashlib.file_digest(handle, 'sha256').hexdigest()
            if digest != item['sha256']:
                raise ValueError('dependency file hash mismatch')
            paths.add(item['path'])
    actual = {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}
    if actual != paths:
        raise ValueError('untracked or missing dependency files')


def prepare(samples_path, dataset_path, evalplus_root, canonical, image=SANDBOX_IMAGE):
    dataset, source = Path(dataset_path).resolve(), Path(evalplus_root).resolve()
    if Path(dataset_path).is_symlink() or Path(evalplus_root).is_symlink():
        raise ValueError('vendor paths cannot be symlinks')
    if file_hash(dataset) != DATA_SHA256:
        raise ValueError('HumanEval+ data hash mismatch')
    manifest = json.loads(read_bounded(source.parent / 'manifest.json'))
    evaluator = manifest['evaluator']
    if evaluator['commit'] != REVISION or not evaluator['all_git_blob_hashes_verified']:
        raise ValueError('EvalPlus revision is not verified')
    for name, item in evaluator['files'].items():
        candidate = source / name
        if not candidate.resolve().is_relative_to(source) or file_hash(candidate) != item['sha256']:
            raise ValueError('EvalPlus source hash mismatch')
    if {str(p.relative_to(source)) for p in source.rglob('*') if p.is_file()} != set(evaluator['files']):
        raise ValueError('untracked or missing EvalPlus source files')
    deps_name = 'deps-py311' if image == SANDBOX_IMAGE else 'deps'
    deps = source.parent / deps_name
    if not deps.is_dir() or deps.is_symlink():
        raise ValueError('pinned CPU dependency directory is required')
    deps_manifest = source.parent / (deps_name + '-manifest.json')
    verify_dependencies(deps, json.loads(read_bounded(deps_manifest)))
    paths = {'dataset': dataset, 'source': source, 'deps': deps}
    if not canonical:
        load_samples(samples_path)
        paths = {**paths, 'samples': Path(samples_path).resolve()}
    return paths, {'dataset_sha256': DATA_SHA256, 'evalplus_revision': REVISION,
        'vendor_manifest_sha256': file_hash(source.parent / 'manifest.json'),
        'deps_manifest_sha256': file_hash(deps_manifest),
        'samples_sha256': None if canonical else file_hash(samples_path), 'canonical': canonical,
        'task_count': 164, 'cpu': 1, 'memory_bytes': 4 * 2**30, 'min_time_limit_s': 4,
        'gt_time_limit_factor': 4, 'upstream_default_task_timeout_s': 60,
        'worker_source_sha256': file_hash(Path(__file__)), 'sandbox_image': image,
        'expected_python_series': '3.11' if image == SANDBOX_IMAGE else '3.12'}


def sandbox_module():
    name = '_thorbench_public_frozen_sandbox'
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / 'runs/round5-20261108-independent/coding-agent/coding_agent/sandbox.py'
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
    return sys.modules[name]


def sandbox_argv(image, name, paths, canonical):
    sandbox = sandbox_module()
    sandbox.validate_image(image)
    if not name.startswith('thorbench-coding-') or len(name.removeprefix('thorbench-coding-')) != 32:
        raise ValueError('invalid owned container name')
    argv = ['docker', 'run', '--rm', '-i', '--pull=never', '--log-driver=none', '--name', name,
        '--label', 'thorbench.coding=' + name.removeprefix('thorbench-coding-'), '--runtime=runc',
        '--network=none', '--cap-drop=ALL', '--security-opt=no-new-privileges', '--read-only',
        '--user=65534:65534', '--cpus=1', '--memory=4g', '--memory-swap=4g', '--pids-limit=64',
        '--ulimit=nofile=128:128', '--ulimit=fsize=1048576:1048576', '--workdir=/tmp',
        '--tmpfs', '/tmp:rw,noexec,nosuid,nodev,size=64m', '--env', 'NVIDIA_VISIBLE_DEVICES=void',
        '--env', 'THORBENCH_PUBLIC_EVAL_SANDBOX=1', '--env', 'EVALPLUS_MAX_MEMORY_BYTES=4294967296',
        '--env', 'OPENBLAS_NUM_THREADS=1', '--env', 'OMP_NUM_THREADS=1', '--env', 'MKL_NUM_THREADS=1',
        '--env', 'HF_HOME=/tmp/hf', '--env', 'XDG_CACHE_HOME=/tmp/cache']
    mounts = {**paths, 'worker': Path(__file__).resolve()}
    targets = {'dataset': '/dataset.jsonl', 'source': '/evalplus', 'deps': '/deps',
               'samples': '/samples.jsonl', 'worker': '/worker.py'}
    for key, path in mounts.items():
        if Path(path).is_symlink() or any(char in str(path) for char in (',', '\n', '\r')):
            raise ValueError('invalid bind mount path')
        argv += ['--mount', f'type=bind,src={Path(path).resolve(strict=True)},dst={targets[key]},readonly']
    return argv + ['--entrypoint=python3', image, '-I', '-B', '/worker.py', '--sandbox-worker'] + (
        ['--canonical'] if canonical else [])


async def drain(stream):
    kept, total = b'', 0
    while block := await stream.read(8192):
        total += len(block)
        kept += block[:max(0, MAX_OUTPUT_BYTES - len(kept))]
    return kept.decode(errors='replace'), total > MAX_OUTPUT_BYTES


async def process(argv, timeout):
    env = {k: v for k, v in os.environ.items() if k in ('PATH', 'HOME', 'DOCKER_HOST', 'XDG_RUNTIME_DIR')}
    proc = await asyncio.create_subprocess_exec(*argv, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE, stdin=asyncio.subprocess.DEVNULL, env=env)
    readers = [asyncio.create_task(drain(proc.stdout)), asyncio.create_task(drain(proc.stderr))]
    timed_out = False
    try:
        try:
            await asyncio.wait_for(proc.wait(), timeout)
        except TimeoutError:
            timed_out = True
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
        captured = await asyncio.wait_for(asyncio.gather(*readers), 5)
    return {'returncode': proc.returncode, 'stdout': captured[0][0], 'stderr': captured[1][0],
            'output_truncated': any(x[1] for x in captured), 'timed_out': timed_out}


def parse_report(result):
    try:
        lines = [line[len(MARKER):] for line in result['stdout'].splitlines() if line.startswith(MARKER)]
        doc = json.loads(lines[0]) if len(lines) == 1 else {}
        if not isinstance(doc, dict):
            raise ValueError('report must be an object')
        tasks = doc.get('tasks', [])
        if (not isinstance(tasks, list) or any(not isinstance(t, dict) for t in tasks)
                or any(type(doc.get(k)) is not int for k in ('task_count', 'base_passed', 'plus_passed'))
                or type(doc.get('canonical')) is not bool):
            raise ValueError('report fields have invalid types')
        complete = (result['returncode'] == 0 and not result['timed_out'] and not result['output_truncated']
            and doc.get('execution_complete') is True and doc.get('task_count') == 164 and len(tasks) == 164
            and {t['task_id'] for t in tasks} == TASK_IDS
            and all(t['base_status'] in ('pass', 'fail', 'timeout') and t['plus_status'] in ('pass', 'fail', 'timeout') for t in tasks)
            and doc['base_passed'] == sum(t['base_status'] == 'pass' for t in tasks)
            and doc['plus_passed'] == sum(t['base_status'] == t['plus_status'] == 'pass' for t in tasks))
    except (ValueError, KeyError, TypeError):
        complete, doc = False, {}
    gate = bool(complete and doc.get('canonical') and doc['base_passed'] == doc['plus_passed'] == 164
                and doc.get('negative_controls_passed') is True)
    return {**doc, 'valid': bool(complete), 'execution_complete': bool(complete),
            'canonical_gate_passed': gate if doc.get('canonical') else None,
            'infrastructure_failure': None if complete else 'worker_incomplete_or_invalid_report'}


async def evaluate_samples(*, samples_path, dataset_path, evalplus_root, out,
                           image=SANDBOX_IMAGE, canonical=False, timeout_s=3600):
    from .validation.records import atomic_json
    if image not in (SANDBOX_IMAGE, LEGACY_SANDBOX_IMAGE) or type(timeout_s) is not int or not 1 <= timeout_s <= 3600:
        raise ValueError('unsupported sandbox image or timeout')
    paths, identity = prepare(samples_path, dataset_path, evalplus_root, canonical, image)
    out = Path(out)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    atomic_json(out / 'identity.json', {**identity, 'timeout_s': timeout_s})
    if not canonical:
        data = read_bounded(paths['samples'])
        if hashlib.sha256(data).hexdigest() != identity['samples_sha256']:
            raise ValueError('sample file changed after validation')
        staged = out / 'sandbox-samples.jsonl'
        staged.write_bytes(data)
        staged.chmod(0o644)  # Bind just this file; its host directory stays private (0700).
        paths = {**paths, 'samples': staged}
    sandbox, name = sandbox_module(), 'thorbench-coding-' + uuid.uuid4().hex
    argv = sandbox_argv(image, name, paths, canonical)
    started, raw, released = time.monotonic(), None, None
    try:
        raw = await process(argv, timeout_s)
    finally:
        cleanup_task = asyncio.create_task(sandbox.cleanup(name))
        try:
            released = await asyncio.shield(cleanup_task)
        except asyncio.CancelledError:
            await cleanup_task
            raise
        finally:
            atomic_json(out / 'worker.json', {'process': raw, 'cleanup': released, 'argv': argv})
    summary = {**parse_report(raw), 'elapsed_s': time.monotonic() - started}
    atomic_json(out / 'summary.json', summary)
    return summary


def worker_guard():
    if (os.environ.get('THORBENCH_PUBLIC_EVAL_SANDBOX') != '1' or os.getuid() != 65534
            or not Path('/.dockerenv').is_file()):
        raise RuntimeError('evaluation worker requires the owned Docker sandbox')


def grade_task(task, solution, trusted_exec, untrusted_check):
    expected = {}
    for kind in ('base', 'plus'):
        values, times = trusted_exec(task['prompt'] + task['canonical_solution'],
            task[kind + '_input'], task['entry_point'], record_time=True)
        expected[kind] = (values, times)
    statuses = {}
    for kind in ('base', 'plus'):
        values, times = expected[kind]
        status, _ = untrusted_check('humaneval', solution, task[kind + '_input'], task['entry_point'],
            expected=values, atol=task['atol'], ref_time=times, fast_check=True,
            min_time_limit=4.0, gt_time_limit_factor=4.0)
        statuses[kind + '_status'] = status
    return {'task_id': task['task_id'], **statuses,
            'solution_sha256': hashlib.sha256(solution.encode()).hexdigest()}


def negative_controls(task, trusted_exec, untrusted_check):
    values, times = trusted_exec(task['prompt'] + task['canonical_solution'],
        task['base_input'], task['entry_point'], record_time=True)
    statuses, elapsed = [], []
    for body in ('raise AssertionError("intentional negative control")', 'while True: pass'):
        code = 'def ' + task['entry_point'] + '(*args, **kwargs):\n    ' + body + '\n'
        start = time.monotonic()
        status, _ = untrusted_check('humaneval', code, task['base_input'], task['entry_point'],
            expected=values, atol=task['atol'], ref_time=times, fast_check=True,
            min_time_limit=4.0, gt_time_limit_factor=4.0)
        statuses.append(status)
        elapsed.append(time.monotonic() - start)
    return {'statuses': statuses, 'elapsed_s': elapsed,
            'passed': statuses[0] == 'fail' and statuses[1] in ('fail', 'timeout') and elapsed[1] >= 3.5,
            'note': 'Upstream maps per-input timeout exceptions to fail; process watchdog returns timeout.'}



def worker(canonical=False):
    worker_guard()
    sys.path[:0] = ['/evalplus', '/deps']
    from evalplus.eval import untrusted_check
    from evalplus.gen.util import trusted_exec
    from evalplus.sanitize import sanitize
    data = read_bounded('/dataset.jsonl')
    if hashlib.sha256(data).hexdigest() != DATA_SHA256:
        raise ValueError('worker dataset hash mismatch')
    tasks = [json.loads(line) for line in data.decode().splitlines() if line.strip()]
    if len(tasks) != 164 or {t['task_id'] for t in tasks} != TASK_IDS:
        raise ValueError('worker requires every HumanEval+ task')
    samples = {} if canonical else load_samples('/samples.jsonl')
    rows = []
    for task in tasks:
        solution = task['prompt'] + task['canonical_solution'] if canonical else sanitize(
            samples[task['task_id']], entrypoint=task['entry_point'])
        rows.append(grade_task(task, solution, trusted_exec, untrusted_check))
    controls = negative_controls(tasks[0], trusted_exec, untrusted_check) if canonical else None
    supplemental = None  # Historical diagnostic only; never substitute reference or model solutions.
    doc = {'execution_complete': True, 'task_count': len(rows), 'canonical': canonical,
        'python_version': sys.version.split()[0],
        'base_passed': sum(r['base_status'] == 'pass' for r in rows),
        'plus_passed': sum(r['base_status'] == r['plus_status'] == 'pass' for r in rows),
        'negative_controls_passed': controls['passed'] if controls else None,
        'negative_controls': controls, 'tasks': rows,
        'supplemental_positive_control_passed': supplemental['passed'] if supplemental else None,
        'supplemental_positive_control': supplemental}
    print(MARKER + json.dumps(doc, separators=(',', ':')), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sandbox-worker', action='store_true')
    parser.add_argument('--canonical', action='store_true')
    args = parser.parse_args(argv)
    if not args.sandbox_worker:
        parser.error('use evaluate_samples(); worker entry is container-only')
    worker(args.canonical)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
