"""Reproducible Qwen4 charts from bounded benchmark summaries; no inference."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import statistics
import sys

from .validation.records import atomic_json, distribution

MAX_JSON_BYTES = 4 * 2**20
INPUTS = (512, 4096, 16384)
METRICS = {'ttft_ms': ('ttft_generation_s', 1000),
           'decode_chunk_estimate_tps': ('decode_chunk_estimate_tps', 1),
           'e2e_tps': ('e2e_tps', 1)}
SERVER_FIELDS = ('server_startup_id', 'container_id', 'started_at', 'image_id', 'model_revision')


def no_symlinks(path):
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError('symlink input/output paths are not supported')


def invalid_constant(value):
    raise ValueError('nonfinite JSON constant')


def unique_fields(pairs):
    if len({key for key, _ in pairs}) != len(pairs):
        raise ValueError('duplicate JSON fields')
    return dict(pairs)


def read_json(path):
    no_symlinks(path)
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, 'rb') as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ValueError('evidence file must be regular')
        raw = handle.read(MAX_JSON_BYTES + 1)
    if len(raw) > MAX_JSON_BYTES:
        raise ValueError('evidence file exceeds size limit')
    value = json.loads(raw, parse_constant=invalid_constant, object_pairs_hook=unique_fields)
    if not isinstance(value, dict):
        raise ValueError('evidence must be a JSON object')
    return value, hashlib.sha256(raw).hexdigest()


def integer(value, low=0, high=2**63):
    if type(value) is not int or not low <= value <= high:
        raise ValueError('invalid integer count')
    return value


def positive(value):
    if (type(value) not in (int, float) or value <= 0 or value > sys.float_info.max
            or not math.isfinite(value)):
        raise ValueError('metric must be a positive finite number')
    return value


def metric_median(value, measured):
    if not isinstance(value, dict):
        raise ValueError('missing metric distribution')
    count = integer(value.get('n'), high=measured)
    if count == 0:
        if any(value.get(key) is not None for key in ('median', 'min', 'max', 'p95')):
            raise ValueError('empty distribution contains observations')
        return None
    middle, low, high = (positive(value.get(key)) for key in ('median', 'min', 'max'))
    if not low <= middle <= high or (count < 100 and value.get('p95') is not None):
        raise ValueError('invalid metric distribution')
    return middle


def identity(document):
    value = document.get('identity')
    if not isinstance(value, dict) or value.get('schema') != 'thorbench.qwen4-comparison.v1':
        raise ValueError('missing or unsupported benchmark identity')
    variant = value.get('variant')
    if not isinstance(variant, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,99}', variant):
        raise ValueError('invalid variant label')
    expected = {'concurrency': 1, 'output_tokens': 256, 'warmups': 2, 'repeats': 3}
    if any(integer(value.get(key)) != count for key, count in expected.items()):
        raise ValueError('benchmark does not use the fixed C1 comparison contract')
    if value.get('input_lengths') != list(INPUTS) or value.get('model') != 'qwen':
        raise ValueError('benchmark workload differs from the comparison contract')
    return {'variant': variant, 'seed': integer(value.get('seed')), **expected,
            'input_lengths': list(INPUTS), 'model': 'qwen'}


def server_identity(directory):
    path = directory / 'server-identity.json'
    if not path.exists() and not path.is_symlink():
        return {'server_startup_id': None}, None
    value, digest = read_json(path)
    if any(not isinstance(value.get(key), str) or not value[key] or len(value[key]) > 512
           for key in SERVER_FIELDS):
        raise ValueError('incomplete server startup identity')
    return {key: value[key] for key in SERVER_FIELDS}, digest


def fixed_groups(document):
    fixed = document.get('fixed')
    if fixed is None:
        return []
    if not isinstance(fixed, dict) or not isinstance(fixed.get('groups'), list):
        raise ValueError('invalid fixed workload summary')
    groups = fixed['groups']
    if (len(groups) != len(INPUTS) or any(not isinstance(g, dict) for g in groups)
            or sorted(g.get('input_tokens', -1) for g in groups) != list(INPUTS)):
        raise ValueError('fixed groups must contain each input length once')
    return [fixed_group(group, fixed, document.get('valid') is True) for group in groups]


def fixed_group(group, fixed, run_valid):
    measured = integer(group.get('measured_requests'), high=3)
    valid = run_valid and fixed.get('valid') is True and group.get('valid') is True
    if valid and measured != 3:
        raise ValueError('valid fixed workload requires three measured requests')
    unknown = integer(group.get('cache_unreported_requests'), high=5)
    metrics = {name: metric_median(group.get(source), measured)
               for name, (source, _) in METRICS.items()}
    if valid and any(group[source]['n'] != measured for source in ('ttft_generation_s', 'e2e_tps')):
        raise ValueError('valid workload lacks timing evidence for every measured request')
    scaled = {name: positive(value * METRICS[name][1]) if value is not None else None
              for name, value in metrics.items()}
    if valid and any(scaled[name] is None for name in ('ttft_ms', 'e2e_tps')):
        raise ValueError('valid workload lacks timing evidence')
    return {'input_tokens': group['input_tokens'], 'valid': valid,
            'ranking_eligible': valid and fixed.get('ranking_eligible') is True
                and group.get('ranking_eligible') is True and unknown == 0,
            'measured_requests': measured, 'cache_unreported_requests': unknown,
            'metrics': scaled}


def coding_record(document, directory, variant, startup):
    coding = document.get('coding')
    if coding is None:
        return None
    if not isinstance(coding, dict) or not isinstance(coding.get('summary'), dict):
        raise ValueError('invalid coding summary')
    summary = coding['summary']
    expected = integer(summary.get('expected_tasks'), low=3, high=3)
    count = integer(summary.get('task_count'), high=expected)
    passed = integer(summary.get('passed_tasks'), high=count)
    complete, quality = summary.get('execution_complete'), summary.get('quality_passed')
    if type(complete) is not bool or type(quality) is not bool:
        raise ValueError('coding completion flags must be boolean')
    if (complete and count != expected) or (quality and (not complete or passed != expected)):
        raise ValueError('coding success contradicts task counts')
    return {'run': str(directory), 'variant': variant, 'server_startup_id': startup,
            'execution_complete': complete and document.get('valid') is True,
            'quality_passed': quality, 'elapsed_s': positive(summary.get('elapsed_s')),
            'passed_tasks': passed, 'task_count': count, 'expected_tasks': expected,
            'observation_unit': 'one_task_suite_run',
            **{key: integer(summary.get(key, 0)) for key in
               ('model_requests', 'prompt_tokens', 'completion_tokens')}}


def read_run(directory):
    no_symlinks(directory)
    if not directory.is_dir():
        raise ValueError('run path must be an existing directory')
    document, digest = read_json(directory / 'summary.json')
    identity_digest = None
    if 'identity' not in document and (directory / 'identity.json').exists():
        fallback, identity_digest = read_json(directory / 'identity.json')
        document = {**document, 'identity': fallback}
    info = identity(document)
    try:
        server, server_digest = server_identity(directory)
        groups = fixed_groups(document)
        coding = coding_record(document, directory, info['variant'], server['server_startup_id'])
    except (OSError, ValueError, TypeError, KeyError, UnicodeError) as exc:
        return {'run': str(directory), 'identity': info, 'summary_sha256': digest,
                'identity_sha256': identity_digest, 'valid': False, 'fixed': [], 'coding': None,
                'error': f'{type(exc).__name__}: {exc}'}
    error = document.get('error') if isinstance(document.get('error'), str) else None
    if document.get('valid') is not True:
        error = error or 'benchmark run is invalid or incomplete'
    if coding and not coding['quality_passed']:
        error = error or f'coding quality: {coding["passed_tasks"]}/{coding["expected_tasks"]} tasks passed'
    return {'run': str(directory), 'identity': info, 'server': server,
            'summary_sha256': digest, 'identity_sha256': identity_digest,
            'server_identity_sha256': server_digest,
            'valid': document.get('valid') is True, 'fixed': groups, 'coding': coding,
            'error': error[:2000] if error else None}


def collect_runs(paths):
    directories = [Path(path).absolute() for path in paths]
    if not directories:
        raise ValueError('at least one run is required')
    if len({os.path.abspath(path) for path in directories}) != len(directories):
        raise ValueError('duplicate run directories')
    runs = []
    for directory in sorted(directories):
        try:
            runs = [*runs, read_run(directory)]
        except (OSError, ValueError, TypeError, KeyError, UnicodeError) as exc:
            runs = [*runs, {'run': str(directory), 'valid': False,
                           'error': f'{type(exc).__name__}: {exc}', 'fixed': [], 'coding': None}]
    known = {}
    for run in runs:
        server = run.get('server', {})
        key = server.get('server_startup_id')
        if key and key in known and known[key] != server:
            raise ValueError('conflicting metadata for the same server startup')
        if key:
            known = {**known, key: server}
    seeds = {run['identity']['seed'] for run in runs if 'identity' in run}
    if len(seeds) > 1:
        raise ValueError('runs use different input seeds')
    return runs


def aggregate_group(variant, count, rows):
    keys = sorted({row['startup_key'] for row in rows})
    starts = [{name: statistics.median(values) if values else None
               for name in METRICS
               for values in [[row['metrics'][name] for row in rows
                               if row['startup_key'] == key and row['metrics'][name] is not None]]}
              for key in keys]
    verified = all(row['startup_verified'] for row in rows)
    return {'variant': variant, 'input_tokens': count, 'run_count': len(rows),
            'measured_requests': sum(row['measured_requests'] for row in rows),
            'independent_startups': len(keys) if verified else len({row['startup_key'] for row in rows
                if row['startup_verified']}), 'independent_startups_verified': verified,
            'aggregation_unit': 'server_startup' if verified else 'unverified_run_group',
            'valid': all(row['valid'] for row in rows),
            'ranking_eligible': verified and all(row['ranking_eligible'] for row in rows),
            'cache_unreported_requests': sum(row['cache_unreported_requests'] for row in rows),
            'metrics': {name: distribution([start[name] for start in starts if start[name] is not None])
                        for name in METRICS}}


def aggregate_fixed(runs):
    failed = {run['identity']['variant'] for run in runs if not run['valid'] and 'identity' in run}
    rows = [{**group, 'variant': run['identity']['variant'],
             'ranking_eligible': group['ranking_eligible'] and run['identity']['variant'] not in failed,
             'startup_key': run['server']['server_startup_id'] or 'unverified:' + run['run'],
             'startup_verified': run['server']['server_startup_id'] is not None}
            for run in runs for group in run['fixed']]
    keys = sorted({(row['variant'], row['input_tokens']) for row in rows})
    return [aggregate_group(variant, count, [row for row in rows
            if row['variant'] == variant and row['input_tokens'] == count]) for variant, count in keys]


def observed_fastest(groups):
    result = []
    for count in INPUTS:
        for metric in METRICS:
            choices = [row for row in groups if row['input_tokens'] == count and row['ranking_eligible']
                       and row['metrics'][metric]['median'] is not None]
            if len(choices) < 2:
                continue
            score = (min if metric == 'ttft_ms' else max)(row['metrics'][metric]['median'] for row in choices)
            result = [*result, {'input_tokens': count, 'metric': metric, 'value': score,
                'variants': sorted(row['variant'] for row in choices if row['metrics'][metric]['median'] == score),
                'interpretation': 'descriptive observed speed only; not a quality or significance claim'}]
    return result


def build_report(paths):
    runs = collect_runs(paths)
    fixed = aggregate_fixed(runs)
    coding = [run['coding'] for run in runs if run['coding'] is not None]
    return {'schema': 'thorbench.qwen4-report.v1', 'runs': runs, 'fixed': fixed, 'coding': coding,
            'errors': [{'run': run['run'], 'message': run['error']} for run in runs if run['error']],
            'observed_fastest': observed_fastest(fixed),
            'methodology': {
                'fixed': 'Warmups excluded by benchmark summaries; median of run sample medians within each '
                         'server startup, then equally weighted median across startup medians.',
                'missing_startup': 'Unverified runs are displayed but excluded from speed comparisons.',
                'eligibility': 'Any invalid run, invalid group or unreported cache excludes its variant/input group.',
                'decode': 'Stream chunk estimate; MTP chunks can contain multiple tokens; not GPU kernel timing.',
                'percentiles': 'No p95 below 100 startup observations; three sequential samples are not restarts.',
                'coding': 'Each row is one three-task suite run; elapsed time and task success are separate. '
                          'No coding quality winner or restart confidence interval is inferred.'}}


def save_figure(figure, directory, stem):
    figure.savefig(directory / f'{stem}.svg', metadata={'Date': None, 'Creator': 'thorbench.qwen4_report'})
    figure.savefig(directory / f'{stem}.png', dpi=160, metadata={'Software': 'thorbench.qwen4_report'})


def startup_whisker(axis, row, metric, color):
    """Show observed startup medians' range without implying uncertainty bounds."""
    values = row['metrics'][metric]
    if values['n'] > 1 and row['independent_startups_verified']:
        axis.errorbar(row['input_tokens'], values['median'],
                      yerr=[[values['median'] - values['min']], [values['max'] - values['median']]],
                      fmt='none', ecolor=color, elinewidth=.8, capsize=3, capthick=.8)


def fixed_figure(plt, document, directory):
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    titles = ('TTFT (ms, lower is faster)', 'Stream decode estimate (tokens/s)', 'End-to-end (tokens/s)')
    variants = sorted({row['variant'] for row in document['fixed']})
    for axis, metric, title in zip(axes, METRICS, titles):
        for index, variant in enumerate(variants):
            rows = [row for row in document['fixed'] if row['variant'] == variant
                    and row['metrics'][metric]['median'] is not None]
            color = f'C{index % 10}'
            axis.plot([row['input_tokens'] for row in rows],
                      [row['metrics'][metric]['median'] for row in rows], color=color, label=variant)
            for row in rows:
                startup_whisker(axis, row, metric, color)
                axis.plot(row['input_tokens'], row['metrics'][metric]['median'], 'o', color=color,
                          markerfacecolor=color if row['ranking_eligible'] else 'white')
        axis.set(title=title, xlabel='Input tokens', xscale='log', ylim=(0, None))
        axis.set_xticks(INPUTS, ['512', '4,096', '16,384'])
        axis.grid(alpha=.2)
        if not variants:
            axis.text(.5, .5, 'No fixed measurements', ha='center', transform=axis.transAxes)
    if variants:
        axes[0].legend(fontsize=8)
    figure.suptitle('Qwen comparison: C1, 256 output tokens')
    figure.text(.5, .015, 'Equal startup weighting. Hollow points are excluded from speed comparisons. '
                'Decode is a stream estimate.\nWhiskers: observed startup min–max, not CI',
                ha='center', fontsize=9)
    figure.tight_layout(rect=(0, .10, 1, .94))
    save_figure(figure, directory, 'fixed')
    plt.close(figure)


def run_label(directory):
    """Keep a run's identity when candidate measurements share a bench leaf."""
    path = Path(directory)
    return f'{path.parent.name}/{path.name}' if path.name == 'bench' else path.name


def coding_figure(plt, document, directory):
    rows = document['coding']
    figure, axes = plt.subplots(1, 2, figsize=(12, max(3.6, .6 * len(rows) + 2)))
    labels = [f'{row["variant"]}\n{run_label(row["run"])}' for row in rows]
    for axis, key, title in zip(axes, ('elapsed_s', 'passed_tasks'),
                               ('Suite completion time (seconds)', 'Passed tasks / 3')):
        bars = axis.barh(range(len(rows)), [row[key] for row in rows],
                         color=['#337a49' if row['quality_passed'] else '#c48a28' for row in rows])
        axis.set_yticks(range(len(rows)), labels, fontsize=8)
        axis.set_title(title)
        axis.invert_yaxis()
        for bar, row in zip(bars, rows):
            if not row['execution_complete']:
                bar.set_hatch('//')
        axis.bar_label(bars, labels=[f'{row[key]:.2f}' if key == 'elapsed_s'
                       else f'{row[key]}/3' for row in rows], padding=3)
        axis.margins(x=.2)
        if not rows:
            axis.text(.5, .5, 'No coding measurements', ha='center', transform=axis.transAxes)
    figure.suptitle('Coding agent: every bar is one suite run')
    figure.text(.5, .02, 'Time and correctness are separate. Hatched bars are incomplete executions. '
                'No independent-restart statistics.', ha='center', fontsize=9)
    figure.tight_layout(rect=(0, .07, 1, .93))
    save_figure(figure, directory, 'coding')
    plt.close(figure)


def write_report(runs, out):
    document = build_report(runs)
    out = Path(out).absolute()
    no_symlinks(out)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    with plt.rc_context({'svg.hashsalt': 'thorbench-qwen4-report-v1', 'svg.fonttype': 'none',
                         'font.family': 'DejaVu Sans'}):
        fixed_figure(plt, document, out)
        coding_figure(plt, document, out)
    atomic_json(out / 'comparison.json', document)
    return document


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        document = write_report(args.runs, args.out)
    except (OSError, ValueError) as exc:
        print(f'Report failed ({type(exc).__name__}): {exc}', file=sys.stderr)
        return 2
    print(f'Report written: {args.out / "comparison.json"}; errors: {len(document["errors"])}')
    return 0 if any(row['valid'] for row in document['fixed']) or document['coding'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
