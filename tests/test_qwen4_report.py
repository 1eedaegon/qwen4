import copy
import json
from pathlib import Path

import pytest

from thorbench import qwen4_report as report


def fixture_run(tmp_path, name, variant='baseline', startup='start-1', value=10,
                *, cached=True, valid=True, coding=True):
    directory = tmp_path / name
    directory.mkdir()
    groups = [
        {'input_tokens': count, 'measured_requests': 3, 'valid': valid,
         'ranking_eligible': cached and valid, 'cache_unreported_requests': 0 if cached else 5,
         **{key: {'n': 3, 'median': value, 'min': value / 2, 'max': value * 2, 'p95': None}
            for key in ('ttft_generation_s', 'decode_chunk_estimate_tps', 'e2e_tps')}}
        for count in (512, 4096, 16384)]
    identity = {'schema': 'thorbench.qwen4-comparison.v1', 'variant': variant,
                'model': 'qwen', 'concurrency': 1, 'input_lengths': [512, 4096, 16384],
                'output_tokens': 256, 'warmups': 2, 'repeats': 3, 'seed': 20261104}
    document = {'valid': valid, 'identity': identity,
                'fixed': {'valid': valid, 'ranking_eligible': cached and valid, 'groups': groups}}
    if coding:
        document['coding'] = {'summary': {'execution_complete': valid, 'quality_passed': valid,
            'elapsed_s': value, 'passed_tasks': 3 if valid else 1, 'task_count': 3, 'expected_tasks': 3,
            'model_requests': 6, 'completion_tokens': 300, 'prompt_tokens': 600}}
    if not valid:
        document['error'] = 'bounded fixture failure'
    (directory / 'summary.json').write_text(json.dumps(document))
    if startup:
        (directory / 'server-identity.json').write_text(json.dumps({
            'server_startup_id': startup, 'container_id': 'abc', 'started_at': startup,
            'image_id': 'sha256:fixture', 'model_revision': 'revision',
            'argv': ['--api-key', 'never-copy-argv']}))
    return directory


def edit_summary(directory, change):
    path = directory / 'summary.json'
    value = json.loads(path.read_text())
    change(value)
    path.write_text(json.dumps(value))


def test_server_startups_receive_equal_weight_and_same_start_is_not_independent(tmp_path):
    runs = [fixture_run(tmp_path, f'r{i}', startup='shared', value=100) for i in range(3)]
    runs += [fixture_run(tmp_path, 'other', startup='independent', value=10)]
    document = report.build_report(runs)
    first = document['fixed'][0]
    assert first['independent_startups'] == 2
    assert first['run_count'] == 4
    assert first['metrics']['e2e_tps']['median'] == 55
    assert first['metrics']['ttft_ms']['median'] == 55000
    assert first['metrics']['e2e_tps']['p95'] is None
    assert first['aggregation_unit'] == 'server_startup'


def test_warmup_values_do_not_enter_report(tmp_path):
    run = fixture_run(tmp_path, 'run', value=10)
    warmup = run / 'fixed' / 'p512'
    warmup.mkdir(parents=True)
    (warmup / 'warmup-0.json').write_text(json.dumps({'e2e_tps': 9999999}))
    document = report.build_report([run])
    assert document['fixed'][0]['metrics']['e2e_tps']['median'] == 10
    assert document['fixed'][0]['measured_requests'] == 3


def test_invalid_and_unreported_cache_runs_cannot_win(tmp_path):
    good = fixture_run(tmp_path, 'good', 'baseline', value=10)
    bad = fixture_run(tmp_path, 'failed', 'broken', value=999, valid=False)
    unknown = fixture_run(tmp_path, 'cache', 'uncached-unknown', value=1000, cached=False)
    other = fixture_run(tmp_path, 'other', 'candidate', value=20)
    document = report.build_report([good, bad, unknown, other])
    speeds = [row for row in document['observed_fastest'] if row['metric'] == 'e2e_tps']
    assert all(row['variants'] == ['candidate'] for row in speeds)
    assert any(row['run'].endswith('failed') for row in document['errors'])
    assert all(not row['ranking_eligible'] for row in document['fixed']
               if row['variant'] in ('broken', 'uncached-unknown'))


def test_single_candidate_and_unverified_startup_do_not_produce_winner(tmp_path):
    good = fixture_run(tmp_path, 'good', value=10)
    assert report.build_report([good])['observed_fastest'] == []
    unknown = fixture_run(tmp_path, 'unknown', 'candidate', startup=None)
    document = report.build_report([good, unknown])
    assert document['observed_fastest'] == []
    assert all(row['independent_startups'] == 0 and not row['ranking_eligible']
               for row in document['fixed'] if row['variant'] == 'candidate')


def test_coding_failure_is_separate_from_speed_and_single_run_stays_single(tmp_path):
    run = fixture_run(tmp_path, 'run')
    edit_summary(run, lambda doc: doc['coding']['summary'].update(
        quality_passed=False, passed_tasks=2))
    document = report.build_report([run])
    coding = document['coding'][0]
    assert coding['passed_tasks'] == 2 and coding['expected_tasks'] == 3
    assert not coding['quality_passed'] and coding['execution_complete']
    assert coding['elapsed_s'] == 10
    assert coding['observation_unit'] == 'one_task_suite_run'
    assert 'quality_winner' not in document
    assert 'coding' in document['errors'][0]['message']


def test_missing_and_malformed_runs_are_preserved_as_errors(tmp_path):
    good = fixture_run(tmp_path, 'good')
    broken = tmp_path / 'broken'; broken.mkdir()
    (broken / 'summary.json').write_text('{oops')
    missing = tmp_path / 'missing'
    document = report.build_report([good, broken, missing])
    assert len(document['runs']) == 3 and len(document['errors']) == 2
    assert len(document['fixed']) == 3


@pytest.mark.parametrize('change', [
    lambda d: d['identity'].update(concurrency=2),
    lambda d: d['identity'].update(variant='../escape'),
    lambda d: d['fixed']['groups'][0]['e2e_tps'].update(median=-1),
    lambda d: d['fixed']['groups'][0]['ttft_generation_s'].update(n=True),
    lambda d: d['fixed']['groups'].append(copy.deepcopy(d['fixed']['groups'][0])),
    lambda d: d['fixed']['groups'].__setitem__(0, None),
    lambda d: d['fixed']['groups'][0]['ttft_generation_s'].update(n=1),
    lambda d: d['fixed']['groups'][0]['e2e_tps'].update(median=10**400),
    lambda d: d['coding']['summary'].update(passed_tasks=4),
])
def test_invalid_input_contract_is_excluded_and_recorded(tmp_path, change):
    run = fixture_run(tmp_path, 'bad')
    edit_summary(run, change)
    document = report.build_report([run])
    assert document['errors'] and not document['observed_fastest']
    assert not document['fixed']


def test_duplicate_runs_are_rejected(tmp_path):
    run = fixture_run(tmp_path, 'one')
    with pytest.raises(ValueError, match='duplicate'):
        report.build_report([run, run])
    with pytest.raises(ValueError, match='duplicate'):
        report.build_report([run, run / '..' / run.name])


def test_failed_run_with_no_measurements_disqualifies_same_variant(tmp_path):
    good = fixture_run(tmp_path, 'good')
    failed = fixture_run(tmp_path, 'failed', valid=False)
    edit_summary(failed, lambda doc: doc.pop('fixed'))
    candidate = fixture_run(tmp_path, 'candidate', variant='candidate')
    document = report.build_report([good, failed, candidate])
    assert document['observed_fastest'] == []
    assert all(not row['ranking_eligible'] for row in document['fixed']
               if row['variant'] == 'baseline')


def test_malformed_measurements_retain_variant_identity_for_exclusion(tmp_path):
    good = fixture_run(tmp_path, 'good')
    bad = fixture_run(tmp_path, 'bad')
    edit_summary(bad, lambda doc: doc['fixed']['groups'][0]['e2e_tps'].update(n=True))
    other = fixture_run(tmp_path, 'candidate', variant='candidate')
    document = report.build_report([good, bad, other])
    assert document['errors'] and not document['observed_fastest']


def test_duplicate_json_fields_are_rejected(tmp_path):
    run = fixture_run(tmp_path, 'run')
    (run / 'summary.json').write_text('{"valid":false,"valid":true}')
    assert 'duplicate' in report.build_report([run])['errors'][0]['message']


def test_interrupted_summary_uses_hashed_identity_sidecar(tmp_path):
    run = fixture_run(tmp_path, 'run')
    original = json.loads((run / 'summary.json').read_text())
    (run / 'identity.json').write_text(json.dumps(original['identity']))
    (run / 'summary.json').write_text(json.dumps({'valid': False, 'error': 'cancelled'}))
    document = report.build_report([run])
    assert document['runs'][0]['identity']['variant'] == 'baseline'
    assert len(document['runs'][0]['identity_sha256']) == 64
    assert document['errors'][0]['message'] == 'cancelled'


def test_empty_decode_distribution_remains_missing_and_is_not_zero(tmp_path):
    run = fixture_run(tmp_path, 'run')
    empty = dict.fromkeys(('median', 'min', 'max', 'p95')) | {'n': 0}
    edit_summary(run, lambda doc: doc['fixed']['groups'][0].update(decode_chunk_estimate_tps=empty))
    document = report.build_report([run])
    assert document['fixed'][0]['metrics']['decode_chunk_estimate_tps'] == empty
    assert not document['errors']


def test_symlink_inputs_are_rejected_without_reading_target(tmp_path):
    run = fixture_run(tmp_path, 'real')
    link = tmp_path / 'linked'; link.symlink_to(run, target_is_directory=True)
    document = report.build_report([link])
    assert document['errors'] and not document['fixed']
    (run / 'summary.json').unlink()
    (run / 'summary.json').symlink_to(tmp_path / 'absent')
    assert report.build_report([run])['errors']


def test_oversized_summary_and_nonfinite_json_are_rejected(tmp_path, monkeypatch):
    run = fixture_run(tmp_path, 'run')
    monkeypatch.setattr(report, 'MAX_JSON_BYTES', 10)
    assert report.build_report([run])['errors']
    monkeypatch.setattr(report, 'MAX_JSON_BYTES', 2**20)
    (run / 'summary.json').write_text('{"value":NaN}')
    assert report.build_report([run])['errors']


def test_conflicting_server_metadata_for_same_startup_is_rejected(tmp_path):
    first = fixture_run(tmp_path, 'first')
    second = fixture_run(tmp_path, 'second')
    path = second / 'server-identity.json'
    data = json.loads(path.read_text()); data['image_id'] = 'different'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='startup'):
        report.build_report([first, second])


def test_portable_report_does_not_copy_server_argv_or_raw_outputs(tmp_path):
    run = fixture_run(tmp_path, 'run')
    edit_summary(run, lambda doc: doc.update(content='raw-secret-response', reasoning='private-thought'))
    value = json.dumps(report.build_report([run]))
    assert 'never-copy-argv' not in value and 'raw-secret-response' not in value
    assert 'private-thought' not in value and 'summary_sha256' in value


def test_run_label_distinguishes_bench_leaves_without_exposing_absolute_paths():
    labels = [report.run_label(path) for path in (
        '/private/runs/qwen4-off-r1c/bench', '/private/runs/qwen4-off-r2/bench',
        '/private/runs/baseline-r1')]
    assert labels == ['qwen4-off-r1c/bench', 'qwen4-off-r2/bench', 'baseline-r1']
    assert len(set(labels)) == 3


def test_coding_figure_displays_distinct_run_names_for_repeated_variant(tmp_path):
    parents = [tmp_path / name for name in ('qwen4-off-r1c', 'qwen4-off-r2')]
    for directory in parents:
        directory.mkdir()
    runs = [fixture_run(directory, 'bench', variant='qwen4-off', startup=f'start-{index}')
            for index, directory in enumerate(parents)]
    runs += [fixture_run(tmp_path, 'baseline-r1')]
    output = tmp_path / 'report'
    report.write_report(runs, output)
    svg = (output / 'coding.svg').read_text()
    assert all(label in svg for label in ('qwen4-off-r1c/bench', 'qwen4-off-r2/bench', 'baseline-r1'))
    assert str(tmp_path) not in svg


def test_write_report_generates_reproducible_json_and_both_figure_formats(tmp_path):
    runs = [fixture_run(tmp_path, 'baseline', value=20),
            fixture_run(tmp_path, 'candidate', 'candidate', startup='second', value=10)]
    first, second = tmp_path / 'out-a', tmp_path / 'out-b'
    report.write_report(runs, first)
    report.write_report(runs, second)
    for filename in ('comparison.json', 'fixed.svg', 'fixed.png', 'coding.svg', 'coding.png'):
        assert (first / filename).is_file()
        assert (first / filename).read_bytes() == (second / filename).read_bytes()
    with pytest.raises(FileExistsError):
        report.write_report(runs, first)


def test_fixed_figure_whiskers_show_observed_startup_medians_not_request_ranges(tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    runs = [fixture_run(tmp_path, 'first', startup='first', value=10),
            fixture_run(tmp_path, 'second', startup='second', value=30)]
    figures = []
    save = report.save_figure

    def capture(figure, directory, stem):
        figures.append(figure)
        save(figure, directory, stem)

    monkeypatch.setattr(report, 'save_figure', capture)
    with plt.rc_context({'svg.fonttype': 'none'}):
        report.fixed_figure(plt, report.build_report(runs), tmp_path)
    for axis, limits in zip(figures[0].axes, ((10000, 30000), (10, 30), (10, 30))):
        assert len(axis.containers) == 3
        segment = axis.containers[0].lines[2][0].get_segments()[0]
        assert segment.tolist() == [[512, limits[0]], [512, limits[1]]]
    assert 'Whiskers: observed startup min–max, not CI' in (tmp_path / 'fixed.svg').read_text()


@pytest.mark.parametrize('startup', ['shared', None])
def test_single_or_unverified_startups_do_not_get_startup_whiskers(tmp_path, monkeypatch, startup):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    runs = [fixture_run(tmp_path, 'first', startup=startup, value=10),
            fixture_run(tmp_path, 'second', startup=startup, value=30)]
    figures = []
    monkeypatch.setattr(report, 'save_figure', lambda figure, *_: figures.append(figure))
    report.fixed_figure(plt, report.build_report(runs), tmp_path)
    assert all(not axis.containers for axis in figures[0].axes)


def test_empty_and_failed_only_reports_still_generate_explanatory_figures(tmp_path):
    with pytest.raises(ValueError, match='at least'):
        report.build_report([])
    missing = tmp_path / 'missing'
    document = report.write_report([missing], tmp_path / 'output')
    assert document['errors'] and not document['fixed'] and not document['coding']
    assert (tmp_path / 'output/fixed.svg').exists()


def test_cli_reports_failures_without_dumping_source_content(tmp_path, capsys):
    run = fixture_run(tmp_path, 'run')
    assert report.main(['--runs', str(run), '--out', str(tmp_path / 'out')]) == 0
    assert report.main(['--runs', str(run), '--out', str(tmp_path / 'out')]) == 2
    assert 'Traceback' not in capsys.readouterr().err
