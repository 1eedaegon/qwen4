import json

import pytest

from thorbench.validation.records import atomic_json, distribution, signature, successful_cases


def test_percentile_is_withheld_for_small_samples_and_nan_is_rejected():
    assert distribution([1, 2, 3]) == {'n': 3, 'median': 2, 'min': 1, 'max': 3, 'p95': None}
    assert distribution(list(range(1, 101)))['p95'] == 95
    assert distribution([])['median'] is None
    with pytest.raises(ValueError):
        distribution([float('nan')])


def test_atomic_writer_rejects_nonfinite_without_destroying_prior_result(tmp_path):
    p = tmp_path/'state.json'
    atomic_json(p, {'ok': True})
    with pytest.raises(ValueError):
        atomic_json(p, {'bad': float('nan')})
    assert json.loads(p.read_text()) == {'ok': True}


def test_fingerprint_is_stable_and_sensitive_to_measurement_options():
    assert signature({'a': 1, 'b': 2}) == signature({'b': 2, 'a': 1})
    assert signature({'samples': 3}) != signature({'samples': 4})


def test_failed_group_and_invalid_cases_are_excluded():
    state = {'groups': {
        'a': {'status': 'ok', 'restart': 1, 'cases': [{'id': 'a', 'valid': True}]},
        'b': {'status': 'failed', 'restart': 1, 'cases': [{'id': 'b', 'valid': True}]},
        'c': {'status': 'ok', 'restart': 2, 'cases': [{'id': 'c', 'valid': False}]},
    }}
    assert [r['id'] for r in successful_cases(state)] == ['a']
