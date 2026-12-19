"""Atomic evidence and sample-aware descriptive statistics."""
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import tempfile


def signature(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.'+path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def distribution(values):
    if any(not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(x) for x in values):
        raise ValueError('statistics require finite numeric observations')
    ordered = sorted(values)
    return {'n': len(values), 'median': statistics.median(values) if values else None,
            'min': min(values) if values else None, 'max': max(values) if values else None,
            'p95': ordered[math.ceil(.95*len(values))-1] if len(values) >= 100 else None}


def successful_cases(state):
    return [{**case, 'restart': group['restart'], 'group_id': name,
             'directory': group.get('directory')}
            for name, group in state['groups'].items() if group['status'] == 'ok'
            for case in group['cases'] if case['valid']]


def digest_files(paths):
    return {str(path): hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for path in sorted(map(str, paths))}
