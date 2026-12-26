"""Read per-seed results from CSV or JSON.

A trial is a dict {seed, success, status}. status is 'ok' (default), or 'invalid' for a run that
says nothing about the policy (sim crash, timeout of the harness, missing log). Accepted input:
  CSV  with a `seed` column and `success` (0/1/true/false); optional `status` column
       (ok, invalid, error, crash, infra) and optional `invalid` (0/1) column.
  JSON a list of such objects, {"results": [...]}, or {"<seed>": 0/1, ...}.
An empty `success` cell counts as invalid, never as a failure."""
import csv
import json

INVALID_WORDS = {'invalid', 'error', 'crash', 'infra', 'missing'}


def _bool(v):
    if isinstance(v, bool):
        return int(v)
    s = str(v).strip().lower()
    if s in ('1', 'true', 'yes', 'pass', '1.0'):
        return 1
    if s in ('0', 'false', 'no', 'fail', '0.0'):
        return 0
    return None


def _seed(row):
    if not isinstance(row, dict) or row.get('seed') in (None, ''):
        raise ValueError('result row without a seed: %r' % (row,))
    try:
        f = float(row['seed'])
        if f != int(f):
            raise ValueError
        return int(f)
    except (ValueError, OverflowError):
        raise ValueError('seed is not an integer: %r' % (row['seed'],)) from None


def _trial(row):
    if not isinstance(row, dict):
        raise ValueError('result row is not an object: %r' % (row,))
    status = str(row.get('status', 'ok') or 'ok').strip().lower()
    inv = status in INVALID_WORDS or _bool(row.get('invalid', 0)) == 1
    succ = _bool(row.get('success', ''))
    if succ is None:
        inv = True
    return dict(seed=_seed(row), success=succ if succ is not None else 0, invalid=inv)


def load(path):
    if path.lower().endswith('.json'):
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
        if isinstance(data, dict) and 'results' in data:
            data = data['results']
        if isinstance(data, dict):
            data = [dict(seed=k, success=v) for k, v in data.items()]
        if not isinstance(data, list):
            raise ValueError('JSON results must be a list, {"results": [...]} or {"<seed>": 0/1}')
        return [_trial(r) for r in data]
    with open(path, newline='', encoding='utf-8') as f:
        return [_trial(r) for r in csv.DictReader(f)]
