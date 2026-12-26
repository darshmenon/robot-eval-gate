import json

import pytest

from robot_eval_gate import convert_csv, op3_bench
from robot_eval_gate.io import load


def result_json(path, alive, n=8, extra=None):
    s = dict(checkpoint='c.pt', num_envs=n, alive_at_end=alive, fallen_by_step50=1)
    path.write_text(json.dumps(dict(passed=True, summaries=[s] + ([extra] if extra else []))))
    return str(path)


def test_op3_counts_become_rows_and_the_gate_reads_them(tmp_path):
    f = result_json(tmp_path / 'case.json', alive=6)
    rows = op3_bench.convert([f])
    assert [r['success'] for r in rows] == [1] * 6 + [0, 0] and [r['seed'] for r in rows] == list(range(8))
    out = tmp_path / 't.csv'
    assert op3_bench.main([f, '-o', str(out)]) == 0
    trials = load(str(out))
    assert len(trials) == 8 and sum(t['success'] for t in trials) == 6 and not any(t['invalid'] for t in trials)


def test_op3_several_files_continue_the_seed_numbers_and_summary_picks_one(tmp_path):
    a = result_json(tmp_path / 'a.json', 2, 4, extra=dict(num_envs=3, alive_at_end=3))
    b = result_json(tmp_path / 'b.json', 1, 2)
    rows = op3_bench.convert([a, b], which=0)
    assert [r['seed'] for r in rows] == list(range(6)) and sum(r['success'] for r in rows) == 3
    assert len(op3_bench.convert([a])) == 7                                                   # both summaries of one file


@pytest.mark.parametrize('payload,msg', [
    ({'summaries': []}, 'no "summaries"'),
    ({'summaries': [{'num_envs': 4}]}, "'alive_at_end'"),
    ({'summaries': [{'num_envs': 4, 'alive_at_end': 5}]}, 'not within'),
    ({'summaries': [{'num_envs': 4, 'alive_at_end': True}]}, "'alive_at_end'"),
    ({'cases': []}, 'no "summaries"'),
])
def test_op3_bad_input_is_an_error(tmp_path, payload, msg, capsys):
    p = tmp_path / 'bad.json'
    p.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match=msg):
        op3_bench.convert([str(p)])
    assert op3_bench.main([str(p)]) == 3 and 'INVALID' in capsys.readouterr().err
    assert op3_bench.main([str(tmp_path / 'missing.json')]) == 3


ARM = 'arm,seed,dist,success\nF,100,0.4,1\nF,101,0.4,0\nN,100,0.4,1\nN,101,0.4,\n'


def test_convert_csv_filters_maps_and_marks_empty_as_invalid():
    f = convert_csv.convert(ARM.splitlines(), where=[('arm', 'F')])
    assert f == [dict(seed=100, success=1, status='ok'), dict(seed=101, success=0, status='ok')]
    n = convert_csv.convert(ARM.splitlines(), where=[('arm', 'N')])
    assert n[1] == dict(seed=101, success='', status='invalid')


@pytest.mark.parametrize('text,kw,msg', [
    (ARM, dict(), 'appears twice'),
    (ARM, dict(where=[('arm', 'Z')]), 'no rows'),
    (ARM, dict(success_col='ok'), "missing column 'ok'"),
    ('seed,success\nx,1\n', {}, 'not a number'),
    ('seed,success\n1.5,1\n', {}, 'not an integer'),
    ('seed,success\n1,maybe\n', {}, 'known values'),
])
def test_convert_csv_errors(text, kw, msg):
    with pytest.raises(ValueError, match=msg):
        convert_csv.convert(text.splitlines(), **kw)


def test_convert_csv_cli(tmp_path, capsys):
    src, out = tmp_path / 'a.csv', tmp_path / 'o.csv'
    src.write_text(ARM)
    assert convert_csv.main([str(src), '--where', 'arm=F', '-o', str(out)]) == 0
    assert len(load(str(out))) == 2
    assert convert_csv.main([str(src)]) == 3 and 'INVALID' in capsys.readouterr().err
    assert convert_csv.main([str(src), '--where', 'arm']) == 3
