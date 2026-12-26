import os

import pytest

from robot_eval_gate.io import load
from robot_eval_gate.shared_csv import main, read, summary

HEAD = 'seed,success,status,failure_phase,cmd,sim,fell,time_s\n'
GOOD = HEAD + '\n'.join([
    '0,1,ok,,0.4,gazebo,0,12.0',
    '1,0,ok,walk,0.4,gazebo,1,6.0',
    '2,0,ok,start,0.4,gazebo,1,1.0',
    '3,,invalid,,0.4,gazebo,,',
    '0,1,ok,,0.4,mujoco,0,11.0',
    '1,1,ok,,0.4,mujoco,0,11.5',
    '0,1,ok,,0.8,gazebo,0,9.0',
]) + '\n'


def lines(text):
    return text.splitlines()


def test_good_file_is_read_and_invalid_rows_lose_their_verdict():
    rows, warnings = read(lines(GOOD))
    assert warnings == [] and len(rows) == 7
    assert [r['success'] for r in rows if r['status'] == 'invalid'] == ['']


def test_same_seed_in_different_sim_or_cmd_is_not_a_duplicate_but_within_a_group_it_is():
    read(lines(GOOD))
    with pytest.raises(ValueError, match='seed 0 appears twice'):
        read(lines(GOOD + '0,0,ok,walk,0.4,gazebo,1,3.0\n'))


@pytest.mark.parametrize('row,msg', [
    ('5,1,ok,,0.4,gazebo,1,3.0', 'a fall is never a success'),
    ('5,2,ok,,0.4,gazebo,0,3.0', 'must be 0 or 1'),
    ('5,1,maybe,,0.4,gazebo,0,3.0', 'must be ok or invalid'),
    ('5,1,ok,,0.4,webots,0,3.0', 'must be one of'),
    ('x,1,ok,,0.4,gazebo,0,3.0', 'not a number'),
    ('5.5,1,ok,,0.4,gazebo,0,3.0', 'not an integer'),
])
def test_bad_rows_name_the_line_and_the_problem(row, msg):
    with pytest.raises(ValueError, match=msg):
        read(lines(HEAD + row + '\n'))


def test_file_without_seed_is_refused_unless_trial_as_seed():
    text = 'trial,success,status\n0,1,ok\n1,0,ok\n'
    with pytest.raises(ValueError, match='no seed column'):
        read(lines(text))
    rows, warnings = read(lines(text), trial_as_seed=True)
    assert [r['seed'] for r in rows] == [0, 1] and 'not comparable' in warnings[0]
    with pytest.raises(ValueError, match='no seed column$'):
        read(lines('x,success,status\n0,1,ok\n'))


def test_missing_required_column_and_empty_file():
    with pytest.raises(ValueError, match="missing required column 'status'"):
        read(lines('seed,success\n0,1\n'))
    with pytest.raises(ValueError, match='no rows'):
        read(lines('seed,success,status\n'))


def test_summary_counts_failures_by_phase():
    rows, _ = read(lines(GOOD))
    g = [r for r in rows if r['sim'] == 'gazebo' and r['cmd'] == '0.4']
    assert summary(g) == '4 trials, 1 invalid, 1/3 success, failures by phase: start 1, walk 1'


def test_cli_filters_and_the_gate_can_read_the_output(tmp_path, capsys):
    src, out = tmp_path / 'run.csv', tmp_path / 'gz.csv'
    src.write_text(GOOD)
    assert main([str(src), '--sim', 'gazebo', '--cmd', '0.4', '-o', str(out)]) == 0
    trials = load(str(out))
    assert [t['seed'] for t in trials] == [0, 1, 2, 3]
    assert [t['invalid'] for t in trials] == [False, False, False, True]
    assert sum(t['success'] for t in trials if not t['invalid']) == 1
    assert out.read_text().splitlines()[0] == 'seed,success,status'


def test_cli_refuses_a_mixed_file_and_split_dir_writes_one_file_per_group(tmp_path, capsys):
    src = tmp_path / 'run.csv'
    src.write_text(GOOD)
    assert main([str(src)]) == 3
    assert 'several (sim, cmd) groups' in capsys.readouterr().err
    d = tmp_path / 'out'
    assert main([str(src), '--split-dir', str(d)]) == 0
    assert sorted(os.listdir(d)) == ['gazebo_cmd0.4.csv', 'gazebo_cmd0.8.csv', 'mujoco_cmd0.4.csv']
    assert len(load(str(d / 'gazebo_cmd0.4.csv'))) == 4


def test_cli_error_exits_3_and_writes_nothing(tmp_path, capsys):
    src, out = tmp_path / 'bad.csv', tmp_path / 'o.csv'
    src.write_text(HEAD + '5,1,ok,,0.4,gazebo,1,3.0\n')
    assert main([str(src), '-o', str(out)]) == 3
    assert not out.exists()
    assert 'INVALID:' in capsys.readouterr().err
    assert main([str(tmp_path / 'nope.csv')]) == 3


def test_filter_that_matches_nothing_is_an_error(tmp_path, capsys):
    src = tmp_path / 'run.csv'
    src.write_text(GOOD)
    assert main([str(src), '--cmd', '9.9']) == 3
    assert 'no rows left' in capsys.readouterr().err
