import importlib.util
import os

import pytest

from robot_eval_gate.adas_csv import by_level, main, read, split_infeasible, table
from robot_eval_gate.io import load

ROOT = os.path.join(os.path.dirname(__file__), '..')
spec = importlib.util.spec_from_file_location('gate_all', os.path.join(ROOT, 'scripts', 'gate_all.py'))
gate_all = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate_all)

HEAD = 'seed,success,status,level,scenario\n'


def make(n_clear=12, n_bad=4, wrong=1):
    """level clear: n_clear ok trials (wrong of them fail); level night_rain: n_bad infeasible, invalid trials."""
    rows = [f'{i},{0 if i < wrong else 1},ok,clear,cruise' for i in range(n_clear)]
    rows += [f'{n_clear + j},0,invalid,night_rain,stopped_vehicle' for j in range(n_bad)]
    return HEAD + '\n'.join(rows) + '\n'


def test_invalid_rows_lose_their_success_and_levels_are_counted():
    rows = read(make().splitlines())
    assert [r['success'] for r in rows if r['status'] == 'invalid'] == ['', '', '', '']
    assert by_level(rows) == {'clear': dict(trials=12, invalid=0, k=11),
                              'night_rain': dict(trials=4, invalid=4, k=0)}
    assert 'night_rain' in table(rows)


@pytest.mark.parametrize('text,msg', [
    ('seed,success,status,level\n0,1,ok,clear\n', "missing column 'scenario'"),
    (HEAD + '0,1,ok,a,b\n0,1,ok,a,b\n', 'appears twice'),
    (HEAD + '0,2,ok,a,b\n', 'must be 0 or 1'),
    (HEAD + '0,,ok,a,b\n', 'must be 0 or 1'),
    (HEAD + '0,1,skipped,a,b\n', 'must be ok or invalid'),
    (HEAD + '0.5,1,ok,a,b\n', 'not an integer'),
    (HEAD + '0,1,ok,a,b\n1,1,invalid,a,b\n', 'mixes ok and invalid'),
    (HEAD, 'no rows'),
])
def test_bad_files_name_the_problem(text, msg):
    with pytest.raises(ValueError, match=msg):
        read(text.splitlines())


def test_cli_writes_a_file_the_gate_counts_correctly(tmp_path, capsys):
    src, out = tmp_path / 't.csv', tmp_path / 'o.csv'
    src.write_text(make())
    assert main([str(src), '-o', str(out)]) == 0
    trials = load(str(out))
    assert sum(t['invalid'] for t in trials) == 4
    assert sum(t['success'] for t in trials if not t['invalid']) == 11
    assert main([str(src), '--level', 'nope']) == 3
    assert main([str(tmp_path / 'missing.csv')]) == 3


RULE = '{"rule_id": "t", "min_valid": 8, "min_wilson_lower": 0.5, "max_invalid_frac": 0.05}'


@pytest.fixture
def only_adas(monkeypatch, tmp_path):
    for name in ('PP_BENCH', 'ADAS'):
        monkeypatch.setattr(gate_all, name, str(tmp_path / 'missing'))
    monkeypatch.setattr(gate_all, 'PERCH_GLOB', str(tmp_path / 'missing*'))


def run_gate_all(tmp_path, text, capsys):
    (tmp_path / 't.csv').write_text(text)
    (tmp_path / 'rule.json').write_text(RULE)
    code = gate_all.main(['--adas-trials', str(tmp_path / 't.csv'), '--adas-rule', str(tmp_path / 'rule.json')])
    return code, [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith('adas-trials')]


def test_gate_all_judges_each_level_and_invalid_status_is_not_a_failure(only_adas, tmp_path, capsys):
    code, lines = run_gate_all(tmp_path, make(), capsys)
    by = {ln.split()[1]: ln.split()[2] for ln in lines}
    assert by['clear'] == 'PASS'                       # 11 of 12 valid, invalid rows excluded
    assert by['night_rain/stopped_vehicle'] == 'EXCLUDED'   # every trial invalid: not judged, never FAIL
    assert 'night_rain' not in by                       # and no level is left to judge
    assert code == 0


def test_invalid_rows_in_a_level_do_not_lower_the_rate(only_adas, tmp_path, capsys):
    mixed = HEAD + ''.join(f'{i},1,ok,clear,cruise\n' for i in range(10)) + ''.join(
        f'{10 + j},,invalid,clear2,x\n' for j in range(2))
    code, lines = run_gate_all(tmp_path, mixed.replace(',,invalid', ',0,invalid'), capsys)
    assert {ln.split()[1]: ln.split()[2] for ln in lines}['clear'] == 'PASS'


def test_gate_all_without_the_adas_file_skips(only_adas, capsys):
    assert gate_all.main([]) == 0
    assert 'adas-trials' in capsys.readouterr().out


def mixed_level():
    """One level: scenario ok has 30 feasible trials (29 pass), scenario dead has 10 invalid trials."""
    return HEAD + ''.join(f'{i},{int(i > 0)},ok,night_rain,ok\n' for i in range(30)) + ''.join(
        f'{30 + j},0,invalid,night_rain,dead\n' for j in range(10))


def test_infeasible_group_is_split_off_and_the_rest_of_the_level_is_judged(only_adas, tmp_path, capsys):
    rows = read(mixed_level().splitlines())
    keep, dead = split_infeasible(rows)
    assert dead == {('night_rain', 'dead'): 10} and len(keep) == 30
    code, lines = run_gate_all(tmp_path, mixed_level(), capsys)
    by = {ln.split()[1]: ln.split()[2] for ln in lines}
    assert by['night_rain'] == 'PASS'                     # 10 of 40 trials invalid no longer sinks the level
    assert by['night_rain/dead'] == 'EXCLUDED'
    assert code == 0                                      # an excluded group is not a failure of the run


def test_a_group_that_mixes_ok_and_invalid_is_rejected_not_split(only_adas, tmp_path, capsys):
    text = HEAD + ''.join(f'{i},1,ok,l,a\n' for i in range(20)) + ''.join(f'{20 + i},0,invalid,l,b\n' for i in range(2))
    keep, dead = split_infeasible(read(text.splitlines()))
    assert dead == {('l', 'b'): 2}                        # fully invalid, so split off
    text2 = HEAD + ''.join(f'{i},1,ok,l,a\n' for i in range(20)) + '20,,invalid,l,a\n'.replace(',,', ',0,')
    with pytest.raises(ValueError, match='mixes'):
        read(text2.splitlines())                          # a group with real faults must not be mixed, so is rejected


def test_cli_drop_infeasible_writes_only_judged_rows(tmp_path, capsys):
    src, out = tmp_path / 't.csv', tmp_path / 'o.csv'
    src.write_text(mixed_level())
    assert main([str(src), '--drop-infeasible', '-o', str(out)]) == 0
    assert len(load(str(out))) == 30
    assert 'infeasible group: level=night_rain scenario=dead (10 trials' in capsys.readouterr().err


def test_scenario_table_shows_a_weak_scenario_inside_a_passing_level_and_marks_small_cells():
    from robot_eval_gate.adas_csv import scenario_table
    text = HEAD + ''.join(f'{i},1,ok,rain,easy\n' for i in range(30)) \
        + ''.join(f'{30 + i},{int(i >= 12)},ok,rain,hard\n' for i in range(30)) \
        + ''.join(f'{60 + i},1,ok,rain,tiny\n' for i in range(5)) \
        + ''.join(f'{65 + i},0,invalid,rain,dead\n' for i in range(30))
    rows = read(text.splitlines())
    lines = scenario_table(rows).splitlines()
    cell = {ln.split('|')[1].strip(): ln.split('|')[2].strip() for ln in lines[2:]}
    assert cell['easy'].startswith('30/30 [0.89')            # the level as a whole passes...
    assert cell['hard'].startswith('18/30 [0.42')            # ...but this scenario is weak and visible
    assert cell['tiny'].endswith('too few') and cell['tiny'].startswith('5/5')
    assert cell['dead'] == 'excluded'
    assert 'too few' not in cell['easy'] and 'too few' not in cell['hard']
    assert 'too few' not in scenario_table(rows, min_n=5).splitlines()[4]


def test_gate_all_prints_the_scenario_table_on_request(only_adas, tmp_path, capsys):
    (tmp_path / 't.csv').write_text(make())
    (tmp_path / 'rule.json').write_text(RULE)
    gate_all.main(['--adas-trials', str(tmp_path / 't.csv'), '--adas-rule', str(tmp_path / 'rule.json'), '--scenarios'])
    out = capsys.readouterr().out
    assert '| scenario | clear | night_rain |' in out and '| cruise |' in out and 'excluded' in out


def hidden_file():
    """Level rain passes pooled (100 of 130) but scenario bad is 0/30; level clear has no weak cell."""
    r = HEAD + ''.join(f'{i},1,ok,rain,good\n' for i in range(100)) + ''.join(f'{100 + i},0,ok,rain,bad\n' for i in range(30))
    return r + ''.join(f'{130 + i},1,ok,clear,good\n' for i in range(30))


def run_hidden(tmp_path, capsys, flag):
    (tmp_path / 't.csv').write_text(hidden_file())
    (tmp_path / 'rule.json').write_text('{"rule_id": "t", "min_valid": 30, "min_wilson_lower": 0.5, "max_invalid_frac": 0.05}')
    code = gate_all.main(['--adas-trials', str(tmp_path / 't.csv'), '--adas-rule', str(tmp_path / 'rule.json')] + flag)
    return code, {ln.split()[1]: ln for ln in capsys.readouterr().out.splitlines() if ln.startswith('adas-trials')}


def test_hidden_failure_check_is_off_by_default_and_flips_only_the_affected_level(only_adas, tmp_path, capsys):
    code, lines = run_hidden(tmp_path, capsys, [])
    assert ' PASS ' in lines['rain'] and code == 0                    # pooled 100/130, Wilson lower above 0.5
    code, lines = run_hidden(tmp_path, capsys, ['--no-hidden-failure'])
    assert ' FAIL ' in lines['rain'] and 'hidden failure: bad 0/30' in lines['rain']
    assert ' PASS ' in lines['clear'] and code == 1


def test_hidden_failure_needs_30_trials_and_an_upper_bound_below_the_floor():
    from robot_eval_gate.adas_csv import hidden_failures
    rows = read(hidden_file().splitlines())
    assert list(hidden_failures(rows, 0.5)) == ['rain']
    assert hidden_failures(rows, 0.05) == {}               # upper bound 0.114 is not below 0.05
    assert hidden_failures(rows, 0.5, min_n=31) == {}      # a 30-trial cell is not enough when 31 are required
    small = read((HEAD + ''.join(f'{i},0,ok,l,s\n' for i in range(29))).splitlines())
    assert hidden_failures(small, 0.5) == {}               # 0/29 is too few to call
    near = read((HEAD + ''.join(f'{i},{int(i >= 7)},ok,l,s\n' for i in range(30))).splitlines())
    assert hidden_failures(near, 0.85) == {}               # 23/30: upper 0.88 is above 0.85, so not flagged


def test_inconclusive_level_with_a_failing_cell_becomes_fail(only_adas, tmp_path, capsys):
    # pooled 70 of 100 against floor 0.75 is INCONCLUSIVE, but scenario bad is 0/30 (upper 0.114 below the floor)
    text = HEAD + ''.join(f'{i},1,ok,l,good\n' for i in range(70)) + ''.join(f'{70 + i},0,ok,l,bad\n' for i in range(30))
    (tmp_path / 't.csv').write_text(text)
    (tmp_path / 'rule.json').write_text('{"rule_id": "t", "min_valid": 30, "min_wilson_lower": 0.75, "max_invalid_frac": 0.05}')
    args = ['--adas-trials', str(tmp_path / 't.csv'), '--adas-rule', str(tmp_path / 'rule.json')]
    gate_all.main(args)
    assert ' INCONCLUSIVE ' in capsys.readouterr().out
    gate_all.main(args + ['--no-hidden-failure'])
    assert ' FAIL ' in capsys.readouterr().out


def many_cells(n_cells=40, bad_k=5):
    """n_cells healthy-looking cells at 28/30 plus one clearly bad cell (bad_k/30)."""
    out = [HEAD.strip()]
    i = 0
    for c in range(n_cells):
        for j in range(30):
            out.append(f'{i},{int(j < 28)},ok,l{c % 4},s{c}')
            i += 1
    for j in range(30):
        out.append(f'{i},{int(j < bad_k)},ok,l0,bad')
        i += 1
    return '\n'.join(out) + '\n'


def test_exact_binomial_values():
    from robot_eval_gate.adas_csv import binom_cdf
    assert binom_cdf(0, 30, 0.85) == pytest.approx(0.15 ** 30, rel=1e-9, abs=0)
    assert binom_cdf(30, 30, 0.85) == pytest.approx(1.0)
    assert binom_cdf(23, 30, 0.85) == pytest.approx(0.1526, abs=0.001)   # 23/30 is not unlikely at a true rate of 0.85


def test_correction_keeps_the_real_failure_and_is_never_more_liberal_than_raw():
    from robot_eval_gate.adas_csv import cell_tests
    rows = read(many_cells().splitlines())
    raw = cell_tests(rows, 0.85, correction='none')
    holm = cell_tests(rows, 0.85, correction='holm')
    bonf = cell_tests(rows, 0.85, correction='bonferroni')
    bad = ('l0', 'bad')
    assert raw[bad]['raw'] and holm[bad]['adjusted'] and bonf[bad]['adjusted']     # 5/30 survives 41 comparisons
    for key in raw:
        assert holm[key]['p_adj'] >= raw[key]['p'] - 1e-12                         # adjusting never lowers a p
        assert holm[key]['p_adj'] <= bonf[key]['p_adj'] + 1e-12                    # Holm is at least as powerful
    assert sum(t['adjusted'] for t in holm.values()) == 1                          # only the bad cell


def test_correction_removes_a_borderline_flag_that_comes_from_testing_many_cells():
    from robot_eval_gate.adas_csv import cell_tests, hidden_failures
    # 7/30 vs floor 0.85: raw p about 0.003..; with 41 cells Bonferroni needs p <= 0.05/41 = 0.0012
    rows = read(many_cells(bad_k=19).splitlines())            # 19/30 = 0.63: upper bound 0.79 < 0.85, raw flag
    assert hidden_failures(rows, 0.85) == {'l0': [('bad', 19, 30, 0.79)]} or list(hidden_failures(rows, 0.85)) == ['l0']
    t = cell_tests(rows, 0.85)[('l0', 'bad')]
    assert t['raw'] and t['p'] < 0.05
    assert t['p'] * 41 > 0.05 and not cell_tests(rows, 0.85, correction='bonferroni')[('l0', 'bad')]['adjusted']
    assert hidden_failures(rows, 0.85, correction='bonferroni') == {}


def test_the_real_pedestrian_cell_is_not_flagged_even_raw_but_the_zero_cells_are():
    from robot_eval_gate.adas_csv import cell_tests
    rows = read((HEAD + ''.join(f'{i},{int(i >= 7)},ok,combined,pedestrian_crossing\n' for i in range(30))
                 + ''.join(f'{30 + i},0,ok,delay_0.5s,curved\n' for i in range(30))).splitlines())
    t = cell_tests(rows, 0.85, correction='holm')
    assert not t[('combined', 'pedestrian_crossing')]['raw'] and not t[('combined', 'pedestrian_crossing')]['adjusted']
    assert t[('delay_0.5s', 'curved')]['raw'] and t[('delay_0.5s', 'curved')]['adjusted']


def test_table_marks_raw_and_adjusted_flags():
    from robot_eval_gate.adas_csv import scenario_table
    rows = read(many_cells(bad_k=19).splitlines())
    table = scenario_table(rows, floor=0.85, correction='bonferroni')
    row = [ln for ln in table.splitlines() if ln.startswith('| bad')][0]
    assert '19/30' in row and row.rstrip(' |').endswith(' *') or ' * |' in row
    assert ' ** ' not in row and 'adjusted: bonferroni' in table
    table = scenario_table(read(many_cells(bad_k=5).splitlines()), floor=0.85, correction='holm')
    assert ' ** |' in [ln for ln in table.splitlines() if ln.startswith('| bad')][0]


def test_gate_all_uses_the_chosen_correction(only_adas, tmp_path, capsys):
    (tmp_path / 't.csv').write_text(many_cells(bad_k=19))
    (tmp_path / 'rule.json').write_text('{"rule_id": "t", "min_valid": 30, "min_wilson_lower": 0.85, "max_invalid_frac": 0.05}')
    base = ['--adas-trials', str(tmp_path / 't.csv'), '--adas-rule', str(tmp_path / 'rule.json'), '--no-hidden-failure']
    gate_all.main(base)
    assert 'hidden failure: bad 19/30' in capsys.readouterr().out
    gate_all.main(base + ['--correction', 'bonferroni'])
    assert 'hidden failure' not in capsys.readouterr().out
