import json
import random

import pytest

from robot_eval_gate.cli import main
from robot_eval_gate.lock import lock
from robot_eval_gate.sequential import Sequential, run
from robot_eval_gate.stats import wilson


def test_clear_cases_decide_quickly_and_in_the_right_direction():
    assert run([1] * 40, 0.5)['verdict'] == 'PASS' and run([1] * 40, 0.5)['stopped_at'] == 8
    assert run([0] * 40, 0.5)['verdict'] == 'FAIL' and run([0] * 40, 0.5)['stopped_at'] == 8
    assert run([1, 0] * 200, 0.5)['verdict'] == 'CONTINUE'                      # a rate on the floor never decides


def test_state_freezes_after_a_decision_and_validates_the_floor():
    s = Sequential(0.5)
    for _ in range(8):
        s.update(1)
    assert s.verdict == 'PASS' and s.stopped_at == 8
    s.update(0)
    assert s.n == 8 and s.verdict == 'PASS'
    with pytest.raises(ValueError):
        Sequential(1.0)


def flags(p, floor, sims, nmax, seed):
    rng = random.Random(seed)
    wrong = wilson_peek = 0
    for _ in range(sims):
        s, k, peeked = Sequential(floor), 0, False
        for n in range(1, nmax + 1):
            x = rng.random() < p
            k += x
            s.update(x)
            if n >= 10 and not peeked and (wilson(k, n)[0] >= floor or wilson(k, n)[1] < floor):
                peeked = True
        wrong += s.verdict != 'CONTINUE'
        wilson_peek += peeked
    return wrong / sims, wilson_peek / sims


def test_on_the_floor_the_sequence_keeps_its_error_rate_while_peeking_at_wilson_does_not():
    seq, peek = flags(0.5, 0.5, sims=500, nmax=150, seed=3)
    assert seq < 0.07                       # alpha 0.05; measured about 0.03
    assert peek > 0.2                       # Wilson read after every trial: measured about 0.3 to 0.4


def test_decides_with_fewer_trials_than_a_fixed_look_that_has_the_same_power_for_a_large_effect():
    rng = random.Random(1)
    stops = []
    for _ in range(200):
        r = run((rng.random() < 0.9 for _ in range(300)), 0.5)
        assert r['verdict'] == 'PASS'
        stops.append(r['stopped_at'])
    assert sum(stops) / len(stops) < 20      # a fixed-n check needs about 15 to be reliable here; the bet is close to that


RULE = dict(rule_id='s', min_valid=8, min_wilson_lower=0.5, max_invalid_frac=0.1)


def cli_run(tmp_path, rows, extra=()):
    rule = tmp_path / 'rule.json'
    rule.write_text(json.dumps(RULE))
    lock(str(rule))
    res = tmp_path / 'r.csv'
    res.write_text('seed,success,status\n' + ''.join(f'{i},{v},{"invalid" if v == "" else "ok"}\n' for i, v in enumerate(rows)))
    return main(['check', str(rule), str(res), '--sequential', *extra])


def test_cli_sequential_exit_codes_and_invalid_trials_are_skipped(tmp_path, capsys):
    assert cli_run(tmp_path, [1] * 12) == 0 and 'PASS (sequential)' in capsys.readouterr().out
    assert cli_run(tmp_path, [0] * 12) == 1
    assert cli_run(tmp_path, [1, 0] * 6) == 2 and 'no decision' in capsys.readouterr().out
    assert cli_run(tmp_path, ['', ''] + [1] * 8) == 0                          # empty cells are invalid, never failures
    assert cli_run(tmp_path, [1] * 12, ['--baseline', str(tmp_path / 'r.csv')]) == 3
    assert 'no paired check' in capsys.readouterr().err
