import pytest

from robot_eval_gate.stats import wilson
from robot_eval_gate.trials_needed import _pmf_row, critical_fail, critical_pass, main, needed, power


def test_pmf_row_sums_to_one_and_matches_a_small_case():
    row = _pmf_row(3, 0.5)
    assert row == pytest.approx([0.125, 0.375, 0.375, 0.125])
    assert sum(_pmf_row(2000, 0.9)) == pytest.approx(1.0)


def test_critical_values_match_the_earlier_hand_calculation_for_a_floor_of_0_85():
    assert critical_fail(100, 0.85, 0.05) == 78 and critical_fail(200, 0.85, 0.05) == 161
    assert critical_fail(30, 0.85, 0.05) == 21
    assert critical_fail(3, 0.5, 0.05) == -1                    # 3 trials: even 0 of 3 has p 0.125, never rejects
    assert power(3, 0.5, 0.1, mode='fail') == 0.0


def test_power_numbers_quoted_in_the_docs():
    assert power(100, 0.85, 0.77) == pytest.approx(0.63, abs=0.01)
    assert power(200, 0.85, 0.77) == pytest.approx(0.90, abs=0.01)
    assert power(30, 0.85, 0.77) == pytest.approx(0.24, abs=0.01)


def test_pass_mode_uses_the_wilson_bound_exactly():
    k = critical_pass(100, 0.85, 0.05)
    assert wilson(k, 100)[0] >= 0.85 > wilson(k - 1, 100)[0]
    assert critical_pass(10, 0.95, 0.05) is None                # 10 of 10 gives a lower bound of 0.72
    assert power(10, 0.95, 0.99, mode='pass') == 0.0
    assert power(300, 0.85, 0.95, mode='pass') > 0.99


def test_needed_is_monotone_in_the_gap_and_in_the_target():
    f80, s80 = needed(0.85, 0.77, 0.8, n_max=400)
    f90, s90 = needed(0.85, 0.77, 0.9, n_max=400)
    assert f80 <= f90 and f80 <= s80 and f90 <= s90 and s80 <= s90
    assert needed(0.85, 0.65, 0.8, n_max=400)[0] < f80                     # a bigger gap needs fewer trials
    assert needed(0.85, 0.77, 0.8, alpha=0.05 / 87, n_max=600)[0] > f80    # a multiple-comparison split needs more


def test_wrong_side_of_the_floor_is_an_error_not_a_number():
    with pytest.raises(ValueError, match='fail mode'):
        needed(0.85, 0.9, 0.8, mode='fail')
    with pytest.raises(ValueError, match='pass mode'):
        needed(0.85, 0.7, 0.8, mode='pass')


def test_cli(capsys):
    assert main(['--floor', '0.85', '--true-rate', '0.77', '--n-max', '300']) == 0
    out = capsys.readouterr().out
    assert '80% power' in out and '90% power' in out
    assert main(['--floor', '0.85', '--true-rate', '0.9']) == 2          # wrong side for fail mode
    assert main(['--floor', '1.5', '--true-rate', '0.9']) == 2
