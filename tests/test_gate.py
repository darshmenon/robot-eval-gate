import json
import os
import random

import pytest

from robot_eval_gate import evaluate, mcnemar_exact, mcnemar_exact_one_sided, wilson
from robot_eval_gate.cli import main
from robot_eval_gate.io import load
from robot_eval_gate.lock import lock, verify_lock
from robot_eval_gate.stats import seeds_sha256

EX = os.path.join(os.path.dirname(__file__), '..', 'examples')
RULE = dict(rule_id='t', min_valid=20, min_wilson_lower=0.5, max_invalid_frac=0.1, baseline=dict(min_paired=20, alpha=0.05))


def T(succ, invalid=None):
    invalid = invalid or set()
    return [dict(seed=i, success=int(s), invalid=i in invalid) for i, s in enumerate(succ)]


def test_wilson_known_values():
    lo, hi = wilson(67, 100)
    assert (round(lo, 3), round(hi, 3)) == (0.573, 0.754)   # matches paired_randomised_9000.txt
    assert wilson(0, 0) == (0.0, 1.0)
    assert wilson(10, 10)[1] == 1.0


def test_mcnemar_known_values():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(43, 1) < 1e-9
    assert mcnemar_exact_one_sided(0, 4) == pytest.approx(1 / 16)


def test_pass_fail_inconclusive_absolute():
    assert evaluate(RULE, T([1] * 95 + [0] * 5))['verdict'] == 'PASS'
    assert evaluate(RULE, T([1] * 20 + [0] * 80))['verdict'] == 'FAIL'
    # 12/25 is 48% but the interval straddles the floor: cannot tell, not FAIL
    assert evaluate(RULE, T([1] * 12 + [0] * 13))['verdict'] == 'INCONCLUSIVE'


def test_too_few_trials_is_inconclusive_not_fail():
    r = evaluate(RULE, T([0] * 10))
    assert r['verdict'] == 'INCONCLUSIVE'


def test_invalid_kept_apart_from_fail():
    r = evaluate(RULE, T([1] * 50, invalid=set(range(20))))     # 40% invalid
    assert r['verdict'] == 'INVALID'
    # invalid trials do not count as failures when under the cap
    c = T([1] * 100, invalid={0, 1, 2})
    for t in c[:3]:
        t['success'] = 0
    r = evaluate(RULE, c)
    assert r['verdict'] == 'PASS' and r['candidate']['valid'] == 97


def test_duplicate_seeds_invalid():
    c = T([1] * 40) + [dict(seed=0, success=1, invalid=False)]
    assert evaluate(RULE, c)['verdict'] == 'INVALID'


def test_paired_regression_fails():
    base = T([1] * 90 + [0] * 10)
    cand = T([1] * 60 + [0] * 40)       # nested: 30 only-baseline, 0 only-candidate
    r = evaluate(dict(RULE, min_wilson_lower=0.1), cand, base)
    assert r['verdict'] == 'FAIL' and r['paired']['only_baseline'] == 30


def test_paired_improvement_and_identical_pass():
    base = T([1, 0] * 50)
    assert evaluate(RULE, base, base)['verdict'] == 'INCONCLUSIVE'   # 50% of 100: interval straddles the 0.5 floor
    rule = dict(RULE, min_wilson_lower=0.3)
    assert evaluate(rule, base, base)['verdict'] == 'PASS'
    better = T([1, 1] * 50)
    assert evaluate(rule, better, base)['verdict'] == 'PASS'


def test_paired_too_few_seeds_inconclusive():
    base, cand = T([1] * 25), T([1] * 25)
    r = evaluate(dict(RULE, baseline=dict(min_paired=50)), cand, base)
    assert r['verdict'] == 'INCONCLUSIVE'


def test_paired_ignores_invalid_seeds():
    base = T([1] * 40)
    cand = T([1] * 40, invalid={0, 1})
    assert evaluate(RULE, cand, base)['paired']['n'] == 38


def test_false_fail_rate_identical_policy_resampled():
    """Same underlying policy, 200 independent reruns of 100 seeds each: the paired gate must rarely say FAIL."""
    rng = random.Random(1)
    rule = dict(RULE, min_wilson_lower=0.3)
    fails = 0
    for _ in range(200):
        base = T([rng.random() < 0.8 for _ in range(100)])
        cand = T([rng.random() < 0.8 for _ in range(100)])
        fails += evaluate(rule, cand, base)['verdict'] == 'FAIL'
    assert fails / 200 <= 0.10          # alpha 0.05, exact test is conservative


def test_broken_policy_fails():
    rng = random.Random(2)
    base = T([rng.random() < 0.9 for _ in range(100)])
    cand = T([rng.random() < 0.3 for _ in range(100)])
    assert evaluate(dict(RULE, min_wilson_lower=0.1), cand, base)['verdict'] == 'FAIL'


def test_io_csv_and_json(tmp_path):
    c = tmp_path / 'a.csv'
    c.write_text('seed,success,status\n0,1,ok\n1,0,ok\n2,,ok\n3,1,crash\n')
    t = load(str(c))
    assert [x['invalid'] for x in t] == [False, False, True, True]   # empty cell and crash are invalid, not fail
    j = tmp_path / 'a.json'
    j.write_text(json.dumps({'results': [{'seed': 5, 'success': True}, {'seed': 6, 'success': False}]}))
    assert [x['success'] for x in load(str(j))] == [1, 0]
    j.write_text(json.dumps({'7': 1, '8': 0}))
    assert [x['seed'] for x in load(str(j))] == [7, 8]


def test_lock_detects_change_and_missing(tmp_path):
    p = tmp_path / 'rule.json'
    p.write_text('{"min_valid": 1}')
    assert verify_lock(str(p))[0] is False                         # never locked
    lock(str(p))
    assert verify_lock(str(p))[0] is True
    p.write_text('{"min_valid": 0}')
    ok, msgs = verify_lock(str(p))
    assert not ok and 'changed after lock' in msgs[0]


def test_expect_sha_pin(tmp_path):
    p = tmp_path / 'rule.json'
    p.write_text('{"a": 1}')
    e = lock(str(p))
    assert verify_lock(str(p), e['sha256'][:10])[0]
    assert not verify_lock(str(p), 'deadbeef')[0]


def _cli_setup(tmp_path, succ):
    rule = tmp_path / 'rule.json'
    rule.write_text(json.dumps(dict(RULE, min_wilson_lower=0.5)))
    res = tmp_path / 'r.csv'
    res.write_text('seed,success\n' + ''.join('%d,%d\n' % (i, s) for i, s in enumerate(succ)))
    return str(rule), str(res)


def test_cli_refuses_when_rule_changed(tmp_path, capsys):
    rule, res = _cli_setup(tmp_path, [1] * 50)
    assert main(['lock', rule]) == 0
    assert main(['check', rule, res]) == 0
    with open(rule, 'a') as f:
        f.write(' ')
    assert main(['check', rule, res]) == 4
    assert 'REFUSED' in capsys.readouterr().err


def test_cli_exit_codes(tmp_path):
    rule, res = _cli_setup(tmp_path, [0] * 50)
    main(['lock', rule])
    assert main(['check', rule, res]) == 1


def test_worked_example_pickplace():
    rule = os.path.join(EX, 'rule.json')
    base = load(os.path.join(EX, 'base_clone_seeds8000.csv'))
    pr = load(os.path.join(EX, 'pr_dagger_seeds8000.csv'))
    with open(rule) as f:
        r = json.load(f)
    good = evaluate(r, pr, base)             # dagger vs clone baseline: improvement
    assert good['verdict'] == 'PASS'
    assert good['paired']['only_baseline'] == 11 and good['paired']['only_candidate'] == 36
    bad = evaluate(r, base, pr)              # swapped: the weaker policy as the PR
    assert bad['verdict'] == 'FAIL'


def test_non_inferiority_margin():
    def rule(m):
        return dict(RULE, min_wilson_lower=0.1, baseline=dict(min_paired=20, alpha=0.05, margin=m))
    base = T([1] * 180 + [0] * 20)
    assert evaluate(rule(0.05), base, base)['verdict'] == 'PASS'
    slightly = T([1] * 176 + [0] * 24)                       # 2 points worse
    assert evaluate(rule(0.10), slightly, base)['verdict'] == 'PASS'
    assert evaluate(rule(0.02), base[:30], base[:30])['verdict'] == 'INCONCLUSIVE'
    worse = T([1] * 120 + [0] * 80)
    r = evaluate(rule(0.05), worse, base)
    assert r['verdict'] == 'FAIL' and any(x.startswith('inferior') for x in r['reasons'])


def test_pinned_seed_list():
    c = T([1] * 50)
    rule = dict(RULE, seeds_sha256=seeds_sha256(range(50)))
    assert evaluate(rule, c[::-1])['verdict'] == 'PASS'
    assert evaluate(rule, c[:-1])['verdict'] == 'INVALID'


def test_cli_markdown_and_results_after_lock(tmp_path):
    rule, res = _cli_setup(tmp_path, [1] * 50)
    os.utime(res, (1, 1))
    assert main(['lock', rule]) == 0
    assert main(['check', rule, res, '--results-after-lock']) == 4
    md = tmp_path / 's.md'
    os.utime(res, (4e9, 4e9))
    assert main(['check', rule, res, '--results-after-lock', '--markdown', str(md)]) == 0
    assert md.read_text().startswith('## robot-eval-gate: PASS')


def test_cli_junit(tmp_path):
    import xml.etree.ElementTree as ET
    rule, res = _cli_setup(tmp_path, [0] * 50)
    main(['lock', rule])
    out = tmp_path / 'j.xml'
    assert main(['check', rule, res, '--junit', str(out)]) == 1
    root = ET.parse(out).getroot()
    assert root.get('failures') == '1' and root.find('testcase/failure') is not None


# ---- edge cases ----

def test_zero_trials_is_invalid_not_fail():
    r = evaluate(RULE, [])
    assert r['verdict'] == 'INVALID' and 'no valid trials' in r['reasons']
    r = evaluate(RULE, T([1] * 5, invalid=set(range(5))))          # all invalid
    assert r['verdict'] == 'INVALID'
    assert evaluate(RULE, T([1] * 30), [])['paired']['n'] == 0     # empty baseline: no crash


def test_all_pass_and_all_fail():
    r = evaluate(RULE, T([1] * 30))
    assert r['verdict'] == 'PASS' and r['rate'] == 1.0 and r['wilson'][1] == 1.0
    r = evaluate(RULE, T([0] * 30))
    assert r['verdict'] == 'FAIL' and r['rate'] == 0.0 and r['wilson'][0] == 0.0


def test_threshold_exactly_at_boundary():
    lo, _ = wilson(18, 20)
    assert evaluate(dict(RULE, min_wilson_lower=lo), T([1] * 18 + [0] * 2))['verdict'] == 'PASS'   # lower == floor passes
    assert evaluate(dict(RULE, min_wilson_lower=lo + 1e-9), T([1] * 18 + [0] * 2))['verdict'] == 'INCONCLUSIVE'
    # exactly min_valid trials is enough, one fewer is not
    assert evaluate(dict(RULE, min_valid=20), T([1] * 20))['verdict'] == 'PASS'
    assert evaluate(dict(RULE, min_valid=20), T([1] * 19))['verdict'] == 'INCONCLUSIVE'
    # invalid fraction exactly at the cap is allowed, just above is not
    assert evaluate(RULE, T([1] * 50, invalid=set(range(5))))['verdict'] == 'PASS'
    assert evaluate(RULE, T([1] * 50, invalid=set(range(6))))['verdict'] == 'INVALID'
    # paired: p exactly at alpha fails (p <= alpha)
    base, cand = T([1] * 30), T([1] * 30)
    for i in range(5):
        cand[i]['success'] = 0                                      # 5 vs 0: p = 1/32
    rule = dict(RULE, min_wilson_lower=0.1, baseline=dict(min_paired=20, alpha=1 / 32))
    assert evaluate(rule, cand, base)['verdict'] == 'FAIL'
    rule['baseline']['alpha'] = 1 / 32 - 1e-6
    assert evaluate(rule, cand, base)['verdict'] != 'FAIL'


def test_load_missing_fields(tmp_path):
    p = tmp_path / 'a.csv'
    p.write_text('seed\n1\n2\n')                                     # no success column: all invalid
    assert all(t['invalid'] for t in load(str(p)))
    p.write_text('success\n1\n')
    with pytest.raises(ValueError, match='seed'):
        load(str(p))
    j = tmp_path / 'a.json'
    j.write_text('[{"success": 1}]')
    with pytest.raises(ValueError, match='seed'):
        load(str(j))
    j.write_text('[{"seed": 3}]')                                    # missing success: invalid, not fail
    assert load(str(j))[0]['invalid']
    p.write_text('seed,success\n8000.0,1\n')
    assert load(str(p))[0]['seed'] == 8000
    p.write_text('seed,success\nabc,1\n')
    with pytest.raises(ValueError, match='integer'):
        load(str(p))
    for bad in ('null', '"s"', '[1, 2]'):
        j.write_text(bad)
        with pytest.raises(ValueError):
            load(str(j))
    p.write_text('')
    assert load(str(p)) == []


def test_cli_malformed_inputs_exit_invalid_not_traceback(tmp_path, capsys):
    rule, res = _cli_setup(tmp_path, [1] * 50)
    main(['lock', rule])
    bad = tmp_path / 'bad.json'
    bad.write_text('{not json')
    assert main(['check', rule, str(bad)]) == 3
    assert 'INVALID' in capsys.readouterr().err
    assert main(['check', rule, str(tmp_path / 'nope.csv')]) == 3
    empty = tmp_path / 'e.csv'
    empty.write_text('seed,success\n')
    assert main(['check', rule, str(empty)]) == 3                    # zero trials
    # rule missing required keys
    r2 = tmp_path / 'r2.json'
    r2.write_text('{"rule_id": "x"}')
    main(['lock', str(r2)])
    assert main(['check', str(r2), res]) == 3


def test_junit_escaping_and_control_chars():
    import xml.etree.ElementTree as ET
    from robot_eval_gate.cli import to_junit
    rep = dict(verdict='FAIL', rule_id='a<b>&"c\' \x01 é\n', reasons=['x < y & "z"', 'bell\x07 vt\x0b'])
    root = ET.fromstring(to_junit(rep))
    assert root.find('testcase').get('name').startswith('a<b>&"c\'')
    assert '<' in root.find('testcase/system-out').text
    assert ET.fromstring(to_junit(dict(verdict='PASS', rule_id=7, reasons=[]))).find('testcase').get('name') == '7'
    assert ET.fromstring(to_junit(dict(verdict='PASS', rule_id=None, reasons=[]))).find('testcase').get('name') == 'gate'
    assert ET.fromstring(to_junit(dict(verdict='INVALID', rule_id='r', reasons=[]))).get('errors') == '1'
    assert ET.fromstring(to_junit(dict(verdict='INCONCLUSIVE', rule_id='r', reasons=[]))).find('testcase/skipped') is not None


def test_markdown_summary_escapes_pipes_and_newlines_in_rule_id():
    from robot_eval_gate.cli import to_markdown
    rep = dict(verdict='PASS', rule_id='a|b\nc', candidate=dict(valid=1, invalid=0, k=1), reasons=[])
    row = to_markdown(rep).splitlines()[4]
    assert row == '| a\\|b c | 1 | 0 | 1 |'
