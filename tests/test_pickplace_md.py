import os

import pytest

from robot_eval_gate.io import load
from robot_eval_gate.pickplace_md import main, parse

FAKE = """# Failure benchmark of fake.zip

fake.zip on 10 held-out seeds (seeds 100 to 109).

- success: 7/10 = 0.700
- mean steps on success: 97
- failures that hit the step limit: 3/3

| Furthest phase reached on failure | Failures |
|---|---|
| grasp | 2 |
| place | 1 |

Failed seeds: 101, 105, 109
"""

ALL_PASS = """fake.zip on 4 held-out seeds (seeds 8000 to 8003).

- success: 4/4 = 1.000

| Furthest phase reached on failure | Failures |
|---|---|
"""


def test_every_seed_in_range_is_a_row_and_failed_ones_are_zero():
    rows = parse(FAKE)
    assert [r['seed'] for r in rows] == list(range(100, 110))
    assert [r['seed'] for r in rows if not r['success']] == [101, 105, 109]
    assert {r['status'] for r in rows} == {'ok'}


def test_file_with_no_failures_and_no_failed_seeds_line():
    rows = parse(ALL_PASS)
    assert len(rows) == 4 and all(r['success'] for r in rows)


@pytest.mark.parametrize('old,new,msg', [
    ('success: 7/10', 'success: 8/10', 'expected 2'),
    ('Failed seeds: 101, 105, 109', 'Failed seeds: 101, 105, 109, 150', 'outside 100 to 109'),
    ('Failed seeds: 101, 105, 109', 'Failed seeds: 101, 101, 109', 'twice'),
    ('seeds 100 to 109', 'seeds 100 to 108', 'n=10'),
    ('| place | 1 |', '| place | 2 |', 'phase table'),
    ('Failed seeds: 101, 105, 109\n', '', 'expected 3'),
])
def test_a_file_that_disagrees_with_itself_is_an_error(old, new, msg):
    assert old in FAKE
    with pytest.raises(ValueError, match=msg):
        parse(FAKE.replace(old, new))


def test_all_pass_file_with_a_missing_failed_line_is_caught_when_k_is_not_n():
    with pytest.raises(ValueError, match='expected 1'):
        parse(ALL_PASS.replace('4/4', '3/4'))


def test_text_that_is_not_a_benchmark_is_an_error():
    with pytest.raises(ValueError, match='not a failure benchmark'):
        parse('hello')


def test_cli_writes_a_csv_the_gate_can_read(tmp_path, capsys):
    md, out = tmp_path / 'b.md', tmp_path / 'b.csv'
    md.write_text(FAKE)
    assert main([str(md), '-o', str(out)]) == 0
    trials = load(str(out))
    assert len(trials) == 10 and sum(t['success'] for t in trials) == 7
    assert not any(t['invalid'] for t in trials)
    assert out.read_text().splitlines()[0] == 'seed,success,status'


def test_cli_prints_to_stdout_without_out(tmp_path, capsys):
    md = tmp_path / 'b.md'
    md.write_text(ALL_PASS)
    assert main([str(md)]) == 0
    assert capsys.readouterr().out.splitlines()[:2] == ['seed,success,status', '8000,1,ok']


def test_cli_bad_or_missing_file_exits_3_with_a_message(tmp_path, capsys):
    bad = tmp_path / 'bad.md'
    bad.write_text(FAKE.replace('success: 7/10', 'success: 9/10'))
    assert main([str(bad)]) == 3
    assert main([str(tmp_path / 'missing.md')]) == 3
    assert capsys.readouterr().err.count('INVALID:') == 2


def test_real_benchmark_files_if_present_parse():
    d = os.path.expanduser('~/pickplace-rl-mobile/docs/experiments/benchmarks')
    files = [f for f in (os.listdir(d) if os.path.isdir(d) else []) if f.startswith('failure_benchmark_')]
    if not files:
        pytest.skip('pickplace benchmarks not on this machine')
    for f in files:
        with open(os.path.join(d, f), encoding='utf-8') as fh:
            parse(fh.read())


def test_adapter_matches_an_independent_count_on_the_real_cube_pair():
    """Triage 2026-12-26: gate_all says FAIL for this pair. Counted without the adapter (set arithmetic on the
    'Failed seeds' lines): baseline ok 178, candidate ok 130, only baseline 51, only candidate 3, both fail 19."""
    d = os.path.expanduser('~/pickplace-rl-mobile/docs/experiments/benchmarks')
    names = ('failure_benchmark_cube_clone_9000.md', 'failure_benchmark_cube_dag_close_9000.md')
    if not all(os.path.isfile(os.path.join(d, n)) for n in names):
        pytest.skip('pickplace benchmarks not on this machine')
    base, cand = ({r['seed']: r['success'] for r in parse(open(os.path.join(d, n), encoding='utf-8').read())}
                  for n in names)
    assert sum(base.values()) == 178 and sum(cand.values()) == 130
    assert sum(base[s] and not cand[s] for s in base) == 51
    assert sum(cand[s] and not base[s] for s in base) == 3
    assert sum(not base[s] and not cand[s] for s in base) == 19
