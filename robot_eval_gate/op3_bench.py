"""Turn op3-bipedal-rl checkpoint benchmark result JSON into a per-seed CSV (seed,success,status).

    python3 -m robot_eval_gate.op3_bench RESULT.json [RESULT2.json ...] -o trials.csv [--summary N]

The benchmark (`scripts/run_checkpoint_benchmarks.sh`, `evaluate_checkpoint_performance.py`) writes one JSON per case
with `summaries[*]` holding `num_envs` and `alive_at_end`: it replays one checkpoint on `num_envs` parallel environments
and counts how many are still upright at the end. Success here = an environment still alive at `max_steps`.
Only counts are kept, not which environment fell, so the rows are numbered 0..num_envs-1 with the alive ones first.
That is enough for the ABSOLUTE check (Wilson floor). Do NOT use it as the baseline or candidate of a paired check: the
row order carries no information about which environment is which.
Also: the environments of one replay share a checkpoint, a stage and a random generator; they are not independent
trials of the policy, so the interval is too narrow. Treat a verdict as a smoke test.
Several summaries (or several files) are written one after another with seeds continuing, unless --summary picks one.
A summary without `num_envs` or `alive_at_end` is an error (exit 3), never a guess."""
import argparse
import csv
import json
import sys


def rows_from(path, which=None):
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    sums = data.get('summaries') if isinstance(data, dict) else None
    if not sums:
        raise ValueError(f'{path}: no "summaries" list')
    if which is not None:
        if not 0 <= which < len(sums):
            raise ValueError(f'{path}: --summary {which} but there are {len(sums)}')
        sums = [sums[which]]
    out = []
    for i, s in enumerate(sums):
        for key in ('num_envs', 'alive_at_end'):
            if not isinstance(s.get(key), int) or isinstance(s.get(key), bool):
                raise ValueError(f'{path}: summary {i} has no integer {key!r}')
        n, alive = s['num_envs'], s['alive_at_end']
        if n <= 0 or not 0 <= alive <= n:
            raise ValueError(f'{path}: summary {i}: alive_at_end {alive} is not within num_envs {n}')
        out.append([1] * alive + [0] * (n - alive))
    return out


def convert(paths, which=None):
    rows, seed = [], 0
    for p in paths:
        for flags in rows_from(p, which):
            for ok in flags:
                rows.append(dict(seed=seed, success=ok, status='ok'))
                seed += 1
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('results', nargs='+')
    ap.add_argument('-o', '--out')
    ap.add_argument('--summary', type=int, help='index of the summary to use in each file')
    a = ap.parse_args(argv)
    try:
        rows = convert(a.results, a.summary)
    except (OSError, ValueError) as e:
        print(f'INVALID: {e}', file=sys.stderr)
        return 3
    out = open(a.out, 'w', newline='', encoding='utf-8') if a.out else sys.stdout
    try:
        w = csv.DictWriter(out, fieldnames=['seed', 'success', 'status'], lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    finally:
        if a.out:
            out.close()
    print(f'{sum(r["success"] for r in rows)}/{len(rows)} environments alive at the end (count only; see docstring)', file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main())
