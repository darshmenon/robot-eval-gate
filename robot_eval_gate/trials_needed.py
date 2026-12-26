"""How many trials does a gate need? Exact binomial power, standard library only.

    python3 -m robot_eval_gate.trials_needed --floor 0.85 --true-rate 0.77 --mode fail
    python3 -m robot_eval_gate.trials_needed --floor 0.85 --true-rate 0.93 --mode pass --alpha 0.05

Two questions, both for ONE cell with a fixed number of trials (no peeking):
  fail  catch a bad policy: flag when a one-sided exact binomial test rejects "rate >= floor" at `alpha`
        (the same test as `adas_csv.cell_tests`). Power = chance of a flag when the true rate is `true-rate` < floor.
  pass  prove a good policy: the gate's absolute check, Wilson lower bound (z for `alpha` two-sided) >= floor.
        Power = chance of PASS when the true rate is `true-rate` > floor.
Reports the smallest n reaching 80% and 90% power, and the smallest n from which power stays above the target for the
next 30 sizes: with a discrete count, power zigzags as n grows, so the first n that reaches it can fall back. For many
cells at once pass `--cells M` to apply a Bonferroni split (alpha / M) in fail mode.
Not covered: the paired McNemar check (it depends on the discordant seeds) and correlated seeds (shared scenes make
every number here too optimistic)."""
import argparse
import sys
from math import comb, log, exp, lgamma, sqrt
from statistics import NormalDist

from .stats import wilson


def _pmf_row(n, p):
    """P(X = k) for k = 0..n, via log gamma so n in the thousands is safe."""
    if p <= 0:
        return [1.0] + [0.0] * n
    if p >= 1:
        return [0.0] * n + [1.0]
    lp, lq, lc = log(p), log(1 - p), lgamma(n + 1)
    return [exp(lc - lgamma(k + 1) - lgamma(n - k + 1) + k * lp + (n - k) * lq) for k in range(n + 1)]


def _cdf(row, k):
    return min(1.0, sum(row[:k + 1])) if k >= 0 else 0.0


def critical_fail(n, floor, alpha):
    """Largest k with P(X <= k | floor) <= alpha, or -1 if none (n too small to ever reject)."""
    row, c, kcrit = _pmf_row(n, floor), 0.0, -1
    for k in range(n + 1):
        c += row[k]
        if c > alpha:
            break
        kcrit = k
    return kcrit


def critical_pass(n, floor, alpha):
    """Smallest k whose Wilson lower bound (z from alpha, two-sided) reaches the floor, or None."""
    z = NormalDist().inv_cdf(1 - alpha / 2)
    for k in range(n + 1):
        if wilson(k, n, z)[0] >= floor:
            return k
    return None


def power(n, floor, true_rate, alpha=0.05, mode='fail'):
    if mode == 'fail':
        k = critical_fail(n, floor, alpha)
        return _cdf(_pmf_row(n, true_rate), k)
    k = critical_pass(n, floor, alpha)
    return 0.0 if k is None else 1.0 - _cdf(_pmf_row(n, true_rate), k - 1)


def needed(floor, true_rate, target, alpha=0.05, mode='fail', n_max=1500, hold=30):
    """(first n reaching `target`, smallest n from which it holds for `hold` further sizes); None if n_max is too small."""
    if (mode == 'fail') != (true_rate < floor):
        raise ValueError('fail mode needs true-rate below the floor, pass mode needs it above')
    ok, first, stable = [], None, None
    for n in range(1, n_max + 1):
        ok.append(power(n, floor, true_rate, alpha, mode) >= target)
        if ok[-1] and first is None:
            first = n
    for n in range(1, n_max - hold + 1):
        if all(ok[n - 1:n + hold]):
            stable = n
            break
    return first, stable


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--floor', type=float, required=True)
    ap.add_argument('--true-rate', type=float, required=True)
    ap.add_argument('--mode', choices=['fail', 'pass'], default='fail')
    ap.add_argument('--alpha', type=float, default=0.05)
    ap.add_argument('--cells', type=int, default=1, help='fail mode: Bonferroni split of alpha over this many cells')
    ap.add_argument('--n-max', type=int, default=1500)
    a = ap.parse_args(argv)
    if not (0 < a.floor < 1 and 0 < a.true_rate < 1):
        print('error: floor and true-rate must be between 0 and 1', file=sys.stderr)
        return 2
    alpha = a.alpha / a.cells if a.mode == 'fail' else a.alpha
    try:
        print(f'mode={a.mode} floor={a.floor} true rate={a.true_rate} alpha={alpha:g}')
        for target in (0.8, 0.9):
            first, stable = needed(a.floor, a.true_rate, target, alpha, a.mode, a.n_max)
            fmt = lambda v: str(v) if v else f'more than {a.n_max}'
            print(f'  {int(target * 100)}% power: first n {fmt(first)}, stays above from n {fmt(stable)}')
    except ValueError as e:
        print(f'error: {e}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
