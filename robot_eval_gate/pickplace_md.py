"""Rebuild a per-seed CSV (seed,success,status) from a pickplace failure_benchmark_*.md file.

    python3 -m robot_eval_gate.pickplace_md failure_benchmark_dag4_s0_8000.md [-o seeds.csv]

The markdown has a seed range ("seeds 9000 to 9199"), "success: k/n" and a "Failed seeds:" list, so every seed in the
range is a success unless it is listed. The file is checked against itself before anything is written: the range size
must equal n, every failed seed must be inside the range and appear once, k must equal n minus the failures, and the
phase table (when it has rows) must add up to the failures. A file that disagrees with itself is an error (exit 3),
not a guess.

Limits: the markdown cannot tell a policy failure from a broken run, so status is always `ok`. If the benchmark
also writes a log of crashed seeds, mark those invalid yourself before gating. Timeouts count as failures here, as in
the benchmark. Only the layout written by pickplace-rl-mobile/scripts/failure_benchmark is understood."""
import argparse
import csv
import re
import sys


def parse(text):
    """Return a list of dicts {seed, success, status} for every seed in the benchmark's range."""
    rng = re.search(r'seeds (\d+) to (\d+)', text)
    res = re.search(r'success: (\d+)/(\d+)', text)
    if not rng or not res:
        raise ValueError("not a failure benchmark: no 'seeds A to B' line or no 'success: k/n' line")
    lo, hi = int(rng.group(1)), int(rng.group(2))
    k, n = int(res.group(1)), int(res.group(2))
    if hi < lo or hi - lo + 1 != n:
        raise ValueError(f'seed range {lo} to {hi} has {max(hi - lo + 1, 0)} seeds but the file says n={n}')
    m = re.search(r'^Failed seeds:[ \t]*(.*)$', text, re.M)
    failed = [int(x) for x in re.findall(r'\d+', m.group(1))] if m else []
    if len(set(failed)) != len(failed):
        raise ValueError('a seed is listed twice under "Failed seeds"')
    outside = [s for s in failed if not lo <= s <= hi]
    if outside:
        raise ValueError(f'failed seeds outside {lo} to {hi}: {outside[:5]}')
    if n - len(failed) != k:
        raise ValueError(f'success: {k}/{n} but {len(failed)} failed seeds are listed (expected {n - k})')
    phases = [int(c) for _, c in re.findall(r'^\| ([A-Za-z][\w -]*) \| (\d+) \|$', text, re.M)]
    if phases and sum(phases) != len(failed):
        raise ValueError(f'phase table adds up to {sum(phases)} failures but {len(failed)} failed seeds are listed')
    bad = set(failed)
    return [dict(seed=s, success=int(s not in bad), status='ok') for s in range(lo, hi + 1)]


def write_csv(rows, out):
    w = csv.DictWriter(out, fieldnames=['seed', 'success', 'status'], lineterminator='\n')
    w.writeheader()
    w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('markdown')
    ap.add_argument('-o', '--out', help='CSV file to write (default: standard output)')
    a = ap.parse_args(argv)
    try:
        with open(a.markdown, encoding='utf-8') as f:
            rows = parse(f.read())
    except (OSError, ValueError) as e:
        print(f'INVALID: {a.markdown}: {e}', file=sys.stderr)
        return 3
    if a.out:
        with open(a.out, 'w', newline='', encoding='utf-8') as f:
            write_csv(rows, f)
    else:
        write_csv(rows, sys.stdout)
    return 0


if __name__ == '__main__':
    sys.exit(main())
