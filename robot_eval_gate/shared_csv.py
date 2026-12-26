"""Check and split the shared per-seed CSV of the quadruped / pickplace comparison, and write gate-ready files.

    python3 -m robot_eval_gate.shared_csv run.csv --cmd 0.4 --sim gazebo -o gz_cmd0.4.csv
    python3 -m robot_eval_gate.shared_csv run.csv --split-dir out/      # one file per (sim, cmd)

Format (quadruped-dog-rl docs/papers/shared_eval_report_proposal_2026-12-26.md): required `seed,success,status`;
optional `cmd`, `failure_phase`, `fell`, `steps`, `time_s`, `sim` (mujoco|gazebo|isaac), `config_sha`, `note`.
The gate already reads `seed,success,status` and ignores the other columns, so this adapter adds what the gate does
not check: the rows must agree with the proposal's rules, and a file with several commands or simulators must be
split before gating, because the gate treats a repeated seed as a duplicate (INVALID).

Checks (a file that fails is an error, exit 3, nothing is written):
  - `seed` is an integer and unique within one (sim, cmd) group; `success` is 0 or 1; `status` is ok or invalid.
  - success=1 needs status=ok and, when a `fell` column exists, fell=0 (rule 1: no credit for a fall).
  - status=invalid rows carry no verdict: success is written as empty, so the gate counts them as invalid.
  - `sim`, when present, is mujoco, gazebo or isaac.
A trial file without a `seed` column (today's benchmark_gazebo output) is refused, unless --trial-as-seed is given;
then `trial` becomes the seed, with a warning that such seeds are not comparable between runs, so use the absolute
check only, never the paired one."""
import argparse
import csv
import os
import re
import sys
from collections import Counter

SIMS = {'mujoco', 'gazebo', 'isaac'}
OUT_FIELDS = ['seed', 'success', 'status']


def _int(v, what, line):
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError(f'line {line}: {what} {v!r} is not a number')
    if f != int(f):
        raise ValueError(f'line {line}: {what} {v!r} is not an integer')
    return int(f)


def read(lines, trial_as_seed=False):
    """Parse and check rows. Returns (rows, warnings); each row is a dict with seed, success ('' for invalid),
    status, cmd, sim, failure_phase."""
    rd = csv.DictReader(lines)
    cols = rd.fieldnames or []
    warnings = []
    if 'seed' not in cols:
        if trial_as_seed and 'trial' in cols:
            warnings.append('no seed column: trial index used as seed. These seeds are not comparable between runs; '
                            'use the absolute check only, not the paired one.')
        elif 'trial' in cols:
            raise ValueError('no seed column (only trial). Add a seed to the benchmark, or pass --trial-as-seed '
                             'for an absolute-check-only gate')
        else:
            raise ValueError('no seed column')
    for need in ('success', 'status'):
        if need not in cols:
            raise ValueError(f'missing required column {need!r}')
    rows, seen = [], set()
    for i, r in enumerate(rd, start=2):
        seed = _int(r['seed'] if 'seed' in cols else r['trial'], 'seed', i)
        status = (r['status'] or '').strip().lower()
        if status not in ('ok', 'invalid'):
            raise ValueError(f'line {i}: status {r["status"]!r} must be ok or invalid')
        sim = (r.get('sim') or '').strip().lower()
        if sim and sim not in SIMS:
            raise ValueError(f'line {i}: sim {sim!r} must be one of {sorted(SIMS)}')
        cmd = (r.get('cmd') or '').strip()
        key = (sim, cmd, seed)
        if key in seen:
            raise ValueError(f'line {i}: seed {seed} appears twice for sim={sim or "-"} cmd={cmd or "-"}')
        seen.add(key)
        if status == 'invalid':
            success = ''
        else:
            success = _int(r['success'], 'success', i)
            if success not in (0, 1):
                raise ValueError(f'line {i}: success {success} must be 0 or 1')
            fell = (r.get('fell') or '').strip()
            if success == 1 and fell and _int(fell, 'fell', i) == 1:
                raise ValueError(f'line {i}: seed {seed} is success=1 but fell=1 (a fall is never a success)')
        rows.append(dict(seed=seed, success=success, status=status, cmd=cmd, sim=sim,
                         failure_phase=(r.get('failure_phase') or '').strip()))
    if not rows:
        raise ValueError('no rows')
    return rows, warnings


def groups(rows):
    out = {}
    for r in rows:
        out.setdefault((r['sim'], r['cmd']), []).append(r)
    return out


def write_csv(rows, out):
    w = csv.DictWriter(out, fieldnames=OUT_FIELDS, extrasaction='ignore', lineterminator='\n')
    w.writeheader()
    w.writerows(sorted(rows, key=lambda r: r['seed']))


def summary(rows):
    ok = [r for r in rows if r['status'] == 'ok']
    k = sum(r['success'] for r in ok)
    phases = Counter(r['failure_phase'] or '-' for r in ok if not r['success'])
    s = f'{len(rows)} trials, {len(rows) - len(ok)} invalid, {k}/{len(ok)} success'
    return s + (', failures by phase: ' + ', '.join(f'{p} {c}' for p, c in sorted(phases.items())) if phases else '')


def _label(sim, cmd):
    return re.sub(r'[^A-Za-z0-9.]+', '_', f'{sim or "any"}_cmd{cmd or "any"}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('csv')
    ap.add_argument('--cmd', help='keep only rows with this cmd value')
    ap.add_argument('--sim', help='keep only rows with this sim value')
    ap.add_argument('--trial-as-seed', action='store_true')
    ap.add_argument('-o', '--out', help='gate-ready CSV to write (default: standard output)')
    ap.add_argument('--split-dir', help='write one gate-ready file per (sim, cmd) here instead')
    a = ap.parse_args(argv)
    try:
        with open(a.csv, newline='', encoding='utf-8') as f:
            rows, warnings = read(f, a.trial_as_seed)
        if a.cmd is not None:
            rows = [r for r in rows if r['cmd'] == a.cmd]
        if a.sim is not None:
            rows = [r for r in rows if r['sim'] == a.sim.lower()]
        if not rows:
            raise ValueError('no rows left after --cmd / --sim')
        grp = groups(rows)
        if len(grp) > 1 and not a.split_dir:
            raise ValueError('several (sim, cmd) groups in one file: ' + ', '.join(
                f'sim={s or "-"} cmd={c or "-"}' for s, c in sorted(grp)) + '. Use --cmd/--sim or --split-dir')
    except (OSError, ValueError) as e:
        print(f'INVALID: {a.csv}: {e}', file=sys.stderr)
        return 3
    for w in warnings:
        print('warning:', w, file=sys.stderr)
    if a.split_dir:
        os.makedirs(a.split_dir, exist_ok=True)
        for (sim, cmd), g in sorted(grp.items()):
            path = os.path.join(a.split_dir, _label(sim, cmd) + '.csv')
            with open(path, 'w', newline='', encoding='utf-8') as f:
                write_csv(g, f)
            print(f'{path}: {summary(g)}', file=sys.stderr)
    elif a.out:
        with open(a.out, 'w', newline='', encoding='utf-8') as f:
            write_csv(rows, f)
        print(f'{a.out}: {summary(rows)}', file=sys.stderr)
    else:
        write_csv(rows, sys.stdout)
        print(summary(rows), file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main())
