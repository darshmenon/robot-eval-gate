"""Map any per-trial CSV to the gate's seed,success,status columns.

    python3 -m robot_eval_gate.convert_csv IN.csv -o OUT.csv [--seed-col seed] [--success-col success]
                                          [--status-col status] [--where arm=F] [--success-values 1,true,pass]

For files like pickplace's arm CSVs (`arm,seed,target_dist,...,success`) or any run log whose columns are named
differently. `--where col=value` keeps only matching rows (repeatable). Success values default to 1/true/yes/pass; an
empty success cell is written as status=invalid (the gate counts it as invalid, never as a failure). Exit 3 with a
message on a missing column, a non-integer seed, a repeated seed after filtering, or no rows."""
import argparse
import csv
import sys

TRUE = {'1', 'true', 'yes', 'pass', '1.0'}
FALSE = {'0', 'false', 'no', 'fail', '0.0'}


def convert(lines, seed_col='seed', success_col='success', status_col=None, where=(), true_values=TRUE):
    rd = csv.DictReader(lines)
    cols = rd.fieldnames or []
    for c in (seed_col, success_col) + ((status_col,) if status_col else ()) + tuple(k for k, _ in where):
        if c not in cols:
            raise ValueError(f'missing column {c!r} (have: {", ".join(cols)})')
    out, seen = [], set()
    for i, r in enumerate(rd, start=2):
        if any((r[k] or '').strip() != v for k, v in where):
            continue
        try:
            f = float(r[seed_col])
        except (TypeError, ValueError):
            raise ValueError(f'line {i}: seed {r[seed_col]!r} is not a number')
        if f != int(f):
            raise ValueError(f'line {i}: seed {r[seed_col]!r} is not an integer')
        seed = int(f)
        if seed in seen:
            raise ValueError(f'line {i}: seed {seed} appears twice after filtering (add --where)')
        seen.add(seed)
        raw = (r[success_col] or '').strip().lower()
        status = (r[status_col] or 'ok').strip().lower() if status_col else 'ok'
        if raw == '' or status == 'invalid':
            out.append(dict(seed=seed, success='', status='invalid'))
        elif raw in true_values or raw in FALSE:
            out.append(dict(seed=seed, success=int(raw in true_values), status='ok'))
        else:
            raise ValueError(f'line {i}: success {r[success_col]!r} is not one of the known values')
    if not out:
        raise ValueError('no rows after filtering')
    return sorted(out, key=lambda r: r['seed'])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('csv')
    ap.add_argument('-o', '--out')
    ap.add_argument('--seed-col', default='seed')
    ap.add_argument('--success-col', default='success')
    ap.add_argument('--status-col')
    ap.add_argument('--where', action='append', default=[], metavar='COL=VALUE')
    ap.add_argument('--success-values', default=','.join(sorted(TRUE)))
    a = ap.parse_args(argv)
    try:
        where = [tuple(w.split('=', 1)) for w in a.where]
        if any(len(w) != 2 for w in where):
            raise ValueError('--where needs COL=VALUE')
        with open(a.csv, newline='', encoding='utf-8') as f:
            rows = convert(f, a.seed_col, a.success_col, a.status_col, where,
                           {v.strip().lower() for v in a.success_values.split(',')})
    except (OSError, ValueError) as e:
        print(f'INVALID: {a.csv}: {e}', file=sys.stderr)
        return 3
    out = open(a.out, 'w', newline='', encoding='utf-8') if a.out else sys.stdout
    try:
        w = csv.DictWriter(out, fieldnames=['seed', 'success', 'status'], lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    finally:
        if a.out:
            out.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
