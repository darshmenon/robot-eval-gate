"""Check and summarise the adas-road-sim trial CSV, and write gate-ready files.

    python3 -m robot_eval_gate.adas_csv trials.csv                      # per-level table, nothing written
    python3 -m robot_eval_gate.adas_csv trials.csv --level night_rain -o night_rain.csv

Format (adas-road-sim `python -m adas.evaluate --csv`): `seed,success,status,level,scenario`. The seed numbers the
trials in a fixed order (level, scenario, seed), so two drivers on the same scenarios pair up. status is `ok`, or
`invalid` for a (level, scenario) pair no driver can pass (stopping room beyond sensor range): the gate leaves those
out of the success rate instead of counting them as failures. The gate already reads this file as it is; this adapter
adds checks and a per-level view, because one pooled rate over all levels hides where the failures are.

Errors (exit 3, nothing written): missing column, non-integer or repeated seed, success not 0 or 1, status not
ok or invalid, a (level, scenario) group that mixes ok and invalid rows, or no rows left after --level / --scenario.
An invalid row's success value is dropped (written empty), so it can never be read as a failure."""
import argparse
import csv
import sys
from math import comb

from .stats import wilson

COLS = ('seed', 'success', 'status', 'level', 'scenario')


def read(lines):
    rd = csv.DictReader(lines)
    for c in COLS:
        if c not in (rd.fieldnames or []):
            raise ValueError(f'missing column {c!r}')
    rows, seen, state = [], set(), {}
    for i, r in enumerate(rd, start=2):
        try:
            f = float(r['seed'])
        except (TypeError, ValueError):
            raise ValueError(f'line {i}: seed {r["seed"]!r} is not a number')
        if f != int(f):
            raise ValueError(f'line {i}: seed {r["seed"]!r} is not an integer')
        seed = int(f)
        if seed in seen:
            raise ValueError(f'line {i}: seed {seed} appears twice')
        seen.add(seed)
        status = (r['status'] or '').strip().lower()
        if status not in ('ok', 'invalid'):
            raise ValueError(f'line {i}: status {r["status"]!r} must be ok or invalid')
        success = ''
        if status == 'ok':
            if (r['success'] or '').strip() not in ('0', '1'):
                raise ValueError(f'line {i}: success {r["success"]!r} must be 0 or 1')
            success = int(r['success'])
        key = (r['level'], r['scenario'])
        if state.setdefault(key, status) != status:
            raise ValueError(f'line {i}: level={key[0]} scenario={key[1]} mixes ok and invalid rows')
        rows.append(dict(seed=seed, success=success, status=status, level=r['level'], scenario=r['scenario']))
    if not rows:
        raise ValueError('no rows')
    return rows


def split_infeasible(rows):
    """Split off (level, scenario) groups whose every trial is invalid: pairs no driver can pass, declared by the
    owner, not infrastructure faults. Returns (rows to judge, {(level, scenario): trial count}). Judged per
    scenario, such a group is reported on its own and never counts against another scenario's invalid fraction."""
    groups = {}
    for r in rows:
        groups.setdefault((r['level'], r['scenario']), []).append(r)
    dead = {k: len(g) for k, g in groups.items() if all(r['status'] == 'invalid' for r in g)}
    return [r for r in rows if (r['level'], r['scenario']) not in dead], dead


def by_level(rows):
    out = {}
    for r in rows:
        d = out.setdefault(r['level'], dict(trials=0, invalid=0, k=0))
        d['trials'] += 1
        if r['status'] == 'invalid':
            d['invalid'] += 1
        else:
            d['k'] += r['success']
    return out


def table(rows):
    lines = [f'{"level":<14}{"trials":>7}{"invalid":>9}{"passed":>8}{"valid":>7}']
    for lv, d in by_level(rows).items():
        lines.append(f'{lv:<14}{d["trials"]:>7}{d["invalid"]:>9}{d["k"]:>8}{d["trials"] - d["invalid"]:>7}')
    return '\n'.join(lines)


def scenario_table(rows, min_n=30, floor=None, correction='holm'):
    """Scenario x level pass rates with 95% Wilson bounds. A cell under `min_n` valid trials is marked too few.
    Rows are the judged ones; a (level, scenario) group with no valid trial shows `excluded`."""
    cells, levels, scenarios = {}, [], []
    for r in rows:
        if r['level'] not in levels:
            levels.append(r['level'])
        if r['scenario'] not in scenarios:
            scenarios.append(r['scenario'])
        c = cells.setdefault((r['scenario'], r['level']), [0, 0])
        if r['status'] == 'ok':
            c[0] += r['success']
            c[1] += 1
    tests = cell_tests(rows, floor, min_n, correction) if floor is not None else {}
    out = ['| scenario | ' + ' | '.join(levels) + ' |', '|---|' + '---|' * len(levels)]
    for sc in scenarios:
        row = []
        for lv in levels:
            k, n = cells.get((sc, lv), (0, 0))
            if (sc, lv) not in cells:
                row.append('-')
            elif n == 0:
                row.append('excluded')
            else:
                lo, hi = wilson(k, n)
                t = tests.get((lv, sc))
                mark = ('' if t is None else (' **' if t['adjusted'] else ' *' if t['raw'] else ''))
                row.append(f'{k}/{n} [{lo:.2f}, {hi:.2f}]' + mark + (' too few' if n < min_n else ''))
        out.append(f'| {sc} | ' + ' | '.join(row) + ' |')
    if tests:
        out += ['', f'* raw: Wilson upper bound below floor {floor}.  ** adjusted: {correction} p <= 0.05 over {len(tests)} cells '
                '(one-sided exact binomial against the floor).']
    return '\n'.join(out)


def binom_cdf(k, n, p):
    """P(X <= k) for X ~ Binomial(n, p), exact."""
    return min(1.0, sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1)))


def cell_tests(rows, floor, min_n=30, correction='holm', alpha=0.05):
    """One-sided exact binomial test per scenario x level cell with at least `min_n` valid trials, H0: success rate
    >= floor. Returns {(level, scenario): dict(k, n, upper, p, p_adj, raw, adjusted)}.
      raw       Wilson 95% upper bound below the floor (the uncorrected screen)
      p_adj     p multiplied for the number of cells tested: 'holm' (step-down), 'bonferroni', or None (= p)
      adjusted  p_adj <= alpha
    With about 88 cells a few raw flags are expected on a healthy driver; the adjusted flag keeps the chance of any
    false flag at about `alpha`."""
    cells = {}
    for r in rows:
        if r['status'] == 'ok':
            c = cells.setdefault((r['level'], r['scenario']), [0, 0])
            c[0] += r['success']
            c[1] += 1
    tested = {key: (k, n) for key, (k, n) in cells.items() if n >= min_n}
    p = {key: binom_cdf(k, n, floor) for key, (k, n) in tested.items()}
    m, adj, running = len(p), {}, 0.0
    for rank, key in enumerate(sorted(p, key=p.get)):
        if correction == 'holm':
            running = max(running, min(1.0, (m - rank) * p[key]))
            adj[key] = running
        elif correction == 'bonferroni':
            adj[key] = min(1.0, m * p[key])
        else:
            adj[key] = p[key]
    return {key: dict(k=k, n=n, upper=wilson(k, n)[1], p=p[key], p_adj=adj[key],
                      raw=wilson(k, n)[1] < floor, adjusted=adj[key] <= alpha)
            for key, (k, n) in tested.items()}


def hidden_failures(rows, floor, min_n=30, correction=None, alpha=0.05):
    """Per level, the (scenario, passed, valid, upper) cells that fail on their own. correction=None uses the raw
    Wilson screen (upper bound below the floor); 'holm' or 'bonferroni' uses the corrected exact test instead."""
    out = {}
    for (lv, sc), t in cell_tests(rows, floor, min_n, correction or 'none', alpha).items():
        if (t['adjusted'] if correction else t['raw']):
            out.setdefault(lv, []).append((sc, t['k'], t['n'], round(t['upper'], 3)))
    return out


def cell_grid(rows, floor, min_n=30, correction='holm'):
    """Scenario x level cells as data (for a page or report): {levels, scenarios, min_n, cells}, where cells maps
    (scenario, level) to dict(k, n, lo, hi, raw, adjusted). A group with no valid trial has n == 0. `floor` None
    means no flags."""
    levels, scenarios, cells = [], [], {}
    for r in rows:
        if r['level'] not in levels:
            levels.append(r['level'])
        if r['scenario'] not in scenarios:
            scenarios.append(r['scenario'])
        c = cells.setdefault((r['scenario'], r['level']), dict(k=0, n=0))
        if r['status'] == 'ok':
            c['k'] += r['success']
            c['n'] += 1
    tests = cell_tests(rows, floor, min_n, correction) if floor is not None else {}
    for (sc, lv), c in cells.items():
        c['lo'], c['hi'] = wilson(c['k'], c['n']) if c['n'] else (None, None)
        t = tests.get((lv, sc))
        c['raw'], c['adjusted'] = (t['raw'], t['adjusted']) if t else (False, False)
    return dict(levels=levels, scenarios=scenarios, min_n=min_n, cells=cells)


def write_csv(rows, out):
    w = csv.DictWriter(out, fieldnames=['seed', 'success', 'status'], extrasaction='ignore', lineterminator='\n')
    w.writeheader()
    w.writerows(sorted(rows, key=lambda r: r['seed']))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('csv')
    ap.add_argument('--level')
    ap.add_argument('--scenario')
    ap.add_argument('--drop-infeasible', action='store_true',
                    help='with -o: leave out groups that are invalid in every trial (judged per scenario, reported alone)')
    ap.add_argument('--by-scenario', action='store_true', help='print the scenario x level table (Wilson bounds)')
    ap.add_argument('--min-cell', type=int, default=30, help='valid trials a cell needs, default 30')
    ap.add_argument('-o', '--out', help='gate-ready seed,success,status file to write')
    a = ap.parse_args(argv)
    try:
        with open(a.csv, newline='', encoding='utf-8') as f:
            rows = read(f)
        if a.level:
            rows = [r for r in rows if r['level'] == a.level]
        if a.scenario:
            rows = [r for r in rows if r['scenario'] == a.scenario]
        if not rows:
            raise ValueError('no rows left after --level / --scenario')
    except (OSError, ValueError) as e:
        print(f'INVALID: {a.csv}: {e}', file=sys.stderr)
        return 3
    keep, dead = split_infeasible(rows)
    if a.out:
        with open(a.out, 'w', newline='', encoding='utf-8') as f:
            write_csv(keep if a.drop_infeasible else rows, f)
    print(table(rows), file=sys.stderr if not a.out else sys.stdout)
    if a.by_scenario:
        print(scenario_table(rows, a.min_cell))
    for (lv, sc), n in sorted(dead.items()):
        print(f'infeasible group: level={lv} scenario={sc} ({n} trials, all invalid)', file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main())
