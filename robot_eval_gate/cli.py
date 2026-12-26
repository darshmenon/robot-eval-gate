"""robot-eval-gate lock RULE | seeds-hash RESULTS |
check RULE CANDIDATE [--baseline B] [--expect-sha256 H] [--json] [--markdown FILE] [--results-after-lock]
Exit codes: 0 PASS, 1 FAIL, 2 INCONCLUSIVE, 3 INVALID, 4 rule lock missing or changed (nothing is evaluated)."""
import argparse
import json
import os
import re
import sys
from xml.sax.saxutils import escape, quoteattr

from .gate import EXIT, evaluate
from .io import load
from .lock import load_ledger, lock, verify_lock
from .stats import seeds_sha256


_BAD_XML = re.compile('[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]')


def _xml_text(v):
    """Text safe for XML 1.0: control characters that cannot appear in a document become U+FFFD."""
    return _BAD_XML.sub('\ufffd', str(v))


def _md_cell(v):
    """A table cell: a pipe would split the row, a newline would end it."""
    return str(v).replace('\\', '\\\\').replace('|', '\\|').replace('\n', ' ')


def sequential_check(a):
    from .sequential import run
    try:
        with open(a.rule, encoding='utf-8') as f:
            rule = json.load(f)
        if a.baseline:
            raise ValueError('--sequential has no paired check; leave out --baseline')
        trials = [t for t in load(a.candidate) if not t['invalid']]
        res = run((t['success'] for t in trials), float(rule['min_wilson_lower']), float(rule.get('alpha', 0.05)))
    except (OSError, ValueError, KeyError, TypeError) as e:
        print('INVALID: cannot read inputs: %s: %s' % (type(e).__name__, e), file=sys.stderr)
        return EXIT['INVALID']
    verdict = 'INCONCLUSIVE' if res['verdict'] == 'CONTINUE' else res['verdict']
    if a.json:
        print(json.dumps(dict(sequential=True, verdict=verdict, **res), indent=1))
    else:
        print(verdict + ' (sequential)')
        print('  %d of %d valid trials read, %d successes; ' % (res['n'], len(trials), res['successes']) +
              ('decided at trial %d' % res['stopped_at'] if res['stopped_at'] else 'no decision: capital %.2f and %.2f below %.2f (log)' % (
                  res['log_capital_pass'], res['log_capital_fail'], res['threshold'])))
    return EXIT[verdict]


def to_markdown(rep):
    c = rep['candidate']
    out = ['## robot-eval-gate: %s' % rep['verdict'], '', '| rule | valid | invalid | successes |', '|---|---|---|---|',
           '| %s | %d | %d | %d |' % (_md_cell(rep.get('rule_id') or '-'), c['valid'], c['invalid'], c['k']), '']
    return '\n'.join(out + ['- ' + r.replace('\n', ' ') for r in rep['reasons']]) + '\n'


def to_junit(rep):
    """One test case: FAIL -> failure, INVALID -> error, INCONCLUSIVE -> skipped."""
    v = rep['verdict']
    tag = {'FAIL': 'failure', 'INVALID': 'error', 'INCONCLUSIVE': 'skipped'}.get(v)
    body = '<%s message=%s/>' % (tag, quoteattr(v)) if tag else ''
    return ('<testsuite name="robot-eval-gate" tests="1" failures="%d" errors="%d" skipped="%d">'
            '<testcase name=%s>%s<system-out>%s</system-out></testcase></testsuite>\n'
            % (v == 'FAIL', v == 'INVALID', v == 'INCONCLUSIVE', quoteattr(_xml_text(rep.get('rule_id') or 'gate')), body,
               escape(_xml_text('\n'.join(rep['reasons'])))))


def main(argv=None):
    ap = argparse.ArgumentParser(prog='robot-eval-gate', description=__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('lock', help='record the rule hash before the run')
    p.add_argument('rule')
    p = sub.add_parser('seeds-hash', help='print the value for the rule key seeds_sha256')
    p.add_argument('results')
    p = sub.add_parser('check', help='verify the lock, then judge the results')
    p.add_argument('rule')
    p.add_argument('candidate')
    p.add_argument('--baseline')
    p.add_argument('--expect-sha256', help='hash prefix pinned outside the PR (e.g. a repo variable)')
    p.add_argument('--json', action='store_true')
    p.add_argument('--markdown', help='append a summary to this file (for example $GITHUB_STEP_SUMMARY)')
    p.add_argument('--junit', help='write a JUnit XML report to this file')
    p.add_argument('--sequential', action='store_true',
                   help='anytime-valid betting verdict instead of Wilson: reads the candidate in file order, stops at the first PASS or FAIL (no paired check)')
    p.add_argument('--results-after-lock', action='store_true',
                   help='refuse if the candidate file is older than the lock (by file mtime)')
    a = ap.parse_args(argv)
    if a.cmd == 'lock':
        e = lock(a.rule)
        print('locked %s sha256 %s' % (a.rule, e['sha256'][:12]))
        return 0
    if a.cmd == 'seeds-hash':
        print(seeds_sha256(t['seed'] for t in load(a.results)))
        return 0
    ok, msgs = verify_lock(a.rule, a.expect_sha256)
    if not ok:
        print('REFUSED: ' + '\n'.join(msgs), file=sys.stderr)
        return EXIT['LOCK']
    if a.results_after_lock and os.path.getmtime(a.candidate) <= load_ledger(a.rule)[-1]['locked_at']:
        print('REFUSED: candidate results are older than the rule lock', file=sys.stderr)
        return EXIT['LOCK']
    if a.sequential:
        return sequential_check(a)
    try:
        with open(a.rule, encoding='utf-8') as f:
            rule = json.load(f)
        rep = evaluate(rule, load(a.candidate), load(a.baseline) if a.baseline else None)
    except (OSError, ValueError, KeyError, TypeError) as e:
        print('INVALID: cannot read inputs: %s: %s' % (type(e).__name__, e), file=sys.stderr)
        return EXIT['INVALID']
    if a.markdown:
        with open(a.markdown, 'a', encoding='utf-8') as f:
            f.write(to_markdown(rep))
    if a.junit:
        with open(a.junit, 'w', encoding='utf-8') as f:
            f.write(to_junit(rep))
    if a.json:
        print(json.dumps(rep, indent=1))
    else:
        print(rep['verdict'])
        for r in rep['reasons']:
            print('  ' + r)
    return EXIT[rep['verdict']]


if __name__ == '__main__':
    sys.exit(main())
