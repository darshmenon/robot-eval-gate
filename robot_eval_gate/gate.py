"""The decision. Verdicts: PASS, FAIL, INCONCLUSIVE, INVALID (INVALID and INCONCLUSIVE are never FAIL).

Rule file (JSON), all keys optional except min_valid and min_wilson_lower:
  rule_id               free text
  min_valid             fewer valid trials than this -> INCONCLUSIVE
  min_wilson_lower      absolute floor for the Wilson lower bound of the candidate success rate
  z                     z for the Wilson interval, default 1.96
  max_invalid_frac      more invalid trials than this fraction -> INVALID (default 0.1)
  baseline              {"min_paired": int, "alpha": float}  paired regression test vs baseline results
                        (default min_paired 20, alpha 0.05)
                        optional "margin": non-inferiority margin on (candidate - baseline) success rate
  seeds_sha256          hash of the pinned seed list (`robot-eval-gate seeds-hash RESULTS`)

Non-inferiority uses a one-sided Agresti-Min adjusted Wald bound on the paired difference at alpha:
lower >= -margin -> ok; upper < -margin -> FAIL; otherwise INCONCLUSIVE. It is approximate.

Logic
  INVALID       candidate seeds differ from the pinned list, duplicate seeds, no valid trials, or invalid fraction above the cap.
  absolute      lower >= floor -> ok; upper < floor -> FAIL; otherwise INCONCLUSIVE (too few seeds to tell).
  paired        (only when a baseline file is given and the rule has min_paired) on seeds valid in
                both: one-sided exact McNemar for 'candidate worse than baseline' at alpha.
                p <= alpha -> FAIL (regression); fewer paired seeds than min_paired -> INCONCLUSIVE.
Order of precedence: INVALID > FAIL > INCONCLUSIVE > PASS.
This is a regression gate: it does not prove the candidate is as good as the baseline, only that no
regression was detected at the chosen alpha with the seeds given."""
from .stats import mcnemar_exact_one_sided, paired_diff_bounds, seeds_sha256, wilson

EXIT = {'PASS': 0, 'FAIL': 1, 'INCONCLUSIVE': 2, 'INVALID': 3, 'LOCK': 4}


def _summ(trials):
    seeds = [t['seed'] for t in trials]
    dup = len(seeds) - len(set(seeds))
    valid = [t for t in trials if not t['invalid']]
    return dict(total=len(trials), duplicates=dup, valid=len(valid), invalid=len(trials) - len(valid),
                k=sum(t['success'] for t in valid))


def evaluate(rule, cand, base=None):
    z = float(rule.get('z', 1.96))
    floor = float(rule['min_wilson_lower'])
    min_valid = int(rule['min_valid'])
    cap = float(rule.get('max_invalid_frac', 0.1))
    s = _summ(cand)
    reasons, verdicts = [], []
    rep = dict(rule_id=rule.get('rule_id'), candidate=s)

    if s['duplicates']:
        verdicts.append('INVALID'); reasons.append('%d duplicate seeds in candidate results' % s['duplicates'])
    pinned = rule.get('seeds_sha256')
    if pinned and seeds_sha256(t['seed'] for t in cand) != str(pinned).lower():
        verdicts.append('INVALID'); reasons.append('candidate seed list differs from the one pinned in the rule')
    if s['total'] == 0 or s['valid'] == 0:
        verdicts.append('INVALID'); reasons.append('no valid trials')
    elif s['invalid'] / s['total'] > cap:
        verdicts.append('INVALID')
        reasons.append('%d of %d trials invalid (> %.0f%% allowed)' % (s['invalid'], s['total'], cap * 100))

    if s['valid']:
        lo, hi = wilson(s['k'], s['valid'], z)
        rep['wilson'] = [round(lo, 4), round(hi, 4)]
        rep['rate'] = round(s['k'] / s['valid'], 4)
        if s['valid'] < min_valid:
            verdicts.append('INCONCLUSIVE'); reasons.append('%d valid trials, rule needs %d' % (s['valid'], min_valid))
        elif lo >= floor:
            reasons.append('Wilson lower %.3f >= %.3f' % (lo, floor))
        elif hi < floor:
            verdicts.append('FAIL'); reasons.append('Wilson upper %.3f < floor %.3f' % (hi, floor))
        else:
            verdicts.append('INCONCLUSIVE')
            reasons.append('Wilson lower %.3f < %.3f <= upper %.3f: cannot tell' % (lo, floor, hi))

    if base is not None:
        b = _summ(base)
        rep['baseline'] = b
        bc = rule.get('baseline', {})
        min_paired, alpha = int(bc.get('min_paired', 20)), float(bc.get('alpha', 0.05))
        if b['duplicates']:
            verdicts.append('INVALID'); reasons.append('%d duplicate seeds in baseline results' % b['duplicates'])
        cm = {t['seed']: t for t in cand if not t['invalid']}
        bm = {t['seed']: t for t in base if not t['invalid']}
        seeds = sorted(set(cm) & set(bm))
        only_base = sum(1 for x in seeds if bm[x]['success'] and not cm[x]['success'])
        only_cand = sum(1 for x in seeds if cm[x]['success'] and not bm[x]['success'])
        p = mcnemar_exact_one_sided(only_base if only_base < only_cand else only_cand,
                                    only_cand if only_base < only_cand else only_base)
        p_worse = p if only_cand < only_base else 1.0
        rep['paired'] = dict(n=len(seeds), only_baseline=only_base, only_candidate=only_cand,
                             p_candidate_worse=round(p_worse, 6), alpha=alpha)
        if len(seeds) < min_paired:
            verdicts.append('INCONCLUSIVE')
            reasons.append('%d paired valid seeds, rule needs %d' % (len(seeds), min_paired))
        elif p_worse <= alpha:
            verdicts.append('FAIL')
            reasons.append('regression vs baseline: only-baseline %d, only-candidate %d, one-sided p %.4f <= %.3f'
                           % (only_base, only_cand, p_worse, alpha))
        else:
            reasons.append('no regression detected: only-baseline %d, only-candidate %d, one-sided p %.4f'
                           % (only_base, only_cand, p_worse))

        margin = bc.get('margin')
        if margin is not None and len(seeds) >= min_paired:
            margin = float(margin)
            lo, hi = paired_diff_bounds(only_cand, only_base, len(seeds), alpha)
            rep['paired'].update(margin=margin, diff_bounds=[round(lo, 4), round(hi, 4)])
            if lo >= -margin:
                reasons.append('non-inferior: difference lower bound %.3f >= -%.3f' % (lo, margin))
            elif hi < -margin:
                verdicts.append('FAIL')
                reasons.append('inferior: difference upper bound %.3f < -%.3f' % (hi, margin))
            else:
                verdicts.append('INCONCLUSIVE')
                reasons.append('non-inferiority not shown: difference bounds %.3f to %.3f, margin %.3f' % (lo, hi, margin))

    for v in ('INVALID', 'FAIL', 'INCONCLUSIVE'):
        if v in verdicts:
            rep['verdict'] = v
            break
    else:
        rep['verdict'] = 'PASS'
    rep['reasons'] = reasons
    return rep
