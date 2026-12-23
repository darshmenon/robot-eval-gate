"""Small statistics. The Wilson interval and the exact McNemar test follow
pickplace-rl-mobile/scripts/paired_compare.py (same formulas), plus a one-sided variant."""
import hashlib
import math
from statistics import NormalDist


def wilson(k, n, z=1.96):
    """Wilson score interval (lower, upper) for k successes in n trials."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar_exact_one_sided(fewer, more):
    """P(X <= fewer) for X ~ Binomial(fewer+more, 0.5): small when `fewer` is surprisingly small
    compared with `more` among discordant pairs."""
    n = fewer + more
    if n == 0:
        return 1.0
    return sum(math.comb(n, i) for i in range(fewer + 1)) / 2 ** n


def mcnemar_exact(a, b):
    """Two-sided exact McNemar p for discordant counts a and b."""
    n = a + b
    if n == 0:
        return 1.0
    return min(1.0, 2 * mcnemar_exact_one_sided(min(a, b), max(a, b)))


def paired_diff_bounds(only_cand, only_base, n, alpha=0.05):
    """One-sided (1 - alpha) lower and upper bounds for candidate minus baseline success rate on n pairs
    (Agresti-Min: add 0.5 to each of the four cells, then Wald)."""
    b, c, m = only_cand + 0.5, only_base + 0.5, n + 2
    d = (b - c) / m
    h = NormalDist().inv_cdf(1 - alpha) * math.sqrt(max(0.0, b + c - (b - c) ** 2 / m)) / m
    return d - h, d + h


def seeds_sha256(seeds):
    """Order-independent hash of a seed list."""
    return hashlib.sha256(','.join(str(s) for s in sorted(set(seeds))).encode()).hexdigest()
