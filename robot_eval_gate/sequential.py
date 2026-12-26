"""Anytime-valid pass/fail test for one success rate against a floor, safe to read after every trial.

The gate's Wilson check is valid for ONE look at a pre-planned n. Looking after every trial and stopping when it says PASS
or FAIL flags a rate sitting exactly on the floor about 37% of the time instead of 5% (scripts/earlystop_sim.py). This module
uses two one-sided betting tests (Waudby-Smith and Ramdas, "Estimating means of bounded random variables by betting",
arXiv 2010.09686), each an equal-weight mixture of constant bets, so Ville's inequality keeps the error at `alpha` however
often you look:
  PASS  rejects "rate <= floor": capital of bets lambda in (0, 1/floor) reaches 2/alpha
  FAIL  rejects "rate >= floor": capital of bets lambda in (-1/(1-floor), 0) reaches 2/alpha
alpha is split between the two sides. CONTINUE means neither has rejected yet. Order matters: feed trials in the order they were
run, and decide the stopping rule (this one) before the run. Not comparable with a Wilson verdict at the same n: it is wider
(see docs/earlystop.md for the measured cost). Standard library only."""
import math

GRID = 16


class Sequential:
    def __init__(self, floor, alpha=0.05, grid=GRID):
        if not 0 < floor < 1:
            raise ValueError('floor must be between 0 and 1')
        self.floor, self.alpha, self.n, self.k = floor, alpha, 0, 0
        self.up = [0.98 / floor * (i + 1) / grid for i in range(grid)]
        self.dn = [-0.98 / (1 - floor) * (i + 1) / grid for i in range(grid)]
        self.lu = [0.0] * grid
        self.ld = [0.0] * grid
        self.threshold = math.log(2.0 / alpha)
        self.verdict, self.stopped_at = 'CONTINUE', None

    @staticmethod
    def _log_mix(logs):
        m = max(logs)
        return m + math.log(sum(math.exp(v - m) for v in logs) / len(logs))

    def update(self, success):
        """Feed one trial (0/1). Returns 'PASS', 'FAIL' or 'CONTINUE'. After a decision the state is frozen."""
        if self.verdict != 'CONTINUE':
            return self.verdict
        x = 1 if success else 0
        self.n += 1
        self.k += x
        d = x - self.floor
        self.lu = [v + math.log1p(l * d) for v, l in zip(self.lu, self.up)]
        self.ld = [v + math.log1p(l * d) for v, l in zip(self.ld, self.dn)]
        if self._log_mix(self.lu) >= self.threshold:
            self.verdict, self.stopped_at = 'PASS', self.n
        elif self._log_mix(self.ld) >= self.threshold:
            self.verdict, self.stopped_at = 'FAIL', self.n
        return self.verdict

    def summary(self):
        return dict(verdict=self.verdict, n=self.n, successes=self.k, stopped_at=self.stopped_at,
                    log_capital_pass=round(self._log_mix(self.lu), 3), log_capital_fail=round(self._log_mix(self.ld), 3),
                    threshold=round(self.threshold, 3))


def run(successes, floor, alpha=0.05):
    """Feed an ordered iterable of 0/1; stops feeding at the first decision. Returns the summary dict."""
    s = Sequential(floor, alpha)
    for x in successes:
        if s.update(x) != 'CONTINUE':
            break
    return s.summary()
