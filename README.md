# robot_eval_gate

A small pure-Python CLI (standard library only) that gates a pull request on a pass rule for per-seed robot eval results. The rule is written and hash-locked before the run, and the gate refuses to judge anything if the rule file no longer matches the lock.

What it does:

- Reads per-seed results (CSV or JSON) for the PR and, optionally, for the base branch on the same seeds.
- Absolute check: the Wilson lower bound of the PR success rate against a floor in the rule.
- Paired check: one-sided exact McNemar test on seeds valid in both runs, for "PR is worse than baseline".
- Four separate outcomes with distinct exit codes: PASS 0, FAIL 1, INCONCLUSIVE 2, INVALID 3. Rule changed or never locked: 4 (nothing is evaluated).
- Infrastructure problems (crash, missing log, empty success cell, status `invalid`) are INVALID trials, never counted as failures. Too many of them gives INVALID. Too few valid seeds or an interval that straddles the floor gives INCONCLUSIVE, not FAIL.

## Use

    robot-eval-gate lock eval/rule.json        # before the run; writes eval/rule.json.ledger.json
    robot-eval-gate check eval/rule.json results.csv --baseline baseline.csv [--expect-sha256 PREFIX] [--json] [--markdown FILE] [--junit FILE] [--results-after-lock]

`examples/rule.json` shows the rule keys (documented in `robot_eval_gate/gate.py`). `examples/workflow.yml` is a GitHub Action sketch. Pin the expected hash in a repository variable (`--expect-sha256`): a ledger that lives in the same PR can be edited together with the rule, an external pin cannot.

## Worked example

`examples/` holds two existing per-seed runs from the pickplace-rl-mobile project (400 seeds, 8000 to 8399, a behaviour-cloning baseline and a DAgger policy). As the PR, DAgger passes (388/400, Wilson lower 0.948, only-baseline 11 vs only-candidate 36 discordant seeds). With the two swapped, the weaker policy as the PR, the gate says FAIL (one-sided p 0.0002). Both runs are the project author's own simulation results; nothing here is third-party data.

## What exists elsewhere

The statistics are not new. LLM-eval tooling already gates CI on significance (for example llmci, agent-regress-cli, the NVIDIA NeMo Evaluator regression gate with McNemar, AgentAssay with Wilson and a three-valued verdict). The Wilson and exact McNemar code follows `pickplace-rl-mobile/scripts/paired_compare.py`. The rule lock is a trimmed copy of the idea in the sibling `run_hygiene` ledger (hash, time and text copy, append-only), without its git and code-directory tracking. Not found in two shallow searches, so not a claim of first: the combination of a hash-locked rule plus INVALID and INCONCLUSIVE as outcomes distinct from FAIL, applied to robot eval seeds.

## Honest limits

- It is a regression gate: "no regression detected at alpha with these seeds" is not "as good as baseline". A rule can add a non-inferiority margin (`baseline.margin`); its bound is an approximation and there is no equivalence test.
- With small N the gate is mostly INCONCLUSIVE. That is the intended result, but it means a rule needs enough seeds to ever pass.
- Seeds must be comparable between base and PR (same sim version, same seed meaning). The tool checks seed IDs only, not that the worlds match.
- The lock stops silent rule edits, not cherry-picked seeds or reruns until green; a rule can pin the seed list (`seeds_sha256`, from `robot-eval-gate seeds-hash`), but reruns are not detected.
- `--results-after-lock` compares file modification times, which a checkout or artifact download resets. It only helps where the results file is written in place.
- Failures within a seed are treated as independent Bernoulli trials; correlated seeds (shared scenes) make the intervals too tight.
- The examples are single runs from one author's simulation. The false-fail test in `tests/` uses synthetic resampling, not real reruns.

## Tests

    python3 -m pytest -q        # no ROS, simulator or GPU
