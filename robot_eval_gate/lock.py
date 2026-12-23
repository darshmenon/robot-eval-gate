"""Rule lock. Minimal copy of the idea in run_hygiene/ledger.py (sibling project, same author):
an append-only ledger next to the rule file holds the sha256, lock time and a full text copy.
Differences: no git or code-dir tracking here, and the check can also pin an expected hash given
from outside the repo (--expect-sha256), because a ledger that lives in the same PR can be edited
together with the rule."""
import difflib
import hashlib
import json
import os
import time


def sha256_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def ledger_path(rule_path):
    return rule_path + '.ledger.json'


def _read(path):
    with open(path, encoding='utf-8') as f:
        return f.read()


def load_ledger(rule_path):
    p = ledger_path(rule_path)
    if not os.path.exists(p):
        return []
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def lock(rule_path, now=None):
    text = _read(rule_path)
    entries = load_ledger(rule_path)
    entry = dict(sha256=sha256_text(text), locked_at=time.time() if now is None else float(now), text=text)
    entries.append(entry)
    with open(ledger_path(rule_path), 'w', encoding='utf-8') as f:
        json.dump(entries, f, indent=1)
    return entry


def verify_lock(rule_path, expect_sha256=None):
    """Returns (ok, messages). ok only if a lock exists, the newest lock matches the file, and
    (when given) the externally supplied hash matches too."""
    entries = load_ledger(rule_path)
    msgs = []
    text = _read(rule_path)
    cur = sha256_text(text)
    if expect_sha256 and not cur.startswith(expect_sha256.lower()):
        return False, ['rule hash %s does not match the expected %s' % (cur[:12], expect_sha256[:12])]
    if not entries:
        return False, ['no lock found: run `robot-eval-gate lock RULE` before the run']
    last = entries[-1]
    if cur != last['sha256']:
        diff = ''.join(difflib.unified_diff(last['text'].splitlines(True), text.splitlines(True), 'locked', 'now'))
        return False, ['rule changed after lock:\n' + diff]
    if len(entries) > 1:
        msgs.append('note: %d locks in the ledger; only the newest is checked' % len(entries))
    return True, msgs
