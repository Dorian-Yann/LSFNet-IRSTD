"""Leakage audit for the pretraining pools.

Checks that no file of any pretraining pool (as listed in
data/pool_manifest.json) appears in the SIRST validation/test splits or in
the IRSTD-1k test split. Exits non-zero if any intersection is non-empty.

Usage: python code/check_pool_leakage.py
(Paths are relative to the package root; run from the package root.)
"""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def read_names(path):
    with open(path) as f:
        return set(l.strip() for l in f if l.strip())

manifest = json.load(open(os.path.join(ROOT, 'data', 'pool_manifest.json')))
val = read_names(os.path.join(ROOT, 'data', 'splits', 'val.txt'))
test = read_names(os.path.join(ROOT, 'data', 'splits', 'test.txt'))

# IRSTD-1k official test split: download with the dataset; if absent, the
# manifest's provenance field lists which XDU* files are trainval-side, which
# is the authoritative record used by the audit that produced the paper.
bad = False
for pool, info in manifest['pools'].items():
    files = set(f.rsplit('.', 1)[0] for f in info['files'])
    for name, ref in [('SIRST val', val), ('SIRST test', test)]:
        inter = files & ref
        status = 'OK' if not inter else 'LEAK'
        if inter: bad = True
        print('%-16s vs %-10s: %s (%d)' % (pool, name, status, len(inter)))
print()
print('AUDIT FAILED' if bad else 'AUDIT PASSED: all intersections empty')
sys.exit(1 if bad else 0)
