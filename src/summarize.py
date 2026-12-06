"""Print one table of every experiment's test results (mean ± std over seeds).

    python src/summarize.py            # all datasets
    python src/summarize.py yelpchi    # one dataset
"""
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

rows = []
for path in sorted(glob.glob(os.path.join(ROOT, 'experiments', '*', 'results.json'))):
    run = os.path.basename(os.path.dirname(path))
    if len(sys.argv) > 1 and not run.startswith(sys.argv[1]):
        continue
    res = json.load(open(path))
    s = res['test_summary']
    n = len(res['per_seed'])
    fmt = lambda m: f'{100 * s[m]["mean"]:6.2f} ± {100 * s[m]["std"]:4.2f}'
    rows.append(f'{run:42s} {n:5d}  {fmt("auc")}  {fmt("ap")}  {fmt("macro_f1")}  {fmt("gmean")}')

print(f'{"run":42s} {"seeds":>5s}  {"AUC":^13s}  {"AP":^13s}  {"macro-F1":^13s}  {"G-mean":^13s}')
print('\n'.join(rows))
