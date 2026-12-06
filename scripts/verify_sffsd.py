"""Cross-check the S-FFSD test results from the saved models.

    python scripts/verify_sffsd.py

For the final run (experiments/sffsd_final_*), every saved checkpoint model_seed*.pt is loaded and
evaluated again on the 5,929 test payments. The recomputed metrics are compared with what training
wrote to results.json. Writes, in results/:
    sffsd_test_results.csv      per seed: stored vs recomputed test AUC, AP, macro-F1, G-mean
    sffsd_test_predictions.csv  every test payment: id, true label, score of each seed, mean score
    sffsd_all_runs.csv          every S-FFSD run (baselines, sweeps, ablations, final): test AUC/AP mean ± std
"""
import csv
import glob
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from binning import bin_encode  # noqa: E402
from data import load_dataset  # noqa: E402
from metrics import evaluate  # noqa: E402
from model import DGAGNN, Graph  # noqa: E402

OUT = os.path.join(ROOT, 'results')
os.makedirs(OUT, exist_ok=True)


def out_file(name):
    """Path in results/; if the file is open in Excel (locked), write a copy with a suffix instead of crashing."""
    path = os.path.join(OUT, name)
    try:
        open(path, 'a').close()
        return path
    except PermissionError:
        alt = path.replace('.csv', '_new.csv')
        print(f'note: {name} is open in another program; writing {os.path.basename(alt)} instead')
        return alt
run = sorted(glob.glob(os.path.join(ROOT, 'experiments', 'sffsd_final_*')))[-1]
cfg = json.load(open(os.path.join(run, 'config.json')))
stored = json.load(open(os.path.join(run, 'results.json')))
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

data = load_dataset('sffsd')
y = data['y'].numpy()
tst = data['tst_idx'].numpy()
x = torch.from_numpy(bin_encode(data['x'].numpy(), y, data['trn_idx'].numpy(), cfg['k'], cfg['binning'])).to(device)
graph = Graph(data['relations'], device)
print(f'run: {os.path.basename(run)}   k={cfg["k"]} z={cfg["z"]}   test payments: {len(tst)} ({int(y[tst].sum())} fraud)   device: {device}\n')

rows, scores = [], {}
print(f'{"seed":>4} | {"stored AUC":>10} {"recomputed":>10} | {"stored AP":>9} {"recomputed":>10} | macro-F1  G-mean')
for seed, res in stored['per_seed'].items():
    model = DGAGNN(x.shape[1], cfg['hidden'], graph.names, graph.num_nodes, p=cfg['p'], n_head=cfg['n_head'],
                   z=cfg['z'], grouping=cfg['grouping']).to(device)
    model.load_state_dict(torch.load(os.path.join(run, f'model_seed{seed}.pt'), map_location=device, weights_only=False))
    model.eval()
    prob = torch.softmax(model.predict_all(x, graph), -1)[:, 1].cpu().numpy()
    m = evaluate(prob, y, tst, res['threshold'])
    s = res['tst']
    scores[seed] = prob[tst]
    rows.append([seed, s['auc'], m['auc'], s['ap'], m['ap'], s['macro_f1'], m['macro_f1'], s['gmean'], m['gmean'], res['threshold'], res['best_epoch']])
    print(f'{seed:>4} | {100 * s["auc"]:10.2f} {100 * m["auc"]:10.2f} | {100 * s["ap"]:9.2f} {100 * m["ap"]:10.2f} | {100 * m["macro_f1"]:7.2f} {100 * m["gmean"]:7.2f}')

arr = np.array([[r[2], r[4], r[6], r[8]] for r in rows])
print(f'\nmean ± std (recomputed): AUC {100 * arr[:, 0].mean():.2f} ± {100 * arr[:, 0].std():.2f}   AP {100 * arr[:, 1].mean():.2f} ± {100 * arr[:, 1].std():.2f}'
      f'   macro-F1 {100 * arr[:, 2].mean():.2f}   G-mean {100 * arr[:, 3].mean():.2f}')
diff = max(abs(r[1] - r[2]) for r in rows) + max(abs(r[3] - r[4]) for r in rows)
print(f'largest difference between stored and recomputed AUC/AP: {diff:.1e}')

with open(out_file('sffsd_test_results.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['seed', 'stored_auc', 'recomputed_auc', 'stored_ap', 'recomputed_ap', 'stored_macro_f1', 'recomputed_macro_f1',
                'stored_gmean', 'recomputed_gmean', 'threshold', 'best_epoch'])
    w.writerows(rows)
with open(out_file('sffsd_test_predictions.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    seeds = list(scores)
    w.writerow(['payment_id', 'true_label'] + [f'score_seed{s}' for s in seeds] + ['mean_score'])
    for i, node in enumerate(tst):
        vals = [scores[s][i] for s in seeds]
        w.writerow([int(node), int(y[node])] + [f'{v:.5f}' for v in vals] + [f'{np.mean(vals):.5f}'])
with open(out_file('sffsd_all_runs.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['run', 'seeds', 'test_auc_mean', 'test_auc_std', 'test_ap_mean', 'test_ap_std'])
    for p in sorted(glob.glob(os.path.join(ROOT, 'experiments', 'sffsd_*', 'results.json'))):
        r = json.load(open(p))
        t = r['test_summary']
        w.writerow([os.path.basename(os.path.dirname(p)), len(r['per_seed']), round(100 * t['auc']['mean'], 2), round(100 * t['auc']['std'], 2),
                    round(100 * t['ap']['mean'], 2), round(100 * t['ap']['std'], 2)])
print(f'\nwritten: results/sffsd_test_results.csv, results/sffsd_test_predictions.csv, results/sffsd_all_runs.csv')
