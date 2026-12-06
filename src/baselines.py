"""Baselines for comparison with DGA-GNN (paper Table 1 groups 1 and 2).

    python src/baselines.py --dataset amazon  --models rf mlp gcn sage --seeds 0 1 2 3 4
    python src/baselines.py --dataset yelpchi --models rf mlp gcn sage --seeds 0 1 2 3 4
    python src/baselines.py --dataset amazon  --models mlp --binning dt --k 4    # MLP + binning only

rf    Random Forest on node features (no graph)
mlp   2-layer MLP on node features (no graph)
gcn   2-layer GCN on the homogeneous graph (all relations merged)
sage  2-layer GraphSAGE-mean on the homogeneous graph

Same split, same selection rule (validation loss, validation nodes only) and same
metrics as train.py. Results go to experiments/<dataset>_base_<model>_<time>/.
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from binning import bin_encode  # noqa: E402
from data import ROOT, load_dataset  # noqa: E402
from metrics import best_macro_f1_threshold, evaluate  # noqa: E402
from train import set_seed  # noqa: E402


# ---------------------------------------------------------------- graph helpers
def union_adjacency(relations, num_nodes, device, norm):
    """Merge all relations into one graph. norm='sym' -> D^-1/2 (A+I) D^-1/2 (GCN), 'mean' -> D^-1 A (SAGE)."""
    rows, cols = [], []
    for crow, col in relations.values():
        deg = crow[1:] - crow[:-1]
        rows.append(torch.repeat_interleave(torch.arange(num_nodes), deg))
        cols.append(col)
    idx = torch.stack([torch.cat(rows), torch.cat(cols)])
    if norm == 'sym':
        loops = torch.arange(num_nodes).repeat(2, 1)
        idx = torch.cat([idx, loops], 1)
    A = torch.sparse_coo_tensor(idx, torch.ones(idx.shape[1]), (num_nodes, num_nodes), check_invariants=False).coalesce()
    idx = A.indices()
    val = torch.ones(idx.shape[1])  # coalesce summed duplicates; make binary again
    deg = torch.zeros(num_nodes).index_add_(0, idx[0], val)
    if norm == 'sym':
        d = deg.pow(-0.5)
        val = d[idx[0]] * val * d[idx[1]]
    else:
        val = val / deg.clamp(min=1)[idx[0]]
    return torch.sparse_coo_tensor(idx, val, (num_nodes, num_nodes), check_invariants=False).coalesce().to(device)


# ---------------------------------------------------------------- models
class MLP(nn.Module):
    def __init__(self, d, hidden, p):
        super().__init__()
        layers = []
        for _ in range(2):
            layers += [nn.Dropout(p), nn.Linear(d, hidden), nn.BatchNorm1d(hidden), nn.ReLU()]
            d = hidden
        self.net = nn.Sequential(*layers, nn.Linear(hidden, 2))

    def forward(self, x, A=None):
        return self.net(x)


class GNN(nn.Module):
    """kind='gcn': h' = ReLU(W · Â h);  kind='sage': h' = ReLU(W_self h + W_neigh · mean(h_N))."""

    def __init__(self, d, hidden, p, kind):
        super().__init__()
        self.kind, self.p = kind, p
        self.inp = nn.Linear(d, hidden)
        self.lin = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(2)])
        self.self_lin = nn.ModuleList([nn.Linear(hidden, hidden, bias=False) for _ in range(2)]) if kind == 'sage' else None
        self.norms = nn.ModuleList([nn.BatchNorm1d(hidden) for _ in range(2)])
        self.out = nn.Linear(hidden, 2)

    def forward(self, x, A):
        h = F.relu(self.inp(F.dropout(x, self.p, self.training)))
        for i in range(2):
            h = F.dropout(h, self.p, self.training)
            agg = self.lin[i](torch.sparse.mm(A, h))
            if self.kind == 'sage':
                agg = agg + self.self_lin[i](h)
            h = self.norms[i](F.relu(agg))
        return self.out(h)


# ---------------------------------------------------------------- training
def train_torch(model, x, A, y, trn, val, cfg):
    """MLP: mini-batches of training nodes. GCN/SAGE: full-graph forward, loss on training nodes."""
    opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    best = dict(loss=float('inf'), state=None, epoch=-1)
    full_graph = A is not None
    for epoch in range(cfg['max_epochs']):
        model.train()
        if full_graph:
            loss = F.cross_entropy(model(x, A)[trn], y[trn])
            opt.zero_grad(); loss.backward(); opt.step()
        else:
            perm = trn[torch.randperm(len(trn), device=x.device)]
            for i in range(0, len(perm), cfg['bs']):
                b = perm[i:i + cfg['bs']]
                if len(b) < 2:
                    continue
                loss = F.cross_entropy(model(x[b]), y[b])
                opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = F.cross_entropy(model(x, A)[val], y[val]).item()
        if val_loss < best['loss']:
            best = dict(loss=val_loss, state=copy.deepcopy(model.state_dict()), epoch=epoch)
        elif epoch - best['epoch'] >= cfg['patience']:
            break
    model.load_state_dict(best['state'])
    model.eval()
    with torch.no_grad():
        prob = torch.softmax(model(x, A), -1)[:, 1].cpu().numpy()
    return prob, best['epoch']


def run(model_name, cfg, data, x_np, device, seed):
    set_seed(seed)
    y_np = data['y'].numpy()
    idx = {k: data[f'{k}_idx'].numpy() for k in ('trn', 'val', 'tst')}
    best_epoch = None
    if model_name == 'rf':
        from sklearn.ensemble import RandomForestClassifier
        rf = RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=seed)
        rf.fit(x_np[idx['trn']], y_np[idx['trn']])
        prob = rf.predict_proba(x_np)[:, 1]
    else:
        x = torch.from_numpy(x_np).to(device)
        y = data['y'].to(device)
        trn, val = data['trn_idx'].to(device), data['val_idx'].to(device)
        if model_name == 'mlp':
            model, A = MLP(x.shape[1], cfg['hidden'], cfg['p']), None
        else:
            A = union_adjacency(data['relations'], len(y_np), device, 'sym' if model_name == 'gcn' else 'mean')
            model = GNN(x.shape[1], cfg['hidden'], cfg['p'], model_name)
            cfg = dict(cfg, lr=cfg['gnn_lr'], patience=cfg['gnn_patience'])
        prob, best_epoch = train_torch(model.to(device), x, A, y, trn, val, cfg)
    thr = best_macro_f1_threshold(y_np[idx['val']], prob[idx['val']])
    res = {s: evaluate(prob, y_np, idx[s], thr) for s in ('trn', 'val', 'tst')}
    res.update(best_epoch=best_epoch, threshold=thr)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='amazon')
    ap.add_argument('--models', nargs='+', default=['rf', 'mlp', 'gcn', 'sage'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[0])
    ap.add_argument('--binning', default='none', help='none | dt | quantile (feature encoding for all models)')
    ap.add_argument('--k', type=int, default=4)
    ap.add_argument('--hidden', type=int, default=64)
    ap.add_argument('--p', type=float, default=0.3)
    ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--gnn_lr', type=float, default=5e-3, help='full-graph GNNs take one step per epoch')
    ap.add_argument('--weight_decay', type=float, default=5e-4)
    ap.add_argument('--max_epochs', type=int, default=1000)
    ap.add_argument('--patience', type=int, default=25)
    ap.add_argument('--gnn_patience', type=int, default=100)
    ap.add_argument('--tag', default='', help='optional prefix for the run folder, e.g. live')
    cfg = vars(ap.parse_args())
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    data = load_dataset(cfg['dataset'])
    x_np = bin_encode(data['x'].numpy(), data['y'].numpy(), data['trn_idx'].numpy(), cfg['k'], cfg['binning'])
    suffix = '' if cfg['binning'] == 'none' else f'_{cfg["binning"]}{cfg["k"]}'

    for model_name in cfg['models']:
        prefix = f'{cfg["tag"]}_' if cfg.get('tag') else ''
        name = f'{cfg["dataset"]}_{prefix}base_{model_name}{suffix}_{time.strftime("%m%d-%H%M%S")}'
        out_dir = os.path.join(ROOT, 'experiments', name)
        os.makedirs(out_dir, exist_ok=True)
        per_seed = {}
        for seed in cfg['seeds']:
            t0 = time.time()
            per_seed[seed] = run(model_name, cfg, data, x_np, device, seed)
            r = per_seed[seed]['tst']
            print(f'{model_name:5s} seed {seed}: TEST AUC {r["auc"]:.4f} AP {r["ap"]:.4f} '
                  f'macro-F1 {r["macro_f1"]:.4f} G-mean {r["gmean"]:.4f} ({time.time() - t0:.0f}s)')
        summary = {m: {'mean': float(np.mean([r['tst'][m] for r in per_seed.values()])),
                       'std': float(np.std([r['tst'][m] for r in per_seed.values()]))}
                   for m in ('auc', 'ap', 'macro_f1', 'gmean')}
        with open(os.path.join(out_dir, 'config.json'), 'w') as f:
            json.dump(dict(cfg, model=model_name), f, indent=2)
        with open(os.path.join(out_dir, 'results.json'), 'w') as f:
            json.dump({'per_seed': per_seed, 'test_summary': summary}, f, indent=2, default=float)
        print(f'==== {model_name}: AUC {100 * summary["auc"]["mean"]:.2f} ± {100 * summary["auc"]["std"]:.2f}  '
              f'AP {100 * summary["ap"]["mean"]:.2f} ± {100 * summary["ap"]["std"]:.2f}   -> {out_dir}\n')


if __name__ == '__main__':
    main()
