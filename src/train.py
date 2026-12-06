"""Train / evaluate DGA-GNN.

Examples (run from the project root):
    python src/train.py --config configs/amazon.yaml
    python src/train.py --config configs/yelpchi.yaml --seeds 0 1 2 3 4
    python src/train.py --config configs/amazon.yaml --grouping static --tag static   # ablation
    python src/train.py --config configs/amazon.yaml --binning none --tag no_enc      # ablation

Model selection uses the loss on *validation nodes only*. The official code
selects on the loss over all nodes (which includes test labels); pass
--leaky_select to reproduce that behaviour for comparison. --select ap picks the
checkpoint (and early-stops) on validation AP instead of validation loss.
"""
import argparse
import collections
import copy
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from binning import bin_encode  # noqa: E402
from data import ROOT, load_dataset  # noqa: E402
from metrics import best_macro_f1_threshold, evaluate  # noqa: E402
from model import DGAGNN, Graph  # noqa: E402

DEFAULTS = dict(dataset='amazon', k=4, z=0.05, binning='dt', grouping='dynamic',
                hidden=64, n_head=1, p=0.3, bs=64, lr=1e-3, weight_decay=5e-4,
                max_epochs=1000, patience=25, history=10, seeds=[0], tag='',
                leaky_select=False, select='loss', skip_done=False, device='cuda')


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config')
    for key, val in DEFAULTS.items():
        if isinstance(val, bool):
            ap.add_argument(f'--{key}', action='store_true', default=None)
        elif isinstance(val, list):
            ap.add_argument(f'--{key}', type=int, nargs='+')
        else:
            ap.add_argument(f'--{key}', type=type(val))
    cli = vars(ap.parse_args())
    cfg = dict(DEFAULTS)
    if cli['config']:
        with open(cli['config']) as f:
            cfg.update(yaml.safe_load(f))
    cfg.update({k: v for k, v in cli.items() if v is not None and k != 'config'})
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_one(cfg, data, x, graph, seed, device, log_path):
    set_seed(seed)
    y = data['y'].to(device)
    trn, val, tst = (data[k].to(device) for k in ('trn_idx', 'val_idx', 'tst_idx'))
    y_np = data['y'].numpy()
    idx_np = {k: data[f'{k}_idx'].numpy() for k in ('trn', 'val', 'tst')}

    model = DGAGNN(x.shape[1], cfg['hidden'], graph.names, graph.num_nodes, p=cfg['p'],
                   n_head=cfg['n_head'], z=cfg['z'], grouping=cfg['grouping']).to(device)
    if cfg['grouping'] == 'static':
        model.static_label[trn] = y[trn].float()
    opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=5)

    prob_hist = collections.deque(maxlen=cfg['history'])
    best = dict(loss=float('inf'), state=None, epoch=-1)
    prev_group = None
    rows = []
    with open(log_path, 'w') as log:
        log.write('epoch,trn_loss,val_loss,lr,trn_auc,val_auc,tst_auc,trn_ap,val_ap,tst_ap,flip_rate,frac_g1,sec\n')
        for epoch in range(cfg['max_epochs']):
            t0 = time.time()
            # ---- train (mini-batches of training nodes, full 1-hop neighbourhood) ----
            model.train()
            perm = trn[torch.randperm(len(trn), device=device)]
            losses = []
            for i in range(0, len(perm), cfg['bs']):
                batch = perm[i:i + cfg['bs']]
                if len(batch) < 2:  # BatchNorm needs >1 sample
                    continue
                h = model.embed(x)
                logits = model.propagate(h, batch, graph)
                loss = F.cross_entropy(logits, y[batch])
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())

            # ---- inference on all nodes, update grouping buffer ----
            model.eval()
            logits = model.predict_all(x, graph)
            sel = torch.arange(len(y), device=device) if cfg['leaky_select'] else val
            val_loss = F.cross_entropy(logits[sel], y[sel]).item()
            prob = torch.softmax(logits, -1)[:, 1]
            prob_hist.append(prob)
            model.group_prob.copy_(torch.stack(list(prob_hist)).mean(0))

            group = model.group_prob > cfg['z']
            flip = (group ^ prev_group).float().mean().item() if prev_group is not None else float('nan')
            prev_group = group

            p_np = prob.cpu().numpy()
            m = {s: evaluate(p_np, y_np, idx_np[s]) for s in ('trn', 'val', 'tst')}
            sched.step(val_loss)
            lr = opt.param_groups[0]['lr']
            row = [epoch, np.mean(losses), val_loss, lr,
                   m['trn']['auc'], m['val']['auc'], m['tst']['auc'],
                   m['trn']['ap'], m['val']['ap'], m['tst']['ap'],
                   flip, group.float().mean().item(), time.time() - t0]
            rows.append(row)
            log.write(','.join(f'{v:.6g}' if isinstance(v, float) else str(v) for v in row) + '\n')
            log.flush()
            print(f'[seed {seed}] ep {epoch:3d} trn_loss {row[1]:.4f} val_loss {val_loss:.4f} '
                  f'val AUC {m["val"]["auc"]:.4f} AP {m["val"]["ap"]:.4f} | flip {flip:.4f} '
                  f'g1 {row[11]:.3f} lr {lr:.1e} ({row[12]:.1f}s)')

            # checkpoint includes the grouping buffer as it is after this epoch (like the official code)
            # select='loss': lowest validation loss (official); select='ap': highest validation AP
            crit = val_loss if cfg['select'] == 'loss' else -m['val']['ap']
            if crit < best['loss']:
                best = dict(loss=crit, state=copy.deepcopy(model.state_dict()), epoch=epoch)
            elif epoch - best['epoch'] >= cfg['patience']:
                print(f'[seed {seed}] early stop at epoch {epoch}, best epoch {best["epoch"]}')
                break

    model.load_state_dict(best['state'])
    model.eval()
    prob = torch.softmax(model.predict_all(x, graph), -1)[:, 1].cpu().numpy()
    thr = best_macro_f1_threshold(y_np[idx_np['val']], prob[idx_np['val']])
    res = {s: evaluate(prob, y_np, idx_np[s], thr) for s in ('trn', 'val', 'tst')}
    res['best_epoch'] = best['epoch']
    res['threshold'] = thr
    return res, best['state']


def main():
    cfg = parse_args()
    if cfg['skip_done'] and cfg['tag']:
        import glob
        done = glob.glob(os.path.join(ROOT, 'experiments', f'{cfg["dataset"]}_{cfg["tag"]}_*', 'results.json'))
        if done:
            print(f'skip: {cfg["dataset"]} {cfg["tag"]} already finished ({os.path.dirname(done[0])})')
            return
    device = torch.device(cfg['device'] if torch.cuda.is_available() else 'cpu')
    print('config:', json.dumps(cfg), '\ndevice:', device)

    data = load_dataset(cfg['dataset'])
    t0 = time.time()
    x = bin_encode(data['x'].numpy(), data['y'].numpy(), data['trn_idx'].numpy(), cfg['k'], cfg['binning'])
    print(f'features after {cfg["binning"]} binning: {x.shape} ({time.time() - t0:.1f}s)')
    x = torch.from_numpy(x).to(device)
    graph = Graph(data['relations'], device)

    name = f'{cfg["dataset"]}_{cfg["tag"] or cfg["grouping"] + "_" + cfg["binning"]}_{time.strftime("%m%d-%H%M%S")}'
    out_dir = os.path.join(ROOT, 'experiments', name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'config.json'), 'w') as f:
        json.dump(cfg, f, indent=2)

    all_res = {}
    for seed in cfg['seeds']:
        res, state = run_one(cfg, data, x, graph, seed, device, os.path.join(out_dir, f'history_seed{seed}.csv'))
        all_res[seed] = res
        torch.save(state, os.path.join(out_dir, f'model_seed{seed}.pt'))
        print(f'[seed {seed}] TEST  AUC {res["tst"]["auc"]:.4f}  AP {res["tst"]["ap"]:.4f}  '
              f'macro-F1 {res["tst"]["macro_f1"]:.4f}  G-mean {res["tst"]["gmean"]:.4f}')

    summary = {}
    for metric in ('auc', 'ap', 'macro_f1', 'gmean'):
        vals = [r['tst'][metric] for r in all_res.values()]
        summary[metric] = {'mean': float(np.mean(vals)), 'std': float(np.std(vals))}
    with open(os.path.join(out_dir, 'results.json'), 'w') as f:
        json.dump({'per_seed': all_res, 'test_summary': summary}, f, indent=2, default=float)
    print('\n==== test summary over seeds', cfg['seeds'])
    for metric, s in summary.items():
        print(f'  {metric:9s} {100 * s["mean"]:.2f} ± {100 * s["std"]:.2f}')
    print('saved to', out_dir)


if __name__ == '__main__':
    main()
