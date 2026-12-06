"""Serve the final S-FFSD DGA-GNN: score any payment and explain the score.

    python src/serving.py --export     # experiments/sffsd_final_* -> app/artifacts/ (run once after training)
    python src/serving.py --check      # load the artifacts, re-score everything, run consistency checks

The web API (app/api/main.py) only calls FraudScorer; nothing here depends on the web framework.

Artifacts (app/artifacts/), everything needed to serve without the training data folder:
    model.pt          weights + grouping buffer of the chosen seed, its config, threshold and metrics
    preprocess.npz    scaler mean/scale and the decision-tree bin cut points (fitted on training rows)
    labels.npz        label (-1 unlabelled) and split (trn/val/tst/none) of every payment
    transactions.csv  the raw S-FFSD file (the payment history new payments are linked to)

Scoring a NEW payment: it is appended after the history, gets the same 121 window features, is
linked to the 2 previous payments with the same card / merchant / location / type, and goes through
one forward pass. Nothing is retrained and the stored history is not changed.
"""
import argparse
import glob
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from data_sffsd import EDGES_PER_TRANS, RELATIONS, TIME_SPAN, build_features  # noqa: E402
from model import DGAGNN, Graph  # noqa: E402

ROOT = os.path.dirname(HERE)
ART = os.path.join(ROOT, 'app', 'artifacts')
GROUP_NAMES = ['all', 'benign-looking', 'fraud-looking']
SPLIT_NAMES = ['train', 'validation', 'test', 'unlabelled']
HISTORY = max(TIME_SPAN)  # a payment's features look back at most this many payments


def apply_bins(x, splits):
    """Same encoding as binning.bin_encode, but with cut points fitted earlier."""
    blocks = [x]
    for j, cuts in enumerate(splits):
        if len(cuts) == 0:
            continue
        onehot = np.zeros((len(x), len(cuts) + 1), dtype=np.float32)
        onehot[np.arange(len(x)), np.searchsorted(cuts, x[:, j], side='left')] = 1.0
        blocks.append(onehot)
    return np.concatenate(blocks, axis=1).astype(np.float32)


# ---------------------------------------------------------------------------- export
def export(run_glob='sffsd_final_*'):
    from sklearn.preprocessing import StandardScaler
    from binning import bin_encode
    from data import load_dataset

    run = sorted(glob.glob(os.path.join(ROOT, 'experiments', run_glob)))[-1]
    cfg = json.load(open(os.path.join(run, 'config.json')))
    res = json.load(open(os.path.join(run, 'results.json')))
    seed = max(res['per_seed'], key=lambda s: res['per_seed'][s]['val']['ap'])  # chosen on validation only
    data = load_dataset('sffsd')
    df = pd.read_csv(os.path.join(ROOT, 'datasets', 'raw', 'S-FFSD.csv'))

    feats = build_features(df).to_numpy()
    scaler = StandardScaler().fit(feats)
    x = scaler.transform(feats).astype(np.float32)
    assert np.allclose(x, data['x'].numpy(), atol=1e-5), 'features differ from the training data'
    xb, splits = bin_encode(x, data['y'].numpy(), data['trn_idx'].numpy(), cfg['k'], cfg['binning'], return_splits=True)

    os.makedirs(ART, exist_ok=True)
    state = torch.load(os.path.join(run, f'model_seed{seed}.pt'), map_location='cpu', weights_only=False)
    torch.save(dict(state=state, cfg=cfg, in_dim=xb.shape[1], rel_names=list(data['relations']), seed=int(seed),
                    threshold=float(res['per_seed'][seed]['threshold']), run=os.path.basename(run),
                    metrics=res['per_seed'][seed], summary=res['test_summary']), os.path.join(ART, 'model.pt'))
    np.savez(os.path.join(ART, 'preprocess.npz'), mean=scaler.mean_, scale=scaler.scale_,
             **{f'cuts{j}': c for j, c in enumerate(splits)}, n_cuts=len(splits))
    split = np.full(len(df), 3, dtype=np.int8)
    for code, key in enumerate(('trn_idx', 'val_idx', 'tst_idx')):
        split[data[key].numpy()] = code
    np.savez(os.path.join(ART, 'labels.npz'), y=data['y'].numpy(), split=split)
    shutil.copy(os.path.join(ROOT, 'datasets', 'raw', 'S-FFSD.csv'), os.path.join(ART, 'transactions.csv'))
    print(f'exported {os.path.basename(run)} seed {seed} (best validation AP) -> {ART}')


# ---------------------------------------------------------------------------- serving
class FraudScorer:
    def __init__(self, art=ART, device='cpu'):
        t0 = time.time()
        self.device = device
        ck = torch.load(os.path.join(art, 'model.pt'), map_location=device, weights_only=False)
        self.cfg, self.threshold, self.info = ck['cfg'], ck['threshold'], ck
        pre = np.load(os.path.join(art, 'preprocess.npz'))
        self.mean, self.scale = pre['mean'], pre['scale']
        self.splits = [pre[f'cuts{j}'] for j in range(int(pre['n_cuts']))]
        lab = np.load(os.path.join(art, 'labels.npz'))
        self.y, self.split = lab['y'], lab['split']
        self.df = pd.read_csv(os.path.join(art, 'transactions.csv'))
        self.N = len(self.df)
        self.rel_names = ck['rel_names']
        self.rel_cols = [RELATIONS[r] for r in self.rel_names]

        # same graph as training: each payment receives messages from the previous 2 sharing a value
        self.by_value = {}   # (column, value) -> row ids in time order
        relations = {}
        for r, col in zip(self.rel_names, self.rel_cols):
            groups = self.df.groupby(col, sort=False).indices
            self.by_value.update({(col, v): idx for v, idx in groups.items()})
            src, dst = [], []
            for idx in groups.values():
                for j in range(1, EDGES_PER_TRANS + 1):
                    src.append(idx[:-j]); dst.append(idx[j:])
            src, dst = np.concatenate(src), np.concatenate(dst)
            order = np.lexsort((src, dst))
            crow = np.zeros(self.N + 1, dtype=np.int64)
            np.add.at(crow, dst[order] + 1, 1)
            relations[r] = (torch.from_numpy(np.cumsum(crow)), torch.from_numpy(src[order].astype(np.int64)))
        self.relations = relations
        self.graph = Graph(relations, device)

        self.model = DGAGNN(ck['in_dim'], self.cfg['hidden'], self.rel_names, self.N, p=self.cfg['p'],
                            n_head=self.cfg['n_head'], z=self.cfg['z'], grouping=self.cfg['grouping']).to(device)
        self.model.load_state_dict(ck['state'])
        self.model.eval()

        x = self._featurise(self.df)
        with torch.no_grad():
            self.h = self.model.embed(x)
            logits, attn = self.model.predict_all(x, self.graph, return_attn=True)
        self.score = torch.softmax(logits, -1)[:, 1].cpu().numpy()
        self.attn = attn.mean(-1).cpu().numpy()          # [N, 3R], averaged over attention heads
        self.group_prob = self.model.group_prob.cpu().numpy()
        self.load_seconds = time.time() - t0

    def _featurise(self, df):
        x = ((build_features(df).to_numpy() - self.mean) / self.scale).astype(np.float32)
        return torch.from_numpy(apply_bins(x, self.splits)).to(self.device)

    # ------------------------------------------------------------ explanations
    def _neighbour_info(self, u):
        return dict(id=int(u), score=round(float(self.score[u]), 4),
                    group='fraud-looking' if self.group_prob[u] > self.cfg['z'] else 'benign-looking',
                    label=self._label(u), card=self.df.at[u, 'Source'], merchant=self.df.at[u, 'Target'],
                    amount=float(self.df.at[u, 'Amount']), time=int(self.df.at[u, 'Time']))

    def _label(self, i):
        return {-1: 'unknown', 0: 'benign', 1: 'fraud'}[int(self.y[i])] if i < self.N else 'unknown'

    def _explain(self, score, attn, neighbours):
        """attn: [3R] weights; neighbours: relation -> list of neighbour ids."""
        nb = {r: [self._neighbour_info(u) for u in neighbours[r]] for r in self.rel_names}
        weights = []
        for k, r in enumerate(self.rel_names):
            for g, gname in enumerate(GROUP_NAMES):
                # 'all' always includes the payment itself; a group summary of zero payments is still a message
                # (the model can learn that "nothing to compare with" is informative), so we report its size
                size = len(nb[r]) if gname == 'all' else sum(n['group'] == gname for n in nb[r])
                weights.append(dict(relation=r, group=gname, weight=round(float(attn[3 * k + g]), 4), payments=size))
        by_rel = {r: round(sum(w['weight'] for w in weights if w['relation'] == r), 4) for r in self.rel_names}
        flagged = bool(score >= self.threshold)
        top = max((w for w in weights if w['group'] == 'all' or w['payments']), key=lambda w: w['weight'])
        n_fraudish = {r: sum(n['group'] == 'fraud-looking' for n in nb[r]) for r in self.rel_names}
        rel_txt = top['relation'].replace('_', ' ')
        if top['group'] == 'all':
            reason = f'The model relied most on the {rel_txt} relation as a whole'
        else:
            reason = f'The model relied most on the {top["group"]} payments with the {rel_txt}'
        if sum(n_fraudish.values()):
            parts = [f'{c} with the {r.replace("_", " ")}' for r, c in n_fraudish.items() if c]
            reason += '; fraud-looking recent payments: ' + ', '.join(parts)
        elif not any(neighbours[r] for r in self.rel_names):
            reason = 'No earlier payment shares its card, merchant, location or type, so the score comes from its own features'
        return dict(score=round(float(score), 4), flagged=flagged, threshold=round(self.threshold, 4),
                    risk=self._band(score), reason=reason + '.', attention=weights,
                    attention_by_relation=by_rel, neighbours=nb)

    def _band(self, s):
        return 'high' if s >= self.threshold else ('medium' if s >= self.threshold / 2 else 'low')

    # ------------------------------------------------------------ public API
    def transaction(self, i):
        if not 0 <= i < self.N:
            raise KeyError(i)
        neighbours = {}
        for r in self.rel_names:
            crow, col = self.relations[r]
            neighbours[r] = col[crow[i]:crow[i + 1]].tolist()
        row = self.df.iloc[i]
        out = dict(id=int(i), time=int(row.Time), card=row.Source, merchant=row.Target, amount=float(row.Amount),
                   location=row.Location, type=row.Type, label=self._label(i), split=SPLIT_NAMES[self.split[i]])
        out.update(self._explain(self.score[i], self.attn[i], neighbours))
        return out

    @torch.no_grad()
    def score_new(self, card, merchant, amount, location, ptype, history_end=None):
        """Score a payment made right after the history (or right after row history_end-1, for checks)."""
        end = self.N if history_end is None else history_end
        new = dict(Time=end, Source=card, Target=merchant, Amount=float(amount), Location=location, Type=ptype, Labels=2)
        tail = pd.concat([self.df.iloc[max(0, end - HISTORY):end], pd.DataFrame([new])], ignore_index=True)
        x_new = self._featurise(tail)[-1:]

        neighbours, rels = {}, {}
        for r, col, val in zip(self.rel_names, self.rel_cols, (card, merchant, location, ptype)):
            idx = self.by_value.get((col, val), np.array([], dtype=np.int64))
            idx = idx[idx < end][-EDGES_PER_TRANS:]          # the previous 2 payments sharing this value
            neighbours[r] = idx.tolist()
            crow = torch.zeros(self.N + 2, dtype=torch.long)
            crow[self.N + 1] = len(idx)
            rels[r] = (crow, torch.as_tensor(idx, dtype=torch.long))
        h = torch.cat([self.h, self.model.embed(x_new)])
        logits, attn = self.model.propagate(h, torch.tensor([self.N]), Graph(rels, self.device), return_attn=True)
        score = torch.softmax(logits, -1)[0, 1].item()
        out = dict(id=None, time=end, card=card, merchant=merchant, amount=float(amount), location=location,
                   type=ptype, label='unknown', split='new')
        out.update(self._explain(score, attn[0].mean(-1).numpy(), neighbours))
        return out

    def summary(self):
        tst = self.split == 2
        return dict(transactions=self.N, labelled=int((self.y >= 0).sum()), fraud=int((self.y == 1).sum()),
                    unlabelled=int((self.y < 0).sum()), cards=int(self.df.Source.nunique()),
                    merchants=int(self.df.Target.nunique()), flagged=int((self.score >= self.threshold).sum()),
                    threshold=round(self.threshold, 4), model=dict(run=self.info['run'], seed=self.info['seed'],
                    k=self.cfg['k'], z=self.cfg['z'], test=self.info['metrics']['tst'],
                    five_seed_test={m: v['mean'] for m, v in self.info['summary'].items()}),
                    test_payments=int(tst.sum()), load_seconds=round(self.load_seconds, 1))


def check():
    from sklearn.metrics import average_precision_score, roc_auc_score
    s = FraudScorer()
    tst = np.where(s.split == 2)[0]
    auc, ap = roc_auc_score(s.y[tst], s.score[tst]), average_precision_score(s.y[tst], s.score[tst])
    print(f'loaded in {s.load_seconds:.1f}s; test AUC {auc:.4f} AP {ap:.4f} '
          f'(training run reported AUC {s.info["metrics"]["tst"]["auc"]:.4f} AP {s.info["metrics"]["tst"]["ap"]:.4f})')
    worst = 0.0
    for i in [1011, 30000, 52345, 77880, int(tst[0]), int(tst[-1])]:
        r = s.df.iloc[i]
        new = s.score_new(r.Source, r.Target, r.Amount, r.Location, r.Type, history_end=i)
        worst = max(worst, abs(new['score'] - s.transaction(i)['score']))
    print(f'new-payment path vs stored graph, max score difference over 6 payments: {worst:.2e}')
    print(json.dumps(s.transaction(1011), indent=1)[:1500])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--export', action='store_true')
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    if a.export:
        export()
    if a.check or not a.export:
        check()
