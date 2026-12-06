"""S-FFSD credit-card transactions -> multi-relation transaction graph.

    python src/data_sffsd.py          # datasets/raw/S-FFSD.csv -> datasets/processed/sffsd.pt
    python src/data_sffsd.py --check  # also compares the fast features with GTAN's slow loop on a sample

Raw file: S-FFSD.csv from github.com/AI4Risk/antifraud (data/S-FFSD.zip), 77,881 transactions with
columns Time, Source (card), Target (merchant), Amount, Location, Type, Labels (0 benign, 1 fraud,
2 unlabelled). We follow the GTAN/RGTAN preprocessing so our numbers are comparable with theirs:

Graph. A transaction is a node. For each column c in (Source, Target, Location, Type), the
transactions sharing a value of c are sorted by time and each one is linked to the next 2 of them.
GTAN merges the four into one graph; DGA-GNN keeps them as four relations (same card, same merchant,
same location, same type). Edges point forward in time, so a transaction only receives messages from
the (at most 2) transactions just before it in each relation: no information from the future.

Features. GTAN's featmap_gen: for 15 window lengths L (counted in transactions, since Time is simply
the row number), over the window [t - L, t]: mean / sum / std of Amount, Amount minus the window mean,
number of transactions, and number of distinct merchants, locations and types. 15 x 8 = 120 columns,
plus the transaction's own Amount. GTAN loops over rows (hours); this version is vectorised and gives
the same numbers (see --check). Amount-valued columns get a signed log1p because amounts range from
0 to 800,000, then every column is standardised.

Split. Exactly GTAN's: train_test_split over all 77,881 rows, stratified on the 3-way label,
test_size 0.2, random_state 2. Test = labelled rows of that 20%. Our validation set is a stratified
20% of the labelled training rows (random_state 2); GTAN uses 5-fold CV instead. Unlabelled rows stay
in the graph (and are grouped like any node) but are in no split; their y is -1 and never read.
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from data import PROC_DIR, RAW_DIR, describe

RAW = os.path.join(RAW_DIR, 'S-FFSD.csv')
TIME_SPAN = [2, 3, 5, 15, 20, 50, 100, 150, 200, 300, 864, 2590, 5100, 10000, 24000]  # GTAN's windows
RELATIONS = {'same_card': 'Source', 'same_merchant': 'Target', 'same_location': 'Location', 'same_type': 'Type'}
EDGES_PER_TRANS = 2   # GTAN links i -> i+1, i+2 (its third "edge" is a self-loop)


def distinct_in_window(codes, L):
    """Number of distinct values of `codes` in rows [t-L, t] for every t (rows are in time order).

    Row i counts towards window t iff i is in the window and the previous row with the same value is
    not: prev[i] < max(0, t-L). Solving for t gives one interval per row, added with a difference array.
    """
    n = len(codes)
    prev = np.full(n, -1)
    last = {}
    for i, c in enumerate(codes):
        prev[i] = last.get(c, -1)
        last[c] = i
    i = np.arange(n)
    start = np.where(prev < 0, i, np.maximum(i, prev + L + 1))
    end = np.minimum(i + L, n - 1)
    ok = start <= end
    diff = np.zeros(n + 1)
    np.add.at(diff, start[ok], 1)
    np.add.at(diff, end[ok] + 1, -1)
    return np.cumsum(diff)[:n]


def window_features(df):
    amt = df['Amount'].astype(float)
    cols = {}
    for L in TIME_SPAN:
        roll = amt.rolling(L + 1, min_periods=1)   # rows t-L .. t  (Time == row number)
        mean = roll.mean()
        cols[f'trans_at_avg_{L}'] = mean
        cols[f'trans_at_totl_{L}'] = roll.sum()
        cols[f'trans_at_std_{L}'] = roll.std()     # pandas std (ddof=1), NaN for a single row, as in GTAN
        cols[f'trans_at_bias_{L}'] = amt - mean
        cols[f'trans_at_num_{L}'] = roll.count()
        for name, col in (('target', 'Target'), ('location', 'Location'), ('type', 'Type')):
            cols[f'trans_{name}_num_{L}'] = distinct_in_window(df[col].to_numpy(), L)
    return pd.DataFrame(cols, index=df.index)


def build_features(df):
    """The 121 unscaled features: Amount + 120 window features, NaN -> 0, signed log1p on money columns.
    Also used by serving.py to featurise a new payment (appended after the history)."""
    feats = window_features(df)
    feats.insert(0, 'Amount', df['Amount'].astype(float))
    feats = feats.fillna(0.0)
    money = [c for c in feats if c == 'Amount' or c.split('_')[2] in ('avg', 'totl', 'std', 'bias')]
    feats[money] = np.sign(feats[money]) * np.log1p(feats[money].abs())
    return feats


def gtan_features_slow(df, rows):
    """GTAN's featmap_gen (feature_engineering/data_process.py), restricted to some rows, for checking."""
    out = []
    t_all = df['Time']
    for r in rows:
        t, a = df.at[r, 'Time'], df.at[r, 'Amount']
        f = {}
        for L in TIME_SPAN:
            w = df[(t_all >= t - L) & (t_all <= t)]
            f[f'trans_at_avg_{L}'] = w['Amount'].mean()
            f[f'trans_at_totl_{L}'] = w['Amount'].sum()
            f[f'trans_at_std_{L}'] = w['Amount'].std()
            f[f'trans_at_bias_{L}'] = a - w['Amount'].mean()
            f[f'trans_at_num_{L}'] = len(w)
            f[f'trans_target_num_{L}'] = w.Target.nunique()
            f[f'trans_location_num_{L}'] = w.Location.nunique()
            f[f'trans_type_num_{L}'] = w.Type.nunique()
        out.append(f)
    return pd.DataFrame(out, index=rows)


def forward_edges(df, column):
    """CSR where row v lists the transactions that point to v: the previous EDGES_PER_TRANS ones sharing `column`."""
    n = len(df)
    src, dst = [], []
    for _, idx in df.groupby(column, sort=False).indices.items():
        idx = idx[np.argsort(df['Time'].to_numpy()[idx], kind='stable')]
        for j in range(1, EDGES_PER_TRANS + 1):
            src.append(idx[:-j]); dst.append(idx[j:])
    src, dst = np.concatenate(src), np.concatenate(dst)
    order = np.lexsort((src, dst))
    src, dst = src[order], dst[order]
    crow = np.zeros(n + 1, dtype=np.int64)
    np.add.at(crow, dst + 1, 1)
    return torch.from_numpy(np.cumsum(crow)), torch.from_numpy(src.astype(np.int64))


def make_split(labels):
    idx = np.arange(len(labels))
    trn_all, tst_all = train_test_split(idx, stratify=labels, test_size=0.2, random_state=2, shuffle=True)  # GTAN
    trn_lab, tst = trn_all[labels[trn_all] != 2], tst_all[labels[tst_all] != 2]
    trn, val = train_test_split(trn_lab, stratify=labels[trn_lab], test_size=0.2, random_state=2, shuffle=True)
    return [torch.from_numpy(np.sort(a).astype(np.int64)) for a in (trn, val, tst)]


def preprocess(check=False):
    df = pd.read_csv(RAW)
    assert df['Time'].is_monotonic_increasing and (df['Time'].to_numpy() == np.arange(len(df))).all(), \
        'expected Time == row number (as in the released file)'
    if check:
        rows = [0, 1, 2, 7, 500, 12345, 40000, 77880]
        slow = gtan_features_slow(df, rows)
        diff = (window_features(df).loc[rows] - slow).abs().fillna(0).to_numpy().max()
        print(f'check: max |fast - GTAN| over {len(rows)} rows x {slow.shape[1]} features = {diff:.2e}')
    feats = build_features(df)
    x = StandardScaler().fit_transform(feats.to_numpy()).astype(np.float32)

    labels = df['Labels'].to_numpy()
    y = np.where(labels == 2, -1, labels).astype(np.int64)
    relations = {name: forward_edges(df, col) for name, col in RELATIONS.items()}
    trn, val, tst = make_split(labels)
    data = dict(x=torch.from_numpy(x), y=torch.from_numpy(y), relations=relations,
                trn_idx=trn, val_idx=val, tst_idx=tst, feature_names=list(feats.columns))
    os.makedirs(PROC_DIR, exist_ok=True)
    torch.save(data, os.path.join(PROC_DIR, 'sffsd.pt'))
    describe('sffsd', data)
    for s in ('trn', 'val', 'tst'):
        ys = y[data[f'{s}_idx'].numpy()]
        print(f'   {s}: {len(ys)} labelled, {ys.sum()} fraud ({ys.mean():.2%})')
    print(f'   unlabelled (in graph, no split): {(y == -1).sum()}')
    return data


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    preprocess(ap.parse_args().check)
