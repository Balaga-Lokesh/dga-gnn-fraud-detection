"""Dataset preprocessing and loading.

Raw files (put them in datasets/raw/):
    YelpChi.mat, Amazon.mat   -- from the CARE-GNN / DGA-GNN data release
    S-FFSD.csv                -- credit-card transactions, built by data_sffsd.py

Each processed dataset is saved as datasets/processed/<name>.pt holding:
    x         float32 [N, d]  standardised node features
    y         int64   [N]     0 = benign, 1 = fraud, -1 = unlabelled (S-FFSD only; never in a split)
    relations dict name -> (crow, col) CSR of a symmetric, binary adjacency
    trn_idx / val_idx / tst_idx  int64 node indices

Splits follow the official DGA-GNN code: stratified 40/20/40 with random_state=2,
and for Amazon the first 3305 (unlabelled in the original release) nodes are
excluded from every split but kept in the graph.
"""
import argparse
import os

import numpy as np
import scipy.sparse as sp
import torch
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, 'datasets', 'raw')
PROC_DIR = os.path.join(ROOT, 'datasets', 'processed')

MAT_SPECS = {
    'yelpchi': ('YelpChi.mat', ['net_rur', 'net_rtr', 'net_rsr'], 0),
    'amazon': ('Amazon.mat', ['net_upu', 'net_usu', 'net_uvu'], 3305),
}


def to_csr_tensors(adj):
    """Symmetrise + binarise a scipy adjacency, drop self-loops, return (crow, col) int64 tensors."""
    adj = sp.csr_matrix(adj)
    adj = ((adj + adj.T) > 0).astype(np.float32).tocsr()
    adj = (adj - sp.diags(adj.diagonal())).tocsr()
    adj.eliminate_zeros()
    adj.sort_indices()
    return torch.from_numpy(adj.indptr.astype(np.int64)), torch.from_numpy(adj.indices.astype(np.int64))


def make_split(y, n_skip, seed=2):
    idx = np.arange(len(y))
    trn, rest, _, y_rest = train_test_split(idx, y, stratify=y, train_size=0.4, random_state=seed, shuffle=True)
    val, tst, _, _ = train_test_split(rest, y_rest, stratify=y_rest, test_size=0.67, random_state=seed, shuffle=True)
    keep = lambda a: np.sort(a[a >= n_skip])
    return [torch.from_numpy(keep(a).astype(np.int64)) for a in (trn, val, tst)]


def preprocess_mat(name):
    fname, rel_names, n_skip = MAT_SPECS[name]
    mat = loadmat(os.path.join(RAW_DIR, fname))
    x = np.asarray(mat['features'].todense(), dtype=np.float64)
    x = StandardScaler().fit_transform(x).astype(np.float32)
    y = mat['label'].reshape(-1).astype(np.int64)
    relations = {r: to_csr_tensors(mat[r]) for r in rel_names}
    trn, val, tst = make_split(y, n_skip)
    data = dict(x=torch.from_numpy(x), y=torch.from_numpy(y), relations=relations,
                trn_idx=trn, val_idx=val, tst_idx=tst)
    os.makedirs(PROC_DIR, exist_ok=True)
    torch.save(data, os.path.join(PROC_DIR, f'{name}.pt'))
    describe(name, data)
    return data


def load_dataset(name):
    path = os.path.join(PROC_DIR, f'{name}.pt')
    if not os.path.exists(path):
        if name == 'sffsd':
            from data_sffsd import preprocess
            return preprocess()
        return preprocess_mat(name)
    return torch.load(path, weights_only=False)


def describe(name, data):
    y = data['y']
    n = len(y)
    lab = y[y >= 0]   # S-FFSD marks unlabelled nodes with -1
    print(f'== {name}: {n} nodes, {data["x"].shape[1]} features, fraud {lab.float().mean():.2%} of {len(lab)} labelled')
    for r, (crow, col) in data['relations'].items():
        print(f'   {r}: {len(col)} edges (directed), avg degree {len(col) / n:.1f}')
    print(f'   split trn/val/tst = {len(data["trn_idx"])}/{len(data["val_idx"])}/{len(data["tst_idx"])}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('datasets', nargs='*', default=list(MAT_SPECS))
    for name in ap.parse_args().datasets:
        preprocess_mat(name)
