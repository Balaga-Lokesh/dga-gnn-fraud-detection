"""Decision-tree binning encoding (paper Algorithm 1).

For every attribute a decision tree with at most k leaves is fitted on the
training nodes only; its split values define the bins. Each value is replaced by
a one-hot bin vector, and the one-hots are concatenated to the original
features (as the official code does).

method='dt'       decision-tree bins   (DGA-GNN)
method='quantile' equal-frequency bins (the "w/ equality" ablation)
method='none'     original features only ("w/o encoding" ablation)
"""
import numpy as np
from sklearn.tree import DecisionTreeClassifier


def _dt_splits(col, y, k, min_samples_leaf):
    tree = DecisionTreeClassifier(max_leaf_nodes=k, min_samples_leaf=min_samples_leaf, random_state=0)
    tree.fit(col.reshape(-1, 1), y)
    t = tree.tree_
    return np.unique(t.threshold[t.feature >= 0])


def _quantile_splits(col, k):
    return np.unique(np.quantile(col, np.linspace(0, 1, k + 1)[1:-1]))


def bin_encode(x, y, trn_idx, k, method='dt', min_samples_leaf=0.01, return_splits=False):
    """x: [N, d] numpy, y: [N] numpy, trn_idx: indices used to fit the bins."""
    x = np.asarray(x, dtype=np.float32)
    if method == 'none' or k <= 1:
        return (x, []) if return_splits else x
    y_trn = np.asarray(y)[trn_idx]
    blocks, all_splits = [x], []
    for j in range(x.shape[1]):
        col = x[:, j]
        if method == 'dt':
            splits = _dt_splits(col[trn_idx], y_trn, k, min_samples_leaf)
        elif method == 'quantile':
            splits = _quantile_splits(col[trn_idx], k)
        else:
            raise ValueError(f'unknown binning method {method}')
        all_splits.append(splits)
        if len(splits) == 0:
            continue  # tree found no useful split -> single constant bin, skip
        # sklearn trees send x <= threshold left, so bin = #splits strictly below x
        bin_id = np.searchsorted(splits, col, side='left')
        onehot = np.zeros((len(col), len(splits) + 1), dtype=np.float32)
        onehot[np.arange(len(col)), bin_id] = 1.0
        blocks.append(onehot)
    out = np.concatenate(blocks, axis=1)
    return (out, all_splits) if return_splits else out
