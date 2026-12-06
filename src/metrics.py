import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def best_macro_f1_threshold(y, prob):
    """Threshold on `prob` that maximises macro-F1 (chosen on validation data)."""
    cands = np.unique(np.quantile(prob, np.linspace(0, 1, 201)))
    scores = [f1_score(y, (prob > t).astype(int), average='macro', zero_division=0) for t in cands]
    return float(cands[int(np.argmax(scores))])


def gmean(y, pred):
    tpr = ((pred == 1) & (y == 1)).sum() / max((y == 1).sum(), 1)
    tnr = ((pred == 0) & (y == 0)).sum() / max((y == 0).sum(), 1)
    return float(np.sqrt(tpr * tnr))


def evaluate(prob, y, idx, thr=None):
    p, t = prob[idx], y[idx]
    out = {'auc': roc_auc_score(t, p), 'ap': average_precision_score(t, p)}
    if thr is not None:
        pred = (p > thr).astype(int)
        out.update(macro_f1=f1_score(t, pred, average='macro'), gmean=gmean(t, pred))
    return out
