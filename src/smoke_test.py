"""Quick check that the code runs end-to-end on a tiny random graph (no dataset needed).

    python src/smoke_test.py
"""
import os
import sys

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from binning import bin_encode  # noqa: E402
from data import to_csr_tensors  # noqa: E402
from metrics import best_macro_f1_threshold, evaluate  # noqa: E402
from model import DGAGNN, Graph, weighted_mean  # noqa: E402

rng = np.random.default_rng(0)
N, d = 500, 8
y = (rng.random(N) < 0.1).astype(np.int64)
x = rng.normal(size=(N, d)).astype(np.float32)
x[:, 0] += 2 * y  # make one feature informative
rels = {f'r{i}': to_csr_tensors(sp.random(N, N, density=0.02, random_state=i)) for i in range(2)}

# 1. binning: 8 original columns + one-hot blocks, each row has exactly one 1 per binned attribute
xb, splits = bin_encode(x, y, np.arange(200), k=4, method='dt', return_splits=True)
n_binned = sum(len(s) > 0 for s in splits)
assert xb.shape[0] == N and np.allclose(xb[:, d:].sum(1), n_binned), 'bin one-hot broken'
print('binning ok:', x.shape, '->', xb.shape)

# 2. neighbour gathering matches scipy
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
g = Graph(rels, device)
rows = torch.tensor([0, 5, 17, 499], device=device)
seg, src = g.neighbours('r0', rows)
crow, col = rels['r0']
for i, r in enumerate(rows.tolist()):
    assert sorted(src[seg == i].tolist()) == sorted(col[crow[r]:crow[r + 1]].tolist())
h = torch.randn(N, 3, device=device)
wm = weighted_mean(h[src], seg, len(rows))
ref = torch.stack([h[col[crow[r]:crow[r + 1]].to(device)].mean(0) if crow[r + 1] > crow[r]
                   else torch.zeros(3, device=device) for r in rows.tolist()])
assert torch.allclose(wm, ref, atol=1e-5), 'mean aggregation broken'
print('neighbour aggregation ok')

# 3. model forward/backward + full inference
X = torch.from_numpy(xb).to(device)
Y = torch.from_numpy(y).to(device)
for grouping in ('dynamic', 'static', 'none'):
    m = DGAGNN(X.shape[1], 16, g.names, N, n_head=2, grouping=grouping).to(device)
    opt = torch.optim.Adam(m.parameters(), 1e-2)
    for _ in range(30):
        m.train()
        b = torch.randint(0, N, (64,), device=device)
        loss = F.cross_entropy(m.propagate(m.embed(X), b, g), Y[b])
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    logits, attn = m.predict_all(X, g, return_attn=True)
    assert logits.shape == (N, 2) and torch.allclose(attn.sum(1), torch.ones_like(attn.sum(1)))
    prob = torch.softmax(logits, -1)[:, 1].cpu().numpy()
    thr = best_macro_f1_threshold(y, prob)
    print(f'{grouping:8s} ok  loss {loss.item():.3f}  train-set {evaluate(prob, y, np.arange(N), thr)}')

print('\nALL SMOKE TESTS PASSED on', device)
