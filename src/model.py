"""DGA-GNN model (Duan et al., AAAI-24), written in plain PyTorch.

Structure follows the official implementation (github.com/AtwoodDuan/DGA-GNN):
  emb MLP -> per relation r: {all neighbours (+self), group-0 neighbours, group-1 neighbours}
  -> attention over the 3R messages (inter-group aggregation) -> MLP head (2 logits).

Neighbour groups come from a buffer `group_prob` holding each node's fraud
probability from previous epochs (feedback dynamic grouping):
  group 0 (benign): p <= z,   group 1 (fraud): p > z.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Graph:
    """Multi-relation graph stored as one CSR (crow, col) per relation."""

    def __init__(self, relations, device):
        self.names = list(relations)
        self.csr = {r: (crow.to(device), col.to(device)) for r, (crow, col) in relations.items()}
        self.num_nodes = len(next(iter(self.csr.values()))[0]) - 1
        self.degree = sum(crow[1:] - crow[:-1] for crow, _ in self.csr.values())

    def neighbours(self, rel, rows):
        """Return (seg, src): edge i links batch position seg[i] to node src[i]."""
        crow, col = self.csr[rel]
        start = crow[rows]
        cnt = crow[rows + 1] - start
        seg = torch.repeat_interleave(torch.arange(len(rows), device=rows.device), cnt)
        first = torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt)
        offs = torch.arange(len(seg), device=rows.device) - first
        return seg, col[start[seg] + offs]

    def chunks(self, rows, max_edges=1_000_000):
        """Split `rows` so each chunk touches at most ~max_edges edges (for inference)."""
        deg = self.degree[rows]
        csum = torch.cumsum(deg, 0)
        cut = torch.div(csum, max_edges, rounding_mode='floor')
        for c in torch.unique(cut):
            yield rows[cut == c]


def weighted_mean(h_src, seg, n, w=None):
    """Mean of neighbour features per target; w masks neighbours (group membership)."""
    if w is None:
        w = torch.ones(len(seg), device=h_src.device)
    num = torch.zeros(n, h_src.shape[1], device=h_src.device).index_add_(0, seg, h_src * w[:, None])
    den = torch.zeros(n, device=h_src.device).index_add_(0, seg, w)
    return num / (den[:, None] + 1e-8)


class IntraConv(nn.Module):
    """GraphSAGE-mean style conv: ReLU(W_self h_v + W_neigh mean(h_u)) -> BatchNorm.
    Eq. (2)-(3) when add_self (concat + linear == sum of two linears), Eq. (4)-(5) otherwise."""

    def __init__(self, dim, add_self):
        super().__init__()
        self.add_self = add_self
        self.fc_self = nn.Linear(dim, dim, bias=False) if add_self else None
        self.fc_neigh = nn.Linear(dim, dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(dim))
        self.norm = nn.BatchNorm1d(dim)
        nn.init.xavier_uniform_(self.fc_neigh.weight, gain=nn.init.calculate_gain('relu'))

    def forward(self, h_self, h_neigh):
        out = self.fc_neigh(h_neigh) + self.bias
        if self.add_self:
            out = out + self.fc_self(h_self)
        return self.norm(F.relu(out))


class DGAGNN(nn.Module):
    def __init__(self, in_dim, hidden, rel_names, num_nodes, p=0.3, n_head=1, z=0.05, grouping='dynamic'):
        super().__init__()
        assert grouping in ('dynamic', 'static', 'none')
        self.rel_names = list(rel_names)
        self.hidden, self.n_head, self.z, self.grouping = hidden, n_head, z, grouping

        layers, d = [], in_dim
        for _ in range(2):
            layers += [nn.Dropout(p), nn.Linear(d, hidden), nn.BatchNorm1d(hidden), nn.ReLU()]
            d = hidden
        self.emb = nn.Sequential(*layers)

        groups = ['all'] + (['gp0', 'gp1'] if grouping != 'none' else [])
        self.convs = nn.ModuleDict({
            r: nn.ModuleDict({g: IntraConv(hidden, add_self=(g == 'all')) for g in groups})
            for r in self.rel_names
        })

        # inter-group attention (official: dot product of two tanh projections, multi-head)
        self.W_f = nn.Sequential(nn.Linear(hidden, hidden * n_head), nn.Tanh())
        self.W_x = nn.Sequential(nn.Linear(hidden, hidden * n_head), nn.Tanh())
        self.head = nn.Sequential(nn.Linear(n_head * hidden, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, 2))

        # feedback grouping buffer: fraud probability per node (starts at 1, as in official code)
        self.register_buffer('group_prob', torch.ones(num_nodes))
        # static grouping: -1 unknown, 0/1 known training labels
        self.register_buffer('static_label', -torch.ones(num_nodes))
        self._reset()

    def _reset(self):
        gain = nn.init.calculate_gain('relu')
        for m in [*self.emb, *self.W_f, *self.W_x, *self.head]:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight, gain=gain)
                nn.init.zeros_(m.bias)

    def group_masks(self, src):
        if self.grouping == 'dynamic':
            p = self.group_prob[src]
            return (p <= self.z).float(), (p > self.z).float()
        lab = self.static_label[src]
        return (lab == 0).float(), (lab == 1).float()

    def embed(self, x):
        return self.emb(x)

    def propagate(self, h, rows, graph, return_attn=False):
        """h: embeddings of all nodes; rows: target node ids. Returns logits [B, 2]."""
        B, h_self = len(rows), h[rows]
        msgs = []
        for r in self.rel_names:
            seg, src = graph.neighbours(r, rows)
            h_src = h[src]
            conv = self.convs[r]
            msgs.append(conv['all'](h_self, weighted_mean(h_src, seg, B)))
            if self.grouping != 'none':
                m0, m1 = self.group_masks(src)
                msgs.append(conv['gp0'](h_self, weighted_mean(h_src, seg, B, m0)))
                msgs.append(conv['gp1'](h_self, weighted_mean(h_src, seg, B, m1)))
        H = torch.stack(msgs, 1)                                            # [B, S, hid]
        S = H.shape[1]
        keys = self.W_f(H).view(B, S, self.n_head, self.hidden)             # [B, S, heads, hid]
        query = self.W_x(h_self).view(B, 1, self.n_head, self.hidden)       # [B, 1, heads, hid]
        attn = torch.softmax((keys * query).sum(-1), dim=1)                 # [B, S, heads]  Eq. (7)
        out = torch.einsum('bsk,bsd->bkd', attn, H).reshape(B, -1)          # Eq. (6)
        logits = self.head(out)
        return (logits, attn) if return_attn else logits

    @torch.no_grad()
    def predict_all(self, x, graph, return_attn=False):
        """Full-neighbour inference for every node (eval mode expected)."""
        h = self.embed(x)
        rows = torch.arange(graph.num_nodes, device=x.device)
        outs, attns = [], []
        for chunk in graph.chunks(rows):
            o = self.propagate(h, chunk, graph, return_attn)
            if return_attn:
                o, a = o
                attns.append(a)
            outs.append(o)
        logits = torch.cat(outs)
        return (logits, torch.cat(attns)) if return_attn else logits
