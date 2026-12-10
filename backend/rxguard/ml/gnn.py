"""Graph neural network severity model (FR-05, model "gnn").

The drug–drug interaction data is a graph: drugs are nodes (described by their Morgan fingerprint)
and each known DDInter pair is an edge typed Major, Moderate or Minor. The model is a two-layer
relational graph network (R-GCN style, mean aggregation per edge type) followed by a small MLP that
reads the two drugs' embeddings and predicts the pair's severity:

    h0      = ReLU(W_in · fingerprint)
    h(l+1)  = ReLU(W_self h(l) + Σ_type mean_{neighbours j by that type} W_type h_j(l))     (2 layers)
    pair    = MLP([h_a * h_b, |h_a − h_b|, h_a + h_b])  →  P(Major), P(Moderate), P(Minor)

No label leakage: each training epoch splits the training edges at random into "message" edges
(the graph the layers see) and "supervision" edges (the ones the loss is computed on), so a pair is
never in the graph while it is being predicted. At evaluation the graph is every training edge and
the predicted pairs are held out. For a brand-new drug (no edges) the model falls back on its
fingerprint, as the other models do.

PyTorch is needed only for training (scripts/compare_models.py). The shipped bundle stores the
model's class probabilities for every pair of known drugs that DDInter lacks, so the API and the
Streamlit app answer from that table without PyTorch.
"""
from __future__ import annotations

import time
from typing import Optional

import numpy as np

CLASSES = ["Major", "Minor", "Moderate"]          # sorted, like sklearn's classes_
INDEX = {c: i for i, c in enumerate(CLASSES)}


def _torch():
    import torch
    return torch


class GNNSeverity:
    """Train on (drug_a, drug_b, label) pairs; predict class probabilities for any drug pairs."""

    # Defaults chosen on the validation pairs only (hidden 128/256, 200–1200 epochs, lr, dropout)
    def __init__(self, hidden: int = 256, layers: int = 2, epochs: int = 800, lr: float = 1e-3,
                 dropout: float = 0.3, message_frac: float = 0.7, seed: int = 42, classes=None):
        self.hidden, self.layers, self.epochs, self.lr = hidden, layers, epochs, lr
        self.dropout, self.message_frac, self.seed = dropout, message_frac, seed
        self.class_list = list(classes) if classes is not None else list(CLASSES)   # severity by default
        self.index = {c: i for i, c in enumerate(self.class_list)}
        self.classes_ = np.array(self.class_list, dtype=object)

    # -- graph helpers ---------------------------------------------------------------------------
    def _edges(self, pairs):
        torch = _torch()
        a = torch.tensor([self.idx[p] for p, _, _ in pairs], dtype=torch.long)
        b = torch.tensor([self.idx[q] for _, q, _ in pairs], dtype=torch.long)
        r = torch.tensor([self.index[l] for _, _, l in pairs], dtype=torch.long)
        return a, b, r

    def _build(self, n_feat: int):
        torch = _torch()
        nn = torch.nn
        torch.manual_seed(self.seed)
        H, R = self.hidden, len(self.class_list)

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.inp = nn.Linear(n_feat, H)
                s.self_w = nn.ModuleList([nn.Linear(H, H) for _ in range(self.layers)])
                s.rel_w = nn.ModuleList([nn.ModuleList([nn.Linear(H, H, bias=False) for _ in range(R)])
                                         for _ in range(self.layers)])
                s.drop = nn.Dropout(self.dropout)
                s.head = nn.Sequential(nn.Linear(3 * H, H), nn.ReLU(), nn.Dropout(self.dropout), nn.Linear(H, R))

            def embed(s, x, src, dst, rel, n):
                h = s.drop(torch.relu(s.inp(x)))
                for l in range(self.layers):
                    out = s.self_w[l](h)
                    for r in range(R):
                        m = rel == r
                        if m.any():
                            msg = s.rel_w[l][r](h[src[m]])
                            agg = torch.zeros(n, H).index_add_(0, dst[m], msg)
                            deg = torch.zeros(n).index_add_(0, dst[m], torch.ones(int(m.sum())))
                            out = out + agg / deg.clamp(min=1).unsqueeze(1)
                    h = s.drop(torch.relu(out))
                return h

            def score(s, h, a, b):
                ha, hb = h[a], h[b]
                return s.head(torch.cat([ha * hb, (ha - hb).abs(), ha + hb], dim=1))

        return Net()

    @staticmethod
    def _undirected(a, b, r):
        torch = _torch()
        return torch.cat([a, b]), torch.cat([b, a]), torch.cat([r, r])

    # -- sklearn-like API ------------------------------------------------------------------------
    def fit(self, pairs: list[tuple[str, str, str]], fps: dict[str, np.ndarray]) -> "GNNSeverity":
        torch = _torch()
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.drugs = sorted(fps)
        self.idx = {d: i for i, d in enumerate(self.drugs)}
        self.x = torch.tensor(np.array([fps[d] for d in self.drugs], dtype=np.float32))
        pairs = [p for p in pairs if p[0] in self.idx and p[1] in self.idx and p[2] in self.index]
        self.graph_pairs = pairs                     # the graph used at prediction time
        a, b, r = self._edges(pairs)
        counts = np.bincount(r.numpy(), minlength=len(self.class_list)).astype(np.float32)
        weight = torch.tensor(len(r) / (len(self.class_list) * np.maximum(counts, 1)))      # balanced
        self.net = self._build(self.x.shape[1])
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=1e-5)
        loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
        n = len(self.drugs)
        t0 = time.perf_counter()
        for _ in range(self.epochs):
            self.net.train()
            msg = torch.tensor(rng.random(len(r)) < self.message_frac)
            sup = ~msg
            src, dst, rel = self._undirected(a[msg], b[msg], r[msg])
            h = self.net.embed(self.x, src, dst, rel, n)
            logits = self.net.score(h, a[sup], b[sup])
            # symmetric: score (b, a) too
            logits = (logits + self.net.score(h, b[sup], a[sup])) / 2
            loss = loss_fn(logits, r[sup])
            opt.zero_grad(); loss.backward(); opt.step()
        self.train_seconds = time.perf_counter() - t0
        return self

    def predict_proba_pairs(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        """Class probabilities (columns = CLASSES) for drug pairs; the graph is every fit pair."""
        torch = _torch()
        self.net.eval()
        a, b, r = self._edges(self.graph_pairs)
        src, dst, rel = self._undirected(a, b, r)
        qa = torch.tensor([self.idx[p] for p, _ in pairs], dtype=torch.long)
        qb = torch.tensor([self.idx[q] for _, q in pairs], dtype=torch.long)
        with torch.no_grad():
            h = self.net.embed(self.x, src, dst, rel, len(self.drugs))
            logits = (self.net.score(h, qa, qb) + self.net.score(h, qb, qa)) / 2
            return torch.softmax(logits, dim=1).numpy()


def gnn_embeddings(model: "GNNSeverity") -> np.ndarray:
    """Final learned vector for every drug (rows in model.drugs order), after message passing on all fit pairs."""
    torch = _torch()
    model.net.eval()
    a, b, r = model._edges(model.graph_pairs)
    src, dst, rel = model._undirected(a, b, r)
    with torch.no_grad():
        return model.net.embed(model.x, src, dst, rel, len(model.drugs)).numpy()


class PrecomputedPredictor:
    """Answers from a stored table of class probabilities (the shipped GNN), with the same decisions
    and interface as MLPredictor: predict, predict_many, knows, metrics, _packed."""

    def __init__(self, bundle: dict):
        from rxguard.normalise.synonyms import name_variants
        self._variants = name_variants
        self.classes = list(bundle["classes"])
        self.major_guard = bundle.get("major_guard")
        self.metrics = bundle.get("metrics", {})
        self.table: dict[str, np.ndarray] = bundle.get("table", {})
        # version 3: a dense drugs x drugs x classes matrix (NaN = pair not predicted, e.g. a known pair)
        self.matrix = bundle.get("matrix")
        self._index = {d: i for i, d in enumerate(bundle["drugs"])}
        self.embeddings = bundle.get("embeddings")                     # learned drug vectors (for explanation)
        self._packed = {d: None for d in bundle["drugs"]}            # drugs it knows

    def _key(self, drug: str) -> Optional[str]:
        return next((v for v in self._variants(drug) if v in self._packed), None)

    def knows(self, drug: str) -> bool:
        return self._key(drug) is not None

    def predict_many(self, pairs):
        from rxguard.ml.train import decide
        out = []
        for a, b in pairs:
            ka, kb = self._key(a), self._key(b)
            if ka is None or kb is None:
                proba = None
            elif self.matrix is not None:
                proba = self.matrix[self._index[ka], self._index[kb]].astype(np.float32)
                proba = None if np.isnan(proba).any() else proba
            else:
                proba = self.table.get("|".join(sorted((ka, kb))))
            if proba is None:
                out.append((None, 0.0))
                continue
            labels, conf = decide(np.asarray(proba, dtype=np.float32)[None, :], self.classes, self.major_guard)
            out.append((None if labels[0] == "Unknown" else str(labels[0]), round(float(conf[0]), 3)))
        return out

    def predict(self, a: str, b: str):
        return self.predict_many([(a, b)])[0]
