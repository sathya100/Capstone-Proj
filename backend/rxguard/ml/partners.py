"""Known-partner model (FR-05, model 3): fingerprints + what is already known about each drug.

Idea: if drugs that look like A (Tanimoto similarity of fingerprints) have a Major interaction
with B, then A + B is probably Major too. For a pair (A, B) and each direction (A→B, B→A):

  B's profile      share of B's known pairs that are Major / Minor, mean severity, number of pairs
  A's neighbours   among B's known partners X (X ≠ A), the most similar to A: top similarity, the
                   severity of that pair, and similarity-weighted mean / Major share / Minor share
                   over the 5 most similar, plus their mean similarity

The two directions are combined order-free (elementwise max and min), so (A, B) and (B, A) always
get the same features. "Known pairs" are the training pairs when evaluating, and every DDInter pair
when the shipped model is fit and used. The pair itself is never among its own known partners
(X ≠ A), so a training row never sees its own label.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

from rxguard.ml.features import pair_features
from rxguard.ml.train import decide
from rxguard.normalise.synonyms import name_variants

SCORE = {"Minor": 1.0, "Moderate": 2.0, "Major": 3.0}
K = 5
N_SIDE = 10          # features per direction
N_FEATURES = 2 * N_SIDE


class KnownPartnerFeatures:
    def __init__(self, fingerprints: dict[str, np.ndarray], known: Iterable[tuple[str, str, str]]):
        self.drugs = sorted(fingerprints)
        self.index = {d: i for i, d in enumerate(self.drugs)}
        F = np.array([fingerprints[d] for d in self.drugs], dtype=np.float32)
        inter = F @ F.T
        bits = F.sum(1)
        self.sim = inter / (bits[:, None] + bits[None, :] - inter + 1e-9)       # Tanimoto
        self.partners: dict[str, dict[str, float]] = {}
        for a, b, label in known:
            if a in self.index and b in self.index and label in SCORE:
                self.partners.setdefault(a, {})[b] = SCORE[label]
                self.partners.setdefault(b, {})[a] = SCORE[label]

    def _side(self, u: str, s: str) -> list[float]:
        known = {x: v for x, v in self.partners.get(s, {}).items() if x != u}
        if not known:
            return [np.nan, np.nan, np.nan, 0.0] + [np.nan] * 6
        lab = np.fromiter(known.values(), dtype=np.float32)
        profile = [float(np.mean(lab == 3)), float(np.mean(lab == 1)), float(lab.mean()), float(len(lab))]
        if u not in self.index:
            return profile + [np.nan] * 6
        sims = self.sim[self.index[u], [self.index[x] for x in known]]
        top = np.argsort(-sims)[:K]
        w, l = sims[top], lab[top]
        ws = w.sum() + 1e-9
        return profile + [float(sims[top[0]]), float(lab[top[0]]), float((w * l).sum() / ws),
                          float((w * (l == 3)).sum() / ws), float((w * (l == 1)).sum() / ws), float(w.mean())]

    def features(self, a: str, b: str) -> np.ndarray:
        fa, fb = np.array(self._side(a, b)), np.array(self._side(b, a))
        both = np.vstack([fa, fb])
        with np.errstate(all="ignore"):
            hi = np.where(np.isnan(both).all(0), np.nan, np.nanmax(np.where(np.isnan(both), -np.inf, both), 0))
            lo = np.where(np.isnan(both).all(0), np.nan, np.nanmin(np.where(np.isnan(both), np.inf, both), 0))
        return np.concatenate([hi, lo]).astype(np.float32)


def kp_matrix(pairs: list[tuple[str, str, str]], fps: dict[str, np.ndarray],
              kpf: KnownPartnerFeatures) -> tuple[np.ndarray, np.ndarray]:
    """Fingerprint pair vector + known-partner features, and labels."""
    rows, labels = [], []
    for a, b, label in pairs:
        if a not in fps or b not in fps or label not in SCORE:
            continue
        rows.append(np.concatenate([pair_features(fps[a], fps[b]).astype(np.float32), kpf.features(a, b)]))
        labels.append(label)
    if not rows:
        return np.zeros((0, 0), dtype=np.float32), np.array([], dtype=object)
    return np.vstack(rows), np.array(labels, dtype=object)


def make_kp_model(seed: int = 42):
    """Random Forest, as for model 1; it handles the missing (NaN) partner features natively."""
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=300, n_jobs=-1, class_weight="balanced_subsample",
                                  min_samples_leaf=2, random_state=seed)


class KnownPartnerPredictor:
    """Same interface as MLPredictor (predict, predict_many, knows, metrics, _packed)."""

    def __init__(self, bundle: dict[str, Any]):
        self.model = bundle["model"]
        self.classes = list(bundle["classes"])
        self.major_guard = bundle.get("major_guard")
        self.n_bits = bundle["n_bits"]
        self._packed = bundle["fingerprints"]
        self.metrics = bundle.get("metrics", {})
        fps = {d: np.unpackbits(p)[: self.n_bits] for d, p in self._packed.items()}
        self._fps = fps
        self.kpf = KnownPartnerFeatures(fps, bundle["known_pairs"])

    def _key(self, drug: str) -> Optional[str]:
        return next((v for v in name_variants(drug) if v in self._packed), None)

    def knows(self, drug: str) -> bool:
        return self._key(drug) is not None

    def _row(self, a: str, b: str) -> Optional[np.ndarray]:
        ka, kb = self._key(a), self._key(b)
        if ka is None or kb is None:
            return None
        return np.concatenate([pair_features(self._fps[ka], self._fps[kb]).astype(np.float32),
                               self.kpf.features(ka, kb)])

    def predict_many(self, pairs: list[tuple[str, str]]) -> list[tuple[Optional[str], float]]:
        out: list[tuple[Optional[str], float]] = [(None, 0.0)] * len(pairs)
        rows, idx = [], []
        for i, (a, b) in enumerate(pairs):
            r = self._row(a, b)
            if r is not None:
                rows.append(r); idx.append(i)
        if rows:
            labels, conf = decide(self.model.predict_proba(np.vstack(rows)), self.classes, self.major_guard)
            for i, lab, c in zip(idx, labels, conf):
                out[i] = (None if lab == "Unknown" else str(lab), round(float(c), 3))
        return out

    def predict(self, a: str, b: str) -> tuple[Optional[str], float]:
        return self.predict_many([(a, b)])[0]


def load_predictor(path: Path | str):
    """Load any saved severity model bundle with the right predictor class."""
    import joblib
    bundle = joblib.load(path)
    if bundle.get("type") == "known_partners":
        return KnownPartnerPredictor(bundle)
    if bundle.get("type") == "precomputed":
        from rxguard.ml.gnn import PrecomputedPredictor
        return PrecomputedPredictor(bundle)
    from rxguard.ml.predictor import MLPredictor
    return MLPredictor(bundle)
