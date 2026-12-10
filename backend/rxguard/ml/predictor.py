"""Runtime severity predictor (FR-05): plugs into the `predictor` hook of the pipeline.

Loads the bundle written by scripts/train_predictor.py. It only answers for drugs whose
fingerprint is in the bundle; anything else is (None, 0.0), which the pipeline turns into
"Unknown — consult a pharmacist" (NFR-03). The confidence floor itself is applied by
interactions.store.base_severity using rules.yaml (ml.min_confidence).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np

from rxguard.ml.features import pair_features
from rxguard.ml.train import decide
from rxguard.normalise.synonyms import name_variants


class MLPredictor:
    def __init__(self, bundle: dict[str, Any]):
        self.model = bundle["model"]
        self.classes = list(bundle["classes"])
        self.major_guard = bundle.get("major_guard")
        self.n_bits = bundle["n_bits"]
        self._packed = bundle["fingerprints"]
        self.metrics = bundle.get("metrics", {})

    @classmethod
    def load(cls, path: Path | str) -> "MLPredictor":
        import joblib
        return cls(joblib.load(path))

    def save(self, path: Path | str) -> None:  # convenience for tests
        import joblib
        joblib.dump({"model": self.model, "classes": self.classes, "major_guard": self.major_guard,
                     "n_bits": self.n_bits, "fingerprints": self._packed, "metrics": self.metrics,
                     "version": 1}, path)

    def _key(self, drug: str) -> Optional[str]:
        """Fingerprints are keyed by the store's (DDInter) spelling; accept the RxNorm one too."""
        return next((v for v in name_variants(drug) if v in self._packed), None)

    def knows(self, drug: str) -> bool:
        return self._key(drug) is not None

    def _fp(self, drug: str) -> Optional[np.ndarray]:
        k = self._key(drug)
        return None if k is None else np.unpackbits(self._packed[k])[: self.n_bits]

    def predict_many(self, pairs: list[tuple[str, str]]) -> list[tuple[Optional[str], float]]:
        """Batch version of predict() (same decisions), for exporting predictions."""
        out: list[tuple[Optional[str], float]] = [(None, 0.0)] * len(pairs)
        rows, idx = [], []
        for i, (a, b) in enumerate(pairs):
            fa, fb = self._fp(a), self._fp(b)
            if fa is not None and fb is not None:
                rows.append(pair_features(fa, fb)); idx.append(i)
        if rows:
            labels, conf = decide(self.model.predict_proba(np.vstack(rows)), self.classes, self.major_guard)
            for i, lab, c in zip(idx, labels, conf):
                out[i] = (None if lab == "Unknown" else str(lab), round(float(c), 3))
        return out

    def predict(self, a: str, b: str) -> tuple[Optional[str], float]:
        fa, fb = self._fp(a), self._fp(b)
        if fa is None or fb is None:
            return None, 0.0
        proba = self.model.predict_proba(pair_features(fa, fb)[None, :])
        labels, conf = decide(proba, self.classes, self.major_guard)
        if labels[0] == "Unknown":   # cannot rule out Major -> "Unknown — consult a pharmacist"
            return None, round(float(conf[0]), 3)
        return str(labels[0]), round(float(conf[0]), 3)
