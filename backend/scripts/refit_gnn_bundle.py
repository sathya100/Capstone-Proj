"""Refit the shipped GNN on every DDInter pair and store its learned drug vectors (embeddings) with the
prediction table. Same data, seed and settings as compare_models.py's final refit; keeps guard and metrics.

    python scripts/refit_gnn_bundle.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from compare_models import gnn_embeddings_for, load_pairs  # noqa: E402
from rxguard.ml.features import DEFAULT_BITS, fingerprints_for  # noqa: E402
from rxguard.ml.gnn import CLASSES, GNNSeverity  # noqa: E402

path = ROOT / "data" / "models" / "gnn" / "severity_model.joblib"
bundle = joblib.load(path)
fps = fingerprints_for(json.loads((ROOT / "data" / "smiles.json").read_text()), n_bits=DEFAULT_BITS)
pairs = [p for p in load_pairs(ROOT / "data" / "interactions.sqlite") if p[0] in fps and p[1] in fps and p[2] in CLASSES]
used = sorted({d for p, q, _ in pairs for d in (p, q)})
assert used == bundle["drugs"], "drug list changed - rerun compare_models.py instead"
gnn = GNNSeverity(seed=42).fit(pairs, fps)
known = {tuple(sorted(p[:2])) for p in pairs}
todo = [(a, b) for i, a in enumerate(used) for b in used[i + 1:] if (a, b) not in known]
proba = gnn.predict_proba_pairs(todo)
idx = {d: i for i, d in enumerate(used)}
matrix = np.full((len(used), len(used), len(gnn.classes_)), np.nan, dtype=np.float16)
for (a, b), pr in zip(todo, proba):
    matrix[idx[a], idx[b]] = matrix[idx[b], idx[a]] = pr
bundle["matrix"] = matrix
bundle["embeddings"] = gnn_embeddings_for(gnn, used)
joblib.dump(bundle, path, compress=3)
print("saved", path, bundle["embeddings"].shape)
