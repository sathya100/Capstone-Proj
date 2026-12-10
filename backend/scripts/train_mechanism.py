"""Train and evaluate the interaction-TYPE models (beyond Major / Moderate / Minor).

    python scripts/train_mechanism.py <tdc_drugbank_ddi.csv> <drugbank_id_to_name.csv> [--epochs 300]

Data: TDC "DDI DrugBank" — 191,798 drug pairs, each labelled with one of 86 DrugBank sentence templates,
grouped into 10 plain-language categories (rxguard/ml/mechanism.py). Split: random pairs 70/10/20
(known drugs, new pair — how the app uses it). Models: majority baseline, XGBoost on summed Morgan
fingerprints, GNN (same R-GCN as the severity model, one relation per category).
Writes data/models/mechanism/mechanism_model.joblib and docs/results/mechanism_results.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rxguard.ml.features import DEFAULT_BITS, fingerprints_for, pair_features  # noqa: E402
from rxguard.ml.mechanism import INFO, KEYS, category  # noqa: E402
from rxguard.ml.train import make_model  # noqa: E402


def load(tdc_csv: str, names_csv: str):
    csv.field_size_limit(10_000_000)
    names = {r["drugbank_id"]: r["name"].strip().lower() for r in csv.DictReader(open(names_csv))}
    templates, tindex, smiles, pairs, known = [], {}, {}, {}, {}
    for r in csv.DictReader(open(tdc_csv)):
        a, b = names.get(r["Drug1_ID"]), names.get(r["Drug2_ID"])
        if not a or not b or a == b:
            continue
        smiles.setdefault(a, r["Drug1"]); smiles.setdefault(b, r["Drug2"])
        t = r["Interaction_Type"]
        if t not in tindex:
            tindex[t] = len(templates); templates.append(t)
        key = tuple(sorted((a, b)))
        if key in pairs:
            continue
        pairs[key] = category(t)
        known["|".join(key)] = (tindex[t], a, b)          # a = #Drug1, b = #Drug2 (direction kept)
    return templates, smiles, [(a, b, c) for (a, b), c in pairs.items()], known


def scores(y, pred, top2=None) -> dict:
    from sklearn.metrics import f1_score
    out = {"accuracy": float(np.mean(y == pred)),
           "macro_f1": float(f1_score(y, pred, labels=KEYS, average="macro", zero_division=0)),
           "per_class_f1": dict(zip(KEYS, map(float, f1_score(y, pred, labels=KEYS, average=None, zero_division=0))))}
    if top2 is not None:
        out["top2_accuracy"] = float(np.mean([t in s for t, s in zip(y, top2)]))
    return out


def topk(proba, classes, k=2):
    order = np.argsort(-proba, axis=1)[:, :k]
    return [[classes[j] for j in row] for row in order]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tdc_csv"); ap.add_argument("names_csv")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--xgb-trees", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args(argv)

    templates, smiles, pairs, known = load(args.tdc_csv, args.names_csv)
    fps = fingerprints_for(smiles, n_bits=DEFAULT_BITS)
    pairs = [p for p in pairs if p[0] in fps and p[1] in fps]
    print(f"{len(pairs)} pairs over {len(fps)} drugs, {len(templates)} templates -> {len(KEYS)} categories")

    ps = sorted(pairs); random.Random(args.seed).shuffle(ps)
    n_te, n_va = int(len(ps) * 0.2), int(len(ps) * 0.1)
    test, val, train = ps[:n_te], ps[n_te:n_te + n_va], ps[n_te + n_va:]
    y = np.array([c for *_, c in test], dtype=object)

    results = {}
    maj = max(KEYS, key=lambda k: sum(1 for *_, c in train if c == k))
    results["majority"] = scores(y, np.array([maj] * len(y), dtype=object))
    print("majority", results["majority"]["accuracy"])

    # XGBoost
    X = lambda part: np.vstack([pair_features(fps[a], fps[b]) for a, b, _ in part])
    t0 = time.perf_counter()
    xgb = make_model("xgboost", args.seed)
    xgb.model.set_params(n_estimators=args.xgb_trees, tree_method="hist", max_bin=4)
    xgb.fit(X(train), np.array([c for *_, c in train], dtype=object))
    px = xgb.predict_proba(X(test)); cx = list(xgb.classes_)
    pred_x = np.array([cx[i] for i in px.argmax(1)], dtype=object)
    results["xgboost"] = scores(y, pred_x, topk(px, cx)); results["xgboost"]["train_s"] = time.perf_counter() - t0
    print("xgboost", {k: round(v, 3) for k, v in results["xgboost"].items() if not isinstance(v, dict)})

    # GNN
    from rxguard.ml.gnn import GNNSeverity
    t0 = time.perf_counter()
    gnn = GNNSeverity(seed=args.seed, epochs=args.epochs, classes=KEYS).fit(train, fps)
    pg = gnn.predict_proba_pairs([(a, b) for a, b, _ in test])
    pred_g = np.array([KEYS[i] for i in pg.argmax(1)], dtype=object)
    results["gnn"] = scores(y, pred_g, topk(pg, KEYS)); results["gnn"]["train_s"] = time.perf_counter() - t0
    print("gnn", {k: round(v, 3) for k, v in results["gnn"].items() if not isinstance(v, dict)})

    # paired bootstrap on accuracy (GNN - XGBoost)
    rng = np.random.default_rng(args.seed)
    cg, cx_ = (pred_g == y).astype(float), (pred_x == y).astype(float)
    diffs = [float(np.mean(cg[i] - cx_[i])) for i in (rng.integers(0, len(y), len(y)) for _ in range(args.n_boot))]
    results["delta_gnn_minus_xgboost"] = {"accuracy": float(cg.mean() - cx_.mean()),
                                          "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}
    print("delta", results["delta_gnn_minus_xgboost"])

    # confusion (GNN) for the report
    from sklearn.metrics import confusion_matrix
    results["gnn_confusion"] = {"labels": KEYS, "matrix": confusion_matrix(y, pred_g, labels=KEYS).tolist()}

    # Ship: DrugBank's known sentences, the GNN's top-2 for every drug pair, and the XGBoost model
    drugs = sorted(fps)
    idx = {d: i for i, d in enumerate(drugs)}
    n = len(drugs)
    top_idx = np.full((n, n, 2), 255, dtype=np.uint8)
    top_p = np.zeros((n, n, 2), dtype=np.float16)
    allp = [(drugs[i], drugs[j]) for i in range(n) for j in range(i + 1, n)]
    for s in range(0, len(allp), 200_000):
        chunk = allp[s:s + 200_000]
        pr = gnn.predict_proba_pairs(chunk)
        order = np.argsort(-pr, axis=1)[:, :2]
        for (a, b), o, row in zip(chunk, order, pr):
            i, j = idx[a], idx[b]
            top_idx[i, j] = top_idx[j, i] = o
            top_p[i, j] = top_p[j, i] = row[o]
    metrics = {"data": {"pairs": len(pairs), "drugs": n, "templates": len(templates), "categories": KEYS,
                        "split": "random pairs 70/10/20", "test_pairs": len(y)},
               "results": results, "names": {k: INFO[k]["name"] for k in KEYS}}
    bundle = {"type": "mechanism", "templates": templates, "known": known, "drugs": drugs,
              "gnn_top_idx": top_idx, "gnn_top_p": top_p, "xgb": xgb,
              "fingerprints": {d: np.packbits(fps[d]) for d in drugs}, "n_bits": DEFAULT_BITS, "metrics": metrics}
    import joblib
    out = ROOT / "data" / "models" / "mechanism"
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out / "mechanism_model.joblib", compress=3)
    (out / "mechanism_results.json").write_text(json.dumps(metrics, indent=2))
    docs = ROOT.parent / "docs" / "results" / "mechanism_results.json"
    docs.parent.mkdir(parents=True, exist_ok=True)
    docs.write_text(json.dumps(metrics, indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
