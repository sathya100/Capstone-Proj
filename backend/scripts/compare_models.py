"""Train three severity models and compare them in two scenarios (FR-05, audit Q4/Q7).

    python scripts/compare_models.py                    # xgboost vs gnn
    python scripts/compare_models.py --models rf xgboost kp gnn   # any of: rf, xgboost, hgb, logreg, kp, gnn

Models
  rf        Random Forest on molecular fingerprints
  xgboost   XGBoost on the same fingerprints
  kp        "Known-partner" Random Forest: fingerprints + what is known about each drug's other
            interactions and how similar drugs interact (rxguard/ml/partners.py)
  gnn       Graph neural network: drugs are nodes, known interactions are typed edges; two relational
            message-passing layers, then an MLP on the two drugs' embeddings (rxguard/ml/gnn.py).
            Needs PyTorch to train; the shipped bundle is a table of its predictions.

Scenarios (each model sees exactly the same split within a scenario)
  drug   A new drug: 20% of drugs held out; every test pair has a drug no model trained on.
         The hardest case, and the one in docs/validation_audit.md.
  pair   Known drugs, new pair: 20% of pairs held out at random; both drugs have other pairs in
         training. This is what the app does: it only predicts for drugs the model knows.

In both, 10% (of drugs or pairs) is a validation set used only to tune each model's Major guard, to
reach 93% Major safe recall on validation (--guard-target; the audit's fix: tune above 0.90 so the
test result clears the 0.90 requirement).
Every metric is computed from the label the user sees (guard on, 0.6 confidence floor,
"Unknown — consult a pharmacist" counted as wrong for accuracy and F1 and as safe for Major safe
recall); raw_* metrics use the plain most-likely class. Differences between models come with a
paired 95% bootstrap interval that resamples drugs (rxguard.evaluation.metrics.paired_cluster_bootstrap).

Writes
  data/models/<model>/severity_model.joblib     one bundle per model, refit on every pair, with the
                                                Major guard tuned in the "pair" scenario (how it is used)
  data/models/comparison.json                   full comparison (served by GET /models)
  docs/results/model_comparison.json            a copy for the report
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rxguard.evaluation.metrics import macro_f1, paired_cluster_bootstrap  # noqa: E402
from rxguard.ml.features import DEFAULT_BITS, fingerprints_for  # noqa: E402
from rxguard.ml.partners import KnownPartnerFeatures, kp_matrix, make_kp_model  # noqa: E402
from rxguard.ml.train import CLASSES, Split, build_matrix, decide, drug_split, make_model, tune_major_guard  # noqa: E402
from scripts.train_predictor import load_pairs  # noqa: E402

NAMES = {"rf": "Random Forest", "xgboost": "XGBoost", "kp": "Known-partner RF", "gnn": "Graph neural network",
         "hgb": "Hist. Gradient Boosting", "logreg": "Logistic regression"}
SHOWN = ["Major", "Moderate", "Minor", "Unknown"]
SCENARIOS = {
    "drug": {"title": "A new drug", "rule": "every test pair contains a drug no model trained on"},
    "pair": {"title": "Known drugs, new pair", "rule": "both drugs have other pairs in training; the pair itself is held out"},
}


def accuracy(y_true, y_pred) -> float:
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def safe_recall(y, shown) -> float:
    y, shown = np.asarray(y), np.asarray(shown)
    return float(np.mean(np.isin(shown[y == "Major"], ["Major", "Unknown"])))


def scores(y: np.ndarray, shown: np.ndarray) -> dict:
    """Every metric from what the user sees: three classes, "Unknown" counted as wrong."""
    per = {}
    for c in ("Major", "Moderate", "Minor"):
        tp = int(np.sum((y == c) & (shown == c)))
        pred, true = int(np.sum(shown == c)), int(np.sum(y == c))
        p = tp / pred if pred else 0.0
        r = tp / true if true else 0.0
        per[c] = {"precision": round(p, 4), "recall": round(r, 4),
                  "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0, "support": true}
    confident = shown != "Unknown"
    return {
        "n": int(len(y)), "accuracy": round(accuracy(y, shown), 4), "macro_f1": round(macro_f1(y, shown), 4),
        "per_class": per,
        "major_recall": round(float(np.mean(shown[y == "Major"] == "Major")), 4),
        "major_safe_recall": round(safe_recall(y, shown), 4),
        "coverage": round(float(np.mean(confident)), 4),
        "accuracy_confident": round(accuracy(y[confident], shown[confident]), 4) if confident.any() else None,
    }


def confusion(y_true: np.ndarray, shown: np.ndarray) -> list[list[int]]:
    return [[int(np.sum((y_true == t) & (shown == s))) for s in SHOWN] for t in ("Major", "Moderate", "Minor")]


def pair_split(pairs, test_frac=0.2, val_frac=0.1, seed=42) -> Split:
    """Random split of pairs (known drugs, new pair). Drugs appear on both sides of the split."""
    ps = sorted(pairs)
    random.Random(seed).shuffle(ps)
    n_te, n_va = int(len(ps) * test_frac), int(len(ps) * val_frac)
    return Split(ps[n_va + n_te:], ps[n_te:n_te + n_va], ps[:n_te], set(), set())


def matrices(kind: str, split: Split, fps):
    if kind == "kp":
        kpf = KnownPartnerFeatures(fps, split.train)          # known = training pairs only
        return [kp_matrix(part, fps, kpf) for part in (split.train, split.val, split.test)]
    return [build_matrix(part, fps) for part in (split.train, split.val, split.test)]


def _probas(kind: str, split: Split, fps, seed: int):
    """(classes, val proba, val labels, test proba, test labels, train seconds, ms per 1,000 predictions)."""
    if kind == "gnn":
        from rxguard.ml.gnn import GNNSeverity
        keep = lambda ps: [p for p in ps if p[0] in fps and p[1] in fps and p[2] in CLASSES]
        tr, va, te = keep(split.train), keep(split.val), keep(split.test)
        t0 = time.perf_counter()
        model = GNNSeverity(seed=seed).fit(tr, fps)
        train_s = time.perf_counter() - t0
        pva = model.predict_proba_pairs([(a, b) for a, b, _ in va])
        t0 = time.perf_counter()
        pte = model.predict_proba_pairs([(a, b) for a, b, _ in te])
        pred_ms = (time.perf_counter() - t0) * 1000 / len(te) * 1000
        lab = lambda ps: np.array([l for *_, l in ps], dtype=object)
        return list(model.classes_), pva, lab(va), pte, lab(te), train_s, pred_ms
    (Xtr, ytr), (Xva, yva), (Xte, yte) = matrices(kind, split, fps)
    t0 = time.perf_counter()
    model = (make_kp_model(seed) if kind == "kp" else make_model(kind, seed)).fit(Xtr, ytr)
    train_s = time.perf_counter() - t0
    pva = model.predict_proba(Xva) if len(yva) else None
    t0 = time.perf_counter()
    pte = model.predict_proba(Xte)
    pred_ms = (time.perf_counter() - t0) * 1000 / len(yte) * 1000
    return list(model.classes_), pva, yva, pte, yte, train_s, pred_ms


def fit_one(kind: str, split: Split, fps, target: float, min_conf: float, seed: int) -> dict:
    classes, pva, yva, proba, yte, train_s, pred_ms = _probas(kind, split, fps, seed)
    guard = tune_major_guard(pva, yva, classes, target, min_conf) if len(yva) else None
    labels, conf = decide(proba, classes, guard)
    raw, _ = decide(proba, classes, None)
    shown = labels.copy()
    shown[conf < min_conf] = "Unknown"
    return {"kind": kind, "name": NAMES.get(kind, kind), "guard": guard, "y_true": yte, "shown": shown, "raw": raw,
            "metrics": {**scores(yte, shown), "raw_accuracy": round(accuracy(yte, raw), 4),
                        "raw_macro_f1": round(macro_f1(yte, raw), 4), "confusion": confusion(yte, shown),
                        "train_seconds": round(train_s, 1), "predict_ms_per_1000": round(pred_ms, 1),
                        "major_guard": guard}}


def run_scenario(name: str, split: Split, fps, kinds, target, min_conf, seed, n_boot) -> tuple[dict, dict]:
    if name == "drug":
        clusters = [a if a in split.test_drugs else b for a, b, _ in split.test]
    else:
        clusters = [min(a, b) for a, b, _ in split.test]   # a pair is grouped with its first drug (by name)
    print(f"\n[{SCENARIOS[name]['title']}] train {len(split.train)} / val {len(split.val)} / test {len(split.test)} pairs")
    runs = {}
    for kind in kinds:
        runs[kind] = fit_one(kind, split, fps, target, min_conf, seed)
        m = runs[kind]["metrics"]
        print(f"  {NAMES.get(kind, kind):18s} accuracy {m['raw_accuracy']:.3f}  macro F1 {m['raw_macro_f1']:.3f}  "
              f"| shown: right-when-answering {m['accuracy_confident']}  coverage {m['coverage']:.3f}  "
              f"Major safe {m['major_safe_recall']:.3f}")
    y = runs[kinds[0]]["y_true"]
    metrics = [("raw_accuracy", accuracy, "raw"), ("raw_macro_f1", macro_f1, "raw"),
               ("accuracy", accuracy, "shown"), ("major_safe_recall", safe_recall, "shown")]
    comparisons = []
    for a, b in combinations(kinds, 2):
        entry = {"a": a, "b": b, "what": f"{NAMES.get(b, b)} minus {NAMES.get(a, a)}"}
        for mname, fn, field in metrics:
            res = paired_cluster_bootstrap(y, [runs[b][field]], runs[a][field], clusters, metric=fn, n_boot=n_boot)
            entry[mname] = {"delta": [round(v, 4) for v in res["delta"]], "n_clusters": res["n_clusters"]}
        comparisons.append(entry)
        d = entry["raw_accuracy"]["delta"]
        print(f"  Δ accuracy {NAMES.get(b, b)} − {NAMES.get(a, a)} = {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]")

    from sklearn.dummy import DummyClassifier
    Xtr, ytr = build_matrix(split.train, fps)
    Xte, _ = build_matrix(split.test, fps)
    maj = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr).predict(Xte)
    lr = make_model("logreg", seed).fit(Xtr, ytr).predict(Xte)
    out = {
        "title": SCENARIOS[name]["title"],
        "split": {"train_pairs": len(split.train), "val_pairs": len(split.val), "test_pairs": int(len(y)),
                  "test_drugs": len(split.test_drugs) or None, "rule": SCENARIOS[name]["rule"],
                  "clusters": "held-out drug" if name == "drug" else "first drug of each pair (by name)"},
        "results": {k: {"name": r["name"], **r["metrics"]} for k, r in runs.items()},
        "comparisons": comparisons,
        "agreement": {f"{a}|{b}": round(float(np.mean(runs[a]["shown"] == runs[b]["shown"])), 4)
                      for a, b in combinations(kinds, 2)},
        "baselines": {
            "majority_class": {"name": "Always the most common class", "accuracy": round(accuracy(y, maj), 4),
                               "macro_f1": round(macro_f1(y, maj), 4)},
            "logistic_regression": {"name": "Logistic regression", "accuracy": round(accuracy(y, lr), 4),
                                    "macro_f1": round(macro_f1(y, lr), 4)},
        },
    }
    return out, runs


def gnn_embeddings_for(gnn, used):
    """Learned drug vectors (float16), in `used` order, for the "Inside the AI" page."""
    from rxguard.ml.gnn import gnn_embeddings
    emb = gnn_embeddings(gnn)
    pos = {d: i for i, d in enumerate(gnn.drugs)}
    return np.stack([emb[pos[d]] for d in used]).astype(np.float16)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["xgboost", "gnn"])
    ap.add_argument("--db", default=ROOT / "data" / "interactions.sqlite")
    ap.add_argument("--smiles", default=ROOT / "data" / "smiles.json")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--guard-target", type=float, default=0.93,
                    help="Major safe recall the guard is tuned to reach on validation (same for every model)")
    args = ap.parse_args(argv)

    rules = yaml.safe_load((ROOT / "config" / "rules.yaml").read_text())
    min_conf, target = rules["ml"]["min_confidence"], args.guard_target
    fps = fingerprints_for(json.loads(Path(args.smiles).read_text()), n_bits=DEFAULT_BITS)
    pairs = [p for p in load_pairs(Path(args.db)) if p[0] in fps and p[1] in fps and p[2] in CLASSES]
    print(f"{len(pairs)} pairs over {len(fps)} drugs with structures")

    scen, runs_by = {}, {}
    for name, split in (("drug", drug_split(pairs, seed=args.seed)), ("pair", pair_split(pairs, seed=args.seed))):
        scen[name], runs_by[name] = run_scenario(name, split, fps, args.models, target, min_conf, args.seed, args.n_boot)

    report = {
        "models": args.models, "names": {k: NAMES.get(k, k) for k in args.models},
        "data": {"pairs": len(pairs), "drugs": len(fps), "seed": args.seed},
        "setting": {"min_confidence": min_conf, "major_guard_target": target,
                    "unknown": "counted as wrong for accuracy and F1; counted as safe for Major safe recall"},
        "scenarios": scen,
        "definitions": {
            "raw_accuracy": "share of test pairs where the plain most-likely class equals DDInter's",
            "raw_macro_f1": "mean F1 over Major, Moderate, Minor, plain most-likely class",
            "accuracy_confident": "with the safety layer: accuracy on the pairs that get a confident answer",
            "coverage": "with the safety layer: share of pairs that get a confident answer (not Unknown)",
            "major_recall": "share of true Major pairs shown as Major",
            "major_safe_recall": "share of true Major pairs shown as Major or Unknown, never milder",
            "accuracy": "with the safety layer, every pair, Unknown counted wrong",
        },
        "confusion_axes": {"rows": ["Major", "Moderate", "Minor"], "columns": SHOWN},
        "runs": 1,
    }

    # Ship one bundle per model: refit on every pair; guard from the "pair" scenario (how the app uses it)
    import joblib
    used = sorted({d for p, q, _ in pairs for d in (p, q)})
    for kind in args.models:
        guard = runs_by["pair"][kind]["guard"]
        if kind == "gnn":
            from rxguard.ml.gnn import GNNSeverity
            gnn = GNNSeverity(seed=args.seed).fit(pairs, fps)
            known = {tuple(sorted(p[:2])) for p in pairs}
            todo = [(a, b) for i, a in enumerate(used) for b in used[i + 1:] if (a, b) not in known]
            proba = gnn.predict_proba_pairs(todo)
            idx = {d: i for i, d in enumerate(used)}
            matrix = np.full((len(used), len(used), len(gnn.classes_)), np.nan, dtype=np.float16)
            for (a, b), pr in zip(todo, proba):
                matrix[idx[a], idx[b]] = matrix[idx[b], idx[a]] = pr
            bundle = {"type": "precomputed", "classes": list(gnn.classes_), "major_guard": guard, "drugs": used,
                      "matrix": matrix,
                      "embeddings": gnn_embeddings_for(gnn, used),
                      "version": 3, "metrics": {"model": kind, "name": NAMES[kind],
                                                "test": {s: runs_by[s][kind]["metrics"] for s in runs_by}}}
            out = ROOT / "data" / "models" / kind
            out.mkdir(parents=True, exist_ok=True)
            joblib.dump(bundle, out / "severity_model.joblib", compress=3)
            continue
        if kind == "kp":
            Xall, yall = kp_matrix(pairs, fps, KnownPartnerFeatures(fps, pairs))
            model = make_kp_model(args.seed).fit(Xall, yall)
        else:
            Xall, yall = build_matrix(pairs, fps)
            model = make_model(kind, args.seed).fit(Xall, yall)
        bundle = {"model": model, "classes": list(model.classes_), "major_guard": guard,
                  "fingerprints": {d: np.packbits(fps[d]) for d in used}, "n_bits": DEFAULT_BITS, "version": 2,
                  "metrics": {"model": kind, "name": NAMES.get(kind, kind),
                              "test": {s: runs_by[s][kind]["metrics"] for s in runs_by}}}
        if kind == "kp":
            bundle["type"] = "known_partners"
            bundle["known_pairs"] = pairs
        out = ROOT / "data" / "models" / kind
        out.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, out / "severity_model.joblib", compress=3)
    (ROOT / "data" / "models" / "comparison.json").write_text(json.dumps(report, indent=2))
    docs = ROOT.parent / "docs" / "results" / "model_comparison.json"
    docs.parent.mkdir(parents=True, exist_ok=True)
    docs.write_text(json.dumps(report, indent=2))
    old = ROOT.parent / "docs" / "results" / "model_comparison_rf_vs_xgboost.json"
    if old.exists():
        old.unlink()   # superseded by model_comparison.json
    print(f"\nSaved bundles to data/models/{{{','.join(args.models)}}}/ and {docs.relative_to(ROOT.parent)}")


if __name__ == "__main__":
    main()
