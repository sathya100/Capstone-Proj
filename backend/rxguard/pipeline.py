"""FastAPI orchestrator: runs the five fixed steps and returns one JSON report."""
from __future__ import annotations

import os
from dataclasses import asdict
from itertools import product
from pathlib import Path
from typing import Any, Optional

from rxguard.interactions.store import InteractionStore, NoModelPredictor, SeverityPredictor, base_severity
from rxguard.models import SeverityResult
from rxguard.normalise.rxnorm import OFFLINE_ALIASES, RxNormNormaliser
from rxguard.normalise.synonyms import OFFLINE_BRANDS, US_TO_DDINTER, canonical_name
from rxguard.rules.engine import RulesEngine

DISCLAIMER = "Clinical decision support only. Not medical advice."
SEVERITY_RANK = {"Major": 3, "Moderate": 2, "Minor": 1, "None": 0}


class CheckError(Exception):
    def __init__(self, status: int, detail: Any):
        self.status, self.detail = status, detail


class Pipeline:
    def __init__(self, normaliser: RxNormNormaliser, store: InteractionStore, patients,
                 engine: RulesEngine, predictor: Optional[SeverityPredictor] = None, explainer=None,
                 predictors: Optional[dict[str, SeverityPredictor]] = None, primary: Optional[str] = None,
                 comparison: Optional[dict] = None):
        self.normaliser = normaliser
        self.store = store
        self.patients = patients
        self.engine = engine
        # Several severity models can be loaded (FR-05 comparison); one is primary unless a request
        # names another. A single `predictor` keeps the old one-model behaviour.
        self.predictors: dict[str, SeverityPredictor] = dict(predictors or {})
        if predictor is not None and not self.predictors:
            self.predictors["model"] = predictor
        self.primary = primary if primary in self.predictors else next(iter(self.predictors), None)
        self.predictor = self.predictors.get(self.primary) or NoModelPredictor()
        self.comparison = comparison
        self.explainer = explainer

    def suggest_drugs(self, q: str, limit: int = 8) -> list[str]:
        """Autocomplete (FR-01): known brand/generic names and every drug in the interaction store."""
        q = q.strip().lower()
        if not q:
            return []
        names = (set(OFFLINE_ALIASES) | set(OFFLINE_BRANDS) | set(US_TO_DDINTER) | set(self.engine.drugs)
                 | {canonical_name(n) for n in self.store.drug_names(q, 50)})
        starts = sorted(n for n in names if n.startswith(q))
        contains = sorted(n for n in names if q in n and not n.startswith(q))
        return (starts + contains)[:limit]

    def list_patients(self) -> list[dict[str, Any]]:
        return self.patients.list()

    def check(self, drug_a: str, drug_b: str, patient_id: str, explain: bool = True,
              model: Optional[str] = None) -> dict[str, Any]:
        """Full report. With explain=False step 5 is skipped so the score returns fast (NFR-01);
        the UI then fetches the explanation separately from explain(). `model` picks one of the
        loaded severity models for pairs missing from DDInter (default: the primary one)."""
        if model is not None and model not in self.predictors:
            raise CheckError(422, {"error": "unknown_model", "model": model, "available": list(self.predictors)})
        model_used = model or self.primary
        predictor = self.predictors.get(model_used) if model_used else None
        predictor = predictor or NoModelPredictor()
        # 1. Normalise
        na, nb = self.normaliser.normalise(drug_a), self.normaliser.normalise(drug_b)
        unresolved = [{"query": n.query, "suggestions": n.suggestions} for n in (na, nb) if not n.found]
        if unresolved:
            raise CheckError(422, {"error": "unknown_drug_name", "unresolved": unresolved})

        # 2. Base severity — every ingredient pair for combination products; keep the worst
        min_conf = self.engine.rules["ml"]["min_confidence"]
        best: Optional[tuple[str, str, SeverityResult]] = None
        for ia, ib in product(na.ingredients, nb.ingredients):
            if ia == ib:
                continue
            sev = base_severity(self.store, predictor, ia, ib, min_conf)
            if best is None or _worse(sev, best[2]):
                best = (ia, ib, sev)
        if best is None:
            raise CheckError(422, {"error": "same_ingredient", "detail": "Both names map to the same ingredient."})
        ia, ib, sev = best

        # Every loaded model's answer for this pair, so the UI can compare them. For a pair DDInter
        # already lists, the answers are a check against the database ("agrees" / "differs").
        model_predictions = []
        known = sev.source == "DDInter"
        for name, pr in self.predictors.items():
            label, conf = pr.predict(ia, ib)
            shown = label if label is not None and conf >= min_conf else None
            if label is None and conf == 0:
                reason = "trained_on" if known and hasattr(pr, "table") and pr.knows(ia) and pr.knows(ib) else "no_structure"
            else:
                reason = "confident" if shown else "major_not_ruled_out" if label is None else "low_confidence"
            model_predictions.append({"model": name, "name": _model_name(name, pr), "label": label,
                                      "confidence": conf, "shown": shown or "Unknown", "reason": reason,
                                      "used": (not known) and name == model_used,
                                      "agrees": (shown == sev.severity) if known and shown else None})

        # 3. Patient context
        patient = self.patients.get(patient_id)
        if patient is None:
            raise CheckError(404, {"error": "patient_not_found", "patient_id": patient_id})

        # 4. Risk score
        risk = self.engine.score([ia, ib], sev, patient)

        # 5. Explanation (RAG over FDA labels + LLM). Only drug names and severity are passed —
        #    never patient data (NFR-06).
        explanation = self._explain(ia, ib, sev.severity) if explain else _empty_explanation("pending")

        return {
            "drugs": [ia, ib],
            "input_names": [drug_a, drug_b],
            "ingredients": {drug_a: na.ingredients, drug_b: nb.ingredients},
            "base_severity": sev.severity or "Unknown",
            "severity_source": sev.source,
            "severity_confidence": sev.confidence,
            "model_used": model_used if sev.source != "DDInter" else None,
            "model_predictions": model_predictions,
            "risk_score": risk.risk_score,
            "risk_level": risk.risk_level,
            "score_breakdown": [{"reason": l.reason, "points": l.points, "rule": l.rule} for l in risk.breakdown],
            "score_capped": risk.capped,
            "missing_fields": risk.missing_fields,
            "patient": {k: v for k, v in asdict(patient).items() if k != "conditions"}
                       | {"conditions": [c.display for c in patient.conditions]},
            **explanation,
            "disclaimer": DISCLAIMER,
        }


    def explain(self, drug_a: str, drug_b: str) -> dict[str, Any]:
        """Step 5 on its own, for POST /explain. Takes ingredient names as returned by check()."""
        na, nb = self.normaliser.normalise(drug_a), self.normaliser.normalise(drug_b)
        if not (na.found and nb.found):
            raise CheckError(422, {"error": "unknown_drug_name"})
        ia, ib = na.ingredients[0], nb.ingredients[0]
        sev = self.store.lookup(ia, ib)
        return {"drugs": [ia, ib], **self._explain(ia, ib, sev), "disclaimer": DISCLAIMER}

    def _explain(self, a: str, b: str, severity: Optional[str]) -> dict[str, Any]:
        if self.explainer is None:
            return _empty_explanation("explainer not configured")
        try:
            return self.explainer.explain(a, b, severity)
        except Exception as e:  # an explanation failure must never block the score
            return _empty_explanation(f"explainer error: {type(e).__name__}")


def _model_name(key: str, predictor) -> str:
    names = {"gnn": "Graph neural network", "kp": "Known-partner RF", "rf": "Random Forest", "xgboost": "XGBoost",
             "hgb": "Hist. Gradient Boosting", "logreg": "Logistic regression"}
    kind = (getattr(predictor, "metrics", None) or {}).get("model", key)
    return names.get(key) or names.get(kind) or key


def _empty_explanation(status: str) -> dict[str, Any]:
    return {"mechanism": None, "affected_systems": [], "monitoring": [], "citations": [],
            "explanation": {"status": status, "sentences": [], "passages": []}}


def _worse(a: SeverityResult, b: SeverityResult) -> bool:
    """Unknown ranks just below Major, so it is never hidden behind a known Moderate/Minor (NFR-03)."""
    ra = 2.5 if a.severity is None else SEVERITY_RANK[a.severity]
    rb = 2.5 if b.severity is None else SEVERITY_RANK[b.severity]
    return ra > rb


def build_default_pipeline() -> Pipeline:
    from rxguard.patients.fhir import FhirPatientSource, FilePatientSource

    root = Path(__file__).resolve().parents[1]
    data = Path(os.getenv("RXGUARD_DATA", root / "data"))
    store = InteractionStore(os.getenv("RXGUARD_DB", data / "interactions.sqlite"))
    fhir_url = os.getenv("RXGUARD_FHIR_URL")
    patients = FhirPatientSource(fhir_url) if fhir_url else FilePatientSource(data / "patients")
    normaliser = RxNormNormaliser(cache_path=data / "cache" / "rxnorm.json",
                                  offline=os.getenv("RXGUARD_OFFLINE") == "1",
                                  known_names=store.all_names())

    # Step 2 fallback: trained severity models (FR-05). scripts/compare_models.py writes one folder per
    # model (rules.yaml ml.models); scripts/train_predictor.py writes a single severity_model.joblib.
    engine = RulesEngine.from_config()
    ml_cfg = engine.rules.get("ml", {})
    predictors: dict[str, SeverityPredictor] = {}
    comparison = None
    from rxguard.ml.partners import load_predictor
    models_dir = data / "models"
    for name in ml_cfg.get("models", []):
        path = models_dir / name / "severity_model.joblib"
        if path.exists():
            predictors[name] = load_predictor(path)
    single = Path(os.getenv("RXGUARD_MODEL", models_dir / "severity_model.joblib"))
    if not predictors and single.exists():
        predictors["model"] = load_predictor(single)
    if (models_dir / "comparison.json").exists():
        import json
        comparison = json.loads((models_dir / "comparison.json").read_text())

    # Step 5: RAG explainer over FDA label passages (FR-11–13)
    from rxguard.explain.explainer import build_explainer
    explainer = build_explainer(data)

    return Pipeline(normaliser, store, patients, engine, explainer=explainer, predictors=predictors,
                    primary=ml_cfg.get("primary"), comparison=comparison)
