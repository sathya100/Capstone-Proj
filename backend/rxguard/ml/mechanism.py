"""Interaction *type* (mechanism), beyond Major / Moderate / Minor.

DrugBank (via TDC) labels 191,798 drug pairs with one of 86 sentence templates such as
"#Drug1 may increase the anticoagulant activities of #Drug2." We group the 86 templates into
10 plain-language categories, train the same two models (XGBoost, GNN) to predict the category for
pairs DrugBank lacks, and keep DrugBank's own sentence for the pairs it has.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

# (key, plain-language name, what it means, body system on the body map or None)
CATEGORIES = [
    ("level_up", "Raises a medicine's level in the blood",
     "One medicine slows the breakdown or removal of the other, so more of it stays in the body — "
     "its effects and side effects can get stronger.", None),
    ("level_down", "Makes a medicine work less well",
     "One medicine lowers the other's level or blocks its effect, so it may not work as well as it should.", None),
    ("bleeding", "Bleeding or clotting",
     "Together they change how the blood clots — usually a higher risk of bleeding.", "blood"),
    ("heart_rhythm", "Heart rhythm",
     "Together they can disturb the heart's rhythm (e.g. QT prolongation, a slow or irregular beat).", "heart"),
    ("blood_pressure", "Blood pressure",
     "Together they can push blood pressure too low (dizziness, fainting) or too high.", "heart"),
    ("drowsiness", "Drowsiness or slowed breathing",
     "Both calm the brain or nerves; together they can cause heavy drowsiness, confusion or slow breathing.",
     "brain"),
    ("nerve_excitation", "Serotonin or nerve over-stimulation",
     "Together they can over-stimulate the brain and nerves (e.g. serotonin syndrome, agitation, seizures).",
     "brain"),
    ("blood_sugar", "Blood sugar",
     "Together they can push blood sugar too low or too high.", None),
    ("kidney_salts", "Kidneys and body salts",
     "Together they can strain the kidneys or upset potassium, sodium or calcium levels.", "kidneys"),
    ("side_effects", "More side effects in general",
     "Together the risk or severity of side effects goes up.", None),
]
KEYS = [c[0] for c in CATEGORIES]
INFO = {c[0]: {"name": c[1], "meaning": c[2], "system": c[3]} for c in CATEGORIES}

_LEVEL_UP = ("metabolism of #drug2 can be decreased", "serum concentration of #drug2 can be increased",
             "decrease the excretion rate", "increase in the absorption", "bioavailability of #drug2 can be increased",
             "active metabolites of #drug2 can be increased", "protein binding")
_LEVEL_DOWN = ("metabolism of #drug2 can be increased", "serum concentration of #drug2 can be decreased",
               "decrease in the absorption", "absorption of #drug2 can be decreased",
               "bioavailability of #drug2 can be decreased", "can be reduced", "increase the excretion rate",
               "therapeutic efficacy of #drug2 can be decreased", "may decrease", "decrease effectiveness")
_GROUPS = [
    ("bleeding", ("anticoagulant", "antiplatelet", "bleeding", "thrombogenic")),
    ("heart_rhythm", ("qtc", "arrhythmogenic", "bradycardic", "av block", "tachycardic", "cardiotoxic",
                      "heart failure")),
    ("blood_pressure", ("hypotensi", "antihypertensive", "hypertensi", "vasoconstrict", "vasopressor", "vasodilat")),
    ("drowsiness", ("cns depressant", "sedative", "respiratory depressant", "analgesic", "anticholinergic",
                    "neuromuscular blocking", "constipating")),
    ("nerve_excitation", ("serotonergic", "neuroexcitatory", "stimulatory", "neurotoxic", "antipsychotic")),
    ("blood_sugar", ("hypoglycemic", "hyperglycemic")),
    ("kidney_salts", ("nephrotoxic", "hypokalemic", "hyperkalemi", "hyponatremic", "hypocalcemic", "hypercalcemic",
                      "fluid retaining")),
]


def category(template: str) -> str:
    """Map one DrugBank sentence template to one of the 10 category keys."""
    t = template.lower()
    if any(k in t for k in _LEVEL_UP):
        return "level_up"
    if any(k in t for k in _LEVEL_DOWN):
        return "level_down"
    for key, words in _GROUPS:
        if any(w in t for w in words):
            return key
    return "side_effects"


def fill(template: str, drug1: str, drug2: str) -> str:
    cap = lambda s: s[:1].upper() + s[1:]
    out = template.replace("#Drug1", drug1).replace("#Drug2", drug2)
    return cap(out)


class MechanismModel:
    """What the app loads: DrugBank's known sentences + the GNN's precomputed top-2 categories for other pairs
    + an XGBoost model on fingerprints (any two drugs with a structure)."""

    def __init__(self, bundle: dict):
        from rxguard.normalise.synonyms import name_variants
        self._variants = name_variants
        self.templates: list[str] = bundle["templates"]
        self.known: dict[str, tuple[int, str, str]] = bundle["known"]          # "a|b" -> (template id, d1, d2)
        self.drugs: list[str] = bundle["drugs"]
        self.index = {d: i for i, d in enumerate(self.drugs)}
        self.top_idx = bundle["gnn_top_idx"]                                   # (n, n, 2) uint8, 255 = none
        self.top_p = bundle["gnn_top_p"]                                       # (n, n, 2) float16
        self.xgb = bundle.get("xgb")
        self.fps = bundle.get("fingerprints", {})
        self.n_bits = bundle.get("n_bits", 1024)
        self.metrics = bundle.get("metrics", {})

    def key(self, drug: str) -> Optional[str]:
        return next((v for v in self._variants(drug) if v in self.index), None)

    def lookup(self, a: str, b: str) -> Optional[dict]:
        ka, kb = self.key(a), self.key(b)
        if ka is None or kb is None:
            return None
        hit = self.known.get("|".join(sorted((ka, kb))))
        if hit is None:
            return None
        tid, d1, d2 = hit
        cat = category(self.templates[tid])
        return {"category": cat, **INFO[cat], "sentence": fill(self.templates[tid], d1, d2), "source": "DrugBank"}

    def gnn(self, a: str, b: str) -> list[tuple[str, float]]:
        ka, kb = self.key(a), self.key(b)
        if ka is None or kb is None:
            return []
        i, j = self.index[ka], self.index[kb]
        return [(KEYS[int(c)], float(p)) for c, p in zip(self.top_idx[i, j], self.top_p[i, j]) if c != 255]

    def xgboost(self, a: str, b: str) -> list[tuple[str, float]]:
        if self.xgb is None:
            return []
        ka, kb = self.key(a), self.key(b)
        if ka not in self.fps or kb not in self.fps:
            return []
        from rxguard.ml.features import pair_features
        fa = np.unpackbits(self.fps[ka])[: self.n_bits]
        fb = np.unpackbits(self.fps[kb])[: self.n_bits]
        proba = self.xgb.predict_proba(pair_features(fa, fb)[None, :])[0]
        order = np.argsort(-proba)[:2]
        return [(str(self.xgb.classes_[k]), float(proba[k])) for k in order]

    def explain(self, a: str, b: str) -> dict:
        """Known sentence if DrugBank has the pair, plus both models' top-2 categories."""
        known = self.lookup(a, b)
        preds = {"gnn": self.gnn(a, b), "xgboost": self.xgboost(a, b)}
        return {"known": known, "predictions": preds}
