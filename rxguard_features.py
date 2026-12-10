"""Extra RxGuard features for the Streamlit app:

* check_list     – check every pair in a list of 3-8 medicines, flag duplicate ingredients
* similar_known  – "why did the AI say this?": known interactions of the most similar drugs
* symptom_check  – which of my medicines could explain a symptom (curated effects + FDA label text)
"""
from __future__ import annotations

import re
from itertools import combinations

import numpy as np

import rxguard_ui as ui
from rxguard.normalise.synonyms import canonical_name, name_variants

SEV_RANK = {"Major": 3, "Moderate": 2, "Minor": 1}


# ---------------------------------------------------------------- medicine list -------------------------------------

def ingredients(pipe, name: str) -> list[str]:
    n = pipe.normaliser.normalise(name)
    return list(n.ingredients) if n.found else []


def check_list(pipe, meds: list[str], patient_id: str, model: str | None) -> dict:
    """Every pair of `meds` for one patient. Returns pair results, duplicate-ingredient warnings and errors."""
    ings = {m: ingredients(pipe, m) for m in meds}
    dupes = []
    for a, b in combinations(meds, 2):
        shared = sorted(set(ings[a]) & set(ings[b]))
        if shared:
            dupes.append((a, b, shared))
    pairs, errors = [], []
    for a, b in combinations(meds, 2):
        if ings[a] and ings[b] and set(ings[a]) == set(ings[b]):
            continue                                  # same medicine twice: reported as a duplicate instead
        try:
            r = pipe.check(a, b, patient_id, explain=False, model=model)
            r["input_pair"] = (a, b)
            pairs.append(r)
        except Exception as e:                        # noqa: BLE001 - shown to the user, never fatal
            errors.append((a, b, getattr(e, "detail", str(e))))
    pairs.sort(key=lambda r: (-(r["risk_score"] if r["risk_score"] is not None else 5.5),
                              -SEV_RANK.get(r["base_severity"], 0)))
    return {"pairs": pairs, "duplicates": dupes, "errors": errors, "ingredients": ings}


def merge_systems(results: list[dict], engine) -> dict[str, dict]:
    """One body map for many pairs: strongest level per organ, vulnerable if any pair says so."""
    rank = {"strong": 2, "possible": 1, None: 0}
    out = {s: {"level": None, "vulnerable": False, "why": [], "src": []} for s in ui.SYSTEMS}
    for r in results:
        for s, v in ui.body_systems(r, engine).items():
            if rank[v["level"]] > rank[out[s]["level"]]:
                out[s]["level"] = v["level"]
            out[s]["vulnerable"] |= v["vulnerable"]
            out[s]["why"] += v["why"]
            out[s]["src"] += [(k, f"{' + '.join(r['drugs'])}: {t}") for k, t in v.get("src", [])]
    return out


# ---------------------------------------------------------------- why did the AI say this ---------------------------

class Similarity:
    """Drug-drug similarity two ways, matching the two models: chemical structure (Tanimoto on the Morgan
    fingerprints XGBoost uses) and shared interaction partners (Jaccard on the DDInter graph the GNN learns from)."""

    def __init__(self, pipe):
        self.pipe = pipe
        self.partners: dict[str, dict[str, str]] = {}
        for a, b, sev in pipe.store.conn.execute("SELECT drug_a, drug_b, severity FROM interactions"):
            self.partners.setdefault(a, {})[b] = sev
            self.partners.setdefault(b, {})[a] = sev
        fp_model = next((m for m in pipe.predictors.values() if hasattr(m, "_fp")), None)
        self.fp_model = fp_model

    def key(self, drug: str) -> str | None:
        return next((v for v in name_variants(drug) if v in self.partners), None)

    def tanimoto(self, a: str, b: str) -> float | None:
        if self.fp_model is None:
            return None
        fa, fb = self.fp_model._fp(a), self.fp_model._fp(b)
        if fa is None or fb is None:
            return None
        inter, union = int(np.sum(fa & fb)), int(np.sum(fa | fb))
        return inter / union if union else 0.0

    def jaccard(self, a: str, b: str) -> float:
        pa, pb = set(self.partners.get(a, {})), set(self.partners.get(b, {}))
        return len(pa & pb) / len(pa | pb) if pa | pb else 0.0

    def similar_known(self, a: str, b: str, k: int = 4) -> dict:
        """Known DDInter pairs (a, x) where x resembles b, and (y, b) where y resembles a."""
        ka, kb = self.key(a), self.key(b)
        rows = []
        for anchor, target, ktarget in ((ka, b, kb), (kb, a, ka)):
            if anchor is None:
                continue
            for x, sev in self.partners.get(anchor, {}).items():
                if x == ktarget:
                    continue
                t = self.tanimoto(x, target)
                j = self.jaccard(x, ktarget) if ktarget else 0.0
                score = max(t or 0.0, j)
                if score >= 0.2:
                    rows.append({"known": anchor, "partner": x, "like": target, "severity": sev,
                                 "structure": t, "partners": j, "score": score})
        rows.sort(key=lambda r: -r["score"])
        top = rows[:k * 2]
        vote: dict[str, float] = {}
        for r in rows[:25]:
            vote[r["severity"]] = vote.get(r["severity"], 0.0) + r["score"]
        total = sum(vote.values()) or 1.0
        return {"rows": top, "vote": {s: v / total for s, v in sorted(vote.items(), key=lambda t: -t[1])},
                "n": len(rows)}


# ---------------------------------------------------------------- symptom check -------------------------------------

SYMPTOMS: dict[str, tuple[str | None, list[str]]] = {
    "Stomach pain, heartburn or nausea": ("stomach", ["abdominal pain", "stomach", "gastrointestinal", "ulcer",
                                                      "dyspepsia", "nausea", "vomiting", "epigastric", "gi bleeding"]),
    "Black stools or vomiting blood": ("stomach", ["gastrointestinal bleeding", "gi bleeding", "black", "tarry",
                                                    "melena", "hematemesis", "bleeding"]),
    "Unusual bleeding or bruising": ("blood", ["bleeding", "bruising", "hemorrhage", "haemorrhage",
                                              "anticoagulant", "platelet"]),
    "Dizziness, drowsiness or confusion": ("brain", ["dizziness", "drowsiness", "somnolence", "sedation",
                                                     "confusion", "cns depression", "impair"]),
    "Racing or irregular heartbeat": ("heart", ["qt", "arrhythmia", "palpitation", "torsade", "tachycardia",
                                               "bradycardia", "heart rate"]),
    "Yellow skin or eyes, dark urine": ("liver", ["hepatotoxicity", "liver", "hepatic", "jaundice", "transaminase"]),
    "Swollen ankles or passing less urine": ("kidneys", ["renal", "kidney", "nephrotoxicity", "edema", "creatinine",
                                                         "fluid retention"]),
    "Muscle pain or weakness": (None, ["myopathy", "rhabdomyolysis", "muscle pain", "myalgia", "muscle weakness"]),
    "Skin rash or itching": (None, ["rash", "pruritus", "itching", "stevens-johnson", "skin reaction", "hives"]),
}
# symptoms that don't map to one organ on the body map: medicines well known to cause them
SYMPTOM_DRUGS = {
    "Muscle pain or weakness": set("atorvastatin simvastatin rosuvastatin pravastatin lovastatin colchicine "
                                   "daptomycin".split()),
    "Skin rash or itching": set("allopurinol lamotrigine amoxicillin sulfamethoxazole carbamazepine terbinafine "
                                "phenytoin".split()),
}
URGENT = {"Black stools or vomiting blood", "Yellow skin or eyes, dark urine"}

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


def _label_hits(pipe, drug: str, words: list[str], limit: int = 2) -> list[tuple[str, str]]:
    retr = getattr(getattr(pipe, "explainer", None), "retriever", None)
    if retr is None or not hasattr(retr, "_by_drug"):
        return []
    idx = next((retr._by_drug[v] for v in name_variants(drug) if v in retr._by_drug), [])
    hits, seen = [], set()
    pats = [re.compile(rf"\b{re.escape(w)}", re.I) for w in words]
    for i in idx:
        psg = retr.passages[i]
        for s in _SENT.split(psg.text):
            n = sum(bool(p.search(s)) for p in pats)
            if n and 40 <= len(s) <= 420 and s not in seen:
                seen.add(s)
                hits.append((n, s.strip(), psg.citation))
    hits.sort(key=lambda t: -t[0])
    return [(s, c) for _, s, c in hits[:limit]]


def symptom_check(pipe, meds: list[str], symptom: str) -> dict:
    system, words = SYMPTOMS[symptom]
    found = []
    for m in meds:
        for ing in ingredients(pipe, m) or [m.lower()]:
            effects = set(ui.drug_effects(ing)[0]) | ui.KNOWN_EFFECTS.get(canonical_name(ing), set())
            known = (system in effects) if system else canonical_name(ing) in SYMPTOM_DRUGS.get(symptom, set())
            hits = _label_hits(pipe, ing, words)
            if known or hits:
                found.append({"med": m, "ingredient": canonical_name(ing), "known": known, "label": hits,
                              "strength": (2 if known else 0) + len(hits)})
    found.sort(key=lambda f: -f["strength"])
    combos = []
    culprits = {f["med"] for f in found if f["known"]}
    for a, b in combinations(meds, 2):
        if a not in culprits and b not in culprits:
            continue
        sev = None
        for ia in ingredients(pipe, a):
            for ib in ingredients(pipe, b):
                s = pipe.store.lookup(ia, ib) if ia != ib else None
                if s and SEV_RANK[s] > SEV_RANK.get(sev, 0):
                    sev = s
        if sev in ("Major", "Moderate"):
            combos.append((a, b, sev))
    combos.sort(key=lambda c: -SEV_RANK[c[2]])
    return {"system": system, "found": found, "combos": combos, "urgent": symptom in URGENT,
            "clear": [m for m in meds if m not in {f["med"] for f in found}]}
