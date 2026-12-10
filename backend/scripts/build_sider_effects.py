"""Body-system effects per drug from SIDER 4.1 (side effects extracted from FDA drug labels).

    python scripts/build_sider_effects.py side-effects.tsv   # from github.com/dhimmel/SIDER4 (data/side-effects.tsv)

Each MedDRA side-effect term is mapped to one of RxGuard's six body systems by keyword; output is
data/sider_effects.json: {drug name: {system: [up to 4 example terms]}}.
SIDER data are licensed CC BY-NC-SA 4.0 (Kuhn et al., Nucleic Acids Res 2016).
"""
import csv
import json
import re
import sys
from pathlib import Path

# Serious, organ-specific MedDRA terms only (whole-word regex), so a drug lights an organ when its label
# lists a characteristic harm there, not any mild symptom. A system needs >= MIN_TERMS distinct terms.
SYSTEM_TERMS = {
    "stomach": [r"gastrointestinal (haemorrhage|hemorrhage|perforation|ulcer)", r"(gastric|peptic|duodenal) ulcer",
                r"melaena", r"haematemesis", r"upper gastrointestinal haemorrhage", r"gastritis haemorrhagic"],
    "blood": [r"coagulopathy", r"international normalised ratio increased", r"prothrombin time prolonged",
              r"bleeding time prolonged", r"thrombocytopenia", r"haemorrhage", r"hemorrhage", r"haematoma",
              r"ecchymosis", r"epistaxis"],
    "liver": [r"hepatotoxicity", r"hepatic failure", r"hepatitis", r"jaundice", r"hepatocellular injury",
              r"liver injury", r"hepatic necrosis", r"acute hepatic failure"],
    "kidneys": [r"renal failure", r"acute kidney injury", r"nephrotoxicity", r"renal impairment",
                r"kidney function abnormal", r"nephritis interstitial", r"tubulointerstitial nephritis",
                r"renal tubular necrosis", r"azotaemia"],
    "heart": [r"electrocardiogram qt prolonged", r"qt prolonged", r"torsade de pointes", r"ventricular arrhythmia",
              r"ventricular tachycardia", r"bradycardia", r"atrioventricular block", r"cardiac arrest"],
    "brain": [r"somnolence", r"sedation", r"respiratory depression", r"serotonin syndrome",
              r"central nervous system depression", r"depressed level of consciousness", r"drowsiness"],
}
MIN_TERMS = 2
_PATS = {s: [re.compile(rf"\b{p}\b", re.I) for p in ps] for s, ps in SYSTEM_TERMS.items()}


def system_of(term: str):
    t = term.lower()
    if any(p.search(t) for p in _PATS["stomach"]):      # GI bleeding counts as stomach, not general bleeding
        return "stomach"
    for s, pats in _PATS.items():
        if s != "stomach" and any(p.search(t) for p in pats):
            return s
    return None


def main(path: str) -> None:
    out: dict[str, dict[str, list[str]]] = {}
    for r in csv.DictReader(open(path), delimiter="\t"):
        s = system_of(r["side_effect_name"])
        if s:
            terms = out.setdefault(r["drugbank_name"].strip().lower(), {}).setdefault(s, [])
            if r["side_effect_name"] not in terms:
                terms.append(r["side_effect_name"])
    out = {d: {s: t for s, t in sy.items() if len(t) >= MIN_TERMS} for d, sy in out.items()}
    out = {d: sy for d, sy in out.items() if sy}
    dest = Path(__file__).resolve().parents[1] / "data" / "sider_effects.json"
    dest.write_text(json.dumps(out, indent=0, sort_keys=True))
    print(f"{len(out)} drugs with body-system side effects -> {dest}")


if __name__ == "__main__":
    main(sys.argv[1])
