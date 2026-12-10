"""Presentation helpers for the Streamlit app: plain-language factors, body map, risk gauge.

Nothing here changes the score. It only explains a result from the pipeline in plain words and
pictures. Organ highlights come from three sources, each shown for what it is:
  * the FDA label sentences quoted for this pair (rxguard explainer: affected_systems)
  * well-known effects of each medicine on its own (KNOWN_EFFECTS below, a short curated table)
  * the patient's own vulnerabilities, from the rules that fired and their conditions
"""
from __future__ import annotations

import html
import re

SYSTEMS = ["brain", "heart", "liver", "stomach", "kidneys", "blood"]
SYSTEM_LABEL = {"brain": "Brain / nerves", "heart": "Heart", "liver": "Liver", "stomach": "Stomach",
                "kidneys": "Kidneys", "blood": "Blood clotting"}

# Well-known effects of common medicines on their own (curated; generic names as RxGuard uses them).
KNOWN_EFFECTS: dict[str, set[str]] = {}
for systems, drugs in [
    ({"blood"}, "warfarin apixaban rivaroxaban dabigatran edoxaban heparin enoxaparin clopidogrel prasugrel ticagrelor"),
    ({"blood", "stomach", "kidneys"}, "aspirin ibuprofen naproxen diclofenac celecoxib meloxicam ketorolac indomethacin"),
    ({"stomach"}, "prednisone prednisolone methylprednisolone dexamethasone alendronate doxycycline"),
    ({"kidneys"}, "lisinopril enalapril ramipril losartan valsartan furosemide hydrochlorothiazide spironolactone "
                  "lithium gentamicin vancomycin tacrolimus cyclosporine"),
    ({"liver"}, "acetaminophen ketoconazole isoniazid valproic acid"),
    ({"liver", "kidneys"}, "methotrexate"),
    ({"heart", "liver"}, "amiodarone"),
    ({"heart"}, "sotalol dofetilide ciprofloxacin levofloxacin moxifloxacin azithromycin clarithromycin erythromycin "
                "ondansetron haloperidol hydroxychloroquine digoxin verapamil diltiazem metoprolol propranolol atenolol"),
    ({"heart", "brain"}, "citalopram escitalopram methadone quetiapine"),
    ({"brain"}, "alprazolam lorazepam diazepam clonazepam zolpidem gabapentin pregabalin oxycodone hydrocodone "
                "morphine tramadol codeine fentanyl olanzapine diphenhydramine cyclobenzaprine sertraline fluoxetine "
                "paroxetine venlafaxine duloxetine trazodone"),
]:
    for d in drugs.split(" "):
        KNOWN_EFFECTS.setdefault(d.replace("_", " "), set()).update(systems)
KNOWN_EFFECTS["valproic acid"] = {"liver"}
# everyday medicines (cold/flu, antifungal, supplements) people check at home
for systems, drugs in [
    ({"liver"}, "terbinafine itraconazole fluconazole voriconazole atorvastatin simvastatin rosuvastatin"),
    ({"heart"}, "fluconazole pseudoephedrine phenylephrine"),
    ({"brain"}, "dextromethorphan doxylamine chlorpheniramine hydroxyzine promethazine meclizine"),
    ({"stomach"}, "ferrous sulfate ferrous fumarate iron metformin amoxicillin oseltamivir metronidazole potassium chloride"),
    ({"kidneys"}, "metformin allopurinol acyclovir"),
]:
    for d in drugs.split(" "):
        KNOWN_EFFECTS.setdefault(d, set()).update(systems)
KNOWN_EFFECTS["ferrous sulfate"] = {"stomach"}

# What could happen / what to watch for, per body system (plain language)
RISK_TEXT = {
    "blood": ("Higher risk of bleeding.", "Unusual bruising, nosebleeds, bleeding gums, blood in urine or black stools."),
    "heart": ("Can disturb the heart's rhythm.", "Palpitations, a racing or irregular heartbeat, dizziness or fainting."),
    "brain": ("Can cause too much drowsiness or confusion, and in some cases slowed breathing.",
              "Extreme sleepiness, confusion, slow or shallow breathing."),
    "liver": ("Extra strain on the liver.", "Yellow skin or eyes, dark urine, pain under the right ribs."),
    "kidneys": ("Extra strain on the kidneys.", "Passing much less urine, swollen ankles, unusual tiredness."),
    "stomach": ("Stomach irritation or bleeding.", "Stomach pain, black or tarry stools, vomiting blood."),
}

LABEL_SYSTEM = {"blood clotting": "blood", "liver": "liver", "kidneys": "kidneys", "stomach": "stomach",
                "heart": "heart", "brain / nervous system": "brain"}

CONDITION_SYSTEM = {"liver_disease": "liver", "chronic_kidney_disease": "kidneys", "heart_failure": "heart",
                    "hypertension": "heart", "peptic_ulcer": "stomach"}


_SIDER = None


def sider() -> dict:
    """{drug: {system: [MedDRA terms]}} from SIDER 4.1 (side effects on FDA labels); see build_sider_effects.py."""
    global _SIDER
    if _SIDER is None:
        import json
        import os
        from pathlib import Path
        f = Path(os.environ.get("RXGUARD_DATA", "backend/data")) / "sider_effects.json"
        _SIDER = json.loads(f.read_text()) if f.exists() else {}
    return _SIDER


def drug_effects(drug: str) -> tuple[dict[str, list[str]], str]:
    """Organs a drug affects: from SIDER when it has the drug, else the curated drug-class table (fallback)."""
    from rxguard.normalise.synonyms import name_variants
    table = sider()
    for v in name_variants(drug):
        if v in table:
            return table[v], "sider"
    return {s: [] for s in KNOWN_EFFECTS.get(drug, set())}, "table"


def body_systems(result: dict, engine) -> dict[str, dict]:
    """{system: {"level": "strong"|"possible"|None, "vulnerable": bool, "why": [reasons]}}."""
    out = {s: {"level": None, "vulnerable": False, "why": [], "src": []} for s in SYSTEMS}
    a, b = result["drugs"]
    (ea, ka), (eb, kb) = drug_effects(a), drug_effects(b)
    for s in SYSTEMS:
        who = [(d, e, k) for d, e, k in ((a, ea, ka), (b, eb, kb)) if s in e]
        if not who:
            continue
        out[s]["level"] = "strong" if len(who) == 2 else "possible"
        out[s]["why"].append(" and ".join(d for d, *_ in who) + " affect it")
        for d, e, k in who:
            if k == "sider":
                out[s]["src"].append(("sider", f"{d}'s FDA label lists " + ", ".join(t.lower() for t in e[s][:3])))
            else:
                out[s]["src"].append(("table", f"{d}: known drug-class effect (curated)"))
    mech = result.get("interaction_type") or {}
    ms = mech.get("system")
    if ms:
        lvl = "strong" if mech.get("source") == "DrugBank" else "possible"
        if lvl == "strong" or out[ms]["level"] is None:
            out[ms]["level"] = lvl
        out[ms]["why"].append(f"interaction type: {mech.get('name', '').lower()}")
        if mech.get("source") == "DrugBank":
            out[ms]["src"].append(("drugbank", f"DrugBank: {mech.get('sentence', mech.get('name'))}"))
        else:
            out[ms]["src"].append(("ai", f"{mech.get('model', 'AI model')} predicts “{mech.get('name', '').lower()}” "
                                         f"({mech.get('confidence', 0):.0%})"))
    for name in result.get("affected_systems") or []:
        s = LABEL_SYSTEM.get(name)
        if s:
            out[s]["level"] = "strong"
            out[s]["why"].append("named in the FDA label text for this pair")
            out[s]["src"].append(("label", "named in the FDA label text for this pair"))
    # patient vulnerabilities: rules that fired, and conditions that map to an organ
    for line in result["score_breakdown"]:
        if line["rule"] == "kidney":
            out["kidneys"]["vulnerable"] = True
        if line["rule"] in ("liver", "alcohol"):
            out["liver"]["vulnerable"] = True
    from rxguard.patients.fhir import Condition
    for c in result["patient"]["conditions"]:
        for g in engine.groups_for(Condition(display=c, code=None)):
            if g in CONDITION_SYSTEM:
                out[CONDITION_SYSTEM[g]]["vulnerable"] = True
    egfr = result["patient"].get("egfr")
    if egfr is not None and egfr < 60:
        out["kidneys"]["vulnerable"] = True
    return out


def body_svg(systems: dict[str, dict], width: int = 230) -> str:
    """A simple front-view figure with organs coloured by level; amber ring = patient vulnerable."""
    fill = {"strong": "#d92d20", "possible": "#f4a7a0", None: "#e4e9f0"}
    stroke = {"strong": "#a11b12", "possible": "#d97066", None: "#b7c1cd"}

    def organ(s: str, shape: str) -> str:
        st = systems[s]
        ring = ' stroke="#f79009" stroke-width="4"' if st["vulnerable"] else f' stroke="{stroke[st["level"]]}" stroke-width="1.5"'
        title = SYSTEM_LABEL[s] + (": " + "; ".join(st["why"]) if st["why"] else "") + (" · patient already vulnerable" if st["vulnerable"] else "")
        return shape.replace("/>", f' fill="{fill[st["level"]]}"{ring}><title>{html.escape(title)}</title></{shape.split()[0][1:]}>', 1)

    blood = systems["blood"]
    vcol = {"strong": "#d92d20", "possible": "#f08a80", None: "#c9d2dc"}[blood["level"]]
    vwidth = 3.2 if blood["level"] else 1.6
    vring = '<path d="M100 92 L100 300" stroke="#f79009" stroke-width="7" opacity=".45" fill="none"/>' if blood["vulnerable"] else ""
    return f"""
<svg viewBox="0 0 200 430" width="{width}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Body map">
  <g fill="#f5f7fa" stroke="#9aa6b5" stroke-width="1.5">
    <circle cx="100" cy="42" r="30"/>
    <rect x="88" y="70" width="24" height="16" rx="6"/>
    <path d="M58 92 Q100 78 142 92 L150 230 Q100 250 50 230 Z"/>
    <path d="M58 94 L32 200 L44 204 L66 120 Z"/><path d="M142 94 L168 200 L156 204 L134 120 Z"/>
    <path d="M62 230 L72 410 L94 410 L98 250 Z"/><path d="M138 230 L128 410 L106 410 L102 250 Z"/>
  </g>
  {vring}
  <g stroke="{vcol}" stroke-width="{vwidth}" fill="none" stroke-linecap="round">
    <path d="M100 92 L100 300"/><path d="M100 100 L48 196"/><path d="M100 100 L152 196"/>
    <path d="M100 250 L82 405"/><path d="M100 250 L118 405"/>
    <title>{html.escape(SYSTEM_LABEL["blood"] + (": " + "; ".join(blood["why"]) if blood["why"] else ""))}</title>
  </g>
  {organ("brain", '<ellipse cx="100" cy="38" rx="20" ry="15"/>')}
  {organ("heart", '<path d="M108 112 C108 104 120 104 120 112 C120 104 132 104 132 112 C132 124 120 132 120 136 C120 132 108 124 108 112 Z"/>')}
  {organ("liver", '<path d="M62 150 Q90 140 104 152 Q98 172 70 172 Q60 166 62 150 Z"/>')}
  {organ("stomach", '<ellipse cx="122" cy="168" rx="15" ry="12"/>')}
  {organ("kidneys", '<path d="M76 192 a8 13 0 1 0 0.1 0 Z M124 192 a8 13 0 1 0 0.1 0 Z"/>')}
</svg>"""


def body_legend() -> str:
    dot = lambda c, ring=False: (f'<span style="display:inline-block;width:12px;height:12px;border-radius:50%;'
                                 f'background:{"#fff" if ring else c};border:{"3px solid " + c if ring else "1px solid #0002"};'
                                 f'vertical-align:-1px;margin-right:6px"></span>')
    return (f'<div style="font-size:13px;line-height:1.9">{dot("#d92d20")}Strong: both medicines, the FDA label or DrugBank point here<br>'
            f'{dot("#f4a7a0")}Possible: one of the medicines affects this<br>'
            f'{dot("#f79009", ring=True)}This patient is already vulnerable here</div>')


def gauge_html(score: int | None, level: str) -> str:
    if score is None:
        return ('<div style="font-size:30px;font-weight:700;color:#6b5ca5;line-height:1.1">Unknown</div>'
                '<div style="color:#6b5ca5;font-weight:600">consult a pharmacist</div>')
    band = {"Low": "#2f7d57", "Moderate": "#b7791f", "High": "#b42318"}.get(level, "#333")
    def cell(point: int) -> str:   # point = 1..10; filled up to the score, coloured by its band
        color = "#e4e9f0" if point > score else "#2f7d57" if point <= 3 else "#b7791f" if point <= 6 else "#b42318"
        return f'<div style="flex:1;height:14px;border-radius:3px;background:{color}"></div>'
    cells = "".join(cell(i) for i in range(1, 11))
    return (f'<div style="display:flex;align-items:baseline;gap:10px"><span style="font-size:56px;font-weight:800;color:{band};line-height:1">{score}</span>'
            f'<span style="font-size:20px;color:#566676">/10</span><span style="font-size:24px;font-weight:700;color:{band}">{level} risk</span></div>'
            f'<div style="display:flex;gap:3px;margin-top:8px">{cells}</div>'
            f'<div style="display:flex;justify-content:space-between;font-size:12px;color:#566676;margin-top:3px">'
            f'<span>Low 0–3</span><span>Moderate 4–6</span><span>High 7–10</span></div>')


def factor_text(line: dict, result: dict) -> tuple[str, str]:
    """(short title, plain-English explanation) for one score line."""
    p, drugs = result["patient"], result["drugs"]
    r = line["rule"]
    if r == "base_severity":
        src = result["severity_source"]
        lvl = result["base_severity"]
        how = "listed in the DDInter interaction database" if src == "DDInter" else (
            f"predicted by the machine-learning model ({result['severity_confidence']:.0%} confident), because the pair "
            "isn't in the database")
        return (f"The two medicines interact: {lvl}",
                f"{drugs[0].capitalize()} and {drugs[1]} are {how}. This is the starting score for any patient.")
    if r == "age":
        return (f"Age {p['age']}", "People aged 65 and over clear medicines more slowly and feel side effects more.")
    if r == "kidney":
        m = re.search(r"kidney-cleared (.+)$", line["reason"])
        return (f"Weak kidneys (eGFR {p['egfr']:g})",
                f"Kidney function is below normal (eGFR under 60), and {m.group(1) if m else 'one medicine'} leaves the body "
                "through the kidneys, so it can build up.")
    if r == "liver":
        m = re.search(r"\+ (.+)$", line["reason"])
        cause = line["reason"].split(" + ")[0]
        return (f"Liver: {cause}",
                f"{m.group(1).capitalize() if m else 'A medicine'} is processed by the liver, which is already under strain.")
    if r == "alcohol":
        return (f"Alcohol: {p['alcohol_drinks_per_day']:g} drinks a day",
                "Regular drinking together with acetaminophen (Tylenol) raises the risk of liver damage.")
    if r == "condition_caution":
        cond, drug = line["reason"].split(" is a caution for ")
        return (f"Condition: {cond.replace(' (disorder)', '')}",
                f"The label of {drug} warns about using it with this condition.")
    return (line["reason"], "")


def what_could_happen(systems: dict[str, dict]) -> list[tuple[str, str, str, list]]:
    """[(system label, what could happen, what to watch for, sources)]. Evidence from the AI prediction,
    DrugBank or the FDA label comes first, then the drug-effect table (strong before possible)."""
    rank = lambda s: (0 if any(k in ("ai", "drugbank", "label") for k, _ in systems[s]["src"]) else 1,
                      0 if any(k == "sider" for k, _ in systems[s]["src"]) else 1,
                      0 if systems[s]["level"] == "strong" else 1)
    prio = {"stomach": 0, "blood": 1, "kidneys": 2, "heart": 3, "liver": 4, "brain": 5}
    order = sorted([s for s in SYSTEMS if systems[s]["level"]], key=lambda s: (*rank(s), prio[s]))
    return [(SYSTEM_LABEL[s], *RISK_TEXT[s], systems[s].get("src", [])) for s in order[:4]]


SOURCE_CHIP = {"sider": ("📑 SIDER side-effect data", "#fdf2e9", "#9a4a12"),
               "ai": ("🤖 AI prediction", "#eceafa", "#4b3f99"), "drugbank": ("📚 DrugBank", "#e6f4ea", "#1e6b3a"),
               "label": ("📄 FDA label", "#e8f1fb", "#1d4f91"), "table": ("💊 Drug-class effect (curated)", "#f2f4f7", "#475467")}


def source_chips(src: list) -> str:
    seen, out = set(), []
    for kind, text in src:
        if kind in seen:
            continue
        seen.add(kind)
        label, bg, fg = SOURCE_CHIP[kind]
        out.append(f"<span title=\"{text}\" style='background:{bg};color:{fg};border-radius:10px;padding:1px 8px;"
                   f"font-size:12px;margin-right:4px;white-space:nowrap'>{label}</span>")
    return "".join(out)


def happen_html(happen: list) -> str:
    rows = []
    for label, what, watch, src in happen:
        detail = "; ".join(t for _, t in src)
        rows.append(f"<div style='margin:6px 0 10px'><b>{label}:</b> {what} <i>Watch for:</i> {watch}"
                    f"<div style='margin-top:3px'>{source_chips(src)}<span style='color:#667085;font-size:12px'>"
                    f"{detail}</span></div></div>")
    return "<div style='font-size:15px'>" + "".join(rows) + "</div>"
