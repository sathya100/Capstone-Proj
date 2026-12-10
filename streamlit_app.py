"""RxGuard — Streamlit app.

    pip install -r requirements.txt
    streamlit run streamlit_app.py          # http://localhost:8501

Runs the same five-step pipeline as the FastAPI backend (backend/rxguard), in-process:
names (RxNorm) -> severity (DDInter, or an ML model for pairs DDInter lacks) -> patient record
(FHIR / Synthea) -> rules (0-10 score) -> explanation quoted from FDA labels.
Clinical decision support only. Not medical advice. Synthetic patients only.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(ROOT))
os.environ.setdefault("RXGUARD_OFFLINE", "1")              # works without internet (cached names)
os.environ.setdefault("RXGUARD_DATA", str(BACKEND / "data"))

from rxguard.normalise.synonyms import OFFLINE_BRANDS, canonical_name  # noqa: E402
from rxguard.pipeline import CheckError, build_default_pipeline  # noqa: E402
import rxguard_ui as ui  # noqa: E402
import rxguard_features as F  # noqa: E402
import rxguard_inside as IN  # noqa: E402

st.set_page_config(page_title="RxGuard", page_icon="💊", layout="wide")
st.markdown("""<style>
.block-container{padding-top:1.6rem}
.factor{border:1px solid #d3dbe3;border-radius:10px;padding:10px 14px;margin-bottom:8px;background:#fff}
.factor b{font-size:15px}.factor .pts{float:right;font-weight:800;font-size:18px}
.factor p{margin:4px 0 0;color:#475467;font-size:14px}
.badge{display:inline-block;padding:3px 10px;border-radius:999px;font-size:13px;font-weight:600}
.pcard{background:#f5f7fa;border-radius:10px;padding:10px 12px;font-size:14px;line-height:1.6}
</style>""", unsafe_allow_html=True)

MODEL_NAMES = {"gnn": "Graph neural network (GNN)", "xgboost": "XGBoost", "rf": "Random Forest", "kp": "Known-partner RF"}
model_names = MODEL_NAMES
EXAMPLES = {
    "Same drugs, different patients — Tylenol + Warfarin": ("Tylenol", "Warfarin", "P-1042", "P-2210"),
    "Brand names, real database — Aspirin + Coumadin": ("Aspirin", "Coumadin", "P-1042", None),
    "A patient with weak kidneys — Advil + Zestril": ("Advil", "Zestril", "P-3301", None),
    "Explained from FDA labels — Coumadin + Plavix": ("Coumadin", "Plavix", "S-008e3c68", None),
    "Not in the database, ML predicts — Tylenol + Eliquis": ("Tylenol", "Eliquis", "P-1042", None),
}


@st.cache_resource(show_spinner="Loading data and models…")
def pipeline():
    return build_default_pipeline()


@st.cache_data
def comparison() -> dict | None:
    path = Path(os.environ["RXGUARD_DATA"]) / "models" / "comparison.json"
    return json.loads(path.read_text()) if path.exists() else None


p = pipeline()
patients = p.patients.list(limit=10_000)
patient_ids = [x["patient_id"] for x in patients]
patient_info = {x["patient_id"]: x for x in patients}


@st.cache_data
def medicine_options() -> list[str]:
    """Every drug in the dataset (US names) plus common brand names."""
    generic = sorted({canonical_name(n) for n in p.store.all_names()})
    brands = sorted(k.title() for k in OFFLINE_BRANDS if k not in generic)
    return brands + generic


def show_med(name: str) -> str:
    key = name.lower()
    if key in OFFLINE_BRANDS:
        return f"{name} ({' + '.join(OFFLINE_BRANDS[key])})"
    return name[:1].upper() + name[1:]


def as_option(name: str) -> str | None:
    """The list entry for a medicine name, whatever its case ("Warfarin" -> "warfarin")."""
    return next((o for o in medicine_options() if o.lower() == name.lower()), None)


def clean(c: str) -> str:
    return c.replace(" (disorder)", "").replace(" (finding)", "")


def describe(pid: str) -> str:
    x = patient_info.get(pid, {"patient_id": pid, "age": None, "conditions": []})
    conds = [clean(c) for c in x.get("conditions", [])]
    more = f" +{len(conds) - 2} more" if len(conds) > 2 else ""
    return f"{pid} · age {x.get('age')}" + (f" · {', '.join(conds[:2])}{more}" if conds else " · no conditions")


@st.cache_data
def patient_record(pid: str) -> dict:
    c = p.patients.get(pid)
    return {"age": c.age, "conditions": [clean(x.display) for x in c.conditions], "egfr": c.egfr, "alt": c.alt,
            "alcohol": c.alcohol_drinks_per_day}


def patient_card(pid: str) -> str:
    r = patient_record(pid)
    egfr = "—" if r["egfr"] is None else f"{r['egfr']:.0f}" + (" <b style='color:#b42318'>(low)</b>" if r["egfr"] < 60 else " (normal)")
    alt = "—" if r["alt"] is None else f"{r['alt']:.0f} U/L" + (" <b style='color:#b42318'>(high)</b>" if r["alt"] > 120 else "")
    alc = "—" if r["alcohol"] is None else f"{r['alcohol']:g} a day"
    conds = ", ".join(r["conditions"][:5]) + (f" +{len(r['conditions']) - 5} more" if len(r["conditions"]) > 5 else "") or "none"
    return (f"<div class='pcard'><b>Age</b> {r['age']} &nbsp;·&nbsp; <b>Kidney (eGFR)</b> {egfr} &nbsp;·&nbsp; "
            f"<b>Liver (ALT)</b> {alt} &nbsp;·&nbsp; <b>Alcohol</b> {alc}<br><b>Conditions</b> {conds}</div>")


def load_example():
    ex = EXAMPLES.get(st.session_state.get("example"))
    if not ex:
        return
    a, b, p1, p2 = ex
    st.session_state.update(med_a=as_option(a), med_b=as_option(b), patient_a=p1, compare=p2 is not None, ran=True)
    if p2:
        st.session_state["patient_b"] = p2


# ---- sidebar ---------------------------------------------------------------------------------------
with st.sidebar:
    st.title("💊 RxGuard")
    st.caption("Patient-specific drug interaction risk, with every point explained.")
    st.markdown(f"**{p.store.count():,}** known drug pairs (DDInter)  \n"
                f"**{len(medicine_options()):,}** medicines and brands  \n"
                f"**{len(p.explainer.retriever.drugs()) if p.explainer else 0}** drugs with FDA label text  \n"
                f"**{len(patients)}** synthetic patients  \n"
                f"**{len(p.predictors)}** ML models: " + ", ".join(MODEL_NAMES.get(k, k) for k in p.predictors))
    st.divider()
    st.caption("Clinical decision support only. Not medical advice. Synthetic patients only — no real patient data.")

st.title("💊 Is this drug combination risky for *this* patient?")
st.caption("Pick two medicines, a patient and a model. RxGuard gives a 0–10 risk score, shows which parts of the body are "
           "at risk, and explains every point in plain language.")

tab_check, tab_list, tab_symptom, tab_inside, tab_models, tab_about = st.tabs(
    ["🔎 Check risk", "💊 My medicine list", "🤒 I have a symptom", "🔬 Inside the AI", "📊 Model comparison",
     "ℹ️ How it works"])


@st.cache_resource(show_spinner=False)
def similarity() -> F.Similarity:
    return F.Similarity(p)


@st.cache_resource(show_spinner=False)
def mechanism_model():
    import joblib
    from rxguard.ml.mechanism import MechanismModel
    path = Path(os.environ["RXGUARD_DATA"]) / "models" / "mechanism" / "mechanism_model.joblib"
    return MechanismModel(joblib.load(path)) if path.exists() else None


def mechanism_for(r: dict) -> dict | None:
    """Interaction type for a result: DrugBank's sentence if known, else the selected model's top guess."""
    mm = mechanism_model()
    if mm is None:
        return None
    from rxguard.ml.mechanism import INFO
    a, b = r["drugs"]
    ex = mm.explain(a, b)
    chosen = r.get("model_used") or p.primary
    preds = ex["predictions"].get(chosen) or ex["predictions"].get("gnn") or ex["predictions"].get("xgboost") or []
    if ex["known"]:
        top = dict(ex["known"])
    elif preds:
        cat, conf = preds[0]
        top = {"category": cat, **INFO[cat], "source": "predicted", "confidence": conf,
               "model": MODEL_NAMES.get(chosen, chosen)}
    else:
        return {"none": True, "predictions": ex["predictions"]}
    top["predictions"] = ex["predictions"]
    return top


def mechanism_panel(m: dict | None) -> str:
    if not m:
        return ""
    from rxguard.ml.mechanism import INFO
    if m.get("none"):
        return ("<div style='border:1px dashed #c8d1db;border-radius:10px;padding:9px 12px;margin:6px 0;font-size:14px;"
                "color:#566676'>🧬 <b>Type of interaction:</b> not in DrugBank, and the models have no structure or graph "
                "data for one of these medicines.</div>")
    if m["source"] == "DrugBank":
        head = (f"<span class='badge' style='background:#e6f4ea;color:#1e6b3a'>DrugBank</span> "
                f"<b>{m['name']}</b><div style='margin-top:4px'>“{m['sentence']}”</div>")
    else:
        alt = ""
        preds = m["predictions"]
        rows = []
        for key, lst in preds.items():
            if lst:
                guesses = " · ".join(f"{INFO[c]['name']} {pr:.0%}" for c, pr in lst)
                rows.append(f"<div style='color:#566676;font-size:13px'>{MODEL_NAMES.get(key, key)}: {guesses}</div>")
        alt = "".join(rows)
        head = (f"<span class='badge' style='background:#eceafa;color:#4b3f99'>AI prediction · {m['model']}</span> "
                f"<b>{m['name']}</b> ({m['confidence']:.0%})"
                + (" <span style='color:#b54708'>— low confidence, treat as a guess</span>" if m["confidence"] < 0.4 else "")
                + alt)
    return (f"<div style='border:1px solid #e3e8ee;border-radius:10px;padding:10px 12px;margin:6px 0;font-size:14px;"
            f"background:#fbfcfe'><div style='font-weight:600;margin-bottom:4px'>🧬 What kind of interaction is it?</div>"
            f"{head}<div style='color:#475467;margin-top:6px'>{m['meaning']}</div></div>")


SEV_COLOR = {"Major": "#b42318", "Moderate": "#b54708", "Minor": "#1e6b3a", "Unknown": "#566676"}


def why_ai(r: dict) -> None:
    """Explain a predicted severity by analogy: the known interactions of the most similar drugs."""
    a, b = r["drugs"]
    sim = similarity().similar_known(a, b)
    used = next((m for m in r["model_predictions"] if m["used"]), None)
    st.markdown(f"The models never saw **{a} + {b}**. They learned from pairs that look like it. These are the "
                "closest known interactions in DDInter, found by **chemical structure** (what XGBoost reads) and "
                "**shared interaction partners** (what the GNN reads):")
    if not sim["rows"]:
        st.write("No sufficiently similar known pairs were found, so the models have little to go on here.")
        return
    bars = "".join(
        f"<div style='display:flex;align-items:center;gap:8px;margin:2px 0'><span style='width:80px'>{sev}</span>"
        f"<div style='background:{SEV_COLOR[sev]};height:12px;width:{max(4, int(v * 260))}px;border-radius:4px'></div>"
        f"<span>{v:.0%}</span></div>" for sev, v in sim["vote"].items())
    st.markdown(f"<div style='font-size:14px;margin:6px 0 10px'><b>What similar pairs say</b>"
                f" (weighted by similarity, {min(sim['n'], 25)} pairs){bars}</div>", unsafe_allow_html=True)
    st.dataframe(pd.DataFrame([{
        "Known pair": f"{canonical_name(x['known'])} + {canonical_name(x['partner'])}",
        "DDInter says": x["severity"],
        "Stands in for": canonical_name(x["like"]),
        "Structure match": "—" if x["structure"] is None else f"{x['structure']:.0%}",
        "Shared partners": f"{x['partners']:.0%}",
    } for x in sim["rows"]]), hide_index=True, use_container_width=True)
    if used and used["label"]:
        top = next(iter(sim["vote"]))
        agree = "agrees with" if top == used["label"] else "differs from"
        st.caption(f"The similar pairs mostly say **{top}**, which {agree} the model's answer (**{used['label']}**). "
                   "This is a sanity check, not the model's exact internal reasoning.")


# ---- check tab -------------------------------------------------------------------------------------
def model_panel(r: dict) -> str:
    """Both AI models' answers for this pair. Unknown pair: which one made the result.
    Known pair: does each model agree with the database (a live accuracy check)."""
    known = r["severity_source"] == "DDInter"
    rows = []
    for m in r["model_predictions"]:
        name = MODEL_NAMES.get(m["model"], m["name"])
        if m["reason"] == "trained_on":
            ans, note, col = "—", "learned this pair in training", "#566676"
        elif m["reason"] == "no_structure":
            ans, note, col = "—", "no chemical structure for one drug", "#566676"
        else:
            ans = f"{m['label'] or 'Major?'} · {m['confidence']:.0%}"
            if m["reason"] != "confident":
                note, col = ("not sure enough → says Unknown" if m["reason"] == "low_confidence"
                             else "can't rule out Major → says Unknown"), "#a15c00"
            elif known:
                note, col = (("✓ agrees with database", "#1e6b3a") if m["agrees"]
                             else (f"✗ database says {r['base_severity']}", "#b3261e"))
            else:
                note, col = ("✓ used for this result" if m["used"] else "other model"), ("#1e6b3a" if m["used"] else "#566676")
        bold = "font-weight:700;" if m["used"] else ""
        rows.append(f"<tr><td style='padding:3px 10px 3px 0;{bold}'>{name}</td>"
                    f"<td style='padding:3px 10px 3px 0;{bold}'>{ans}</td>"
                    f"<td style='padding:3px 0;color:{col}'>{note}</td></tr>")
    head = ("Score uses the database. The AI models' predictions, shown as a check:" if known
            else "This pair isn't in the database, so an AI model predicts it:")
    return (f"<div style='background:#f6f8fa;border:1px solid #e3e8ee;border-radius:10px;padding:10px 12px;"
            f"margin:6px 0 4px;font-size:14px'><div style='font-weight:600;margin-bottom:4px'>🤖 {head}</div>"
            f"<table style='border-collapse:collapse;width:100%'>{''.join(rows)}</table></div>")


def render_result(r: dict, compact: bool = False) -> None:
    if "interaction_type" not in r:
        r["interaction_type"] = mechanism_for(r)
    systems = ui.body_systems(r, p.engine)
    with st.container(border=True):
        names = " + ".join(r["drugs"])
        st.markdown(f"<div style='color:#566676;font-size:14px'>{describe(r['patient']['patient_id'])}</div>"
                    f"<div style='font-size:24px;font-weight:700;margin:2px 0 6px'>{names}</div>", unsafe_allow_html=True)
        if r["severity_source"] == "DDInter":
            badge = f"<span class='badge' style='background:#e6f4ea;color:#1e6b3a'>Known interaction · DDInter database: {r['base_severity']}</span>"
        elif r["severity_source"] == "predicted":
            badge = (f"<span class='badge' style='background:#eceafa;color:#4b3f99'>Not in database · predicted by "
                     f"{MODEL_NAMES.get(r['model_used'], r['model_used'])}: {r['base_severity']} ({r['severity_confidence']:.0%} confident)</span>")
        else:
            badge = "<span class='badge' style='background:#eceafa;color:#4b3f99'>Not in database · model not confident enough</span>"
        st.markdown(badge, unsafe_allow_html=True)
        st.markdown(ui.gauge_html(r["risk_score"], r["risk_level"]), unsafe_allow_html=True)
        st.markdown(model_panel(r), unsafe_allow_html=True)
        st.markdown(mechanism_panel(r.get("interaction_type")), unsafe_allow_html=True)
        st.write("")

        def factors() -> None:
            st.markdown("**What raises the risk**")
            for line in r["score_breakdown"]:
                title, text = ui.factor_text(line, r)
                st.markdown(f"<div class='factor'><span class='pts'>+{line['points']}</span><b>{title}</b><p>{text}</p></div>",
                            unsafe_allow_html=True)
            if r["risk_score"] is None:
                used = next((m for m in r["model_predictions"] if m["used"]), None)
                if used and used["reason"] == "no_structure":
                    why = ("the AI models have no chemical structure for one of these medicines, so they can't "
                           "make a prediction")
                elif used and used["reason"] == "low_confidence":
                    why = "the AI model isn't confident enough to give an answer"
                else:
                    why = "the AI model can't rule out a serious interaction"
                st.info(f"This pair isn't in the interaction database and {why}. RxGuard gives no score, so "
                        "check with a pharmacist.")
            missing = [{"egfr": "kidney test (eGFR)", "alt": "liver test (ALT)", "alcohol_drinks_per_day": "alcohol use",
                        "age": "age"}.get(m, m) for m in r["missing_fields"] if not m.startswith("drug_flags:")]
            if missing:
                st.caption("Not in this patient's record, so not scored: " + ", ".join(missing) + ".")

        def body(width: int) -> None:
            st.markdown("**Body systems at risk**")
            st.markdown(ui.body_svg(systems, width=width), unsafe_allow_html=True)

        if compact:      # half-width card: stack factors, then a smaller body map with its legend beside it
            factors()
            bcol, lcol = st.columns([1, 1])
            with bcol:
                body(150)
            with lcol:
                st.write("")
                st.markdown(ui.body_legend(), unsafe_allow_html=True)
        else:
            body_col, why_col = st.columns([1, 1.5])
            with body_col:
                body(230)
                st.markdown(ui.body_legend(), unsafe_allow_html=True)
            with why_col:
                factors()
                happen = ui.what_could_happen(systems)
                if happen:
                    st.markdown("**What could happen**")
                    st.markdown(ui.happen_html(happen), unsafe_allow_html=True)
                st.caption("Don't stop a prescribed medicine without talking to your doctor.")


def render_details(r: dict) -> None:
    with st.expander("📄 Evidence from the FDA labels"):
        try:
            ex = p.explain(*r["drugs"])
        except CheckError:
            ex = {"explanation": {"status": "none"}}
        info = ex.get("explanation", {})
        if info.get("status") != "ok":
            st.write("There's no FDA label text in this app that describes this pair, so nothing is quoted rather than "
                     "inventing an explanation.")
        else:
            for s in info["sentences"]:
                st.markdown(f"> {s['text']} " + "".join(f"[{n}]" for n in s["sources"]))
            for src in info["sources"]:
                st.caption(f"[{src['n']}] {src['citation']}")
    if r["severity_source"] != "DDInter" and r["model_predictions"]:
        with st.expander("🧠 Why did the AI predict this? (similar known interactions)", expanded=False):
            why_ai(r)
    with st.expander("⚙️ How RxGuard decided (step by step)"):
        names_step = "; ".join(f"{q} → {' + '.join(ing)}" for q, ing in r["ingredients"].items())
        st.markdown(f"1. **Names** (RxNorm): {names_step}")
        if r["severity_source"] == "DDInter":
            st.markdown(f"2. **Severity**: found in the DDInter database — **{r['base_severity']}**.")
        else:
            st.markdown("2. **Severity**: not in DDInter, so the machine-learning models were asked:")
            st.dataframe(pd.DataFrame([{
                "Model": MODEL_NAMES.get(m["model"], m["model"]) + (" ← used" if m["used"] else ""),
                "Answer": m["shown"], "Confidence": f"{m['confidence']:.0%}" if m["confidence"] else "—",
                "Why": {"confident": "confident enough (≥ 60%)", "low_confidence": "under 60% confident",
                        "major_not_ruled_out": "can't rule out Major", "no_structure": "no molecular structure"}[m["reason"]],
            } for m in r["model_predictions"]]), hide_index=True, use_container_width=True)
        st.markdown("3. **Patient record** (FHIR): age, conditions, kidney and liver tests, alcohol.")
        st.markdown(f"4. **Rules**: {len(r['score_breakdown'])} line(s) add up to "
                    f"{'**' + str(r['risk_score']) + '/10**' if r['risk_score'] is not None else 'no score'}.")
        st.markdown("5. **Explanation**: FDA label sentences that name both drugs, each with its source.")


with tab_check:
    left, right = st.columns([1, 2.2], gap="large")
    options = medicine_options()
    with left:
        with st.container(border=True):
            st.markdown("**1 · Medicines**")
            st.selectbox("First medicine", options, index=None, key="med_a", placeholder="Search, e.g. Tylenol",
                         format_func=show_med)
            st.selectbox("Second medicine", options, index=None, key="med_b", placeholder="Search, e.g. Warfarin",
                         format_func=show_med)
            st.markdown("**2 · Patient**")
            pa = st.selectbox("Patient", patient_ids, key="patient_a", format_func=describe, label_visibility="collapsed")
            st.markdown(patient_card(pa), unsafe_allow_html=True)
            compare = st.toggle("Compare with a second patient", key="compare")
            pb = st.selectbox("Second patient", patient_ids, key="patient_b", format_func=describe) if compare else None
            st.markdown("**3 · Model** <span style='color:#566676;font-size:13px'>(used when the pair isn't in the database)</span>",
                        unsafe_allow_html=True)
            model_keys = list(p.predictors)
            model = st.radio("Model", model_keys, key="model", horizontal=True, label_visibility="collapsed",
                             index=model_keys.index(p.primary) if p.primary in model_keys else 0,
                             format_func=lambda k: MODEL_NAMES.get(k, k))
            st.caption("If the pair is already in the database, the score comes from the database and both "
                       "models are shown as a check. To see a model make the prediction, load the "
                       "\"Tylenol + Eliquis\" example.")
            if st.button("Check risk", type="primary", use_container_width=True):
                st.session_state["ran"] = True
        st.selectbox("Or load an example", list(EXAMPLES), index=None, key="example", on_change=load_example,
                     placeholder="Choose an example…")

    with right:
        a, b = st.session_state.get("med_a"), st.session_state.get("med_b")
        if not (st.session_state.get("ran") and a and b):
            st.info("👈 Choose two medicines and a patient, then press **Check risk** — or load an example.")
        else:
            pids = [pa] + ([pb] if compare and pb else [])
            try:
                results = [p.check(a, b, pid, explain=False, model=model) for pid in pids]
                # explanation fields feed the body map
                ex = p.explain(*results[0]["drugs"])
                for r in results:
                    r["affected_systems"] = ex.get("affected_systems", [])
            except CheckError as e:
                d = e.detail if isinstance(e.detail, dict) else {}
                st.error("Both are the same active ingredient — choose two different medicines."
                         if d.get("error") == "same_ingredient" else f"The check failed: {e.detail}")
                results = []
            if len(results) == 2 and None not in (results[0]["risk_score"], results[1]["risk_score"]):
                r1, r2 = results
                diff = r1["risk_score"] - r2["risk_score"]
                if diff:
                    hi, lo = (r1, r2) if diff > 0 else (r2, r1)
                    extra = [ui.factor_text(l, hi)[0] for l in hi["score_breakdown"]
                             if l["reason"] not in {m["reason"] for m in lo["score_breakdown"]}]
                    st.success(f"Same medicines, different risk: **{hi['patient']['patient_id']}** scores {abs(diff)} "
                               f"points higher than **{lo['patient']['patient_id']}** because of: " + "; ".join(extra) + ".")
            if len(results) == 1:
                render_result(results[0])
                render_details(results[0])
            elif results:
                cols = st.columns(2)
                for col, r in zip(cols, results):
                    with col:
                        render_result(r, compact=True)
                render_details(results[0])



def pair_row(r: dict) -> str:
    a, b = r["input_pair"]
    score = r["risk_score"]
    col = "#566676" if score is None else ("#b42318" if score >= 7 else "#b54708" if score >= 4 else "#1e6b3a")
    if "interaction_type" not in r:
        r["interaction_type"] = mechanism_for(r)
    m = r["interaction_type"]
    mech = "" if not m or m.get("none") else f" · <b>{m['name']}</b>" + (" (DrugBank)" if m["source"] == "DrugBank" else " (AI)")
    src = "database" if r["severity_source"] == "DDInter" else ("AI prediction" if r["severity_source"] == "predicted"
                                                                 else "unknown")
    return (f"<div style='display:flex;align-items:center;gap:12px;border:1px solid #e3e8ee;border-radius:10px;"
            f"padding:8px 12px;margin-bottom:6px;background:#fff'>"
            f"<div style='font-size:22px;font-weight:800;color:{col};width:52px;text-align:center'>"
            f"{'?' if score is None else score}</div>"
            f"<div style='flex:1'><b>{show_med(a)} + {show_med(b)}</b><br><span style='color:#566676;font-size:13px'>"
            f"{r['base_severity']} interaction · from {src}{mech}</span></div></div>")


def load_list_example() -> None:
    st.session_state["list_meds"] = [o for o in (as_option(n) for n in
                                     ["Tylenol", "Dayquil", "Coumadin", "Advil", "Lamisil"]) if o]
    st.session_state["list_ran"] = True


def load_symptom_example() -> None:
    st.session_state["sym_meds"] = [o for o in (as_option(n) for n in ["Advil", "Coumadin", "Lamisil", "Zyrtec"]) if o]
    st.session_state["sym_symptom"] = "Unusual bleeding or bruising"
    st.session_state["sym_ran"] = True


with tab_list:
    st.markdown("#### Check everything you take, all at once")
    st.caption("Add 3–8 medicines (prescriptions, cold & flu medicines, supplements). RxGuard checks every pair "
               "for the chosen patient and points out the ones to ask a pharmacist about.")
    lc, rc = st.columns([1, 2.2], gap="large")
    with lc:
        with st.container(border=True):
            meds = st.multiselect("Medicines", options, key="list_meds", max_selections=8, format_func=show_med,
                                  placeholder="Search and add, e.g. Advil, DayQuil, Lamisil")
            lp = st.selectbox("Patient", patient_ids, key="list_patient", format_func=describe)
            st.markdown(patient_card(lp), unsafe_allow_html=True)
            lm = st.radio("Model for pairs not in the database", list(p.predictors), key="list_model",
                          horizontal=True, format_func=lambda k: MODEL_NAMES.get(k, k))
            go = st.button("Check my list", type="primary", use_container_width=True)
        st.button("Load an example list", use_container_width=True, on_click=load_list_example)
        if go:
            st.session_state["list_ran"] = True
    with rc:
        if not (st.session_state.get("list_ran") and len(meds) >= 2):
            st.info("👈 Add at least two medicines, then press **Check my list**.")
        else:
            with st.spinner("Checking every pair…"):
                res = F.check_list(p, meds, lp, lm)
            pairs = res["pairs"]
            n_hi = sum(1 for r in pairs if (r["risk_score"] or 0) >= 7)
            n_mid = sum(1 for r in pairs if r["risk_score"] is not None and 4 <= r["risk_score"] < 7)
            n_unk = sum(1 for r in pairs if r["risk_score"] is None)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Pairs checked", len(pairs))
            c2.metric("High risk (7–10)", n_hi)
            c3.metric("Moderate (4–6)", n_mid)
            c4.metric("No score — ask", n_unk)
            for a, b, shared in res["duplicates"]:
                st.error(f"⚠️ **{show_med(a)}** and **{show_med(b)}** both contain **{', '.join(shared)}**. "
                         "Taking both can double the dose — check the labels or ask a pharmacist.")
            for a, b, err in res["errors"]:
                st.warning(f"Couldn't check {show_med(a)} + {show_med(b)}: {err}")
            if pairs:
                worst = pairs[0]
                bcol, lcol = st.columns([1, 1.6])
                with bcol:
                    st.markdown("**Body systems at risk (all medicines together)**")
                    systems = F.merge_systems(pairs, p.engine)
                    st.markdown(ui.body_svg(systems, width=210), unsafe_allow_html=True)
                    st.markdown(ui.body_legend(), unsafe_allow_html=True)
                with lcol:
                    st.markdown("**Every pair, riskiest first**")
                    st.markdown("".join(pair_row(r) for r in pairs), unsafe_allow_html=True)
                happen = ui.what_could_happen(systems)
                if happen:
                    st.markdown("**What to watch for**")
                    st.markdown(ui.happen_html(happen), unsafe_allow_html=True)
                st.markdown(f"**Riskiest pair: {show_med(worst['input_pair'][0])} + {show_med(worst['input_pair'][1])}**")
                render_result(worst)
                render_details(worst)
                st.caption("Don't stop a prescribed medicine without talking to your doctor or pharmacist.")


with tab_symptom:
    st.markdown("#### Got a new symptom? See which of your medicines could explain it")
    st.caption("For example: stomach pain a few days after starting a flu medicine on top of your regular ones. "
               "RxGuard looks at each medicine's known effects and the official FDA label text.")
    sl, sr = st.columns([1, 2.2], gap="large")
    with sl:
        with st.container(border=True):
            smeds = st.multiselect("Medicines you are taking", options, key="sym_meds", max_selections=10,
                                   format_func=show_med, placeholder="e.g. Advil, Coumadin, Lamisil")
            symptom = st.selectbox("Your symptom", list(F.SYMPTOMS), key="sym_symptom")
            sgo = st.button("Find possible causes", type="primary", use_container_width=True)
        st.button("Load an example", key="sym_example", use_container_width=True, on_click=load_symptom_example)
        if sgo:
            st.session_state["sym_ran"] = True
    with sr:
        if not (st.session_state.get("sym_ran") and smeds):
            st.info("👈 Add your medicines and pick a symptom.")
        else:
            out = F.symptom_check(p, smeds, symptom)
            if out["urgent"]:
                st.error("🚨 This symptom can be a sign of something serious. Contact a doctor today, or emergency "
                         "services if it is severe or getting worse.")
            bcol, tcol = st.columns([1, 1.8])
            with bcol:
                systems = {s: {"level": None, "vulnerable": False, "why": []} for s in ui.SYSTEMS}
                if out["system"]:
                    systems[out["system"]]["level"] = "strong"
                st.markdown(ui.body_svg(systems, width=190), unsafe_allow_html=True)
            with tcol:
                if not out["found"]:
                    st.success("None of these medicines is known to cause this symptom, and their FDA label text "
                               "in this app doesn't mention it. It may have another cause — ask a doctor if it continues.")
                else:
                    st.markdown("**Medicines that could be involved**")
                    for f in out["found"]:
                        tag = ("<span class='badge' style='background:#fde7e4;color:#b42318'>Known to cause this</span>"
                               if f["known"] else
                               "<span class='badge' style='background:#fff4e5;color:#b54708'>Mentioned in FDA label</span>")
                        name = show_med(f["med"]) + (f" ({f['ingredient']})" if f["ingredient"].lower() not in show_med(f["med"]).lower() else "")
                        st.markdown(f"<div class='factor'><b>{name}</b> &nbsp;{tag}</div>", unsafe_allow_html=True)
                        for text, cite in f["label"]:
                            st.markdown(f"> {text}")
                            st.caption(cite)
                if out["combos"]:
                    st.markdown("**Combinations that can make it worse**")
                    for a, b, sev in out["combos"]:
                        st.markdown(f"- **{show_med(a)} + {show_med(b)}** — {sev} interaction in DDInter")
                if out["clear"]:
                    st.caption("Not linked to this symptom: " + ", ".join(show_med(m) for m in out["clear"]) + ".")
            st.caption("This points to possible causes only — it is not a diagnosis. Don't stop a prescribed medicine "
                       "without talking to your doctor or pharmacist.")

# ---- inside the AI tab ------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def structure_options() -> list[str]:
    """Medicines (brand or generic) with one ingredient that has a chemical structure."""
    out = []
    for o in options:
        ings = F.ingredients(p, o)
        if len(ings) == 1 and IN.smiles_for(ings[0], os.environ["RXGUARD_DATA"])[1]:
            out.append(o)
    return out


@st.cache_resource(show_spinner=False)
def gnn_view():
    return IN.GNNView(p.predictors["gnn"], similarity().partners) if "gnn" in p.predictors else None


def prob_bars(proba: dict, highlight: str | None = None) -> str:
    rows = []
    for c in ["Major", "Moderate", "Minor"]:
        v = proba.get(c, 0.0)
        w = "font-weight:700;" if c == highlight else ""
        rows.append(f"<div style='display:flex;align-items:center;gap:8px;margin:3px 0;{w}'>"
                    f"<span style='width:72px'>{c}</span><div style='flex:1;background:#eef1f5;border-radius:4px'>"
                    f"<div style='width:{v * 100:.0f}%;background:{IN.SEV_COLOR[c]};height:14px;border-radius:4px'></div>"
                    f"</div><span style='width:44px;text-align:right'>{v:.0%}</span></div>")
    return "<div style='font-size:14px'>" + "".join(rows) + "</div>"


def step(n: str, title: str, text: str) -> None:
    st.markdown(f"<div style='margin:18px 0 6px'><span style='background:#0e6773;color:#fff;border-radius:50%;"
                f"padding:3px 10px;font-weight:700;margin-right:8px'>{n}</span><span style='font-size:21px;"
                f"font-weight:700'>{title}</span></div><div style='color:#475467;margin-bottom:8px'>{text}</div>",
                unsafe_allow_html=True)


def render_inside() -> None:
    sopts = structure_options()
    pick = lambda n: sopts.index(as_option(n)) if as_option(n) in sopts else 0
    c1, c2 = st.columns(2)
    ia = c1.selectbox("Medicine A", sopts, index=pick("Tylenol"), key="in_a", format_func=show_med)
    ib = c2.selectbox("Medicine B", sopts, index=pick("Eliquis"), key="in_b", format_func=show_med)
    data_dir = os.environ["RXGUARD_DATA"]
    A = {"input": ia, "ing": F.ingredients(p, ia)[0], "color": "#0e6773"}
    B = {"input": ib, "ing": F.ingredients(p, ib)[0], "color": "#7c3aed"}
    if A["ing"] == B["ing"]:
        st.info("Pick two different medicines.")
        return
    for d in (A, B):
        d["key"], d["smiles"] = IN.smiles_for(d["ing"], data_dir)
        d["fp"], d["info"] = IN.fingerprint(d["smiles"])
    truth = p.store.lookup(A["ing"], B["ing"])

    # ---- the input both models get
    step("1", "Input: two molecules",
         "Each medicine's chemical structure (from DrugBank). Both models start from these.")
    m1, m2 = st.columns(2)
    for d, col in ((A, m1), (B, m2)):
        with col:
            st.markdown(f"<b style='color:{d['color']};font-size:18px'>{show_med(d['input'])}</b>",
                        unsafe_allow_html=True)
            st.markdown(IN.mol_svg(d["smiles"], 360, 230), unsafe_allow_html=True)
            st.caption(d["smiles"])
    if truth:
        st.info(f"DDInter already lists this pair as **{truth}**, so the app uses the database. The models below "
                "are shown for explanation; pick a pair that's not in DDInter (e.g. Tylenol + Eliquis) to see "
                "them predict for real.")

    cmp = comparison() or {}
    perf = (cmp.get("scenarios", {}).get("pair", {}) or {}).get("results", {})

    def perf_block(m: str) -> None:
        r = perf.get(m)
        if not r:
            return
        st.markdown(f"<div style='display:flex;gap:22px;flex-wrap:wrap'>"
                    f"<div><div style='font-size:28px;font-weight:800'>{r['raw_accuracy']:.2%}</div>"
                    f"<div style='font-size:13px;color:#566676'>accuracy</div></div>"
                    f"<div><div style='font-size:28px;font-weight:800'>{r['raw_macro_f1']:.2f}</div>"
                    f"<div style='font-size:13px;color:#566676'>macro F1</div></div>"
                    f"<div><div style='font-size:28px;font-weight:800'>{r['major_recall']:.0%}</div>"
                    f"<div style='font-size:13px;color:#566676'>Major pairs caught</div></div></div>",
                    unsafe_allow_html=True)
        st.caption("On 13,185 test pairs the model never saw.")

    def head(t: str) -> None:
        st.markdown(f"<div style='font-weight:700;color:#0e6773;margin:14px 0 4px'>{t}</div>",
                    unsafe_allow_html=True)

    step("2", "The two models, side by side", "Same input, two different ways of reading it.")
    xcol, gcol = st.columns(2, gap="large")

    # ---- XGBoost
    with xcol:
        st.markdown("### XGBoost")
        st.caption("Reads chemistry only, one pair at a time.")
        xp = p.predictors.get("xgboost")
        head("Features extracted")
        st.markdown(f"Each molecule → a **Morgan fingerprint** (1,024 yes/no chemical patterns). "
                    f"{show_med(A['input'])}: {int(A['fp'].sum())} on · {show_med(B['input'])}: "
                    f"{int(B['fp'].sum())} on. The two are added into one pair vector:")
        if xp is not None:
            xe = IN.xgb_explain(xp, A["fp"], B["fp"])
            st.markdown(IN.grid_svg(xe["x"], {1: "#9cc9cf", 2: "#0e4f57"}, cell=9), unsafe_allow_html=True)
            st.caption("Light = one drug has the pattern · dark = both do")
            head("Result")
            st.markdown(prob_bars(xe["proba"], xe["predicted"]), unsafe_allow_html=True)
            st.markdown(f"**{xe['predicted']}** ({xe['proba'][xe['predicted']]:.0%})")
        head("Performance")
        perf_block("xgboost")

    # ---- GNN
    with gcol:
        st.markdown("### Graph neural network")
        st.caption("Reads chemistry and every known interaction around both drugs.")
        gv = gnn_view()
        ok = gv is not None and gv.key(A["ing"]) and gv.key(B["ing"])
        head("Input graph")
        if ok:
            st.graphviz_chart(gv.dot(A["ing"], B["ing"], k=4), use_container_width=True)
            st.caption("Drugs = nodes, known interactions = edges (red Major, orange Moderate, green Minor). "
                       "The dashed edge is the pair being predicted.")
            head("Features extracted")
            da, db = gv.degree(A["ing"]), gv.degree(B["ing"])
            st.markdown(f"Each drug's fingerprint, updated by **2 rounds of message passing** from its neighbours "
                        f"({canonical_name(A['ing'])}: {sum(da.values())} known partners · "
                        f"{canonical_name(B['ing'])}: {sum(db.values())}) → a learned 256-number vector per drug.")
            if gv.emb is not None:
                sim = ", ".join(canonical_name(x) for x, _ in gv.similar(B["ing"], 3))
                st.caption(f"What it learned: {canonical_name(B['ing'])}'s closest drugs are {sim}.")
            head("Result")
            gp = gv.proba(A["ing"], B["ing"])
            if gp:
                top = max(gp, key=gp.get)
                st.markdown(prob_bars(gp, top), unsafe_allow_html=True)
                st.markdown(f"**{top}** ({gp[top]:.0%})")
            else:
                st.markdown(f"Learned in training (DDInter: **{truth}**).")
        else:
            st.info("The GNN doesn't have one of these drugs in its graph.")
        head("Performance")
        perf_block("gnn")

    # ---- why
    step("3", "Why the GNN performs best", "")
    xr, gr = perf.get("xgboost", {}), perf.get("gnn", {})
    gain = (gr.get("raw_accuracy", 0) - xr.get("raw_accuracy", 0)) * 100
    st.markdown(f"""
- **It sees more.** XGBoost only knows what the two molecules look like. The GNN also knows how each drug behaves
  with hundreds of others — and interactions mostly come from what a drug *does* in the body, not just its shape.
- **It learns roles.** Two blood thinners can look different chemically but interact with the same partners;
  the GNN places them close together, so knowledge transfers between similar drugs.
- **The result:** +{gain:.1f} points accuracy ({xr.get('raw_accuracy', 0):.2%} → {gr.get('raw_accuracy', 0):.2%},
  statistically significant) and far more dangerous (Major) pairs caught
  ({xr.get('major_recall', 0):.0%} → {gr.get('major_recall', 0):.0%}).
- **Its limit:** for a brand-new drug with no known partners, the GNN has nothing to learn from, so XGBoost is
  better there.
""")


with tab_inside:
    st.markdown("#### What the two AI models actually see and do")
    st.caption("Pick two medicines. This page opens up both models step by step: the molecule, the numbers it "
               "becomes, how XGBoost decides from chemistry alone, and how the graph neural network learns from "
               "the whole network of known interactions.")
    if not IN.rdkit_ok():
        st.warning("This page needs the RDKit chemistry library. Close the app and double-click "
                   "**Start RxGuard.command** again — it installs it automatically.")
    else:
        render_inside()

# ---- model comparison tab --------------------------------------------------------------------------
with tab_models:
    cmp = comparison()
    if not cmp:
        st.info("Run `python backend/scripts/compare_models.py` to create the model comparison.")
    else:
        shown = [m for m in cmp["models"] if m in p.predictors] or cmp["models"]
        st.subheader("Comparing the ML models")
        st.write(f"Same data ({cmp['data']['pairs']:,} DDInter pairs, {cmp['data']['drugs']} drugs with structures), "
                 "same split for every model, DDInter's label as the right answer.")
        st.markdown("- **XGBoost** looks at one pair at a time: the two drugs' molecular fingerprints (1,024 bits from RDKit).\n"
                    "- **Graph neural network (GNN)** looks at the whole network: drugs are nodes, known interactions are "
                    "edges labelled Major / Moderate / Minor, and each drug learns from its neighbours before the pair is scored.")
        scen = st.radio("Test scenario", ["pair", "drug"], horizontal=True,
                        format_func=lambda s: {"pair": "Known drugs, new pair (how the app uses the models)",
                                               "drug": "A brand-new drug (the hardest case)"}[s])
        sc = cmp["scenarios"][scen]
        st.caption(f"{sc['split']['test_pairs']:,} test pairs: {sc['split']['rule']}"
                   + (f" ({sc['split']['test_drugs']} held-out drugs)." if sc["split"].get("test_drugs") else "."))
        R = sc["results"]
        best = max(shown, key=lambda m: R[m]["raw_accuracy"])
        st.success(f"**{R[best]['name']}** is the most accurate here: **{R[best]['raw_accuracy']:.1%}** of test pairs right, "
                   f"against {sc['baselines']['majority_class']['accuracy']:.1%} for always guessing the most common severity.")

        rows = [("Accuracy", "raw_accuracy", "{:.1%}"), ("Macro F1", "raw_macro_f1", "{:.3f}"),
                ("Right when it answers (safety layer on)", "accuracy_confident", "{:.1%}"),
                ("Pairs it answers", "coverage", "{:.1%}"), ("Major found as Major", "major_recall", "{:.1%}"),
                ("Major never shown milder (≥ 90%)", "major_safe_recall", "{:.1%}"),
                ("Training time (s)", "train_seconds", "{:.1f}"), ("Prediction time per 1,000 pairs (ms)", "predict_ms_per_1000", "{:.1f}")]
        table = pd.DataFrame({R[m]["name"]: [fmt.format(R[m][k]) for _, k, fmt in rows] for m in shown},
                             index=[label for label, _, _ in rows])
        st.table(table)

        c1, c2 = st.columns(2)
        base = sc["baselines"]
        acc = pd.DataFrame({"Accuracy": [base["majority_class"]["accuracy"], base["logistic_regression"]["accuracy"]]
                            + [R[m]["raw_accuracy"] for m in shown]},
                           index=["Always most common", "Logistic regression"] + [R[m]["name"] for m in shown])
        f1 = pd.DataFrame({"Macro F1": [base["majority_class"]["macro_f1"], base["logistic_regression"]["macro_f1"]]
                           + [R[m]["raw_macro_f1"] for m in shown]}, index=acc.index)
        with c1:
            st.markdown("**Accuracy against simple baselines**")
            st.bar_chart(acc, horizontal=True)
        with c2:
            st.markdown("**Macro F1 (each severity counts equally)**")
            st.bar_chart(f1, horizontal=True)

        st.markdown("**Is the difference real?** 95% paired bootstrap intervals, resampling drugs")
        for c in sc["comparisons"]:
            if c["a"] in shown and c["b"] in shown:
                d, lo, hi = c["raw_accuracy"]["delta"]
                sig = lo > 0 or hi < 0
                st.markdown(f"- {cmp['names'][c['b']]} vs {cmp['names'][c['a']]}: **{d:+.1%}** accuracy "
                            f"[{lo:+.1%}, {hi:+.1%}] — {'**significant**' if sig else 'not significant'}")

        st.markdown("**What each model showed the user, by true severity** (rows: true, columns: shown)")
        cols = st.columns(len(shown))
        axes = cmp["confusion_axes"]
        for col, m in zip(cols, shown):
            with col:
                st.caption(R[m]["name"])
                st.dataframe(pd.DataFrame(R[m]["confusion"], index=axes["rows"], columns=axes["columns"]),
                             use_container_width=True)
        st.caption("A Major pair shown as Moderate or Minor is the dangerous error. “Unknown” is the safe refusal: "
                   "the model answers “consult a pharmacist” when under 60% confident or when it can't rule out Major.")

    mm = mechanism_model()
    if mm and mm.metrics.get("results"):
        st.divider()
        st.subheader("Beyond severity: predicting the TYPE of interaction")
        md, R2 = mm.metrics["data"], mm.metrics["results"]
        st.write(f"DrugBank labels {md['pairs']:,} drug pairs ({md['drugs']:,} drugs) with one of {md['templates']} "
                 f"interaction sentences. RxGuard groups them into {len(md['categories'])} plain-language types "
                 "(bleeding, heart rhythm, drowsiness, raises a drug's level, …) and trains the same two models to "
                 f"predict the type for pairs DrugBank lacks. Test set: {md['test_pairs']:,} unseen pairs.")
        rows = [("Always most common", R2["majority"])] + [(MODEL_NAMES[k], R2[k]) for k in ("xgboost", "gnn") if k in R2]
        st.dataframe(pd.DataFrame([{"Model": n, "Accuracy": f"{v['accuracy']:.1%}", "Macro F1": f"{v['macro_f1']:.3f}",
                                    "Right type in top 2": f"{v['top2_accuracy']:.1%}" if "top2_accuracy" in v else "—"}
                                   for n, v in rows]), hide_index=True, use_container_width=True)
        d = R2.get("delta_gnn_minus_xgboost")
        if d:
            lo, hi = d["ci95"]
            st.markdown(f"GNN vs XGBoost: **{d['accuracy']:+.1%}** accuracy [{lo:+.1%}, {hi:+.1%}] — "
                        f"{'**significant**' if lo > 0 or hi < 0 else 'not significant'} (paired bootstrap, 95%).")
        f1 = pd.DataFrame({MODEL_NAMES[k]: [R2[k]["per_class_f1"][c] for c in md["categories"]]
                           for k in ("xgboost", "gnn") if k in R2},
                          index=[mm.metrics["names"][c] for c in md["categories"]])
        st.markdown("**F1 score for each interaction type**")
        st.bar_chart(f1, horizontal=True, stack=False)


# ---- about tab -------------------------------------------------------------------------------------
with tab_about:
    st.subheader("How RxGuard works")
    st.markdown("""
1. **Understand the medicine names** — brand → ingredient (RxNorm): Tylenol → acetaminophen.
2. **How serious is the pair in general?** — look it up in **DDInter** (Major / Moderate / Minor). If the pair isn't
   there, a **machine-learning model** predicts it: a **graph neural network** that learns from the whole network of
   known drug interactions (default), or **XGBoost** on the two drugs' molecular fingerprints. When the model isn't
   confident, RxGuard says *Unknown — consult a pharmacist* instead of guessing low.
3. **Read the patient's record** — age, conditions, kidney (eGFR) and liver (ALT) results, alcohol use (FHIR, Synthea).
4. **Adjust for this patient** — transparent rules add points: Major 6 / Moderate 4 / Minor 2; age ≥ 65 +1;
   weak kidneys + kidney-cleared drug +2; liver disease + liver-processed drug +2; ≥ 3 drinks/day + acetaminophen +2;
   a condition the label warns about +2. Capped at 10: 0–3 Low, 4–6 Moderate, 7–10 High.
5. **Explain why** — retrieve the FDA label passages for both drugs and quote the sentences that name the other drug,
   each with its source. Nothing is invented.
""")
    st.subheader("Data")
    st.table(pd.DataFrame([
        ("DDInter", "Drug pairs labelled Major / Moderate / Minor (ground truth)", f"{p.store.count():,} pairs"),
        ("DrugBank structures (TDC)", "Molecular structure (SMILES) → fingerprints for both ML models", "1,166 drugs"),
        ("openFDA drug labels", "Official label text for explanations", f"{len(p.explainer.retriever.drugs()) if p.explainer else 0} drugs"),
        ("Synthea", "Synthetic patient records (FHIR)", f"{len(patients)} patients"),
        ("RxNorm", "Brand → ingredient names", "offline table + live API"),
    ], columns=["Source", "Used for", "Size"]).set_index("Source"))
    st.caption("All data is public or synthetic. No real patient data is used. "
               "Clinical decision support only — not medical advice.")
