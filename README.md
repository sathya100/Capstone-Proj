# RxGuard: Patient-Specific Drug Interaction Risk Scoring

RxGuard tells a clinician how risky it is for **one specific patient** to take two medicines together,
as a 0–10 score with the reason behind every point and an explanation cited from FDA labels.
When a drug pair is missing from the DDInter database, a relational graph neural network (R-GCN)
predicts its severity; when no model is confident, RxGuard says "Unknown — consult a pharmacist".

> Clinical decision support only. Not medical advice. Uses synthetic patients (Synthea) only.

**Final report:** [PDF](docs/RxGuard_Final_Report.pdf) · [Word](docs/RxGuard_Final_Report.docx) · **Version:** tag `v1.0-final`
· M.S. AI Systems capstone, University of Florida (EGN 6933 / CAI 6826, Fall 2026) · Advisor: Ashish Agarwal

## Run the app (from a fresh clone)

Needs Python 3.11 or newer. All data and trained models are in the repository; no download or API key is needed.

```bash
git clone https://github.com/sathya100/Capstone-Proj.git
cd Capstone-Proj
git checkout v1.0-final
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py            # opens http://localhost:8501
```

On a Mac you can instead double-click `Start RxGuard.command`. Pick two medicines (brand or generic),
a patient and a model, then press **Check risk**, or load one of the examples.

The same pipeline is available as an API: `cd backend && uvicorn rxguard.api.main:app` (docs at http://localhost:8000/docs).

## Reproduce the report's results

```bash
pip install -r requirements-train.txt     # adds PyTorch, needed only for training
cd backend
python -m pytest                          # 97 tests
python scripts/compare_models.py          # Table III: XGBoost vs GNN, both splits (~15 min on CPU)
```

`compare_models.py` writes `backend/data/models/comparison.json` and `docs/results/model_comparison.json`
(seed 42). It retrains and overwrites the shipped models; run `git checkout backend/data/models` to restore them.
The interaction-type results (Table VII) come from
`python scripts/train_mechanism.py <tdc_drugbank_ddi.csv> <drugbank_id_to_name.csv>`, using the TDC
"DDI DrugBank" files (not redistributed here; download from https://tdcommons.ai).

## Results (held-out test set)

| Known drugs, new pair (13,185 pairs) | Logistic regression | XGBoost | **GNN** | Target |
|---|---|---|---|---|
| Accuracy | 0.743 | 0.880 | **0.915** | — |
| Macro F1 | 0.647 | 0.815 | **0.861** | ≥ 0.70 |
| Major safe recall (never shown milder) | — | 0.939 | **0.967** | ≥ 0.90 |
| Macro F1 for a **new drug** (24,562 pairs) | 0.448 | **0.653** | 0.538 | ≥ 0.70 |

The GNN is the best model for drugs it knows (+3.4 accuracy points over XGBoost, 95% CI +2.6 to +4.2,
drug-clustered bootstrap) but worse for unseen drugs, so the app predicts only for known drugs.
Median response time is 0.9 ms per check (2.9 ms with explanation). Full details are in the report.

## Data

| Data | Source | License |
|---|---|---|
| Interaction severity (127,715 pairs) | DDInter (`DDInter_interactions.csv`, `backend/data/interactions.sqlite`) | Free for academic use |
| Drug structures | PubChem SMILES (`backend/data/smiles.json`) | Public domain |
| Label passages (258 drugs) | FDA labels via openFDA (`backend/data/labels/`) | Public domain |
| Side effects | SIDER 4.1 (`backend/data/sider_effects.json`) | CC BY-NC-SA 4.0 |
| Patients (63) | Synthea, synthetic FHIR bundles (`backend/data/patients/`) | Apache-2.0 |

## Optional: an LLM for explanations

Without a key, explanations quote and cite FDA label sentences directly (extractive mode).
To use an LLM, copy `.env.example` to `.env` and set `GEMINI_API_KEY` or `GROQ_API_KEY`, or run a
local model with Ollama. The LLM never sees patient data.

## Repository layout

```
streamlit_app.py, rxguard_*.py   Streamlit app
backend/rxguard/                 Pipeline: normalise, interactions, ml (gnn.py, train.py), patients, rules, explain, api
backend/config/                  Scoring rules, drug flags, explainer settings (YAML)
backend/scripts/                 Training, evaluation and data pipelines
backend/tests/                   Unit and end-to-end tests
backend/data/                    Data and trained models used by the app
frontend/                        Earlier React UI (superseded by the Streamlit app)
docs/                            Final report, requirements, validation audit
```

## Links

- Demo video: https://drive.google.com/file/d/1tahcvowxSzg30zlX6I-cZ-kJGtHCqbf8/view?usp=sharing
- Portfolio: https://github.com/sathya100/Capstone-Proj

## License

MIT — see [LICENSE](LICENSE).
