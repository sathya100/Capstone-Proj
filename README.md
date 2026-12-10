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

## Run the tests and see coverage

```bash
pip install -r requirements-dev.txt
cd backend
python -m pytest --cov=rxguard --cov-report=term     # 101 tests, ~78% coverage, under 1 minute
```

The code lives in `backend/rxguard/` (this project's `src/`). Tests include unit tests for data loading,
splits, features, metrics, the rules engine, the GNN and the model wrappers, leakage tests, and
end-to-end smoke tests that run the whole pipeline on the bundled sample patients. LLM calls are mocked,
so no API key is needed. GitHub Actions runs the tests on every push.

## Reproduce the report's results

```bash
pip install -r requirements-train.txt     # adds PyTorch, needed only for training
cd backend
python scripts/compare_models.py          # Table III: XGBoost vs GNN on both splits
```

- **Seed:** 42 for every split and model (`--seed`).
- **Run time and hardware:** about 30 to 40 minutes on a laptop CPU (the GNN is trained three times, 8 to 12 min each; XGBoost about 1 min). Results in the report
  were produced on UF HiPerGator and a MacBook Air CPU. No GPU needed.
- **Output:** `backend/data/models/comparison.json` and `docs/results/model_comparison.json`; the console prints
  the accuracy, macro F1 and Major safe recall for each model.
- The script retrains and overwrites the shipped models; run `git checkout backend/data/models` to restore them.
- The interaction-type results (report Table VII) come from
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

## Configuration and secrets

Scoring rules, per-drug flags and explainer settings are YAML files in `backend/config/`. No secrets are
needed to run the app or the tests. To use an LLM for explanations, copy `.env.example` to `.env`
(already in `.gitignore`) and set your key there; never commit it.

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

## License and acknowledgments

Code: MIT, see [LICENSE](LICENSE). Datasets keep their own licenses (see Data).

- Advisor: Dr. Ashish Agarwal. Supervisor: Edwin, who defined the project requirements. Individual project (no partner).
- Data: DDInter (Xiong et al., 2022), PubChem, openFDA drug labels, SIDER 4.1 (Kuhn et al., 2016),
  TDC / DrugBank (Huang et al., 2021; Wishart et al., 2018), Synthea (Walonoski et al., 2018).
- Libraries: RDKit, scikit-learn, XGBoost, PyTorch, Streamlit, FastAPI.
- The GNN follows the relational GCN of Schlichtkrull et al. (2018).
- AI tools: Claude (Anthropic) assisted with code, documentation and the final report.
