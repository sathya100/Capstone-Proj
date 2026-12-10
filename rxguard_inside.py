"""'Inside the AI' page helpers: molecule drawings, fingerprints, XGBoost feature contributions and the
GNN's graph neighbourhood / learned drug vectors. RDKit is used only to draw; predictions come from the
shipped models, exactly as on the Check risk page."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from rxguard.normalise.synonyms import canonical_name, name_variants

N_BITS, RADIUS = 1024, 2
SEV_COLOR = {"Major": "#b42318", "Moderate": "#d97706", "Minor": "#16a34a"}


def rdkit_ok() -> bool:
    try:
        import rdkit  # noqa: F401
        return True
    except ImportError:
        return False


@lru_cache(maxsize=1)
def _smiles(data_dir: str) -> dict[str, str]:
    return {k.lower(): v for k, v in json.loads((Path(data_dir) / "smiles.json").read_text()).items()}


def smiles_for(drug: str, data_dir: str) -> tuple[str | None, str | None]:
    table = _smiles(data_dir)
    key = next((v for v in name_variants(drug) if v in table), None)
    return key, (table[key] if key else None)


# ---------------------------------------------------------------- molecule -> picture and numbers ----------------

def mol(smiles: str):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    return Chem.MolFromSmiles(smiles)


def mol_svg(smiles: str, w: int = 340, h: int = 240, atoms: list[int] | None = None, color=(0.95, 0.6, 0.2)) -> str:
    from rdkit.Chem.Draw import rdMolDraw2D
    m = mol(smiles)
    d = rdMolDraw2D.MolDraw2DSVG(w, h)
    opts = d.drawOptions()
    opts.clearBackground = False
    opts.bondLineWidth = 2
    if atoms:
        rdMolDraw2D.PrepareAndDrawMolecule(d, m, highlightAtoms=atoms,
                                           highlightAtomColors={a: color for a in atoms})
    else:
        rdMolDraw2D.PrepareAndDrawMolecule(d, m)
    d.FinishDrawing()
    import base64
    svg = d.GetDrawingText().encode()
    # as an <img>: Streamlit's HTML sanitiser strips parts of raw RDKit SVG (blank space instead of a molecule)
    return (f'<img src="data:image/svg+xml;base64,{base64.b64encode(svg).decode()}" width="{w}" height="{h}" '
            f'style="max-width:100%;height:auto">')


def properties(smiles: str) -> dict:
    from rdkit.Chem import Descriptors, rdMolDescriptors
    m = mol(smiles)
    return {"Formula": rdMolDescriptors.CalcMolFormula(m),
            "Weight": f"{Descriptors.MolWt(m):.1f} g/mol",
            "Atoms (heavy)": m.GetNumHeavyAtoms(),
            "Rings": rdMolDescriptors.CalcNumRings(m),
            "H-bond donors / acceptors": f"{rdMolDescriptors.CalcNumHBD(m)} / {rdMolDescriptors.CalcNumHBA(m)}"}


def fingerprint(smiles: str) -> tuple[np.ndarray, dict[int, list[tuple[int, int]]]]:
    """The exact Morgan fingerprint the models use (radius 2, 1,024 bits) + which atoms set each bit."""
    from rdkit.Chem import rdFingerprintGenerator
    m = mol(smiles)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=RADIUS, fpSize=N_BITS)
    ao = rdFingerprintGenerator.AdditionalOutput()
    ao.AllocateBitInfoMap()
    fp = gen.GetFingerprintAsNumPy(m, additionalOutput=ao).astype(np.uint8)
    return fp, {int(k): [tuple(x) for x in v] for k, v in ao.GetBitInfoMap().items()}


def bit_atoms(smiles: str, info: dict, bit: int) -> list[int]:
    """Atoms of the chemical pattern behind one fingerprint bit (centre atom + its radius)."""
    from rdkit import Chem
    if bit not in info:
        return []
    centre, radius = info[bit][0]
    m = mol(smiles)
    if radius == 0:
        return [centre]
    env = Chem.FindAtomEnvironmentOfRadiusN(m, radius, centre)
    atoms = {centre}
    for b in env:
        bond = m.GetBondWithIdx(b)
        atoms |= {bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()}
    return sorted(atoms)


def grid_svg(values: np.ndarray, colors: dict[int, str], cell: int = 9, cols: int = 32,
             mark: set[int] | None = None) -> str:
    """1,024 bits as a 32 x 32 grid. colors maps a value (0/1/2) to a fill."""
    rows = int(np.ceil(len(values) / cols))
    out = [f'<svg width="{cols * cell}" height="{rows * cell}" xmlns="http://www.w3.org/2000/svg">']
    for i, v in enumerate(values):
        x, y = (i % cols) * cell, (i // cols) * cell
        stroke = ' stroke="#111" stroke-width="1.6"' if mark and i in mark else ""
        out.append(f'<rect x="{x}" y="{y}" width="{cell - 1}" height="{cell - 1}" rx="1.5" '
                   f'fill="{colors.get(int(v), "#eef1f5")}"{stroke}><title>bit {i}: {int(v)}</title></rect>')
    out.append("</svg>")
    return "".join(out)


# ---------------------------------------------------------------- XGBoost ------------------------------------------

def xgb_explain(xgb_predictor, fa: np.ndarray, fb: np.ndarray, top: int = 6) -> dict:
    """Prediction + per-bit contributions (TreeSHAP, built into XGBoost) toward the predicted class."""
    import xgboost as xgb
    from rxguard.ml.features import pair_features
    x = pair_features(fa, fb)[None, :]
    wrapper = xgb_predictor.model
    proba = wrapper.predict_proba(x)[0]
    classes = list(wrapper.classes_)
    k = int(np.argmax(proba))
    contrib = wrapper.model.get_booster().predict(xgb.DMatrix(x), pred_contribs=True)
    contrib = np.asarray(contrib)
    c = contrib[0, k, :-1] if contrib.ndim == 3 else contrib[0, :-1]
    order = np.argsort(-c)
    push_for = [(int(i), float(c[i]), int(x[0, i])) for i in order[:top] if c[i] > 0]
    push_against = [(int(i), float(c[i]), int(x[0, i])) for i in np.argsort(c)[:top] if c[i] < 0]
    return {"x": x[0], "proba": dict(zip(classes, map(float, proba))), "predicted": classes[k],
            "for": push_for, "against": push_against, "n_trees": wrapper.model.get_params()["n_estimators"]}


# ---------------------------------------------------------------- GNN ----------------------------------------------

class GNNView:
    def __init__(self, gnn_predictor, partners: dict[str, dict[str, str]]):
        self.p = gnn_predictor
        self.drugs = list(self.p._index)
        self.emb = getattr(self.p, "embeddings", None)
        if self.emb is not None:
            e = self.emb.astype(np.float32)
            self.unit = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-6)
        self.partners = partners

    def key(self, drug: str) -> str | None:
        return self.p._key(drug)

    def proba(self, a: str, b: str) -> dict | None:
        ka, kb = self.key(a), self.key(b)
        if ka is None or kb is None or self.p.matrix is None:
            return None
        row = self.p.matrix[self.p._index[ka], self.p._index[kb]].astype(np.float32)
        return None if np.isnan(row).any() else dict(zip(self.p.classes, map(float, row)))

    def neighbours(self, drug: str, k: int = 6) -> list[tuple[str, str]]:
        """Known DDInter partners inside the GNN's graph, most severe first."""
        key = self.key(drug)
        rank = {"Major": 0, "Moderate": 1, "Minor": 2}
        nb = [(d, s) for d, s in self.partners.get(key, {}).items() if d in self.p._index]
        nb.sort(key=lambda t: (rank.get(t[1], 3), t[0]))
        return nb[:k]

    def degree(self, drug: str) -> dict[str, int]:
        key = self.key(drug)
        out = {"Major": 0, "Moderate": 0, "Minor": 0}
        for d, s in self.partners.get(key, {}).items():
            if d in self.p._index and s in out:
                out[s] += 1
        return out

    def similar(self, drug: str, k: int = 6) -> list[tuple[str, float]]:
        if self.emb is None:
            return []
        i = self.p._index[self.key(drug)]
        sims = self.unit @ self.unit[i]
        order = [j for j in np.argsort(-sims) if j != i][:k]
        return [(self.drugs[j], float(sims[j])) for j in order]

    def cosine(self, a: str, b: str) -> float | None:
        if self.emb is None:
            return None
        return float(self.unit[self.p._index[self.key(a)]] @ self.unit[self.p._index[self.key(b)]])

    def pca_map(self) -> np.ndarray | None:
        if self.emb is None:
            return None
        e = self.unit - self.unit.mean(0)
        _, _, vt = np.linalg.svd(e, full_matrices=False)
        return e @ vt[:2].T

    def dot(self, a: str, b: str, k: int = 6) -> str:
        """Graphviz DOT of A, B, their strongest known partners, and the unknown A-B edge."""
        ka, kb = self.key(a), self.key(b)
        lines = ['graph G {', 'graph [rankdir=LR, bgcolor="transparent", pad=0.2, nodesep=0.25, ranksep=0.9];',
                 'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, '
                 'fillcolor="#f2f4f7", color="#d0d5dd"];', 'edge [penwidth=2];']
        name = lambda d: canonical_name(d).replace('"', "")
        lines.append(f'"{ka}" [label="{name(ka)}", fillcolor="#0e6773", fontcolor="white", fontsize=14];')
        lines.append(f'"{kb}" [label="{name(kb)}", fillcolor="#7c3aed", fontcolor="white", fontsize=14];')
        seen = set()
        for anchor in (ka, kb):
            for d, sev in self.neighbours(anchor, k):
                if d in (ka, kb):
                    continue
                if d not in seen:
                    lines.append(f'"{d}" [label="{name(d)}"];')
                    seen.add(d)
                lines.append(f'"{anchor}" -- "{d}" [color="{SEV_COLOR.get(sev, "#98a2b3")}"];')
        lines.append(f'"{ka}" -- "{kb}" [style=dashed, color="#111111", penwidth=2.5, label="  ?  ", fontsize=16];')
        lines.append("}")
        return "\n".join(lines)
