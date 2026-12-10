"""Unit tests for the GNN severity model, its precomputed runtime predictor, and known-partner features.

Tiny hand-made inputs only: they check shapes, symmetry and decisions, not accuracy.
"""
import numpy as np
import pytest

from rxguard.ml.gnn import PrecomputedPredictor
from rxguard.ml.partners import KnownPartnerFeatures

DRUGS = ["a", "b", "c", "d", "e", "f"]
RNG = np.random.default_rng(0)
FPS = {d: RNG.integers(0, 2, 32).astype(np.uint8) for d in DRUGS}
PAIRS = [("a", "b", "Major"), ("a", "c", "Moderate"), ("b", "c", "Minor"), ("c", "d", "Moderate"),
         ("d", "e", "Major"), ("e", "f", "Moderate"), ("a", "f", "Minor"), ("b", "e", "Moderate")]


def test_gnn_fit_predict_shape_and_symmetry():
    pytest.importorskip("torch")
    from rxguard.ml.gnn import GNNSeverity, gnn_embeddings

    model = GNNSeverity(hidden=8, epochs=5, seed=1).fit(PAIRS, FPS)
    proba = model.predict_proba_pairs([("a", "d"), ("d", "a"), ("b", "f")])
    assert proba.shape == (3, 3)
    assert np.allclose(proba.sum(1), 1, atol=1e-5)
    assert np.allclose(proba[0], proba[1], atol=1e-6)          # (A, B) == (B, A)
    assert gnn_embeddings(model).shape == (len(DRUGS), 8)


def _bundle(proba_ad, guard=None):
    classes = ["Major", "Minor", "Moderate"]
    m = np.full((len(DRUGS), len(DRUGS), 3), np.nan, dtype=np.float16)
    i, j = DRUGS.index("a"), DRUGS.index("d")
    m[i, j] = m[j, i] = proba_ad
    return {"classes": classes, "drugs": DRUGS, "matrix": m, "major_guard": guard, "metrics": {}}


def test_precomputed_predictor_answers_from_table():
    p = PrecomputedPredictor(_bundle([0.8, 0.05, 0.15]))
    label, conf = p.predict("a", "d")
    assert label == "Major" and conf == pytest.approx(0.8, abs=1e-3)
    assert p.predict("d", "a") == p.predict("a", "d")
    assert p.predict("a", "b") == (None, 0.0)                    # pair not in the table
    assert p.predict("a", "unknown-drug") == (None, 0.0)
    assert p.knows("a") and not p.knows("unknown-drug")


def test_precomputed_predictor_major_guard_gives_unknown():
    p = PrecomputedPredictor(_bundle([0.35, 0.05, 0.60], guard=0.3))
    label, _ = p.predict("a", "d")
    assert label is None                                        # cannot rule out Major


def test_known_partner_features_are_order_free_and_exclude_own_label():
    kpf = KnownPartnerFeatures(FPS, PAIRS)
    f_ab, f_ba = kpf.features("a", "b"), kpf.features("b", "a")
    assert f_ab.shape == (20,)
    assert np.allclose(np.nan_to_num(f_ab, nan=-1), np.nan_to_num(f_ba, nan=-1))
    # b's profile seen from a must not count the a-b pair itself
    side = kpf._side("a", "b")
    assert side[3] == 2.0                                       # b's other partners: c (Minor), e (Moderate)
