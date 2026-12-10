"""Several severity models loaded at once: the primary one is used unless a request names another,
and every model's answer is reported for a pair missing from DDInter."""
from datetime import date

import pytest

from rxguard.interactions.store import InteractionStore
from rxguard.normalise.rxnorm import RxNormNormaliser
from rxguard.patients.fhir import FilePatientSource
from rxguard.pipeline import CheckError, Pipeline
from rxguard.rules.engine import RulesEngine


class Fixed:
    def __init__(self, label, conf):
        self.label, self.conf = label, conf

    def predict(self, a, b):
        return self.label, self.conf


from scripts.make_dev_data import main as make_dev_data


def _pipe(tmp_path, store_path, **kw):
    make_dev_data(tmp_path)
    return Pipeline(RxNormNormaliser(offline=True), InteractionStore(store_path),
                    FilePatientSource(tmp_path / "patients", today=date(2026, 9, 30)), RulesEngine.from_config(), **kw)


@pytest.fixture
def pipe(tmp_path):
    # empty store: nothing in DDInter, so the models decide
    return _pipe(tmp_path, tmp_path / "empty.sqlite",
                 predictors={"rf": Fixed("Moderate", 0.8), "xgboost": Fixed(None, 0.9)}, primary="rf")


@pytest.fixture
def pipeline(tmp_path):
    return _pipe(tmp_path, tmp_path / "interactions.sqlite", predictors={"rf": Fixed("Minor", 0.9)}, primary="rf")


def test_primary_model_used_by_default(pipe):
    r = pipe.check("Tylenol", "Warfarin", "P-2210", explain=False)
    assert (r["base_severity"], r["severity_source"], r["model_used"]) == ("Moderate", "predicted", "rf")
    by = {m["model"]: m for m in r["model_predictions"]}
    assert by["rf"]["shown"] == "Moderate" and by["rf"]["used"]
    assert by["xgboost"]["shown"] == "Unknown" and by["xgboost"]["reason"] == "major_not_ruled_out"


def test_request_can_pick_the_other_model(pipe):
    r = pipe.check("Tylenol", "Warfarin", "P-2210", explain=False, model="xgboost")
    assert r["base_severity"] == "Unknown" and r["risk_score"] is None and r["model_used"] == "xgboost"


def test_unknown_model_is_an_error(pipe):
    with pytest.raises(CheckError) as e:
        pipe.check("Tylenol", "Warfarin", "P-2210", explain=False, model="nope")
    assert e.value.status == 422


def test_ddinter_pair_reports_models_as_a_check(pipeline):
    r = pipeline.check("Tylenol", "Warfarin", "P-1042", explain=False)
    assert r["severity_source"] == "DDInter" and r["model_used"] is None
    assert r["model_predictions"] and not any(m["used"] for m in r["model_predictions"])
