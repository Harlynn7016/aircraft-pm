"""Automated tests: data generator, features, predictor and the web app.

Run from the project root:  python -m pytest -q
(The web tests need the trained artefacts - run `python run_pipeline.py` first.)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from apms import config
from apms.features import FEATURE_NAMES, build_features, latest_features
from apms.simulate import SENSOR_NAMES, simulate_fleet
from apms.train import nasa_score

ARTEFACTS = [config.MODEL_DIR / "apms_models.joblib", config.MODEL_DIR / "metrics.json",
             config.MODEL_DIR / "economics.json", config.DATA_DIR / "test_fleet.csv",
             config.DATA_DIR / "test_fleet_predictions.csv"]
needs_models = pytest.mark.skipif(not all(p.exists() for p in ARTEFACTS), reason="run run_pipeline.py first")


# ------------------------------------------------------------------ simulator
def test_simulator_is_deterministic_and_well_formed():
    a = simulate_fleet(5, seed=1)
    b = simulate_fleet(5, seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert a["engine_id"].nunique() == 5
    for _, g in a.groupby("engine_id"):
        assert g["rul"].iloc[-1] == 0                      # run to failure
        assert list(g["cycle"]) == list(range(1, len(g) + 1))
    assert not a[SENSOR_NAMES].isna().any().any()


def test_truncated_fleet_has_positive_rul():
    t = simulate_fleet(20, seed=3, truncate=True)
    assert (t.groupby("engine_id")["rul"].min() > 0).all()
    assert (t.groupby("engine_id")["cycle"].max() >= 40).all()


# ------------------------------------------------------------------ features
def test_features_shape_and_no_nans():
    df = simulate_fleet(4, seed=2)
    f = build_features(df)
    assert set(f.columns) == {"engine_id"} | set(FEATURE_NAMES)
    assert len(FEATURE_NAMES) == 1 + 3 * len(SENSOR_NAMES)
    assert not f[FEATURE_NAMES].isna().any().any()
    assert f["cycle"].min() == config.MIN_HISTORY


def test_features_do_not_leak_future():
    """Features at cycle t must be identical whether or not later cycles exist."""
    df = simulate_fleet(1, seed=5)
    cut = 80
    full = build_features(df).set_index("cycle").loc[cut, FEATURE_NAMES[1:]]
    part = build_features(df[df["cycle"] <= cut]).set_index("cycle").loc[cut, FEATURE_NAMES[1:]]
    np.testing.assert_allclose(full.to_numpy(float), part.to_numpy(float), rtol=1e-9, atol=1e-9)


def test_latest_features_requires_min_history():
    df = simulate_fleet(1, seed=6)[["cycle"] + SENSOR_NAMES].head(config.MIN_HISTORY - 1)
    with pytest.raises(ValueError):
        latest_features(df)


def test_nasa_score_penalises_late_more():
    y = np.array([50.0])
    assert nasa_score(y, y + 10) > nasa_score(y, y - 10) > 0
    assert nasa_score(y, y) == 0


# ------------------------------------------------------------------ models + web app
@pytest.fixture(scope="module")
def client():
    from webapp import create_app
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


@needs_models
def test_models_beat_naive_baseline():
    from apms.predictor import load_metrics
    m = load_metrics()
    fleet = pd.read_csv(config.DATA_DIR / "test_fleet.csv")
    last = fleet.sort_values("cycle").groupby("engine_id").tail(1)
    naive_rmse = float(np.sqrt(((last["rul"].clip(upper=config.RUL_CAP) - config.RUL_CAP / 2) ** 2).mean()))
    assert m["regression_last_cycle"]["rmse"] < 0.5 * naive_rmse
    assert m["regression_last_cycle"]["r2"] > 0.8
    assert m["classification"]["roc_auc"] > 0.95


@needs_models
def test_predictions_are_in_valid_ranges():
    p = pd.read_csv(config.DATA_DIR / "test_fleet_predictions.csv")
    assert p["pred_rul"].between(0, config.RUL_CAP).all()
    assert p["fail_prob"].between(0, 1).all()


@needs_models
@pytest.mark.parametrize("path", ["/", "/engine", "/engine/1001", "/whatif", "/model", "/healthz"])
def test_pages_render(client, path):
    r = client.get(path)
    assert r.status_code == 200


@needs_models
def test_unknown_pages_and_engines(client):
    assert client.get("/engine/999999").status_code == 404
    assert client.get("/nope").status_code == 404
    r = client.get("/api/engine/999999")
    assert r.status_code == 404 and "error" in r.get_json()


@needs_models
def test_fleet_api(client):
    d = client.get("/api/fleet").get_json()
    assert d["total"] == config.N_TEST == len(d["engines"])
    assert sum(d["counts"].values()) == d["total"]
    assert {e["status"] for e in d["engines"]} <= {"critical", "warning", "healthy"}


@needs_models
def test_engine_api_consistency(client):
    d = client.get("/api/engine/1001").get_json()
    n = len(d["cycles"])
    assert all(len(v) == n for v in d["sensors"].values())
    assert len(d["pred_rul"]) == len(d["true_rul"]) == len(d["fail_prob"]) == len(d["pred_cycles"])
    assert d["summary"]["cycle"] == n


def _history(n=60, seed=11):
    df = simulate_fleet(1, seed=seed)
    return df[["cycle"] + SENSOR_NAMES].head(n).to_dict("records")


@needs_models
def test_predict_api_happy_path(client):
    r = client.post("/api/predict", json={"history": _history(60)})
    assert r.status_code == 200
    d = r.get_json()
    assert 0 <= d["predicted_rul"] <= config.RUL_CAP and d["status"] == "healthy"


@needs_models
def test_predict_flags_end_of_life_engine(client):
    df = simulate_fleet(1, seed=11)
    life = int(df["life"].iloc[0])
    hist = df[["cycle"] + SENSOR_NAMES].head(life - 5).to_dict("records")
    d = client.post("/api/predict", json={"history": hist}).get_json()
    assert d["status"] == "critical" and d["predicted_rul"] < 40


@needs_models
@pytest.mark.parametrize("body", [
    None, {}, {"history": []}, {"history": "x"}, {"history": [1, 2, 3]},
    {"history": _history(5)},                                              # too short
    {"history": [{"cycle": i} for i in range(1, 20)]},                     # missing sensors
])
def test_predict_rejects_bad_input(client, body):
    r = client.post("/api/predict", json=body) if body is not None else client.post("/api/predict", data="not json")
    assert r.status_code == 400 and "error" in r.get_json()


@needs_models
def test_predict_rejects_non_numeric_and_duplicates(client):
    h = _history(30)
    h[3]["fan_speed"] = "abc"
    assert client.post("/api/predict", json={"history": h}).status_code == 400
    h = _history(30)
    h[4]["cycle"] = h[3]["cycle"]
    assert client.post("/api/predict", json={"history": h}).status_code == 400
    h = _history(30)
    h[2]["vibration"] = None
    assert client.post("/api/predict", json={"history": h}).status_code == 400


@needs_models
def test_whatif_fault_injection_lowers_rul(client):
    base = {"engine_id": 1001, "cycle": 60}
    ok = client.post("/api/whatif", json={**base, "mode": "none", "severity": 0}).get_json()
    bad = client.post("/api/whatif", json={**base, "mode": "hpc", "severity": 1.5}).get_json()
    assert bad["scenario"]["predicted_rul"] < ok["scenario"]["predicted_rul"]
    assert ok["baseline"] == ok["scenario"]            # no fault -> identical
    assert len(ok["cycles"]) == len(ok["series"]["vibration"]["baseline"])


@needs_models
@pytest.mark.parametrize("body", [
    {"engine_id": 1001, "cycle": 5, "mode": "none", "severity": 0},         # below min history
    {"engine_id": 1001, "cycle": 10**6, "mode": "none", "severity": 0},     # beyond engine life
    {"engine_id": 424242, "cycle": 50, "mode": "none", "severity": 0},
    {"engine_id": 1001, "cycle": 50, "mode": "bogus", "severity": 0},
    {"engine_id": 1001, "cycle": 50, "mode": "hpc", "severity": 9},
    {"engine_id": "x", "cycle": 50, "mode": "hpc", "severity": 1},
])
def test_whatif_validation(client, body):
    assert client.post("/api/whatif", json=body).status_code in (400, 404)


@needs_models
def test_metrics_api(client):
    d = client.get("/api/metrics").get_json()
    assert "metrics" in d and "economics" in d
    assert len(d["economics"]["policies"]) == 3
