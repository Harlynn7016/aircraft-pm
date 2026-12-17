"""HTTP routes: pages and JSON API."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from flask import Blueprint, current_app, jsonify, render_template, request

from apms import config
from apms.simulate import MODE_NAMES, SENSORS, SENSOR_BY_NAME, SENSOR_NAMES

bp = Blueprint("main", __name__)

MAX_HISTORY_ROWS = 2000


def state():
    return current_app.extensions["apms"]


def api_error(message: str, code: int = 400):
    return jsonify({"error": message}), code


def clean(obj):
    """Make numpy / NaN values JSON safe."""
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if math.isnan(float(obj)) or math.isinf(float(obj)) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


# --------------------------------------------------------------------------- pages
@bp.get("/")
def dashboard():
    return render_template("dashboard.html", page="dashboard")


@bp.get("/engine")
@bp.get("/engine/<int:engine_id>")
def engine_page(engine_id: int | None = None):
    s = state()
    if engine_id is None:
        # default to the most at-risk engine
        engine_id = min(s.summary.values(), key=lambda r: r["predicted_rul"])["engine_id"]
    if engine_id not in s.history:
        return render_template("error.html", page="engine", code=404,
                               message=f"Engine {engine_id} is not in the monitored fleet."), 404
    return render_template("engine.html", page="engine", engine_id=engine_id, engine_ids=s.engine_ids)


@bp.get("/whatif")
def whatif_page():
    s = state()
    return render_template("whatif.html", page="whatif", engine_ids=s.engine_ids)


@bp.get("/model")
def model_page():
    return render_template("model.html", page="model")


@bp.app_errorhandler(404)
def not_found(_):
    if request.path.startswith("/api/"):
        return api_error("not found", 404)
    return render_template("error.html", page="", code=404, message="That page does not exist."), 404


@bp.app_errorhandler(500)
def server_error(_):
    if request.path.startswith("/api/"):
        return api_error("internal server error", 500)
    return render_template("error.html", page="", code=500, message="Something went wrong on our side."), 500


# --------------------------------------------------------------------------- API
@bp.get("/healthz")
def healthz():
    return jsonify({"status": "ok", "model": state().predictor.model_name, "engines": len(state().engine_ids)})


@bp.get("/api/fleet")
def api_fleet():
    s = state()
    rows = []
    for eid in s.engine_ids:
        r = s.summary[eid]
        rows.append({
            "engine_id": eid, "cycles": r["cycle"], "predicted_rul": r["predicted_rul"],
            "health_index": r["health_index"], "failure_probability": r["failure_probability"],
            "status": r["status"], "likely_component": r["likely_component"],
        })
    counts = {k: sum(1 for r in rows if r["status"] == k) for k in ("critical", "warning", "healthy")}
    avg = float(np.mean([r["predicted_rul"] for r in rows])) if rows else 0.0
    return jsonify(clean({"engines": rows, "counts": counts, "avg_rul": round(avg, 1), "total": len(rows)}))


@bp.get("/api/engine/<int:engine_id>")
def api_engine(engine_id: int):
    s = state()
    if engine_id not in s.history:
        return api_error(f"engine {engine_id} not found", 404)
    hist = s.history[engine_id]
    preds = s.preds[s.preds["engine_id"] == engine_id].sort_values("cycle")
    truth = hist.set_index("cycle")["rul"].clip(upper=config.RUL_CAP)
    payload = {
        "engine_id": engine_id,
        "summary": s.summary[engine_id],
        "cycles": hist["cycle"].tolist(),
        "sensors": {n: hist[n].round(4).tolist() for n in SENSOR_NAMES},
        "sensor_meta": [{"name": x.name, "label": x.label, "unit": x.unit} for x in SENSORS],
        "pred_cycles": preds["cycle"].tolist(),
        "pred_rul": preds["pred_rul"].round(2).tolist(),
        "fail_prob": preds["fail_prob"].round(4).tolist(),
        "true_rul": [float(truth.loc[c]) for c in preds["cycle"]],   # simulated ground truth
        "true_mode": MODE_NAMES[int(hist["fault_mode"].iloc[0])],
    }
    return jsonify(clean(payload))


def _parse_history(payload) -> pd.DataFrame:
    if not isinstance(payload, dict) or "history" not in payload:
        raise ValueError('body must be JSON like {"history": [{"cycle": 1, "fan_speed": ...}, ...]}')
    rows = payload["history"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("'history' must be a non-empty list of cycle records")
    if len(rows) > MAX_HISTORY_ROWS:
        raise ValueError(f"'history' is limited to {MAX_HISTORY_ROWS} cycles")
    if not all(isinstance(r, dict) for r in rows):
        raise ValueError("every history entry must be an object")
    df = pd.DataFrame(rows)
    missing = [c for c in ["cycle"] + SENSOR_NAMES if c not in df.columns]
    if missing:
        raise ValueError(f"missing fields: {', '.join(missing)}")
    df = df[["cycle"] + SENSOR_NAMES]
    try:
        df = df.apply(pd.to_numeric, errors="raise")
    except (ValueError, TypeError):
        raise ValueError("all values must be numeric") from None
    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError("values must be finite numbers (no null / NaN / Infinity)")
    if df["cycle"].duplicated().any():
        raise ValueError("cycle numbers must be unique")
    df = df.sort_values("cycle").reset_index(drop=True)
    if len(df) < config.MIN_HISTORY:
        raise ValueError(f"need at least {config.MIN_HISTORY} cycles of history, got {len(df)}")
    return df


@bp.post("/api/predict")
def api_predict():
    payload = request.get_json(silent=True)
    try:
        df = _parse_history(payload)
    except ValueError as e:
        return api_error(str(e))
    return jsonify(clean(state().predictor.predict_history(df)))


def inject_fault(hist: pd.DataFrame, mode: str, severity: float, ramp: int = 40) -> pd.DataFrame:
    """Add a synthetic fault signature ramping up over the last ``ramp`` cycles."""
    out = hist.copy()
    if mode == "none" or severity <= 0:
        return out
    n = min(ramp, len(out))
    shape = np.linspace(0.0, 1.0, n)
    for s in SENSORS:
        coef = s.drift_hpc if mode == "hpc" else s.drift_fan
        out.loc[out.index[-n:], s.name] = out[s.name].iloc[-n:].to_numpy() + coef * s.noise * severity * shape
    return out


@bp.post("/api/whatif")
def api_whatif():
    p = request.get_json(silent=True)
    if not isinstance(p, dict):
        return api_error("body must be a JSON object")
    s = state()
    try:
        eid = int(p.get("engine_id"))
        cycle = int(p.get("cycle"))
        severity = float(p.get("severity", 0))
    except (TypeError, ValueError):
        return api_error("engine_id and cycle must be integers; severity must be a number")
    mode = p.get("mode", "none")
    if mode not in ("none", "hpc", "fan"):
        return api_error("mode must be one of: none, hpc, fan")
    if eid not in s.history:
        return api_error(f"engine {eid} not found", 404)
    if not math.isfinite(severity) or not 0 <= severity <= 2:
        return api_error("severity must be between 0 and 2")
    hist = s.history[eid]
    if not config.MIN_HISTORY <= cycle <= len(hist):
        return api_error(f"cycle must be between {config.MIN_HISTORY} and {len(hist)} for this engine")

    base = hist[hist["cycle"] <= cycle][["cycle"] + SENSOR_NAMES].reset_index(drop=True)
    scen = inject_fault(base, mode, severity)
    tail = 60
    payload = {
        "baseline": s.predictor.predict_history(base),
        "scenario": s.predictor.predict_history(scen),
        "cycles": base["cycle"].tail(tail).tolist(),
        "series": {n: {"baseline": base[n].tail(tail).round(4).tolist(),
                       "scenario": scen[n].tail(tail).round(4).tolist()} for n in SENSOR_NAMES},
        "sensor_meta": [{"name": x.name, "label": x.label, "unit": x.unit} for x in SENSORS],
        "max_cycle": len(hist),
    }
    return jsonify(clean(payload))


@bp.get("/api/engine/<int:engine_id>/length")
def api_engine_length(engine_id: int):
    s = state()
    if engine_id not in s.history:
        return api_error(f"engine {engine_id} not found", 404)
    return jsonify({"engine_id": engine_id, "cycles": len(s.history[engine_id]), "min_cycle": config.MIN_HISTORY})


@bp.get("/api/metrics")
def api_metrics():
    s = state()
    return jsonify(clean({"metrics": s.metrics, "economics": s.economics}))
