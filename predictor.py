"""Inference layer: load trained models and score engine sensor histories."""
from __future__ import annotations

import json
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

from . import config
from .features import FEATURE_NAMES, build_features, latest_features
from .simulate import MODE_NAMES, SENSOR_NAMES, SENSOR_BY_NAME


def status_from(rul: float, prob: float) -> str:
    """Map predicted RUL / failure probability to an operational status."""
    if rul <= config.FAIL_HORIZON or prob >= 0.80:
        return "critical"
    if rul <= config.WARN_HORIZON or prob >= 0.40:
        return "warning"
    return "healthy"


RECOMMENDATIONS = {
    "critical": "Remove from service at the next opportunity and schedule an unplanned shop visit.",
    "warning": "Plan a maintenance slot within the next 30 cycles and order spare modules.",
    "healthy": "No action required. Continue routine monitoring.",
}


@dataclass
class Predictor:
    regressor: object
    classifier: object
    diagnoser: object
    model_name: str

    @classmethod
    def load(cls, model_dir=config.MODEL_DIR) -> "Predictor":
        bundle = joblib.load(model_dir / "apms_models.joblib")
        return cls(bundle["regressor"], bundle["classifier"], bundle["diagnoser"], bundle["model_name"])

    # ---- batch scoring (one row per cycle) ----------------------------------------------
    def score_features(self, feats: pd.DataFrame) -> pd.DataFrame:
        X = feats[FEATURE_NAMES]
        out = feats[["engine_id", "cycle"]].copy()
        out["pred_rul"] = np.clip(self.regressor.predict(X), 0, config.RUL_CAP)
        out["fail_prob"] = self.classifier.predict_proba(X)[:, 1]
        out["hpc_prob"] = self.diagnoser.predict_proba(X)[:, 0]
        return out

    def score_fleet_history(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.score_features(build_features(df))

    # ---- single engine ------------------------------------------------------------------
    def predict_history(self, history: pd.DataFrame) -> dict:
        feats = latest_features(history)
        row = self.score_features(feats).iloc[0]
        rul, prob = float(row["pred_rul"]), float(row["fail_prob"])
        status = status_from(rul, prob)
        hpc = float(row["hpc_prob"])
        mode = 0 if hpc >= 0.5 else 1
        drivers = self._drivers(feats.iloc[0])
        return {
            "cycle": int(row["cycle"]),
            "predicted_rul": round(rul, 1),
            "failure_probability": round(prob, 4),
            "health_index": round(100.0 * rul / config.RUL_CAP, 1),
            "status": status,
            "likely_component": MODE_NAMES[mode] if status != "healthy" else None,
            "component_confidence": round(max(hpc, 1 - hpc), 3) if status != "healthy" else None,
            "recommendation": RECOMMENDATIONS[status],
            "top_drivers": drivers,
        }

    @staticmethod
    def _drivers(feat_row: pd.Series, k: int = 4) -> list[dict]:
        """Sensors that have moved most from their own baseline, in noise-sigma units."""
        items = []
        for name in SENSOR_NAMES:
            s = SENSOR_BY_NAME[name]
            z = float(feat_row[f"{name}_dev"]) / s.noise
            items.append({"sensor": name, "label": s.label, "unit": s.unit,
                          "shift_sigma": round(z, 1), "shift": round(float(feat_row[f"{name}_dev"]), 3)})
        items.sort(key=lambda d: abs(d["shift_sigma"]), reverse=True)
        return items[:k]


def load_metrics() -> dict:
    with open(config.MODEL_DIR / "metrics.json") as f:
        return json.load(f)
