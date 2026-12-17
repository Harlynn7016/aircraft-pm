"""Flask web application for the Aircraft Predictive Maintenance System."""
from __future__ import annotations

import json

import pandas as pd
from flask import Flask

from apms import config
from apms.predictor import Predictor


class AppState:
    """Everything the web app needs, loaded once at start-up."""

    def __init__(self, model_dir=config.MODEL_DIR, data_dir=config.DATA_DIR):
        self.predictor = Predictor.load(model_dir)
        self.fleet = pd.read_csv(data_dir / "test_fleet.csv")
        self.preds = pd.read_csv(data_dir / "test_fleet_predictions.csv")
        with open(model_dir / "metrics.json") as f:
            self.metrics = json.load(f)
        with open(model_dir / "economics.json") as f:
            self.economics = json.load(f)
        self.engine_ids = sorted(int(i) for i in self.fleet["engine_id"].unique())
        self.history = {eid: g.sort_values("cycle").reset_index(drop=True)
                        for eid, g in self.fleet.groupby("engine_id")}
        self.summary = {eid: self._summarise(eid) for eid in self.engine_ids}

    def _summarise(self, eid: int) -> dict:
        res = self.predictor.predict_history(self.history[eid])
        res["engine_id"] = eid
        return res


def create_app(model_dir=config.MODEL_DIR, data_dir=config.DATA_DIR) -> Flask:
    app = Flask(__name__)
    app.json.sort_keys = False      # keep metric / bucket order as written (Flask 3 default sorts)
    app.extensions["apms"] = AppState(model_dir, data_dir)

    from .routes import bp
    app.register_blueprint(bp)
    return app
