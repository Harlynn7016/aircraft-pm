#!/usr/bin/env python3
"""End-to-end pipeline: simulate data -> train models -> evaluate -> cost study -> figures.

Usage:  python run_pipeline.py
Outputs: data/*.csv, models/apms_models.joblib, models/metrics.json, models/economics.json,
         data/test_fleet_predictions.csv, reports/figures/*.png
"""
import json
import time

import pandas as pd

from apms import config
from apms.economics import run_economics
from apms.plots import make_figures
from apms.predictor import Predictor
from apms.simulate import generate_all
from apms.train import run_training, save_metrics


def main() -> None:
    t0 = time.time()
    print("[1/5] Simulating engine fleets ...")
    data = generate_all(save=True)
    for k, v in data.items():
        print(f"      {k:<5} {v['engine_id'].nunique():>4} engines, {len(v):>6} cycles")

    print("[2/5] Training and comparing models ...")
    result = run_training(data)
    metrics = result["metrics"]
    save_metrics(metrics)
    print(f"      best regressor: {metrics['best_model']}")

    print("[3/5] Scoring the live (test) fleet ...")
    predictor = Predictor.load()
    scored = predictor.score_fleet_history(data["test"])
    scored.round(4).to_csv(config.DATA_DIR / "test_fleet_predictions.csv", index=False)

    print("[4/5] Maintenance cost study ...")
    econ = run_economics(predictor, data["econ"])
    with open(config.MODEL_DIR / "economics.json", "w") as f:
        json.dump(econ, f, indent=2)

    print("[5/5] Rendering figures ...")
    make_figures(metrics, econ, data)

    r, c = metrics["regression_last_cycle"], metrics["classification"]
    print(f"\nDone in {time.time() - t0:.0f}s")
    print(f"  RUL (last cycle, {metrics['n_test_engines']} engines): RMSE={r['rmse']:.2f}  MAE={r['mae']:.2f}  R2={r['r2']:.3f}")
    print(f"  Failure<={config.FAIL_HORIZON} cycles: AUC={c['roc_auc']:.3f}  precision={c['precision']:.3f}  recall={c['recall']:.3f}")
    for p in econ["policies"]:
        print(f"  {p['policy']:<32} failures={p['unplanned_failures']:>3}  life used={p['life_utilisation_pct']:.1f}%  "
              f"cost/1000cyc=${p['cost_per_1000_cycles_usd']:,.0f}")


if __name__ == "__main__":
    main()
