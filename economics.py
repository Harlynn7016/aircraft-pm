"""Maintenance-strategy cost study on a separate run-to-failure fleet.

Three policies are simulated on the same engines:

* **Reactive**   - run to failure, repair afterwards.
* **Scheduled**  - overhaul every ``SCHEDULED_INTERVAL`` cycles regardless of condition.
* **Predictive** - pull the engine when the ML model's predicted RUL stays at or below the
  alert threshold for ``ALERT_PERSISTENCE`` consecutive cycles.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .features import build_features
from .predictor import Predictor


def _summarise(name: str, removal_cycle: np.ndarray, life: np.ndarray) -> dict:
    failed = removal_cycle >= life                        # still flying at end of life = in-service failure
    removal = np.minimum(removal_cycle, life)
    cost = np.where(failed, config.COST_UNPLANNED, config.COST_PLANNED)
    return {
        "policy": name,
        "unplanned_failures": int(failed.sum()),
        "life_utilisation_pct": float(100.0 * (removal / life).mean()),
        "total_cost_musd": float(cost.sum() / 1e6),
        "cost_per_1000_cycles_usd": float(cost.sum() / removal.sum() * 1000.0),
        "mean_cycles_flown": float(removal.mean()),
    }


def predictive_removal(pred_rul: pd.DataFrame, life: pd.Series, threshold: float, persistence: int) -> np.ndarray:
    """First cycle at which predicted RUL <= threshold for ``persistence`` consecutive cycles."""
    out = []
    for eid, g in pred_rul.sort_values("cycle").groupby("engine_id"):
        below = (g["pred_rul"].to_numpy() <= threshold).astype(int)
        run = np.convolve(below, np.ones(persistence, dtype=int), mode="full")[: len(below)]
        hits = np.where(run >= persistence)[0]
        out.append(int(g["cycle"].to_numpy()[hits[0]]) if len(hits) else int(life[eid]))
    return np.array(out)


def run_economics(predictor: Predictor, econ_raw: pd.DataFrame) -> dict:
    life = econ_raw.groupby("engine_id")["life"].first()
    scored = predictor.score_features(build_features(econ_raw))
    ids = life.index.to_numpy()
    life_arr = life.to_numpy()

    reactive = _summarise("Reactive (run to failure)", life_arr.copy(), life_arr)
    scheduled = _summarise(f"Scheduled (every {config.SCHEDULED_INTERVAL} cycles)",
                           np.full(len(ids), config.SCHEDULED_INTERVAL), life_arr)
    removal = predictive_removal(scored, life, config.ALERT_RUL, config.ALERT_PERSISTENCE)
    predictive = _summarise("Predictive (ML)", removal, life_arr)

    # sensitivity of the predictive policy to its alert threshold
    sweep = []
    for thr in range(10, 71, 5):
        r = predictive_removal(scored, life, thr, config.ALERT_PERSISTENCE)
        s = _summarise("x", r, life_arr)
        sweep.append({"threshold": thr, "unplanned_failures": s["unplanned_failures"],
                      "life_utilisation_pct": s["life_utilisation_pct"],
                      "cost_per_1000_cycles_usd": s["cost_per_1000_cycles_usd"]})

    saving_vs_reactive = 100 * (1 - predictive["cost_per_1000_cycles_usd"] / reactive["cost_per_1000_cycles_usd"])
    saving_vs_sched = 100 * (1 - predictive["cost_per_1000_cycles_usd"] / scheduled["cost_per_1000_cycles_usd"])
    return {
        "policies": [reactive, scheduled, predictive],
        "threshold_sweep": sweep,
        "saving_vs_reactive_pct": float(saving_vs_reactive),
        "saving_vs_scheduled_pct": float(saving_vs_sched),
        "n_engines": int(len(ids)),
        "alert_rul": config.ALERT_RUL,
        "alert_persistence": config.ALERT_PERSISTENCE,
        "cost_planned": config.COST_PLANNED,
        "cost_unplanned": config.COST_UNPLANNED,
    }
