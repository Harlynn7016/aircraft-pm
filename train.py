"""Train, compare and evaluate the predictive-maintenance models.

Three models are produced:

1. **RUL regressor** - predicts remaining useful life (cycles). Three algorithms are compared
   on a held-out slice of *engines* (never rows of the same engine) and the best is refit.
2. **Failure classifier** - probability that the engine fails within ``FAIL_HORIZON`` cycles.
3. **Fault diagnoser** - which component family is degrading (HPC vs fan/bearing).
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import (confusion_matrix, f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score, roc_curve,
                             precision_recall_curve)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .features import FEATURE_NAMES, build_features
from .simulate import SENSOR_NAMES, SENSOR_BY_NAME


def nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Asymmetric PHM08 score: late predictions are penalised more than early ones."""
    d = y_pred - y_true
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)))


def reg_metrics(y_true, y_pred) -> dict:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def attach_labels(feats: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Join ground-truth targets (RUL, fault mode) onto feature rows."""
    lab = raw[["engine_id", "cycle", "rul", "fault_mode"]]
    out = feats.merge(lab, on=["engine_id", "cycle"], how="left", validate="one_to_one")
    out["rul_cap"] = out["rul"].clip(upper=config.RUL_CAP)
    out["fail_soon"] = (out["rul"] <= config.FAIL_HORIZON).astype(int)
    return out


def candidates() -> dict:
    return {
        "Ridge regression": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Random forest": RandomForestRegressor(n_estimators=150, min_samples_leaf=5, max_features=0.5,
                                               n_jobs=-1, random_state=config.SEED),
        "Gradient boosting": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, max_leaf_nodes=24,
                                                           l2_regularization=1.0, random_state=config.SEED),
    }


def run_training(data: dict[str, pd.DataFrame], verbose: bool = True) -> dict:
    train_raw, test_raw = data["train"], data["test"]
    tr = attach_labels(build_features(train_raw), train_raw)
    te = attach_labels(build_features(test_raw), test_raw)

    # ---- model selection on a held-out slice of engines -----------------------------------
    rng = np.random.default_rng(config.SEED)
    engines = tr["engine_id"].unique()
    val_ids = set(rng.choice(engines, size=len(engines) // 4, replace=False))
    is_val = tr["engine_id"].isin(val_ids)
    comparison = {}
    for name, model in candidates().items():
        model.fit(tr.loc[~is_val, FEATURE_NAMES], tr.loc[~is_val, "rul_cap"])
        pred = np.clip(model.predict(tr.loc[is_val, FEATURE_NAMES]), 0, config.RUL_CAP)
        comparison[name] = reg_metrics(tr.loc[is_val, "rul_cap"], pred)
        if verbose:
            print(f"  validation  {name:<18} RMSE={comparison[name]['rmse']:.2f}  MAE={comparison[name]['mae']:.2f}")
    best_name = min(comparison, key=lambda n: comparison[n]["rmse"])

    # ---- refit best regressor on all training engines --------------------------------------
    regressor = candidates()[best_name]
    regressor.fit(tr[FEATURE_NAMES], tr["rul_cap"])
    classifier = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=24,
                                                l2_regularization=1.0, random_state=config.SEED)
    classifier.fit(tr[FEATURE_NAMES], tr["fail_soon"])
    near = tr[tr["rul"] <= config.WARN_HORIZON + 20]          # diagnose once symptoms are visible
    diagnoser = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_leaf_nodes=16,
                                               random_state=config.SEED)
    diagnoser.fit(near[FEATURE_NAMES], near["fault_mode"])     # classes_: [0 = HPC, 1 = fan]

    # ---- test-set evaluation ---------------------------------------------------------------
    te = te.copy()
    te["pred_rul"] = np.clip(regressor.predict(te[FEATURE_NAMES]), 0, config.RUL_CAP)
    te["fail_prob"] = classifier.predict_proba(te[FEATURE_NAMES])[:, 1]
    last = te.sort_values("cycle").groupby("engine_id").tail(1)

    all_cmp = {name: None for name in comparison}
    for name, model in candidates().items():                    # test RMSE for every candidate
        if name == best_name:
            p = te["pred_rul"]
        else:
            model.fit(tr[FEATURE_NAMES], tr["rul_cap"])
            p = np.clip(model.predict(te[FEATURE_NAMES]), 0, config.RUL_CAP)
        all_cmp[name] = reg_metrics(te["rul_cap"], p)

    reg_all = reg_metrics(te["rul_cap"], te["pred_rul"])
    reg_last = reg_metrics(last["rul_cap"], last["pred_rul"])
    reg_last["nasa_score"] = nasa_score(last["rul_cap"].to_numpy(), last["pred_rul"].to_numpy())

    # error by true-RUL bucket (all test rows)
    bins = [0, 15, 30, 50, 75, 100, 126]
    te["bucket"] = pd.cut(te["rul_cap"], bins=bins, right=False,
                          labels=[f"{a}-{b - 1}" for a, b in zip(bins[:-1], bins[1:])])
    by_bucket = {str(k): float(np.sqrt(mean_squared_error(g["rul_cap"], g["pred_rul"])))
                 for k, g in te.groupby("bucket", observed=True)}

    y, p = te["fail_soon"], te["fail_prob"]
    yhat = (p >= 0.5).astype(int)
    fpr, tpr, _ = roc_curve(y, p)
    prec, rec, _ = precision_recall_curve(y, p)
    step_roc = max(1, len(fpr) // 60)
    step_pr = max(1, len(prec) // 60)
    clf = {
        "roc_auc": float(roc_auc_score(y, p)),
        "precision": float(precision_score(y, yhat)),
        "recall": float(recall_score(y, yhat)),
        "f1": float(f1_score(y, yhat)),
        "confusion": confusion_matrix(y, yhat).tolist(),     # [[TN, FP], [FN, TP]]
        "positive_rate": float(y.mean()),
        "roc_curve": {"fpr": fpr[::step_roc].round(4).tolist(), "tpr": tpr[::step_roc].round(4).tolist()},
        "pr_curve": {"recall": rec[::step_pr].round(4).tolist(), "precision": prec[::step_pr].round(4).tolist()},
    }

    # diagnosis accuracy once failure is within the warning horizon
    d_rows = te[te["rul"] <= config.WARN_HORIZON]
    d_pred = (diagnoser.predict_proba(d_rows[FEATURE_NAMES])[:, 0] < 0.5).astype(int)   # 1 = fan
    diag_acc = float((d_pred == d_rows["fault_mode"].to_numpy()).mean()) if len(d_rows) else None

    # permutation importance, grouped per sensor
    sample = te.sample(n=min(4000, len(te)), random_state=config.SEED)
    pi = permutation_importance(regressor, sample[FEATURE_NAMES], sample["rul_cap"], n_repeats=3,
                                random_state=config.SEED, scoring="neg_root_mean_squared_error", n_jobs=1)
    imp = pd.Series(pi.importances_mean, index=FEATURE_NAMES).clip(lower=0)
    per_sensor = {SENSOR_BY_NAME[s].label: float(sum(imp[f"{s}_{k}"] for k in ("dev", "slope", "std")))
                  for s in SENSOR_NAMES}
    per_sensor["Engine age (cycles)"] = float(imp["cycle"])
    total = sum(per_sensor.values()) or 1.0
    per_sensor = {k: v / total for k, v in sorted(per_sensor.items(), key=lambda kv: -kv[1])}

    metrics = {
        "best_model": best_name,
        "n_train_engines": int(train_raw["engine_id"].nunique()),
        "n_test_engines": int(test_raw["engine_id"].nunique()),
        "n_train_rows": int(len(tr)),
        "n_features": len(FEATURE_NAMES),
        "validation": comparison,
        "test_all_cycles": all_cmp,
        "regression_all_cycles": reg_all,
        "regression_last_cycle": reg_last,
        "rmse_by_rul_bucket": by_bucket,
        "classification": clf,
        "diagnosis_accuracy": diag_acc,
        "feature_importance": per_sensor,
        "scatter_last_cycle": [{"x": round(float(a), 1), "y": round(float(b), 1)}
                               for a, b in zip(last["rul_cap"], last["pred_rul"])],
        "fail_horizon": config.FAIL_HORIZON,
        "rul_cap": config.RUL_CAP,
    }

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"regressor": regressor, "classifier": classifier, "diagnoser": diagnoser,
                 "model_name": best_name, "features": FEATURE_NAMES},
                config.MODEL_DIR / "apms_models.joblib", compress=3)
    return {"metrics": metrics, "regressor": regressor, "classifier": classifier, "diagnoser": diagnoser,
            "test_scored": te}


def save_metrics(metrics: dict) -> None:
    with open(config.MODEL_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
