"""Static report figures (PNG) generated from the pipeline results."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import config
from .simulate import SENSOR_BY_NAME

NAVY, BLUE, TEAL, AMBER, RED, GREY = "#12263f", "#2f6fed", "#12a594", "#f5a524", "#e5484d", "#8b97a8"


def _style():
    plt.rcParams.update({
        "figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#c7cfdb", "axes.labelcolor": NAVY, "xtick.color": NAVY, "ytick.color": NAVY,
        "axes.titleweight": "bold", "axes.titlecolor": NAVY, "font.size": 10, "axes.grid": True,
        "grid.color": "#e6ebf2", "grid.linewidth": 0.8, "axes.axisbelow": True,
    })


def _save(fig, name):
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / name, bbox_inches="tight")
    plt.close(fig)


def make_figures(metrics: dict, econ: dict, data: dict) -> None:
    _style()
    train = data["train"]

    # 1 - sensor degradation by fault mode
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, sname in zip(axes, ["hpc_temp", "vibration", "oil_pressure"]):
        s = SENSOR_BY_NAME[sname]
        for mode, col in [(0, BLUE), (1, RED)]:
            eng = train[train["fault_mode"] == mode]["engine_id"].unique()[:6]
            for e in eng:
                d = train[train["engine_id"] == e]
                ax.plot(d["rul"], d[sname].rolling(5, min_periods=1).mean(), color=col, alpha=0.5, lw=1)
        ax.invert_xaxis()
        ax.set(title=s.label, xlabel="Cycles before failure", ylabel=s.unit)
    axes[0].plot([], [], color=BLUE, label="HPC degradation")
    axes[0].plot([], [], color=RED, label="Fan / bearing wear")
    axes[0].legend(frameon=False)
    _save(fig, "01_sensor_degradation.png")

    # 2 - model comparison
    names = list(metrics["test_all_cycles"])
    rmse = [metrics["test_all_cycles"][n]["rmse"] for n in names]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    bars = ax.bar(names, rmse, color=[GREY if n != metrics["best_model"] else BLUE for n in names])
    ax.bar_label(bars, fmt="%.1f", padding=2)
    ax.set(title="Test RMSE by model (cycles, lower is better)", ylabel="RMSE")
    _save(fig, "02_model_comparison.png")

    # 3 - predicted vs actual
    pts = metrics["scatter_last_cycle"]
    x, y = np.array([p["x"] for p in pts]), np.array([p["y"] for p in pts])
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.scatter(x, y, color=BLUE, alpha=0.8, edgecolor="white")
    ax.plot([0, config.RUL_CAP], [0, config.RUL_CAP], color=RED, ls="--", lw=1.2, label="Perfect")
    ax.set(title="Predicted vs actual RUL (last cycle)", xlabel="Actual RUL", ylabel="Predicted RUL")
    ax.legend(frameon=False)
    _save(fig, "03_pred_vs_actual.png")

    # 4 - feature importance
    imp = list(metrics["feature_importance"].items())[:8][::-1]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.barh([k for k, _ in imp], [100 * v for _, v in imp], color=TEAL)
    ax.set(title="What drives the RUL prediction (% importance)")
    _save(fig, "04_feature_importance.png")

    # 5 - ROC + confusion matrix
    c = metrics["classification"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    axes[0].plot(c["roc_curve"]["fpr"], c["roc_curve"]["tpr"], color=BLUE, lw=2, label=f"AUC = {c['roc_auc']:.3f}")
    axes[0].plot([0, 1], [0, 1], color=GREY, ls="--")
    axes[0].set(title="ROC: failure within 30 cycles", xlabel="False positive rate", ylabel="True positive rate")
    axes[0].legend(frameon=False)
    cm = np.array(c["confusion"])
    axes[1].imshow(cm, cmap="Blues")
    axes[1].grid(False)
    for i in range(2):
        for j in range(2):
            axes[1].text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                         color="white" if cm[i, j] > cm.max() / 2 else NAVY, fontsize=13, fontweight="bold")
    axes[1].set(title="Confusion matrix", xticks=[0, 1], yticks=[0, 1],
                xticklabels=["Healthy", "Fails soon"], yticklabels=["Healthy", "Fails soon"],
                xlabel="Predicted", ylabel="Actual")
    _save(fig, "05_classifier.png")

    # 6 - error by RUL bucket
    b = metrics["rmse_by_rul_bucket"]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    bars = ax.bar(list(b), list(b.values()), color=AMBER)
    ax.bar_label(bars, fmt="%.1f", padding=2)
    ax.set(title="RMSE by true remaining life (cycles)", xlabel="True RUL bucket", ylabel="RMSE")
    _save(fig, "06_error_by_bucket.png")

    # 7 - cost study
    pol = econ["policies"]
    short = ["Reactive", "Scheduled", "Predictive"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, key, title, fmt in [(axes[0], "cost_per_1000_cycles_usd", "Cost per 1,000 flight cycles (USD)", "{:,.0f}"),
                                (axes[1], "life_utilisation_pct", "Engine life utilised (%)", "{:.1f}"),
                                (axes[2], "unplanned_failures", "Unplanned in-service failures", "{:d}")]:
        vals = [p[key] for p in pol]
        bars = ax.bar(short, vals, color=[RED, AMBER, TEAL])
        ax.bar_label(bars, labels=[fmt.format(v) for v in vals], padding=2)
        ax.set_title(title, fontsize=10)
    _save(fig, "07_cost_study.png")

    # 8 - threshold sweep
    sw = econ["threshold_sweep"]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot([s["threshold"] for s in sw], [s["life_utilisation_pct"] for s in sw], color=BLUE, marker="o")
    ax.set(xlabel="Alert threshold (predicted RUL, cycles)", ylabel="Life utilised (%)",
           title="Alert threshold trade-off")
    ax2 = ax.twinx()
    ax2.plot([s["threshold"] for s in sw], [s["unplanned_failures"] for s in sw], color=RED, marker="s")
    ax2.set_ylabel("Unplanned failures", color=RED)
    ax2.grid(False)
    _save(fig, "08_threshold_sweep.png")
