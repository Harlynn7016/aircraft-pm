"""Feature engineering: turn raw sensor histories into model-ready condition indicators.

For every engine and every cycle ``t`` (using ONLY data up to ``t`` - no leakage) we compute,
per sensor:

* ``<s>_dev``   - smoothed current value minus the engine's own early-life baseline
* ``<s>_slope`` - linear trend (units per cycle) over the last ``WINDOW`` cycles
* ``<s>_std``   - volatility over the last ``WINDOW`` cycles

plus the engine age (``cycle``). Self-baselining removes engine-to-engine manufacturing
offsets so the model sees degradation rather than identity.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .simulate import SENSOR_NAMES

FEATURE_NAMES: list[str] = (
    ["cycle"]
    + [f"{s}_dev" for s in SENSOR_NAMES]
    + [f"{s}_slope" for s in SENSOR_NAMES]
    + [f"{s}_std" for s in SENSOR_NAMES]
)


def _engine_features(d: pd.DataFrame) -> pd.DataFrame:
    d = d.sort_values("cycle")
    t = pd.Series(d["cycle"].to_numpy(dtype=float))
    w, mp = config.WINDOW, 5
    mt = t.rolling(w, min_periods=mp).mean()
    var_t = (t * t).rolling(w, min_periods=mp).mean() - mt**2

    feats: dict[str, np.ndarray] = {
        "engine_id": d["engine_id"].to_numpy(),
        "cycle": d["cycle"].to_numpy(),
    }
    for s in SENSOR_NAMES:
        x = pd.Series(d[s].to_numpy(dtype=float))
        baseline = x.iloc[: config.BASE_WINDOW].mean()
        feats[f"{s}_dev"] = (x.rolling(config.SMOOTH, min_periods=1).mean() - baseline).to_numpy()
        mx = x.rolling(w, min_periods=mp).mean()
        cov = (x * t).rolling(w, min_periods=mp).mean() - mx * mt
        feats[f"{s}_slope"] = (cov / var_t).to_numpy()
        feats[f"{s}_std"] = x.rolling(w, min_periods=mp).std().to_numpy()
    return pd.DataFrame(feats)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return one feature row per (engine_id, cycle) with at least MIN_HISTORY cycles of history."""
    frames = [_engine_features(g) for _, g in df.groupby("engine_id", sort=True)]
    out = pd.concat(frames, ignore_index=True)
    out = out[out["cycle"] >= config.MIN_HISTORY].reset_index(drop=True)
    return out


def latest_features(history: pd.DataFrame) -> pd.DataFrame:
    """Feature row for the most recent cycle of a single engine's history."""
    feats = build_features(history.assign(engine_id=0))
    if feats.empty:
        raise ValueError(f"need at least {config.MIN_HISTORY} cycles of history")
    return feats.tail(1).reset_index(drop=True)
