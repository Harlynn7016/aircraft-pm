"""Synthetic turbofan engine run-to-failure data generator.

Each engine has a hidden life ``L`` (cycles to failure) and one of two fault modes:

* ``0`` - HPC (high-pressure compressor) degradation: temperatures, fuel flow and core
  speed rise while compressor pressure falls.
* ``1`` - Fan / bearing wear: vibration rises sharply, oil pressure and fan speed fall.

Sensors drift along a convex wear curve ``h(t) = (t / L) ** p`` on top of per-engine
manufacturing offsets, a shared operating-load factor and sensor noise. The structure
mimics public turbofan benchmarks (e.g. NASA C-MAPSS) without needing a download.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config


@dataclass(frozen=True)
class Sensor:
    name: str
    label: str
    unit: str
    base: float          # nominal value of a healthy engine
    noise: float         # measurement noise (1 sigma)
    offset_sd: float     # engine-to-engine manufacturing spread (1 sigma)
    drift_hpc: float     # end-of-life drift for HPC fault, in units of ``noise``
    drift_fan: float     # end-of-life drift for fan/bearing fault, in units of ``noise``
    load: float          # sensitivity to the shared operating-load factor (units of noise)


SENSORS: list[Sensor] = [
    Sensor("fan_speed", "Fan speed", "rpm", 2388.0, 4.0, 6.0, 1.0, -9.0, 0.8),
    Sensor("core_speed", "Core speed", "rpm", 9050.0, 14.0, 25.0, 9.0, 2.0, 0.9),
    Sensor("lpc_temp", "LPC outlet temp", "°C", 475.0, 1.5, 2.5, 5.0, 4.0, 0.7),
    Sensor("hpc_temp", "HPC outlet temp", "°C", 590.0, 2.0, 3.5, 12.0, 3.0, 0.8),
    Sensor("lpt_temp", "LPT outlet temp", "°C", 760.0, 2.5, 4.0, 9.0, 6.0, 0.8),
    Sensor("hpc_pressure", "HPC outlet pressure", "psia", 553.0, 0.6, 1.0, -8.0, -2.0, 0.6),
    Sensor("fuel_flow", "Fuel flow", "pph", 520.0, 1.8, 3.0, 8.0, 4.0, 0.9),
    Sensor("vibration", "Vibration", "mm/s", 2.1, 0.08, 0.1, 3.0, 14.0, 0.3),
    Sensor("oil_pressure", "Oil pressure", "psi", 62.0, 0.7, 1.2, -2.0, -9.0, 0.2),
    Sensor("egt_margin", "EGT margin", "°C", 55.0, 1.5, 3.0, -10.0, -5.0, 0.7),
]
SENSOR_NAMES: list[str] = [s.name for s in SENSORS]
SENSOR_BY_NAME = {s.name: s for s in SENSORS}
MODE_NAMES = {0: "HPC degradation", 1: "Fan / bearing wear"}


def _simulate_engine(rng: np.random.Generator, engine_id: int, truncate: bool) -> pd.DataFrame:
    life = int(np.clip(rng.normal(220, 45), 130, 340))
    mode = int(rng.random() < 0.4)                    # 0 = HPC, 1 = fan/bearing
    power = float(rng.uniform(1.8, 2.6))              # wear-curve convexity
    n_cycles = life
    if truncate:                                      # observed part-way through life
        n_cycles = max(40, int(life * rng.uniform(0.35, 0.97)))
        n_cycles = min(n_cycles, life - 1)

    cycles = np.arange(1, n_cycles + 1)
    wear = (cycles / life) ** power                   # 0 -> 1 at failure
    load = rng.normal(0.0, 1.0, n_cycles)             # shared operating-condition factor

    data = {"engine_id": engine_id, "cycle": cycles}
    for s in SENSORS:
        drift = s.drift_fan if mode == 1 else s.drift_hpc
        offset = rng.normal(0.0, s.offset_sd)
        noise = rng.normal(0.0, s.noise, n_cycles)
        values = s.base + offset + drift * s.noise * wear + s.load * s.noise * load + noise
        data[s.name] = np.round(values, 4)
    df = pd.DataFrame(data)
    df["rul"] = life - cycles                         # ground truth, never used as a feature
    df["fault_mode"] = mode
    df["life"] = life
    return df


def simulate_fleet(n_engines: int, seed: int, truncate: bool = False, id_start: int = 1) -> pd.DataFrame:
    """Simulate ``n_engines`` engines. ``truncate=True`` cuts each engine's history early."""
    rng = np.random.default_rng(seed)
    frames = [_simulate_engine(rng, id_start + i, truncate) for i in range(n_engines)]
    return pd.concat(frames, ignore_index=True)


def generate_all(save: bool = True) -> dict[str, pd.DataFrame]:
    """Create the train / test / economics fleets (distinct seeds, distinct engine ids)."""
    train = simulate_fleet(config.N_TRAIN, config.SEED, truncate=False, id_start=1)
    test = simulate_fleet(config.N_TEST, config.SEED + 1, truncate=True, id_start=1001)
    econ = simulate_fleet(config.N_ECON, config.SEED + 2, truncate=False, id_start=2001)
    out = {"train": train, "test": test, "econ": econ}
    if save:
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        for name, df in out.items():
            df.to_csv(config.DATA_DIR / f"{name}_fleet.csv", index=False)
    return out
