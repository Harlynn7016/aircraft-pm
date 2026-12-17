# Aircraft Predictive Maintenance System (APMS)

Predict turbofan engine and component failures **before they happen** using machine learning.
APMS simulates engine sensor data, trains models that estimate **remaining useful life (RUL)**,
**failure risk** and the **degrading component**, and serves everything in a web dashboard with a REST API.

## Quick start

```bash
pip install -r requirements.txt
python run_app.py            # opens on http://127.0.0.1:5000
```

The first run trains the models automatically (about one minute). To rebuild everything explicitly:

```bash
python run_pipeline.py       # simulate -> train -> evaluate -> cost study -> figures
python -m pytest -q          # 35 automated tests
```

Requires Python 3.10+. The dashboard works offline (Chart.js is bundled).

## What it does

| Layer | What happens |
|---|---|
| **Data** | `apms/simulate.py` generates run-to-failure histories for 300 engines with 10 sensors, two fault modes (HPC degradation, fan/bearing wear), engine-to-engine offsets, shared load effects and noise. |
| **Features** | `apms/features.py` builds 31 leakage-free indicators per cycle: deviation from the engine's own baseline, 30-cycle trend and volatility for every sensor, plus engine age. |
| **Models** | `apms/train.py` compares Ridge, Random Forest and Gradient Boosting for RUL (engine-wise validation), then trains a failure-within-30-cycles classifier and a fault-component diagnoser. |
| **Business case** | `apms/economics.py` simulates reactive, scheduled and ML-predictive maintenance on 100 unseen engines. |
| **Web app** | `webapp/` Flask dashboard: fleet health, engine drill-down, what-if fault injection, model and cost results. |

## Results (held-out engines)

| Metric | Value |
|---|---|
| RUL RMSE / MAE / R² (latest cycle, 50 engines) | 9.87 / 6.76 cycles / 0.924 |
| RUL RMSE (every cycle of every test engine) | 9.65 cycles (Ridge 10.37, Random forest 10.13) |
| RMSE when failure is within 15 cycles | 1.98 cycles |
| Failure-within-30-cycles ROC AUC | 0.997 (precision 70%, recall 72% at threshold 0.5) |
| Component diagnosis accuracy (RUL ≤ 60) | 100% on this simulated data |

Maintenance study (100 engines, planned visit $150k, in-service failure $750k):

| Policy | Unplanned failures | Life used | Cost per 1,000 cycles |
|---|---|---|---|
| Reactive | 100 | 100% | $3.41M |
| Scheduled (every 130 cycles) | 2 | 61% | $1.25M |
| **Predictive (ML)** | **0** | **87%** | **$0.78M** |

## Project layout

```
aircraft-predictive-maintenance/
├── run_app.py            start the web dashboard
├── run_pipeline.py       end-to-end training / evaluation pipeline
├── requirements.txt
├── apms/                 core library (no web code)
│   ├── config.py         all tunable constants
│   ├── simulate.py       sensor + degradation simulator
│   ├── features.py       feature engineering
│   ├── train.py          model comparison, training, evaluation
│   ├── predictor.py      inference, status rules, recommendations
│   ├── economics.py      maintenance-policy cost study
│   └── plots.py          report figures
├── webapp/               Flask app (routes, templates, static JS/CSS)
├── tests/                pytest suite (simulator, features, API, validation)
├── data/                 generated CSVs (created by the pipeline)
├── models/               trained models + metrics.json + economics.json
└── reports/figures/      PNG charts
```

## REST API

| Endpoint | Purpose |
|---|---|
| `GET /api/fleet` | status counts and one row per monitored engine |
| `GET /api/engine/<id>` | full sensor history, predicted vs true RUL, failure probability |
| `POST /api/predict` | score your own history: `{"history": [{"cycle": 1, "fan_speed": ..., ...}, ...]}` (≥ 10 cycles; fields: `cycle`, `fan_speed`, `core_speed`, `lpc_temp`, `hpc_temp`, `lpt_temp`, `hpc_pressure`, `fuel_flow`, `vibration`, `oil_pressure`, `egt_margin`) |
| `POST /api/whatif` | `{"engine_id": 1001, "cycle": 80, "mode": "hpc" \| "fan" \| "none", "severity": 0-2}` |
| `GET /api/metrics` | model metrics and cost study |
| `GET /healthz` | liveness check |

Invalid input returns HTTP 400 with `{"error": "..."}`.

## Status rules

* **Critical**: predicted RUL ≤ 30 cycles or failure probability ≥ 80%
* **Warning**: predicted RUL ≤ 60 cycles or failure probability ≥ 40%
* **Healthy**: otherwise

## Limitations (please read)

* The data is **simulated**. Real engines add operating-condition changes, maintenance events, missing data and more fault modes, so real-world accuracy will be lower. The 100% diagnosis accuracy in particular reflects well-separated simulated fault signatures.
* RUL is capped at 125 cycles (early-life remaining life is not predictable); the classifier threshold and alert policy should be tuned to an operator's own risk appetite and costs.
* Costs in the business case are illustrative assumptions (edit `apms/config.py`), not airline data.
* The classifier's precision/recall are measured on every cycle of the test engines, where only about 1% of rows are within 30 cycles of failure.
* This is a teaching / portfolio project and not certified for airworthiness decisions.

## Using real data

Swap `simulate.py` for a loader that returns the same columns (`engine_id`, `cycle`, the sensor columns, and `rul` / `fault_mode` / `life` for training). The NASA C-MAPSS turbofan dataset has the same structure.
