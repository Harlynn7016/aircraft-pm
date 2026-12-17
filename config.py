"""Central configuration for the Aircraft Predictive Maintenance System."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"

SEED = 42

# Fleet sizes used by the simulator
N_TRAIN = 150   # engines run to failure, used for training
N_TEST = 50     # engines observed up to a random point in life (the "live" fleet)
N_ECON = 100    # separate run-to-failure fleet for the maintenance cost study

# Modelling
RUL_CAP = 125          # remaining useful life is capped (early life is "healthy")
FAIL_HORIZON = 30      # "failure imminent" = fails within this many cycles
WARN_HORIZON = 60      # "warning" = fails within this many cycles
WINDOW = 30            # rolling window (cycles) for slope / volatility features
BASE_WINDOW = 10       # first cycles used as each engine's own baseline
SMOOTH = 5             # smoothing window for the current-condition feature
MIN_HISTORY = 10       # minimum cycles of history needed to make a prediction

# Alerting / maintenance policy
ALERT_RUL = 30         # predictive policy: pull engine when predicted RUL <= this
ALERT_PERSISTENCE = 3  # ... for this many consecutive cycles (debounce)

# Cost model (USD) used in the economic study
COST_PLANNED = 150_000      # planned shop visit / module replacement
COST_UNPLANNED = 750_000    # in-service failure (AOG, collateral damage, disruption)
SCHEDULED_INTERVAL = 130    # time-based policy: overhaul every N cycles
