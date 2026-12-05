"""Runtime configuration (env) and the frozen decision policy (code, not env).

Policy constants live here on purpose: the brief forbids runtime settings overriding
drift/quality criteria during replay. Rationale for each value is in DECISIONS.md.
"""
import os

# ---- runtime configuration (environment) ----
ROLL_NO = os.getenv("ROLL_NO", "")
DATA_MODE = os.getenv("DATA_MODE", "offline").lower()
DATASET_PATH = os.getenv("DATASET_PATH", "data/nvda.csv")
MARKET_API_URL = os.getenv("MARKET_API_URL", "").rstrip("/")
MARKET_API_TOKEN = os.getenv("MARKET_API_TOKEN", "")
SESSION_ID = os.getenv("SESSION_ID", "")
POLL_SECONDS = float(os.getenv("POLL_SECONDS", "5"))
BARS_LIMIT = int(os.getenv("BARS_LIMIT", "750"))
EVIDENCE_PATH = os.getenv("EVIDENCE_PATH", "evidence")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "")

# ---- frozen policy ----
SYMBOL = "NVDA"
MIN_TRAIN_ROWS = 250          # labeled, feature-complete rows needed to (re)train
HOLDOUT_FRACTION = 0.2        # most recent share of labeled rows used as the gate holdout
BASELINE_WINDOW = 60          # brief's baseline: UP rate over the last 60 labels, clipped
BASELINE_CLIP = (0.05, 0.95)
GATE_MAX_BRIER_MARGIN = 0.0   # candidate Brier must be <= incumbent and <= baseline (+ margin)
BOOTSTRAP_MAX_BRIER = 0.25   # first model (no incumbent) must at least beat an always-0.5 forecast
DRIFT_WINDOW = 20             # recent bars tested; short so a shift is caught within ~10-15 replay events
DRIFT_REFERENCE = 250         # ~1 trading year before the recent window
DRIFT_KS_PVALUE = 0.01        # two-sample KS on daily log returns; 1.2% alarm rate on clean history
DRIFT_VOLUME_LOG_RATIO = 0.92 # |log median volume shift| > ln(2.5); clean-history p99 = 0.83
PERF_WINDOW = 20              # matured predictions needed before performance drift is judged
PERF_BRIER_MARGIN = 0.05      # model rolling Brier worse than baseline by this much = bias alert
MIN_BARS_TO_PREDICT = 21      # longest feature window (20) + today
