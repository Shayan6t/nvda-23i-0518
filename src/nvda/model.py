"""Features, labels, candidate models and chronological (past-only) evaluation."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, log_loss
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config

FEATURES = ["ret1", "ret2", "ret3", "ret4", "ret5", "mean5", "mean10", "mean20",
            "vol10", "vol20", "volume_z20", "range", "body"]


def frame(bars):
    """Feature rows for every bar. Row t uses bars <= t only; `y` uses t+1 and is NaN on the last row."""
    df = pd.DataFrame(bars).sort_values("date").reset_index(drop=True)
    r = np.log(df["close"]).diff()
    for k in range(1, 6):
        df[f"ret{k}"] = r.shift(k - 1)
    for w in (5, 10, 20):
        df[f"mean{w}"] = r.rolling(w).mean()
    for w in (10, 20):
        df[f"vol{w}"] = r.rolling(w).std()
    lv = np.log1p(df["volume"].astype(float))
    df["volume_z20"] = (lv - lv.rolling(20).mean()) / lv.rolling(20).std()
    df["range"] = (df["high"] - df["low"]) / df["close"]
    df["body"] = (df["close"] - df["open"]) / df["open"]
    nxt = df["close"].shift(-1)
    df["y"] = np.where(nxt.isna(), np.nan, (nxt > df["close"]).astype(float))  # ties -> 0 (DOWN)
    df["label_date"] = df["date"].shift(-1)
    return df


def labeled(df):
    """Rows usable for fitting: complete features and a known next-day label."""
    return df.dropna(subset=FEATURES + ["y"]).reset_index(drop=True)


def candidates():
    # Strongly regularised: daily direction is near-random, so calibration matters more than fit.
    return {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(C=0.002, max_iter=1000)),
        "hgb": HistGradientBoostingClassifier(max_depth=2, learning_rate=0.03, max_iter=100,
                                              l2_regularization=1.0, random_state=0),
    }


def baseline_prob(y_hist):
    """Brief's causal baseline: UP fraction of the last 60 known labels, clipped to [0.05, 0.95]."""
    recent = np.asarray(y_hist)[-config.BASELINE_WINDOW:]
    return float(np.clip(recent.mean() if len(recent) else 0.5, *config.BASELINE_CLIP))


def baseline_series(y_train, y_eval):
    """Baseline probability for each eval row, using only labels known before that row."""
    hist = list(y_train)
    out = []
    for y in y_eval:
        out.append(baseline_prob(hist))
        hist.append(y)
    return np.array(out)


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    m = {"brier": brier_score_loss(y, p), "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]),
         "accuracy": accuracy_score(y, p > 0.5), "n": int(len(y)), "up_rate": float(y.mean())}
    if len(set(y)) == 2:
        m["balanced_accuracy"] = balanced_accuracy_score(y, p > 0.5)
    return {k: float(v) if k != "n" else v for k, v in m.items()}


def walk_forward(data, n_splits=5):
    """Expanding-window CV: each fold trains strictly on earlier rows than it tests."""
    X, y = data[FEATURES].to_numpy(), data["y"].to_numpy()
    scores = {name: [] for name in [*candidates(), "baseline"]}
    for tr, te in TimeSeriesSplit(n_splits=n_splits).split(X):
        for name, est in candidates().items():
            scores[name].append(metrics(y[te], est.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1])["brier"])
        scores["baseline"].append(metrics(y[te], baseline_series(y[tr], y[te]))["brier"])
    return {name: float(np.mean(v)) for name, v in scores.items()}


def split_holdout(data):
    cut = int(len(data) * (1 - config.HOLDOUT_FRACTION))
    return data.iloc[:cut], data.iloc[cut:]
