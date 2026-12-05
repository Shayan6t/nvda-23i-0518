"""Train a candidate, gate it against the incumbent and the baseline, promote or reject.

Registry lives in <EVIDENCE_PATH>/models/registry.json; the serving model's manifest is
<EVIDENCE_PATH>/model_manifest.json. Every decision is reported through `emit`.
"""
import hashlib
import json
import math
import os
import pickle
from datetime import datetime, timezone

import numpy as np

from . import config, model


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _dir():
    d = os.path.join(config.EVIDENCE_PATH, "models")
    os.makedirs(d, exist_ok=True)
    return d


def _sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)  # atomic: a crash never leaves a half-written registry


def registry():
    p = os.path.join(_dir(), "registry.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {"serving": None, "models": {}, "history": []}


def load_serving():
    """Return (estimator, entry) for the serving model, falling back to the last good promoted model."""
    reg = registry()
    promoted = [h["version"] for h in reg["history"] if h["decision"] == "PROMOTE"]
    order = [reg["serving"]] + [v for v in reversed(promoted) if v != reg["serving"]]
    for v in filter(None, order):
        e = reg["models"][v]
        try:
            if _sha(e["path"]) == e["model_sha256"]:
                with open(e["path"], "rb") as f:
                    return pickle.load(f), e
        except (OSError, pickle.UnpicklingError, EOFError):
            continue
    return None, None


def predict_proba(est, df):
    """P(UP) for the last row of a feature frame, or None if its features are incomplete."""
    row = df[model.FEATURES].iloc[[-1]]
    if row.isna().any(axis=None):
        return None
    p = float(est.predict_proba(row.to_numpy())[0, 1])
    return p if math.isfinite(p) and 0 <= p <= 1 else None


def _mlflow_log(version, params, metrics_, artifact, tags):
    """Log to MLflow if configured; training never fails because tracking is down."""
    if not config.MLFLOW_TRACKING_URI:
        return None
    try:
        import mlflow
        mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
        mlflow.set_experiment("nvda-direction")
        with mlflow.start_run(run_name=version) as run:
            mlflow.log_params(params)
            mlflow.log_metrics({k: v for k, v in metrics_.items() if isinstance(v, (int, float))})
            mlflow.set_tags(tags)
            mlflow.log_artifact(artifact)
            return run.info.run_id
    except Exception as exc:  # noqa: BLE001 - tracking is best-effort, decision still recorded locally
        print(f"mlflow logging failed: {exc}")
        return None


def train_and_gate(bars, data_sha256, data_version, trigger, emit=lambda *a, **k: None):
    """Full retrain cycle. Returns the decision: PROMOTE, REJECT, BLOCKED or FAILED."""
    data = model.labeled(model.frame(bars))
    if len(data) < config.MIN_TRAIN_ROWS:
        emit("TRAIN", "BLOCKED", {"reason": "insufficient_labeled_rows", "rows": len(data),
                                  "required": config.MIN_TRAIN_ROWS, "trigger": trigger})
        return "BLOCKED"

    reg = registry()
    version = f"nvda-v{len(reg['models']) + 1}"
    train, hold = model.split_holdout(data)
    Xh, yh = hold[model.FEATURES].to_numpy(), hold["y"].to_numpy()
    try:
        cand = model.candidates()["logreg"].fit(train[model.FEATURES].to_numpy(), train["y"].to_numpy())
        p_cand = cand.predict_proba(Xh)[:, 1]
        wf = model.walk_forward(data)
    except Exception as exc:  # noqa: BLE001 - a failed fit must not take down serving
        emit("TRAIN", "FAILED", {"error": str(exc), "trigger": trigger, "candidate": version})
        return "FAILED"
    emit("TRAIN", "COMPLETED", {"candidate": version, "rows": len(data), "train_rows": len(train),
                                "holdout_rows": len(hold), "label_cutoff": data["label_date"].iloc[-1],
                                "data_sha256": data_sha256, "data_version": data_version, "trigger": trigger})

    m_cand = model.metrics(yh, p_cand)
    m_base = model.metrics(yh, model.baseline_series(train["y"], yh))
    inc_est, inc = load_serving()
    # Compare with the incumbent only on holdout rows it never trained on (else it is graded in-sample).
    unseen = (hold["label_date"] > inc["trained_through"]).to_numpy() if inc else np.zeros(len(hold), bool)
    m_inc = m_cand_unseen = None
    if inc and unseen.sum() >= config.PERF_WINDOW:
        m_inc = model.metrics(yh[unseen], inc_est.predict_proba(Xh[unseen])[:, 1])
        m_cand_unseen = model.metrics(yh[unseen], p_cand[unseen])
    checks = {"probabilities_valid": bool(np.isfinite(p_cand).all() and ((p_cand >= 0) & (p_cand <= 1)).all())}
    if inc is None:  # bootstrap: the alternative is abstaining (scored Brier 1), so require only beating a coin flip
        checks["beats_coin_flip"] = m_cand["brier"] <= config.BOOTSTRAP_MAX_BRIER
    else:
        checks["beats_baseline"] = m_cand["brier"] <= m_base["brier"] + config.GATE_MAX_BRIER_MARGIN
        if m_inc is not None:
            checks["beats_incumbent"] = m_cand_unseen["brier"] <= m_inc["brier"] + config.GATE_MAX_BRIER_MARGIN
    passed = all(checks.values())
    emit("QUALITY_CHECK", "PASS" if passed else "FAIL", {
        "candidate": version, "incumbent": inc and inc["version"], "candidate_metrics": m_cand,
        "candidate_metrics_on_incumbent_unseen": m_cand_unseen, "incumbent_metrics": m_inc,
        "incumbent_unseen_rows": int(unseen.sum()), "baseline_metrics": m_base, "checks": checks,
        "criteria": "probabilities finite in [0,1]; bootstrap: brier <= 0.25; else holdout brier <= baseline, "
                    f"and <= incumbent on rows it never saw when >= {config.PERF_WINDOW} such rows"})

    # Deploy the gated recipe refit on all labeled rows so the newest labels are used.
    final = model.candidates()["logreg"].fit(data[model.FEATURES].to_numpy(), data["y"].to_numpy()) if passed else cand
    path = os.path.join(_dir(), f"{version}.pkl")
    with open(path, "wb") as f:
        pickle.dump(final, f)
    entry = {"version": version, "path": path, "model_sha256": _sha(path), "family": "logreg",
             "features": model.FEATURES, "trained_through": data["label_date"].iloc[-1] if passed else train["label_date"].iloc[-1],
             "data_sha256": data_sha256, "data_version": data_version, "trained_at": _now(),
             "holdout_metrics": m_cand, "baseline_holdout_metrics": m_base, "walk_forward_brier": wf,
             "gate": {"passed": passed, "checks": checks, "incumbent": inc and inc["version"],
                      "incumbent_unseen_rows": int(unseen.sum()), "incumbent_metrics": m_inc,
                      "candidate_metrics_on_incumbent_unseen": m_cand_unseen}, "trigger": trigger}
    decision = "PROMOTE" if passed else "REJECT"
    entry["mlflow_run_id"] = _mlflow_log(
        version, {"model": "logreg", "C": 0.002, "rows": len(data), "data_version": data_version,
                  "data_sha256": data_sha256, "trained_through": entry["trained_through"]},
        {**{f"holdout_{k}": v for k, v in m_cand.items()}, "baseline_brier": m_base["brier"],
         **{f"wf_brier_{k}": v for k, v in wf.items()}},
        path, {"decision": decision, "trigger": str(trigger), "incumbent": str(inc and inc["version"]),
               "gate_checks": json.dumps(checks)})

    old = reg["serving"]
    reg["models"][version] = entry
    reg["history"].append({"at": _now(), "version": version, "decision": decision, "previous": old, "trigger": trigger})
    if passed:
        reg["serving"] = version
        _write_json(os.path.join(config.EVIDENCE_PATH, "model_manifest.json"), entry)
    _write_json(os.path.join(_dir(), "registry.json"), reg)
    emit(decision, "SERVING" if passed else "KEPT_INCUMBENT", {
        "old_version": old, "old_sha256": old and reg["models"][old]["model_sha256"],
        "new_version": version, "new_sha256": entry["model_sha256"], "serving": reg["serving"],
        "mlflow_run_id": entry["mlflow_run_id"]}, model_version=reg["serving"])
    return decision


if __name__ == "__main__":  # `make train`: offline = configured CSV; replay = bars the agent has seen
    from . import data as d
    state_path = os.path.join(config.EVIDENCE_PATH, "state.json")
    if config.DATA_MODE == "replay" and os.path.exists(state_path):
        with open(state_path, encoding="utf-8") as f:
            hist = json.load(f)["history"]
        bars, version = [hist[k] for k in sorted(hist)], "replay:visible-history"
    else:
        bars, version = d.load_csv(config.DATASET_PATH), d.dataset_version(config.DATASET_PATH)
    valid, rejected = d.validate_bars(bars)
    print(f"{len(valid)} valid rows, {len(rejected)} rejected, data={version}")
    trigger = os.getenv("TRAIN_TRIGGER", "manual_train")

    def log(action, outcome, details, model_version=None):  # same trace format as the agent
        rec = {"timestamp_utc": _now(), "roll_no": config.ROLL_NO, "session_id": None, "event_id": None,
               "action": action, "outcome": outcome, "model_version": model_version, "details": details}
        with open(os.path.join(config.EVIDENCE_PATH, "agent_events.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        print(action, outcome, json.dumps(details, default=str)[:300])
    print(train_and_gate(valid, d.canonical_sha256(bars), version, trigger, log))
