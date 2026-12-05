"""Model promotion, rejection, blocked/failed retraining and fallback to the last good model."""
import numpy as np
import pytest
from sklearn.dummy import DummyClassifier

from nvda import agent as agent_mod
from nvda import config, lifecycle, model


@pytest.fixture
def empty_registry(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "EVIDENCE_PATH", str(tmp_path))
    return tmp_path


def use_candidate(monkeypatch, est):
    monkeypatch.setattr(model, "candidates", lambda: {"logreg": est})


class Overconfident(DummyClassifier):
    """Always predicts P(UP)=0.95: valid probabilities but far worse than the baseline."""
    def predict_proba(self, X):
        return np.tile([0.05, 0.95], (len(X), 1))


class Boom(DummyClassifier):
    def fit(self, X, y):
        raise RuntimeError("fit exploded")


def decisions(events):
    return [(a, o) for a, o, _ in events]


def recorder():
    events = []
    return events, lambda a, o, d, model_version=None: events.append((a, o, d))


def test_bootstrap_promotes_and_records_provenance(empty_registry, valid_bars):
    events, emit = recorder()
    assert lifecycle.train_and_gate(valid_bars[:1000], "sha-x", "dvc:data-v1", "t", emit) == "PROMOTE"
    est, entry = lifecycle.load_serving()
    assert est is not None and entry["version"] == "nvda-v1" and len(entry["model_sha256"]) == 64
    assert entry["data_version"] == "dvc:data-v1" and entry["gate"]["passed"]
    assert ("PROMOTE", "SERVING") in decisions(events)
    assert (empty_registry / "model_manifest.json").exists()


def test_bad_candidate_rejected_incumbent_keeps_serving(empty_registry, valid_bars, monkeypatch):
    lifecycle.train_and_gate(valid_bars[:1000], "s", "v1", "t")
    use_candidate(monkeypatch, Overconfident())
    events, emit = recorder()
    assert lifecycle.train_and_gate(valid_bars, "s", "v2", "drift", emit) == "REJECT"
    reg = lifecycle.registry()
    assert reg["serving"] == "nvda-v1" and reg["history"][-1]["decision"] == "REJECT"
    assert reg["models"]["nvda-v2"]["gate"]["checks"]["beats_baseline"] is False
    assert lifecycle.load_serving()[1]["version"] == "nvda-v1"
    assert ("QUALITY_CHECK", "FAIL") in decisions(events) and ("REJECT", "KEPT_INCUMBENT") in decisions(events)


def test_better_candidate_promoted_over_weak_incumbent(empty_registry, valid_bars, monkeypatch):
    real = model.candidates
    use_candidate(monkeypatch, DummyClassifier(strategy="prior"))          # weak but valid incumbent
    assert lifecycle.train_and_gate(valid_bars[:900], "s", "v1", "t") == "PROMOTE"
    monkeypatch.setattr(model, "candidates", real)
    events, emit = recorder()
    assert lifecycle.train_and_gate(valid_bars, "s", "v2", "drift", emit) == "PROMOTE"
    gate = lifecycle.registry()["models"]["nvda-v2"]["gate"]
    assert gate["checks"]["beats_incumbent"] and gate["incumbent_unseen_rows"] >= config.PERF_WINDOW
    assert lifecycle.load_serving()[1]["version"] == "nvda-v2"


def test_insufficient_data_blocks_and_changes_nothing(empty_registry, valid_bars):
    events, emit = recorder()
    assert lifecycle.train_and_gate(valid_bars[:100], "s", "v", "drift", emit) == "BLOCKED"
    assert decisions(events) == [("TRAIN", "BLOCKED")] and lifecycle.registry()["serving"] is None


def test_failed_fit_keeps_serving(empty_registry, valid_bars, monkeypatch):
    lifecycle.train_and_gate(valid_bars[:1000], "s", "v1", "t")
    use_candidate(monkeypatch, Boom())
    events, emit = recorder()
    assert lifecycle.train_and_gate(valid_bars, "s", "v2", "drift", emit) == "FAILED"
    assert decisions(events) == [("TRAIN", "FAILED")] and lifecycle.load_serving()[1]["version"] == "nvda-v1"


def test_corrupted_serving_model_falls_back_to_previous_promoted(empty_registry, valid_bars, monkeypatch):
    real = model.candidates
    use_candidate(monkeypatch, DummyClassifier(strategy="prior"))
    lifecycle.train_and_gate(valid_bars[:900], "s", "v1", "t")
    monkeypatch.setattr(model, "candidates", real)
    lifecycle.train_and_gate(valid_bars, "s", "v2", "t")
    entry = lifecycle.registry()["models"]["nvda-v2"]
    with open(entry["path"], "ab") as f:
        f.write(b"tampered")                                              # sha256 no longer matches
    est, fallback = lifecycle.load_serving()
    assert est is not None and fallback["version"] == "nvda-v1"


def test_blocked_retrain_is_remembered_and_resumed(empty_registry, valid_bars):
    a = agent_mod.Agent()
    assert a.retrain(valid_bars[:100], "s", "v", {"reason": "data_drift"}) == "BLOCKED"
    assert a.state["retrain_pending"] == {"reason": "data_drift"}
    assert a.retrain(valid_bars, "s", "v", a.state["retrain_pending"]) == "PROMOTE"
    assert a.state["retrain_pending"] is None and a.entry["version"] == "nvda-v1"
