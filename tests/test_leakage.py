"""Date/label leakage: features use only the past, labels only the next session, cutoffs never pass as_of."""
import numpy as np

from nvda import config, lifecycle, model


def test_features_do_not_change_when_future_rows_arrive(valid_bars):
    n = 300
    past = model.frame(valid_bars[:n])
    more = model.frame(valid_bars[: n + 30])
    np.testing.assert_allclose(past[model.FEATURES].iloc[-1], more[model.FEATURES].iloc[n - 1])


def test_label_is_next_close_up_ties_down_and_last_row_unlabelled():
    bars = [{"date": f"2025-03-0{i}", "open": c, "high": c, "low": c, "close": c, "volume": 1}
            for i, c in zip(range(3, 8), [10.0, 11.0, 11.0, 9.0, 12.0])]
    df = model.frame(bars)
    assert df["y"].iloc[:4].tolist() == [1.0, 0.0, 0.0, 1.0]   # up, tie->DOWN, down, up
    assert np.isnan(df["y"].iloc[-1])
    assert df["label_date"].iloc[0] == "2025-03-04"


def test_last_visible_row_never_used_for_fitting(valid_bars):
    data = model.labeled(model.frame(valid_bars))
    assert data["date"].iloc[-1] < valid_bars[-1]["date"]
    assert data["label_date"].iloc[-1] == valid_bars[-1]["date"]


def test_holdout_is_strictly_after_training_rows(valid_bars):
    train, hold = model.split_holdout(model.labeled(model.frame(valid_bars)))
    assert train["label_date"].max() <= hold["date"].min()


def test_baseline_uses_only_earlier_labels():
    y_train, y_eval = [1, 0, 1], [1, 1, 0, 0]
    p = model.baseline_series(y_train, y_eval)
    changed = model.baseline_series(y_train, [1, 1, 1, 1])  # alter later labels only
    assert p[0] == changed[0] and p[1] == changed[1] and p[2] == changed[2]
    assert p[0] == model.baseline_prob(y_train)


def test_trained_through_never_exceeds_data_seen(valid_bars, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "EVIDENCE_PATH", str(tmp_path))
    as_of = valid_bars[799]["date"]
    assert lifecycle.train_and_gate(valid_bars[:800], "sha", "test", "t") == "PROMOTE"
    assert lifecycle.registry()["models"]["nvda-v1"]["trained_through"] <= as_of
