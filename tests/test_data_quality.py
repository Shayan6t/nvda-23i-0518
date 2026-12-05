"""Data quality: the brief's field rules, duplicates, ingestion and the canonical snapshot hash."""
import json
import math
import random

import pytest

from nvda import data

GOOD = {"date": "2025-03-06", "open": 120.0, "high": 124.0, "low": 119.0, "close": 123.0, "volume": 210000000}


def bar(**kw):
    return {**GOOD, **kw}


def test_valid_bar_passes():
    assert data.row_errors(GOOD) == []
    assert data.row_errors(bar(volume=0)) == []          # zero volume is permitted


@pytest.mark.parametrize("b, err", [
    (bar(close=None), "missing_close"),
    ({k: v for k, v in GOOD.items() if k != "open"}, "missing_open"),
    (bar(close=math.nan), "non_finite_price"),
    (bar(high=math.inf), "non_finite_price"),
    (bar(close="123"), "non_finite_price"),
    (bar(low=0.0, open=0.5, close=0.5), "non_positive_price"),
    (bar(high=122.0), "invalid_ohlc"),                    # high below close
    (bar(low=121.0), "invalid_ohlc"),                     # low above open
    (bar(open=125.0), "invalid_ohlc"),                    # open outside [low, high]
    (bar(volume=-1), "invalid_volume"),
    (bar(volume=1.5), "invalid_volume"),                  # fractional shares
    (bar(volume=True), "invalid_volume"),                 # bool is not an integer count
    (bar(date="2025-02-30"), "bad_date"),
    (bar(date="2025/03/06"), "bad_date"),
    (bar(date="2025-3-6"), "bad_date"),
    ("not a bar", "not_an_object"),
])
def test_invalid_bars_rejected(b, err):
    assert err in data.row_errors(b)


def test_duplicate_dates_all_rejected_never_picked():
    bars = [GOOD, bar(close=122.0), bar(date="2025-03-07")]
    valid, rejected = data.validate_bars(bars)
    assert [b["date"] for b in valid] == ["2025-03-07"]
    assert sorted(r[1][0] for r in rejected) == ["duplicate_date", "duplicate_date"]


def test_output_sorted_and_normalised():
    valid, _ = data.validate_bars([bar(date="2025-03-07", volume=5.0), GOOD])
    assert [b["date"] for b in valid] == ["2025-03-06", "2025-03-07"]
    assert isinstance(valid[1]["volume"], int) and all(isinstance(valid[0][k], float) for k in ("open", "close"))


def test_canonical_hash_matches_reference_and_ignores_order():
    bars = [bar(date="2025-03-07"), GOOD]
    ref = json.dumps(sorted(bars, key=lambda b: b["date"]), sort_keys=True, separators=(",", ":"),
                     ensure_ascii=False, allow_nan=False)
    import hashlib
    assert data.canonical_sha256(bars) == hashlib.sha256(ref.encode()).hexdigest()
    shuffled = bars[:]
    random.Random(0).shuffle(shuffled)
    assert data.canonical_sha256(shuffled) == data.canonical_sha256(bars)
    assert data.canonical_sha256([bar(close=123.01)]) != data.canonical_sha256([GOOD])


def test_canonical_hash_refuses_nan():
    with pytest.raises(ValueError):
        data.canonical_sha256([bar(close=math.nan)])


def test_load_csv_keeps_only_nvda(tmp_path):
    p = tmp_path / "multi.csv"
    p.write_text("date,open,high,low,close,volume,Name\n"
                 "2013-02-08,15.07,15.12,14.63,14.75,8407500,AAL\n"
                 "2013-02-08,12.37,12.4699,12.29,12.37,7677336,NVDA\n"
                 "2013-02-11,12.47,12.635,12.35,,10207599,NVDA\n")
    bars = data.load_csv(p)
    assert len(bars) == 2 and bars[0]["volume"] == 7677336 and bars[1]["close"] is None
    valid, rejected = data.validate_bars(bars)
    assert len(valid) == 1 and rejected[0][1] == ["missing_close"]


def test_development_dataset_is_clean(valid_bars):
    assert len(valid_bars) == 1259
    dates = [b["date"] for b in valid_bars]
    assert dates == sorted(set(dates))
