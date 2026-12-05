"""Ingestion, validation and canonical hashing of NVDA daily bars."""
import csv
import hashlib
import json
import math
import os
import sys
from datetime import date

COLUMNS = ("date", "open", "high", "low", "close", "volume")


def canonical_sha256(bars):
    """Lowercase SHA-256 of the received bars, using the brief's reference serialization."""
    ordered = sorted(bars, key=lambda b: str(b.get("date")) if isinstance(b, dict) else "")  # stable sort
    text = json.dumps(ordered, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def row_errors(b):
    """Return the list of contract violations for one bar (empty = valid)."""
    if not isinstance(b, dict):
        return ["not_an_object"]
    errs = [f"missing_{c}" for c in COLUMNS if b.get(c) is None]
    if errs:
        return errs
    try:
        ok = isinstance(b["date"], str) and date.fromisoformat(b["date"]).isoformat() == b["date"]
    except ValueError:
        ok = False
    if not ok:
        errs.append("bad_date")
    o, h, l, c, v = (b[k] for k in COLUMNS[1:])
    if not all(_num(x) for x in (o, h, l, c)):
        return errs + ["non_finite_price"]
    if min(o, h, l, c) <= 0:
        errs.append("non_positive_price")
    if not (l <= min(o, c) and h >= max(o, c) and l <= h):
        errs.append("invalid_ohlc")
    if not _num(v) or v < 0 or v != int(v):
        errs.append("invalid_volume")
    return errs


def validate_bars(bars):
    """Split a snapshot into (valid bars sorted by date, rejected [(bar, reasons)]).

    Duplicate dates are all rejected: we cannot tell which copy is true, and we never pick or invent one.
    """
    rejected, good = [], []
    for b in bars:
        errs = row_errors(b)
        (rejected.append((b, errs)) if errs else good.append(b))
    counts = {}
    for b in good:
        counts[b["date"]] = counts.get(b["date"], 0) + 1
    valid = []
    for b in good:
        if counts[b["date"]] > 1:
            rejected.append((b, ["duplicate_date"]))
        else:
            valid.append({"date": b["date"], **{k: float(b[k]) for k in COLUMNS[1:5]}, "volume": int(b["volume"])})
    valid.sort(key=lambda b: b["date"])
    return valid, rejected


def load_csv(path, symbol="NVDA"):
    """Read a contract CSV (or the multi-ticker source, filtered to `symbol`) into bars."""
    bars = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if "Name" in r and r["Name"] != symbol:
                continue
            bar = {"date": r["date"]}
            for k in COLUMNS[1:]:
                try:
                    x = float(r[k]) if r.get(k) not in (None, "") else None
                except ValueError:
                    x = None
                bar[k] = int(x) if k == "volume" and x is not None and x == int(x) else x
            bars.append(bar)
    return bars


def dataset_version(path):
    """Label + file MD5; the MD5 equals the DVC hash in data/nvda.csv.dvc, so runs map to a DVC snapshot."""
    with open(path, "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    return f"{os.getenv('DATA_VERSION') or 'csv:' + path} md5:{md5}"


def write_csv(bars, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows({k: b[k] for k in COLUMNS} for b in bars)


if __name__ == "__main__":
    # python -m nvda.data <source.csv> <out.csv> [max_rows]  -> NVDA-only contract CSV
    src, out = sys.argv[1], sys.argv[2]
    valid, rejected = validate_bars(load_csv(src))
    if len(sys.argv) > 3:
        valid = valid[: int(sys.argv[3])]
    write_csv(valid, out)
    print(f"wrote {len(valid)} rows ({valid[0]['date']}..{valid[-1]['date']}), rejected {len(rejected)}")
