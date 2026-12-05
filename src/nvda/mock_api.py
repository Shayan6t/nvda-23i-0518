"""Local mock of the instructor market API (contract v1/v2), for tests and local replay only.

Run: MOCK_TOKEN=t MOCK_DATASET=data/nvda.csv uvicorn nvda.mock_api:app --port 8099
Test controls live under /mock/* and are not part of the instructor contract.
"""
import copy
import hashlib
import json
import os
from datetime import datetime, timedelta, timezone

from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse

from . import data

app = FastAPI()
S = {}


def reset(dataset=None, warmup=1000, token="t", session_id="mock-01", window_seconds=90):
    bars = data.load_csv(dataset or os.getenv("MOCK_DATASET") or os.getenv("DATASET_PATH", "data/nvda.csv"))
    S.clear()
    S.update(bars=bars, released=warmup, token=os.getenv("MOCK_TOKEN", token), session_id=session_id,
             phase="WAITING", event_no=0, deadline=None, window=window_seconds, overrides={},
             predictions={}, evidence={}, fail_next=0)


def _now():
    return datetime.now(timezone.utc)


def _iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ") if t else None


def _err(code, error_code, msg):
    return JSONResponse({"error_code": error_code, "message": msg}, status_code=code)


def _event_id():
    return f"evt-{S['event_no']:04d}" if S["phase"] in ("OPEN", "CLOSED") else None


def _guard(auth):
    if S["fail_next"] > 0:
        S["fail_next"] -= 1
        return _err(503, "UNAVAILABLE", "injected failure")
    if auth != f"Bearer {S['token']}":
        return _err(401, "UNAUTHORIZED", "bad token")
    if S["phase"] == "OPEN" and _now() > S["deadline"]:
        S["phase"] = "CLOSED"
    return None


def _visible():
    out = [copy.deepcopy(b) for b in S["bars"][: S["released"]]]
    for i, b in S["overrides"].items():
        if i < len(out):
            out[i] = b
    return out


@app.get("/v1/session")
def session(authorization: str = Header(None)):
    if (e := _guard(authorization)) is not None:
        return e
    vis = _visible()
    started = S["phase"] != "WAITING"
    nxt = S["bars"][S["released"]]["date"] if S["phase"] in ("OPEN", "CLOSED") and S["released"] < len(S["bars"]) else None
    return {"session_id": S["session_id"], "symbol": "NVDA", "mode": "REPLAY", "phase": S["phase"],
            "as_of": vis[-1]["date"] if started else None, "next_session": nxt, "event_id": _event_id(),
            "deadline_utc": _iso(S["deadline"]) if S["phase"] in ("OPEN", "CLOSED") else None,
            "poll_seconds": 1, "evidence_deadline_utc": None}


@app.get("/v1/bars")
def bars(limit: int = 750, authorization: str = Header(None)):
    if (e := _guard(authorization)) is not None:
        return e
    vis = _visible()[-max(1, min(limit, 1500)):]
    started = S["phase"] != "WAITING"
    return {"session_id": S["session_id"], "event_id": _event_id(), "as_of": vis[-1]["date"] if started else None, "bars": vis}


def _receipt(store, key, body):
    digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    if key in store:
        prev_digest, receipt = store[key]
        return (JSONResponse(receipt, 200) if prev_digest == digest
                else _err(409, "CONFLICT", "conflicting duplicate"))
    receipt = {"receipt_id": digest[:32], "accepted_at": _iso(_now()), "status": "ACCEPTED"}
    store[key] = (digest, receipt)
    return JSONResponse(receipt, 201)


@app.post("/v1/predictions")
async def predictions(request: Request, authorization: str = Header(None)):
    if (e := _guard(authorization)) is not None:
        return e
    body = await request.json()
    key = (body.get("session_id"), body.get("roll_no"), body.get("event_id"))
    if key in S["predictions"]:
        return _receipt(S["predictions"], key, body)
    if S["phase"] != "OPEN" or body.get("event_id") != _event_id():
        return _err(409, "STALE_EVENT", "event closed or stale")
    required = {"schema_version", "roll_no", "session_id", "event_id", "symbol", "as_of", "target_date", "status",
                "direction", "probability_up", "model_version", "model_sha256", "trained_through", "data_sha256",
                "drift_detected", "reason_code"}
    if set(body) != required or body["session_id"] != S["session_id"]:
        return _err(422, "INVALID_PAYLOAD", f"keys {sorted(set(body) ^ required)}")
    return _receipt(S["predictions"], key, body)


@app.post("/v1/agent-events")
async def agent_events(request: Request, authorization: str = Header(None)):
    if (e := _guard(authorization)) is not None:
        return e
    body = await request.json()
    required = {"schema_version", "roll_no", "session_id", "event_id", "evidence_id", "timestamp_utc",
                "action", "outcome", "model_version", "details"}
    if set(body) != required or not isinstance(body["details"], dict):
        return _err(422, "INVALID_PAYLOAD", f"keys {sorted(set(body) ^ required)}")
    return _receipt(S["evidence"], (body["session_id"], body["roll_no"], body["evidence_id"]), body)


# ---- test controls ----
@app.post("/mock/open")
def mock_open():
    """Release the next bar and open a new event."""
    S["released"] += 1
    S["event_no"] += 1
    S["phase"] = "OPEN" if S["released"] < len(S["bars"]) else "FINISHED"
    S["deadline"] = _now() + timedelta(seconds=S["window"])
    return {"phase": S["phase"], "event_id": _event_id()}


@app.post("/mock/phase/{phase}")
def mock_phase(phase: str):
    S["phase"] = phase
    return {"phase": phase}


@app.post("/mock/corrupt/{offset}")
def mock_corrupt(offset: int, field: str = "close", value: float | None = None):
    """Corrupt the visible bar `offset` from the end (1 = latest)."""
    i = S["released"] - offset
    bar = copy.deepcopy(S["bars"][i])
    bar[field] = value
    S["overrides"][i] = bar
    return bar


@app.post("/mock/scale/{field}")
def mock_scale(field: str, factor: float):
    """Market shift: multiply `field` on every not-yet-released bar (e.g. volume x3)."""
    for b in S["bars"][S["released"]:]:
        b[field] = int(b[field] * factor) if field == "volume" else b[field] * factor
    return {"field": field, "factor": factor, "bars_affected": len(S["bars"]) - S["released"]}


@app.post("/mock/fail/{n}")
def mock_fail(n: int):
    S["fail_next"] = n
    return {"fail_next": n}


reset()
