"""Student-hosted REST API (port 8000). Starting it starts the agent: no manual step needed.

/agent/status `state` values: STARTING, RETRAINING, IDLE_OFFLINE, WAITING, OPEN, CLOSED, FINISHED,
SESSION_MISMATCH, CONFIG_ERROR, ERROR. `last_action` is the last agent action enum value.
"""
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Response
from fastapi.responses import HTMLResponse, JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel

from . import config, notify
from .agent import Agent

PAGE = (Path(__file__).parent / "notify.html").read_text(encoding="utf-8")

agent = None


@asynccontextmanager
async def lifespan(app):
    global agent
    agent = Agent()
    threading.Thread(target=agent.run, daemon=True, name="agent").start()
    yield


app = FastAPI(title="NVDA Market Intelligence", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "roll_no": config.ROLL_NO}


@app.get("/ready")
def ready():
    version = agent.entry["version"] if agent and agent.entry else None
    ok = agent is not None and agent.est is not None and agent.status not in ("CONFIG_ERROR", "ERROR")
    return JSONResponse({"ready": ok, "model_version": version}, status_code=200 if ok else 503)


@app.get("/prediction/latest")
def latest():
    if not agent or not agent.state.get("latest"):
        return JSONResponse({"error_code": "NOT_FOUND", "message": "no prediction attempted yet"}, status_code=404)
    return agent.state["latest"]


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/agent/status")
def status():
    s = agent.state if agent else {}
    return {"roll_no": config.ROLL_NO, "last_event_id": s.get("last_event_id"),
            "state": agent.status if agent else "STARTING", "last_action": agent and agent.last_action,
            "model_version": agent.entry["version"] if agent and agent.entry else None,
            "drift_detected": bool(s.get("drift_active", False)), "last_receipt_id": s.get("last_receipt_id")}


class Webhook(BaseModel):
    url: str


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    return PAGE


@app.post("/notify/subscribe")
def subscribe(body: Webhook):
    code, message = notify.subscribe(body.url)
    return JSONResponse({"message": message}, status_code=code)


@app.post("/notify/unsubscribe")
def unsubscribe(body: Webhook):
    code, message = notify.unsubscribe(body.url)
    return JSONResponse({"message": message}, status_code=code)
