"""Operational agent: polls the market API, decides, submits, monitors drift and retrains.

Tools it chooses between per event: fetch, validate, drift check, predict/abstain, submit, retrain.
All state needed to stay idempotent across restarts lives in <EVIDENCE_PATH>/state.json.
"""
import json
import os
import threading
import time
from datetime import datetime, timezone

import requests
from prometheus_client import Counter, Gauge, Histogram

from . import config, data, drift, lifecycle, model, notify

PREDICTIONS = Counter("nvda_predictions_total", "Accepted prediction records", ["status"])
VALIDATION_FAILURES = Counter("nvda_data_validation_failures_total", "Rows rejected by validation")
DRIFT = Gauge("nvda_drift_detected", "1 if data drift or performance bias is currently detected")
RETRAINS = Counter("nvda_model_retrains_total", "Retraining outcomes", ["outcome"])
LATENCY = Histogram("nvda_prediction_latency_seconds", "Event processing time (excludes polling)",
                    buckets=(0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30, 60, 90))
SUBMIT_FAILURES = Counter("nvda_submission_failures_total", "Failed prediction submission attempts")
DRIFT_STAT = Gauge("nvda_drift_return_ks_pvalue", "KS p-value of recent vs reference returns")
VOLUME_SHIFT = Gauge("nvda_drift_volume_log_shift", "|log median volume shift| recent vs reference")
MODEL_INFO = Gauge("nvda_model_info", "Serving model (value 1)", ["version"])
MATURED_BRIER = Gauge("nvda_matured_brier", "Rolling Brier of matured predictions", ["who"])
LAST_PROB = Gauge("nvda_last_probability_up", "Last submitted probability_up")
EVIDENCE_FAILURES = Counter("nvda_evidence_delivery_failures_total", "Failed agent-event deliveries")
EVENTS = Counter("nvda_agent_actions_total", "Agent actions", ["action", "outcome"])

for _s in ("PREDICTED", "ABSTAINED"):  # expose zero-valued series before the first event
    PREDICTIONS.labels(_s)
for _o in ("promoted", "rejected", "failed"):
    RETRAINS.labels(_o)

TRANSIENT = {429, 500, 502, 503, 504}


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp() if s else None


class Agent:
    def __init__(self):
        os.makedirs(os.path.join(config.EVIDENCE_PATH, "snapshots"), exist_ok=True)
        self.state_path = os.path.join(config.EVIDENCE_PATH, "state.json")
        self.state = {"decisions": {}, "history": {}, "evidence_queue": [], "evidence_seq": 0,
                      "drift_active": False, "retrain_pending": None, "latest": None, "last_event_id": None,
                      "last_receipt_id": None}
        if os.path.exists(self.state_path):
            with open(self.state_path, encoding="utf-8") as f:
                self.state.update(json.load(f))
        self.status = "STARTING"
        self.last_action = None
        self.session_id = config.SESSION_ID or None
        self.lock = threading.Lock()
        self.est, self.entry = None, None
        self.warmed, self.evidence_deadline = False, None
        self.http = requests.Session()
        self.http.headers["Authorization"] = f"Bearer {config.MARKET_API_TOKEN}"

    # ---------- persistence / evidence ----------
    def save(self):
        tmp = self.state_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.state, f)
        os.replace(tmp, self.state_path)

    def _append(self, name, obj):
        with open(os.path.join(config.EVIDENCE_PATH, name), "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")

    def emit(self, action, outcome, details, model_version=None, event_id=None):
        """Local trace for every action; queued for central delivery in replay mode."""
        self.last_action = action
        EVENTS.labels(action, outcome).inc()
        mv = model_version if model_version is not None else (self.entry and self.entry["version"])
        rec = {"timestamp_utc": now(), "roll_no": config.ROLL_NO, "session_id": self.session_id,
               "event_id": event_id, "action": action, "outcome": outcome, "model_version": mv,
               "details": details}
        self._append("agent_events.jsonl", rec)
        if config.DATA_MODE == "replay":
            self.state["evidence_seq"] += 1
            env = {"schema_version": "1.0", **{k: rec[k] for k in ("roll_no", "session_id", "event_id")},
                   "evidence_id": f"{event_id or 'session'}-{action.lower()}-{self.state['evidence_seq']}"[:128],
                   "timestamp_utc": rec["timestamp_utc"], "action": action, "outcome": outcome,
                   "model_version": mv, "details": json.loads(json.dumps(details, default=str))}
            self.state["evidence_queue"].append(env)
            self.save()
            return env["evidence_id"]
        return None

    # ---------- model ----------
    def load_model(self):
        self.est, self.entry = lifecycle.load_serving()
        MODEL_INFO.clear()
        if self.entry:
            MODEL_INFO.labels(self.entry["version"]).set(1)
        return self.entry

    def sync_model(self):
        """Reload if a model was promoted elsewhere (e.g. `make train` in the same volume)."""
        if lifecycle.registry()["serving"] != (self.entry and self.entry["version"]):
            self.load_model()

    def ensure_model(self, bars, data_version, event_id=None):
        """Load the serving model; bootstrap-train from the given bars if none exists."""
        if self.load_model():
            return
        sha = data.canonical_sha256(bars)
        valid, _ = data.validate_bars(bars)
        self.retrain(valid, sha, data_version, {"reason": "no_serving_model"}, event_id)

    def retrain(self, valid, data_sha, data_version, trigger, event_id=None):
        self.status = "RETRAINING"
        emit = lambda a, o, d, model_version=None: self.emit(a, o, d, model_version, event_id)
        decision = lifecycle.train_and_gate(valid, data_sha, data_version, trigger, emit)
        RETRAINS.labels({"PROMOTE": "promoted", "REJECT": "rejected"}.get(decision, "failed")).inc()
        if decision == "PROMOTE":
            self.load_model()
        self.state["retrain_pending"] = trigger if decision == "BLOCKED" else None
        self.save()
        return decision

    # ---------- HTTP ----------
    def _get(self, path, deadline=None):
        """GET with retry on transient errors; returns parsed JSON or None."""
        for attempt in range(5):
            try:
                r = self.http.get(f"{config.MARKET_API_URL}{path}", timeout=10)
                if r.status_code == 200:
                    return r.json()
                if r.status_code not in TRANSIENT:
                    self.emit("ERROR", f"HTTP_{r.status_code}", {"path": path, "body": r.text[:500]})
                    return None
                wait = float(r.headers.get("Retry-After", 2))
            except requests.RequestException as exc:
                wait = 2
                self.emit("ERROR", "TRANSPORT", {"path": path, "error": str(exc)[:300]})
            if deadline and time.time() + wait > deadline:
                return None
            time.sleep(wait)
        return None

    def submit(self, event_id, deadline):
        """POST the persisted envelope (never a regenerated one) until accepted, final error or deadline."""
        d = self.state["decisions"][event_id]
        payload = d["payload"]
        while True:
            d["attempts"] = d.get("attempts", 0) + 1
            status, receipt, error = None, None, None
            try:
                r = self.http.post(f"{config.MARKET_API_URL}/v1/predictions", json=payload, timeout=10)
                status = r.status_code
                body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {"text": r.text[:300]}
                receipt, error = (body, None) if status in (200, 201) else (None, json.dumps(body)[:500])
            except (requests.RequestException, ValueError) as exc:
                error = str(exc)[:300]
            self._append("predictions.jsonl", {"timestamp_utc": now(), "roll_no": config.ROLL_NO,
                                               "session_id": payload["session_id"], "event_id": event_id,
                                               "attempt_no": d["attempts"], "payload": payload,
                                               "http_status": status, "receipt": receipt, "error": error})
            if receipt:
                d.update(receipt=receipt, state="ACCEPTED")
                self.state["last_receipt_id"] = receipt.get("receipt_id")
                PREDICTIONS.labels(payload["status"]).inc()
                self.emit("SUBMIT", "ACCEPTED", {"http_status": status, "receipt_id": receipt.get("receipt_id"),
                                                 "attempt_no": d["attempts"]}, event_id=event_id)
                self.save()
                return True
            SUBMIT_FAILURES.inc()
            if status not in TRANSIENT and status is not None:  # 401/403/409/422: config/contract issue, no blind retry
                d["state"] = "REJECTED"
                self.emit("SUBMIT", f"FAILED_{status}", {"error": error, "attempt_no": d["attempts"]}, event_id=event_id)
                self.save()
                return False
            self.save()
            wait = float(r.headers.get("Retry-After", 2)) if status else 2
            if time.time() + wait > deadline:
                self.emit("SUBMIT", "DEADLINE", {"error": error, "attempt_no": d["attempts"]}, event_id=event_id)
                return False
            time.sleep(wait)

    def deliver_evidence(self):
        """Send queued agent events; drop on final errors, keep on transient ones."""
        queue, keep = self.state["evidence_queue"], []
        for env in queue:
            status, receipt, error = None, None, None
            try:
                r = self.http.post(f"{config.MARKET_API_URL}/v1/agent-events", json=env, timeout=10)
                status = r.status_code
                body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {"text": r.text[:300]}
                receipt, error = (body, None) if status in (200, 201) else (None, json.dumps(body)[:500])
            except (requests.RequestException, ValueError) as exc:
                error = str(exc)[:300]
            self._append("agent_receipts.jsonl", {"timestamp_utc": now(), "payload": env, "http_status": status,
                                                  "receipt": receipt, "error": error})
            if not receipt:
                EVIDENCE_FAILURES.inc()
                if status is None or status in TRANSIENT:
                    keep.append(env)
        self.state["evidence_queue"] = keep
        self.save()

    # ---------- one event ----------
    def decide(self, bars, as_of, target_date, event_id, session_id):
        """Validate, check drift, predict or abstain. Returns (payload, retrain_trigger, valid_series)."""
        try:
            data_sha = data.canonical_sha256(bars)
        except (TypeError, ValueError):
            data_sha = None
        valid, rejected = data.validate_bars(bars)
        VALIDATION_FAILURES.inc(len(rejected))
        self.emit("VALIDATE", "FAIL" if rejected else "PASS",
                  {"rows": len(bars), "valid": len(valid), "rejected": len(rejected),
                   "reasons": [{"date": b.get("date") if isinstance(b, dict) else None, "errors": e} for b, e in rejected][:20]},
                  event_id=event_id)

        # Snapshot is authoritative for the dates it covers; earlier valid history is kept separately.
        hist = self.state["history"]
        covered = {b.get("date") for b in bars if isinstance(b, dict)}
        for dt in covered:
            hist.pop(dt, None)
        hist.update({b["date"]: b for b in valid})
        series = [hist[k] for k in sorted(hist) if k <= as_of]
        as_of_ok = bool(series) and series[-1]["date"] == as_of

        self.settle(series)
        dd = drift.data_drift(series)
        pb = drift.performance_bias(self.state.get("matured", []))
        detected = bool(dd["detected"] or pb["detected"])
        if "return_ks_pvalue" in dd:
            DRIFT_STAT.set(dd["return_ks_pvalue"])
            VOLUME_SHIFT.set(dd["volume_log_median_shift"])
        DRIFT.set(int(detected))
        drift_evidence_id = self.emit("DRIFT_CHECK", "DETECTED" if detected else "NOT_DETECTED",
                                      {"data_drift": dd, "performance_bias": pb}, event_id=event_id)
        trigger = None
        if detected and not self.state["drift_active"]:
            trigger = {"reason": "data_drift" if dd["detected"] else "performance_bias", "event_id": event_id,
                       "trigger_evidence_id": drift_evidence_id, "data_drift": dd, "performance_bias": pb}
        elif self.state["retrain_pending"]:
            trigger = {**self.state["retrain_pending"], "resumed_at_event": event_id}
        self.state["drift_active"] = detected
        leak = bool(self.entry and self.entry["trained_through"] > as_of)  # model saw labels after as_of
        if leak:
            self.emit("ERROR", "MODEL_CUTOFF_AFTER_AS_OF", {"trained_through": self.entry["trained_through"],
                                                            "as_of": as_of}, event_id=event_id)
            trigger = trigger or {"reason": "model_cutoff_after_as_of", "event_id": event_id}

        e = self.entry or {}
        payload = {"schema_version": "1.0", "roll_no": config.ROLL_NO, "session_id": session_id, "event_id": event_id,
                   "symbol": config.SYMBOL, "as_of": as_of, "target_date": target_date, "status": "ABSTAINED",
                   "direction": None, "probability_up": None, "model_version": e.get("version"),
                   "model_sha256": e.get("model_sha256"), "trained_through": e.get("trained_through"),
                   "data_sha256": data_sha, "drift_detected": detected, "reason_code": None}
        p = None
        if data_sha is None or not as_of_ok:
            payload["reason_code"] = "INVALID_DATA"
        elif len(series) < config.MIN_BARS_TO_PREDICT:
            payload["reason_code"] = "INSUFFICIENT_DATA"
        elif self.est is None or leak:
            payload["reason_code"] = "MODEL_UNAVAILABLE"
        else:
            p = lifecycle.predict_proba(self.est, model.frame(series))
            payload["reason_code"] = "OK" if p is not None else "INSUFFICIENT_DATA"
        if p is not None:
            payload.update(status="PREDICTED", probability_up=round(p, 6), direction="UP" if p > 0.5 else "DOWN")
            LAST_PROB.set(p)
            self.emit("PREDICT", payload["direction"], {"probability_up": payload["probability_up"],
                                                        "features_date": as_of}, event_id=event_id)
        else:
            self.emit("ABSTAIN", payload["reason_code"], {"as_of_valid": as_of_ok, "bars": len(series)}, event_id=event_id)
        return payload, trigger, series, data_sha

    def settle(self, series):
        """Mature past predictions whose target-date close is now visible and valid."""
        closes = {b["date"]: b["close"] for b in series}
        labels = [b["close"] for b in series]
        matured = self.state.setdefault("matured", [])
        for d in self.state["decisions"].values():
            pl = d["payload"]
            if d.get("settled") or pl["status"] != "PREDICTED" or d.get("state") != "ACCEPTED":
                continue
            if pl["target_date"] in closes and pl["as_of"] in closes:
                y = float(closes[pl["target_date"]] > closes[pl["as_of"]])
                ys = [float(b > a) for a, b in zip(labels, labels[1:])]  # labels known before this forecast
                idx = sorted(closes).index(pl["as_of"])
                matured.append((pl["probability_up"], y, model.baseline_prob(ys[:idx])))
                d["settled"] = True
        if matured:
            rec = matured[-config.PERF_WINDOW:]
            MATURED_BRIER.labels("model").set(sum((p - y) ** 2 for p, y, _ in rec) / len(rec))
            MATURED_BRIER.labels("baseline").set(sum((b - y) ** 2 for _, y, b in rec) / len(rec))

    def process_event(self, sess):
        t0 = time.time()
        event_id, deadline = sess["event_id"], parse_utc(sess["deadline_utc"]) or time.time() + 60
        snap = self._get(f"/v1/bars?limit={config.BARS_LIMIT}", deadline)
        if not snap:
            return
        if (snap.get("session_id"), snap.get("event_id"), snap.get("as_of")) != (sess["session_id"], event_id, sess["as_of"]):
            self.emit("FETCH", "EVENT_MISMATCH", {"session": [sess["session_id"], event_id, sess["as_of"]],
                                                  "bars": [snap.get("session_id"), snap.get("event_id"), snap.get("as_of")]},
                      event_id=event_id)
            return  # discard and re-poll
        raw = os.path.join(config.EVIDENCE_PATH, "snapshots", f"{event_id}.json")
        if not os.path.exists(raw):  # keep the original even if a later snapshot repairs it
            with open(raw, "w", encoding="utf-8") as f:
                json.dump(snap, f)
        bars = snap.get("bars") or []
        self.emit("FETCH", "OK", {"rows": len(bars), "as_of": sess["as_of"], "snapshot": raw}, event_id=event_id)
        payload, trigger, series, data_sha = self.decide(bars, sess["as_of"], sess["next_session"], event_id, sess["session_id"])
        self.state["decisions"][event_id] = {"payload": payload, "state": "PENDING"}
        self.state["latest"] = payload
        self.state["last_event_id"] = event_id
        self.save()  # persisted before sending
        self.submit(event_id, deadline)
        LATENCY.observe(time.time() - t0)
        threading.Thread(target=notify.broadcast, args=(payload,), daemon=True).start()  # never delays submission
        if trigger:  # after submission so training never delays an on-time prediction
            self.emit("RETRAIN_REQUESTED", "STARTED", {"trigger": trigger, "data_version": f"snapshot:{event_id}",
                                                       "label_cutoff": sess["as_of"]}, event_id=event_id)
            self.retrain(series, data_sha, f"snapshot:{event_id}", trigger, event_id)

    # ---------- loops ----------
    def run_offline(self):
        """Offline: CSV only, no network. Train/load, then one local decision on the latest row."""
        bars = data.load_csv(config.DATASET_PATH)
        self.ensure_model(bars, data.dataset_version(config.DATASET_PATH))
        dates = [b["date"] for b in bars]
        payload, trigger, series, sha = self.decide(bars, max(dates), None, None, "offline")
        self.state["latest"] = payload
        self.save()
        if trigger:
            self.emit("RETRAIN_REQUESTED", "STARTED", {"trigger": trigger, "data_version": data.dataset_version(config.DATASET_PATH)})
            self.retrain(series, sha, data.dataset_version(config.DATASET_PATH), trigger)
        self.status = "IDLE_OFFLINE"

    def run_replay(self):
        missing = [k for k in ("ROLL_NO", "MARKET_API_URL", "MARKET_API_TOKEN", "SESSION_ID") if not getattr(config, k)]
        if missing:
            self.status = "CONFIG_ERROR"
            self.emit("ERROR", "MISSING_CONFIG", {"missing": missing})
            raise SystemExit(f"replay mode requires {', '.join(missing)}")
        if self.state.get("session_id") != config.SESSION_ID:  # never carry decisions across sessions
            old = self.state.get("session_id")
            self.state.update(decisions={}, history={}, matured=[], evidence_queue=[], latest=None,
                              last_event_id=None, last_receipt_id=None, finished=False, drift_active=False,
                              retrain_pending=None, session_id=config.SESSION_ID)
            self.save()
            self.emit("ERROR" if old else "FETCH", "SESSION_STATE_RESET" if old else "SESSION_START",
                      {"previous_session": old, "session": config.SESSION_ID})
        self.load_model()
        if not self.entry:  # offline-trained model missing: bootstrap from the mounted development CSV
            self.ensure_model(data.load_csv(config.DATASET_PATH), data.dataset_version(config.DATASET_PATH))
        while True:
            time.sleep(self.tick())

    def tick(self):
        """One poll iteration; returns seconds to wait before the next."""
        self.sync_model()
        sess = self._get("/v1/session")
        poll = config.POLL_SECONDS
        if sess:
            poll = float(sess.get("poll_seconds") or poll)
            self.evidence_deadline = parse_utc(sess.get("evidence_deadline_utc")) or self.evidence_deadline
            if sess.get("session_id") != config.SESSION_ID:
                self.status = "SESSION_MISMATCH"
                self.emit("ERROR", "SESSION_MISMATCH", {"expected": config.SESSION_ID, "got": sess.get("session_id")})
            else:
                phase, ev = sess.get("phase"), sess.get("event_id")
                self.status = phase
                d = self.state["decisions"].get(ev) if ev else None
                if phase == "WAITING" and not self.warmed:
                    warm = self._get(f"/v1/bars?limit={config.BARS_LIMIT}")
                    if warm and warm.get("bars"):
                        valid, rej = data.validate_bars(warm["bars"])
                        self.state["history"].update({b["date"]: b for b in valid})
                        self.emit("FETCH", "WARMUP", {"rows": len(warm["bars"]), "valid": len(valid), "rejected": len(rej)})
                        self.save()
                    self.warmed = True
                elif phase == "OPEN" and ev:
                    if d is None:
                        self.process_event(sess)
                    elif d["state"] == "PENDING":  # restarted mid-submission: resend the identical envelope
                        self.submit(ev, parse_utc(sess["deadline_utc"]) or time.time() + 30)
                elif phase == "CLOSED" and d and d["state"] == "PENDING":  # identical retry may recover a receipt
                    self.submit(ev, time.time() + 10)
                elif phase == "FINISHED":
                    snap = self._get(f"/v1/bars?limit={config.BARS_LIMIT}")
                    if snap and not self.state.get("finished"):
                        valid, _ = data.validate_bars(snap.get("bars") or [])
                        self.state["history"].update({b["date"]: b for b in valid})
                        self.settle([self.state["history"][k] for k in sorted(self.state["history"])])
                        self.state["finished"] = True
                        self.emit("FETCH", "FINISHED", {"as_of": sess.get("as_of"), "matured": len(self.state.get("matured", []))})
                        self.save()
        if self.state["evidence_queue"] and (self.evidence_deadline is None or time.time() < self.evidence_deadline):
            self.deliver_evidence()
        if self.state.get("finished") and not self.state["evidence_queue"]:
            self.status = "FINISHED"
        return max(poll, 1)

    def run(self):
        if config.DATA_MODE != "replay":
            self.run_offline()
            while True:  # offline never touches the network; only follow model promotions
                time.sleep(config.POLL_SECONDS)
                self.sync_model()
        while True:  # unattended: a crash in one iteration must not stop the listener
            try:
                return self.run_replay()
            except SystemExit as exc:
                print(exc)
                return None
            except Exception as exc:  # noqa: BLE001
                self.status = "ERROR"
                self.emit("ERROR", "AGENT_CRASH", {"error": repr(exc)[:500]})
                time.sleep(5)
