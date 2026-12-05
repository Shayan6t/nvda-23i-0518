"""Agent against the local mock of the instructor API: contract, idempotence, restart, bad data, errors."""
import json

import requests

from nvda import agent as agent_mod


def lines(ev, name):
    p = ev / name
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def new_agent():
    a = agent_mod.Agent()
    a.load_model()
    return a


def test_event_predicted_submitted_and_receipted(replay, evidence):
    a = new_agent()
    a.tick()                                   # WAITING: warm-up
    requests.post(replay + "/mock/open")
    a.tick()                                   # OPEN: fetch, decide, submit
    d = a.state["decisions"]["evt-0001"]
    p = d["payload"]
    assert d["state"] == "ACCEPTED" and d["receipt"]["status"] == "ACCEPTED"
    assert p["status"] == "PREDICTED" and p["reason_code"] == "OK"
    assert 0 <= p["probability_up"] <= 1 and p["direction"] == ("UP" if p["probability_up"] > 0.5 else "DOWN")
    assert p["trained_through"] <= p["as_of"] < p["target_date"]
    log = lines(evidence, "predictions.jsonl")
    assert len(log) == 1 and log[0]["http_status"] == 201 and log[0]["payload"] == p
    assert set(log[0]) == {"timestamp_utc", "roll_no", "session_id", "event_id", "attempt_no", "payload",
                           "http_status", "receipt", "error"}
    assert (evidence / "snapshots" / "evt-0001.json").exists()
    actions = [e["action"] for e in lines(evidence, "agent_events.jsonl")]
    assert {"FETCH", "VALIDATE", "DRIFT_CHECK", "PREDICT", "SUBMIT"} <= set(actions)
    a.tick()                                   # evidence queue delivered (also done in same tick)
    assert a.state["evidence_queue"] == []
    assert all(r["http_status"] in (200, 201) for r in lines(evidence, "agent_receipts.jsonl"))


def test_repeated_poll_makes_no_new_decision(replay, evidence):
    a = new_agent()
    a.tick()
    requests.post(replay + "/mock/open")
    a.tick()
    a.tick()
    a.tick()
    assert len(lines(evidence, "predictions.jsonl")) == 1
    assert [e["action"] for e in lines(evidence, "agent_events.jsonl")].count("PREDICT") == 1


def test_restart_resends_identical_payload(replay, evidence, monkeypatch):
    a = new_agent()
    a.tick()
    requests.post(replay + "/mock/open")
    real_submit = agent_mod.Agent.submit
    monkeypatch.setattr(agent_mod.Agent, "submit", lambda self, ev, dl: False)  # crash before sending
    a.tick()
    pending = a.state["decisions"]["evt-0001"]
    assert pending["state"] == "PENDING"
    monkeypatch.setattr(agent_mod.Agent, "submit", real_submit)
    b = new_agent()                            # "restart": state reloaded from disk
    b.tick()
    sent = lines(evidence, "predictions.jsonl")
    assert len(sent) == 1 and sent[0]["payload"] == pending["payload"] and sent[0]["http_status"] == 201
    assert b.state["decisions"]["evt-0001"]["state"] == "ACCEPTED"


def test_malformed_latest_bar_abstains_invalid_data(replay, evidence):
    a = new_agent()
    a.tick()
    requests.post(replay + "/mock/open")
    requests.post(replay + "/mock/corrupt/1", params={"field": "close"})  # null close on the as_of bar
    a.tick()
    p = a.state["decisions"]["evt-0001"]["payload"]
    assert p["status"] == "ABSTAINED" and p["reason_code"] == "INVALID_DATA"
    assert p["direction"] is None and p["probability_up"] is None and isinstance(p["drift_detected"], bool)
    assert a.state["decisions"]["evt-0001"]["state"] == "ACCEPTED"


def test_transient_503_retried_then_accepted(replay, evidence):
    a = new_agent()
    a.tick()
    requests.post(replay + "/mock/open")
    sess = a._get("/v1/session")
    payload, *_ = a.decide(a._get("/v1/bars")["bars"], sess["as_of"], sess["next_session"], sess["event_id"], "mock-01")
    a.state["decisions"]["evt-0001"] = {"payload": payload, "state": "PENDING"}
    requests.post(replay + "/mock/fail/2")
    assert a.submit("evt-0001", agent_mod.parse_utc(sess["deadline_utc"]))
    statuses = [r["http_status"] for r in lines(evidence, "predictions.jsonl")]
    assert statuses == [503, 503, 201]


def test_conflicting_resubmission_409_not_retried(replay, evidence):
    a = new_agent()
    a.tick()
    requests.post(replay + "/mock/open")
    a.tick()
    d = a.state["decisions"]["evt-0001"]
    d["payload"] = {**d["payload"], "probability_up": 0.123}   # a different payload for an accepted event
    assert a.submit("evt-0001", agent_mod.parse_utc(a._get("/v1/session")["deadline_utc"])) is False
    statuses = [r["http_status"] for r in lines(evidence, "predictions.jsonl")]
    assert statuses == [201, 409]


def test_replay_requires_credentials(replay, evidence, monkeypatch):
    from nvda import config
    monkeypatch.setattr(config, "MARKET_API_TOKEN", "")
    a = agent_mod.Agent()
    try:
        a.run_replay()
        raise AssertionError("expected SystemExit")
    except SystemExit as exc:
        assert "MARKET_API_TOKEN" in str(exc)
    assert a.status == "CONFIG_ERROR"


def test_new_session_does_not_reuse_old_decisions(replay, evidence, monkeypatch):
    from nvda import config
    a = new_agent()
    a.state["session_id"] = "mock-01"
    a.tick()
    requests.post(replay + "/mock/open")
    a.tick()
    assert "evt-0001" in a.state["decisions"]
    monkeypatch.setattr(config, "SESSION_ID", "other-session")
    b = agent_mod.Agent()
    monkeypatch.setattr(agent_mod.Agent, "tick", lambda self: (_ for _ in ()).throw(SystemExit("stop")))
    try:
        b.run_replay()
    except SystemExit:
        pass
    assert b.state["decisions"] == {} and b.state["session_id"] == "other-session" and b.state["history"] == {}
    assert b.entry is not None  # trained models are kept


def test_identical_retry_returns_original_receipt(replay, evidence):
    a = new_agent()
    a.tick()
    requests.post(replay + "/mock/open")
    a.tick()
    d = a.state["decisions"]["evt-0001"]
    first = d["receipt"]
    d["state"] = "PENDING"                                  # e.g. timeout: receipt not stored locally
    assert a.submit("evt-0001", agent_mod.parse_utc(a._get("/v1/session")["deadline_utc"]))
    log = lines(evidence, "predictions.jsonl")
    assert [r["http_status"] for r in log] == [201, 200] and log[1]["payload"] == log[0]["payload"]
    assert a.state["decisions"]["evt-0001"]["receipt"]["receipt_id"] == first["receipt_id"]


def test_drift_retrains_after_submission_citing_drift_evidence(replay, evidence, monkeypatch):
    from nvda import drift
    monkeypatch.setattr(drift, "data_drift", lambda bars: {"detected": True, "statistic": 0.001, "window": 20})
    a = new_agent()
    a.tick()
    requests.post(replay + "/mock/open")
    a.tick()
    ev = [e for e in lines(evidence, "agent_events.jsonl") if e["event_id"] == "evt-0001"]
    actions = [e["action"] for e in ev]
    assert actions.index("SUBMIT") < actions.index("RETRAIN_REQUESTED") < actions.index("TRAIN")
    assert "QUALITY_CHECK" in actions and ({"PROMOTE", "REJECT"} & set(actions))
    trigger = next(e for e in ev if e["action"] == "RETRAIN_REQUESTED")["details"]["trigger"]
    drift_id = next(env["evidence_id"] for env in a.state["evidence_queue"] + [
        r["payload"] for r in lines(evidence, "agent_receipts.jsonl")] if env["action"] == "DRIFT_CHECK")
    assert trigger["trigger_evidence_id"] == drift_id and trigger["reason"] == "data_drift"
    assert a.state["decisions"]["evt-0001"]["payload"]["drift_detected"] is True
    a.tick()                                                 # same alert still active: no second retrain
    assert [e["action"] for e in lines(evidence, "agent_events.jsonl")].count("RETRAIN_REQUESTED") == 1


def test_model_trained_after_as_of_is_never_used(replay, evidence):
    a = new_agent()
    a.entry = {**a.entry, "trained_through": "2099-01-01"}
    a.tick()
    requests.post(replay + "/mock/open")
    sess = a._get("/v1/session")
    payload, trigger, *_ = a.decide(a._get("/v1/bars")["bars"], sess["as_of"], sess["next_session"], sess["event_id"], "mock-01")
    assert payload["status"] == "ABSTAINED" and payload["reason_code"] == "MODEL_UNAVAILABLE"
    assert trigger["reason"] == "model_cutoff_after_as_of"
