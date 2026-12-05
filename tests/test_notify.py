"""Customer webhooks: only public https endpoints, payload sent without credentials, dead hooks dropped."""
import socket
import time

import pytest
import requests

from nvda import config, notify

GOOD, DEAD = "https://hooks.example.com/nvda", "https://dead.example.com/hook"


@pytest.fixture
def subs(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "EVIDENCE_PATH", str(tmp_path))
    dns = {"hooks.example.com": "93.184.216.34", "dead.example.com": "93.184.216.35",
           "internal.example.com": "10.0.0.5", "meta.example.com": "169.254.169.254"}
    real = socket.getaddrinfo

    def fake(host, port, *a, **k):  # offline DNS: names above, IP literals resolve to themselves
        if host in dns:
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (dns[host], port))]
        if host.replace(".", "").isdigit() or ":" in host:
            return real(host, port, *a, **k)
        raise socket.gaierror("unknown host")
    monkeypatch.setattr(socket, "getaddrinfo", fake)
    return tmp_path


@pytest.mark.parametrize("url", [
    "http://hooks.example.com/nvda",            # not https
    "ftp://hooks.example.com/nvda",
    "https://127.0.0.1/hook",                   # loopback
    "https://[::1]/hook",
    "https://169.254.169.254/latest/meta-data",  # cloud metadata
    "https://meta.example.com/x",               # public name resolving to metadata IP
    "https://internal.example.com/x",           # public name resolving to a private IP
    "https://mlflow/api",                       # internal compose name (does not resolve publicly)
    "https://user:pw@hooks.example.com/nvda",   # embedded credentials
    "not a url",
])
def test_unsafe_urls_rejected(subs, url):
    assert notify.subscribe(url)[0] == 422
    assert notify._load() == []


def test_subscribe_idempotent_and_unsubscribe(subs):
    assert notify.subscribe(GOOD) == (201, "subscribed")
    assert notify.subscribe(GOOD)[0] == 200 and len(notify._load()) == 1
    assert (subs / "subscribers.json").stat().st_mode & 0o777 == 0o600
    assert notify.unsubscribe(GOOD)[0] == 200 and notify._load() == []
    assert notify.unsubscribe(GOOD)[0] == 404


def test_broadcast_posts_payload_without_credentials_and_drops_dead_hooks(subs, monkeypatch):
    notify.subscribe(GOOD)
    notify.subscribe(DEAD)
    calls = []

    def post(url, **kw):
        calls.append((url, kw))
        if url == DEAD:
            raise requests.ConnectionError("refused")
        return type("R", (), {"status_code": 204})()
    monkeypatch.setattr(requests, "post", post)
    payload = {"event_id": "evt-0001", "status": "PREDICTED", "probability_up": 0.55}
    for _ in range(notify.MAX_FAILURES):
        notify.broadcast(payload)
    sent = [kw for u, kw in calls if u == GOOD]
    assert len(sent) == notify.MAX_FAILURES and sent[0]["json"] == payload
    assert sent[0]["allow_redirects"] is False and "headers" not in sent[0] and "auth" not in sent[0]
    assert [s["url"] for s in notify._load()] == [GOOD]     # dead hook dropped after MAX_FAILURES


def test_agent_notifies_after_each_submitted_event(replay, evidence, monkeypatch):
    from nvda import agent as agent_mod
    got = []
    monkeypatch.setattr(notify, "broadcast", got.append)
    a = agent_mod.Agent()
    a.load_model()
    a.tick()
    requests.post(replay + "/mock/open")
    a.tick()
    for _ in range(50):
        if got:
            break
        time.sleep(0.05)
    assert got == [a.state["decisions"]["evt-0001"]["payload"]]
    assert a.state["decisions"]["evt-0001"]["state"] == "ACCEPTED"   # submission was not affected
