"""Optional customer webhooks: every new prediction is POSTed as JSON to subscriber URLs.

The URLs come from anyone on the internet, so this is an SSRF surface on a public host: only https
URLs whose host resolves to public IPs are accepted, redirects are not followed, and no credentials
(e.g. the market API token) are ever sent.
"""
import ipaddress
import json
import os
import socket
import threading
from urllib.parse import urlsplit

import requests
from prometheus_client import Counter

from . import config

MAX_SUBSCRIBERS = 100
MAX_FAILURES = 5  # consecutive failed deliveries before a subscriber is dropped
NOTIFICATIONS = Counter("nvda_notifications_total", "Customer webhook deliveries", ["outcome"])
for _o in ("delivered", "failed", "dropped"):
    NOTIFICATIONS.labels(_o)
_lock = threading.Lock()


def _path():
    return os.path.join(config.EVIDENCE_PATH, "subscribers.json")


def _load():
    try:
        with open(_path(), encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return []


def _save(subs):
    tmp = _path() + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(subs, f)
    os.chmod(tmp, 0o600)  # webhook URLs often embed a secret
    os.replace(tmp, _path())


def url_error(url):
    """None if `url` is a public https endpoint, else the reason it is refused."""
    if not isinstance(url, str) or len(url) > 2048:
        return "url must be a string of at most 2048 characters"
    try:
        u = urlsplit(url)
        port = u.port or 443
    except ValueError:
        return "malformed url"
    if u.scheme != "https" or not u.hostname:
        return "only https:// URLs are accepted"
    if u.username or u.password:
        return "credentials in the url are not accepted"
    try:
        addrs = {a[4][0] for a in socket.getaddrinfo(u.hostname, port, proto=socket.IPPROTO_TCP)}
    except (socket.gaierror, UnicodeError):
        return "host does not resolve"
    # shortcut: DNS could change between this check and the POST (rebinding); https limits the damage
    # because the internal services speak plain http. Pin the resolved IP if stronger isolation is needed.
    if not all(ipaddress.ip_address(a.split("%")[0]).is_global for a in addrs):
        return "host must resolve to public addresses only"
    return None


def subscribe(url):
    """Returns (http_status, message)."""
    err = url_error(url)
    if err:
        return 422, err
    with _lock:
        subs = _load()
        if any(s["url"] == url for s in subs):
            return 200, "already subscribed"
        if len(subs) >= MAX_SUBSCRIBERS:
            return 503, "subscriber limit reached"
        subs.append({"url": url, "failures": 0})
        _save(subs)
    return 201, "subscribed"


def unsubscribe(url):
    with _lock:
        subs = _load()
        keep = [s for s in subs if s["url"] != url]
        _save(keep)
    return (200, "unsubscribed") if len(keep) < len(subs) else (404, "not subscribed")


def broadcast(payload):
    """POST `payload` to every subscriber. Called off the submission path (background thread)."""
    with _lock:
        subs = _load()
    results = {}
    for s in subs:
        ok = url_error(s["url"]) is None  # re-check: DNS may have changed since subscribing
        if ok:
            try:
                r = requests.post(s["url"], json=payload, timeout=5, allow_redirects=False)
                ok = 200 <= r.status_code < 300
            except requests.RequestException:
                ok = False
        results[s["url"]] = ok
        NOTIFICATIONS.labels("delivered" if ok else "failed").inc()
    if not results:
        return
    with _lock:  # merge into the current list: subscriptions may have changed meanwhile
        subs = _load()
        for s in subs:
            if s["url"] in results:
                s["failures"] = 0 if results[s["url"]] else s["failures"] + 1
        keep = [s for s in subs if s["failures"] < MAX_FAILURES]
        NOTIFICATIONS.labels("dropped").inc(len(subs) - len(keep))
        _save(keep)
