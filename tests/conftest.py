import os
import shutil
import socket
import sys
import threading
import time

import pytest
import requests
import uvicorn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
DATASET = os.getenv("DATASET_PATH") or os.path.join(ROOT, "data", "nvda.csv")  # container mounts /data/nvda.csv

from nvda import config, data, lifecycle, mock_api  # noqa: E402

config.MLFLOW_TRACKING_URI = ""  # tests must never write runs into the real MLflow server


@pytest.fixture(scope="session")
def valid_bars():
    return data.validate_bars(data.load_csv(DATASET))[0]


@pytest.fixture(scope="session")
def trained_models(tmp_path_factory, valid_bars):
    """Train once on the first 1000 rows (same rows the mock releases as warm-up)."""
    ev = tmp_path_factory.mktemp("trained")
    config.EVIDENCE_PATH = str(ev)
    assert lifecycle.train_and_gate(valid_bars[:1000], "sha", "test", "fixture") == "PROMOTE"
    return ev


@pytest.fixture
def evidence(tmp_path, trained_models, monkeypatch):
    """Fresh evidence dir holding a copy of the trained model registry."""
    shutil.copytree(trained_models / "models", tmp_path / "models")
    reg = (tmp_path / "models" / "registry.json")
    reg.write_text(reg.read_text().replace(str(trained_models), str(tmp_path)))
    monkeypatch.setattr(config, "EVIDENCE_PATH", str(tmp_path))
    monkeypatch.setattr(config, "DATASET_PATH", DATASET)
    return tmp_path


@pytest.fixture(scope="session")
def mock_url():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(mock_api.app, port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    url = f"http://127.0.0.1:{port}"
    for _ in range(50):
        try:
            requests.get(url + "/v1/session", timeout=1)
            break
        except requests.ConnectionError:
            time.sleep(0.1)
    yield url
    server.should_exit = True


@pytest.fixture
def replay(mock_url, evidence, monkeypatch):
    """Replay-mode config pointed at a freshly reset mock session."""
    mock_api.reset(DATASET, warmup=1000, token="t", session_id="mock-01")
    for k, v in {"DATA_MODE": "replay", "MARKET_API_URL": mock_url, "MARKET_API_TOKEN": "t",
                 "SESSION_ID": "mock-01", "ROLL_NO": "23i-0518"}.items():
        monkeypatch.setattr(config, k, v)
    return mock_url
