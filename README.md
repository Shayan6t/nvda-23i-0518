# NVDA Market Intelligence — roll 23i-0518

A self-operating ML service. For each released NVDA trading session it estimates
**P(next close > today's close)**, submits the forecast to the instructor's central API,
monitors data quality and drift, and retrains itself behind a quality gate.
This is a simulated research service, not investment advice. No trading or money is involved.

| | |
|---|---|
| Plan and its evolution | [PLAN.md](PLAN.md) |
| Design choices, risks, debugging | [DECISIONS.md](DECISIONS.md) |
| Individualised exercise | [challenge.md](challenge.md) |
| AI interaction log | [prompts.jsonl](prompts.jsonl) |
| Submission manifest | [submission.json](submission.json) |
| Published image | `ghcr.io/shayan6t/nvda-23i-0518:latest` (plus `:sha-<commit>`) |
| **Live service** (review week) | **http://3.26.218.117:8000/**: details in [Live deployment](#live-deployment-review-week) |

## Start

```bash
cp .env.example .env            # fill in ROLL_NO, SLACK_WEBHOOK_URL, and for replay the instructor values
dvc pull                        # restores data/nvda.csv from the DVC remote packaged in this repo
docker compose up --build -d    # app, mlflow, prometheus, alertmanager, grafana
```

| Service | URL | Notes |
|---|---|---|
| Student API | http://localhost:8000 | `/health` `/ready` `/prediction/latest` `/metrics` `/agent/status`; `/` is a small page with the *Get notified* webhook form |
| MLflow | http://localhost:5000 | experiment `nvda-direction` |
| Grafana | http://localhost:3000 | read-only dashboard without login; admin / `GRAFANA_ADMIN_PASSWORD` to edit |
| Prometheus | http://localhost:9090 | alert rules in `monitoring/alerts.yml` |
| Alertmanager | http://localhost:9093 | routes to Slack. The webhook is read from `.env` at runtime and never stored in the repo |

**Modes**, switched by configuration only:
- `DATA_MODE=offline`: uses `DATASET_PATH` only and never contacts the central API.
- `DATA_MODE=replay`: the listener starts automatically and polls `MARKET_API_URL`. It refuses to start if `ROLL_NO`, `MARKET_API_URL`, `MARKET_API_TOKEN` or `SESSION_ID` is missing.

`docker compose down` keeps the named volumes: evidence, models, MLflow, Prometheus and Grafana.

## Test and train

```bash
docker compose exec app make test     # 52 pytest tests (also run in CI on every push)
docker compose exec app make train    # retrain -> quality gate -> promote or reject; the API reloads a promoted model
```

`make train` uses the configured CSV in offline mode, and the bars the agent has already seen in replay mode.
Set `DATA_VERSION=dvc:<tag>` to label a run with its DVC snapshot. The run also records the file MD5, which equals the DVC hash.

Local replay demo against a mock of the instructor API, in a separate compose project so the real volumes are untouched:

```bash
docker compose -p nvda-demo -f compose.yaml -f compose.mock.yaml up --build -d
```

## Live deployment (review week)

| | URL |
|---|---|
| Web page | http://3.26.218.117:8000/ (links to the latest prediction and agent status, plus the *Get notified* webhook form) |
| Student API | http://3.26.218.117:8000/agent/status (also `/health`, `/ready`, `/prediction/latest`, `/metrics`) |
| Grafana | http://3.26.218.117:3000 (opens read-only on the *NVDA Market Intelligence – Operations* dashboard, no login; editing needs the admin password) |

- **Host:** AWS EC2 `m7i-flex.large` (2 vCPU, 8 GB, x86) running Ubuntu 24.04 in `ap-southeast-2`.
- **How it was deployed:** the same `docker compose up -d` as locally, with `APP_IMAGE=ghcr.io/shayan6t/nvda-23i-0518:latest`, the image CI publishes.
- **Persistence:** every service has `restart: unless-stopped`, Docker starts on boot, and state lives in named volumes.
- **What's public:** the security group opens only 22 (SSH key only), 8000 and 3000. MLflow, Prometheus and Alertmanager are unreachable from outside and can be used through an SSH tunnel, e.g. `ssh -L 5000:localhost:5000 ubuntu@<ip>`.
- **Secrets:** `.env` on the host (mode 600) holds the Slack webhook and a random Grafana admin password. Neither is in Git.
- **Update:** `git pull && docker compose pull && docker compose up -d --no-build`.

## Architecture

```
            instructor API (GET session/bars, POST predictions/agent-events)
                         ^  outbound polling only, Bearer token
                         |
  +----------------------+----------------------+
  | app (FastAPI :8000 + agent thread)          |----> MLflow (:5000, sqlite + artifacts volume)
  |  fetch -> validate -> drift check ->        |
  |  predict/abstain -> persist -> submit ->    |<---- Prometheus (:9090) scrapes /metrics
  |  retrain (gate) -> promote/reject           |         |-> Alertmanager (:9093) -> Slack
  |  evidence volume: state.json, *.jsonl,      |         '-> Grafana (:3000) dashboard
  |  snapshots/, models/registry.json           |
  +---------------------------------------------+
```

| Module | Responsibility |
|---|---|
| `src/nvda/data.py` | NVDA ingestion, the brief's validation rules, canonical snapshot SHA-256, DVC-matching data version |
| `src/nvda/model.py` | Past-only features, next-day label, candidate models, walk-forward evaluation, the brief's 60-label baseline |
| `src/nvda/lifecycle.py` | Train, then quality gate, then promote or reject; registry, manifest, MLflow logging, fallback to the last good model |
| `src/nvda/drift.py` | Data drift (KS on returns, median-volume shift) and performance bias (rolling Brier vs baseline) |
| `src/nvda/agent.py` | Replay listener, decisions, idempotent submission, central evidence delivery, metrics |
| `src/nvda/api.py` | Student endpoints; starts the agent with the app |
| `src/nvda/notify.py` | Optional customer webhooks: validates and stores subscriber URLs, POSTs each new prediction |
| `src/nvda/mock_api.py` | Mock of the instructor contract, for tests and the local demo only |

**Per-event decision flow (replay):**
1. Poll `/v1/session`.
2. On a new OPEN event, fetch the bars and verify that `session_id`, `event_id` and `as_of` match.
3. Archive the raw snapshot.
4. Validate. Invalid rows are rejected, never repaired.
5. Check drift.
6. Predict, or abstain with `INVALID_DATA`, `INSUFFICIENT_DATA` or `MODEL_UNAVAILABLE`.
7. Persist the envelope, then POST it, retrying the same envelope within the deadline.
8. Store the receipt.
9. Only after submitting: if the drift alert is new, retrain through the gate.

A repeated poll, a restart or a CLOSED event never produces a second decision.

**`/agent/status` values**
- `state`: `STARTING`, `WAITING`, `OPEN`, `CLOSED`, `FINISHED`, `RETRAINING`, `IDLE_OFFLINE`, `SESSION_MISMATCH`, `CONFIG_ERROR`, `ERROR`
- `last_action`: one of the brief's action enum values (`FETCH`, `VALIDATE`, `DRIFT_CHECK`, `RETRAIN_REQUESTED`, `TRAIN`, `QUALITY_CHECK`, `PROMOTE`, `REJECT`, `PREDICT`, `SUBMIT`, `ABSTAIN`, `ERROR`)

## Optional: prediction webhooks (Get notified)

The page at `/` shows a *Get notified* form, with no extra clicks: a customer enters a webhook URL, and every new prediction (the same JSON envelope submitted to the central API, including abstentions) is POSTed there after the central submission.
- API: `POST /notify/subscribe` and `POST /notify/unsubscribe` with `{"url": "https://..."}`. Responses: 201 subscribed, 200 already subscribed or unsubscribed, 422 refused URL, 503 list full.
- **Accepted URLs:** only `https://` URLs whose host resolves to public IP addresses. Private, loopback and link-local addresses are refused, which includes the compose services and the cloud metadata IP. Redirects are not followed, and no credentials are sent.
- **Limits:** at most 100 subscribers, a 5-second timeout per delivery, and an endpoint is dropped after 5 consecutive failures.
- **Metric:** deliveries are counted in `nvda_notifications_total{outcome}`.
- **Storage:** subscriber URLs are kept in `subscribers.json` in the evidence volume (mode 600). They are never returned by any endpoint or exported.
- **When notifications are sent:** only for replay events. In offline mode the service makes one decision at start-up, so there are no new predictions to send.

## Evidence

All under `EVIDENCE_PATH` (the named volume `evidence`). Export with `scripts/export_evidence.sh` into [`evidence/`](evidence/):

- `predictions.jsonl`: one line per POST attempt, with the exact payload, HTTP status, receipt and error.
- `agent_events.jsonl`: every agent action with measured values and thresholds.
- `agent_receipts.jsonl`: central evidence envelopes and their receipts.
- `snapshots/<event_id>.json`: the original received snapshot, never overwritten.
- `models/registry.json`: every candidate, its gate result and the promotion history.
- `model_manifest.json`: the serving model's path, version, SHA-256, cutoff, data hash and DVC version, MLflow run ID and metrics.
- `mlflow_runs.json`: export of all MLflow runs.
- `evidence/demo_replay/`: the full mock replay. A malformed bar leads to an `INVALID_DATA` abstention; a 3× volume shift leads to drift, then retrain, gate PASS and promotion.
- `evidence/slack_alert.png`: real Alertmanager alerts delivered to Slack.

## Current model and measured quality

Logistic regression (C = 0.002, standardised, 13 past-only features), chosen by 5-fold walk-forward evaluation (Brier score; lower is better):

| Model | Walk-forward Brier |
|---|---|
| **Logistic regression C=0.002** | **0.2486** |
| Brief's baseline (UP rate over the last 60 labels) | 0.2514 |
| HistGradientBoosting (depth 2) | 0.2551 |

The serving model is `nvda-v1`, trained on DVC snapshot `data-v1` through 2017-01-27. On its 196-row holdout it scored Brier 0.2463, accuracy 0.592 and balanced accuracy 0.510.

A candidate trained on `data-v2` was **rejected** by the gate. It scored 0.2450 against the incumbent's 0.2445 on 248 rows the incumbent never saw. Details and the reasoning are in [DECISIONS.md](DECISIONS.md).

## Limitations (commercial)

- **The skill is small.** Next-day direction is close to a coin flip. The model beats the baseline by about 0.003 Brier, so the value is in honest, calibrated probabilities, not confident calls. Measured on the full history, the serving model's probability_up runs from 0.517 to 0.571 (5th–95th percentile) and is **above 0.5 on every row**. It is effectively the historical UP rate (about 54%) plus a small feature-driven adjustment, so its **direction is always UP** and balanced accuracy is about 0.51. This is deliberate: strong regularisation scored best on Brier, the metric the replay is graded on. **There is no guarantee of returns, and this is not investment advice.**
- **Data scope:** one ticker, daily OHLCV only, with no news or fundamentals. History covers 2013-02 → 2018-02. Behaviour outside that range (new regimes, splits on a different adjustment basis) is unknown until drift detection reacts.
- **Drift detection lag:** with a 20-bar window, a shift is usually detected after about 10–15 events. Small or slow shifts may never alarm.
- **Data availability:** if the latest bar is malformed or missing, the service abstains rather than guessing. Abstentions are counted as misses by the scorer.
- **Single instance:** there's one agent with state in one volume. It isn't designed for horizontal scaling.
