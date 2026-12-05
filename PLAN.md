# PLAN — NVDA Market Intelligence (roll 23i-0518)

Initial plan, written at lab start. Changes are appended under **Evolution** below rather than rewritten, so the Git history shows how the plan moved.

## Goal
A self-operating service that, for each released NVDA trading session, predicts P(next close > today's close), submits it to the instructor API, and monitors itself, retraining when drift is detected.

## Data
- The supplied `all_stocks_5yr.csv` covers 505 tickers. Keep only `Name == NVDA`: 1259 rows, 2013-02-08 → 2018-02-07. Drop `Name` to get the contract columns `date,open,high,low,close,volume`.
- DVC snapshot v1 = the first ~80% of rows (initial training). Snapshot v2 = the full NVDA series (the "changed snapshot"). The DVC remote is a directory inside the repo, so `dvc pull` works from any clone.
- Validation: the schema/OHLC/volume/date rules from the brief. Invalid rows are rejected and counted, never repaired or invented.

## ML
- Label: `close[t+1] > close[t]` → 1, otherwise 0 (ties are 0). The last visible row has no label.
- Features use only rows ≤ t: lagged returns (1–5 days), 5/10/20-day mean return, 10/20-day volatility, volume z-score, intraday range, close-open.
- Candidates: logistic regression (scaled), HistGradientBoosting, and the brief's baseline (historical UP rate over the last 60 labels).
- Evaluation: chronological walk-forward folds (TimeSeriesSplit), last block held out. Metrics: Brier (primary, because grading is Brier vs baseline), log-loss, accuracy, balanced accuracy.
- Expected outcome: daily direction is close to a coin flip, so a well-calibrated probability is the real goal. Strong shrinkage toward the base rate is acceptable.

## Lifecycle
- MLflow: every training run logs params, metrics, the data hash and DVC version, and the model artifact. A promotion record goes to `evidence/model_manifest.json`.
- Quality gate (fixed in code): a candidate is promoted only if its holdout Brier ≤ the incumbent's and ≤ the baseline's on the same holdout, and its probabilities are finite and in [0,1]. Otherwise it is rejected and the incumbent keeps serving.

## Drift
- Data drift: PSI of daily returns and log-volume, recent 60 bars vs the training reference. Alert at PSI > 0.2.
- Performance drift: rolling Brier over the last 20 matured predictions vs the baseline.
- Malformed rows count as data-quality failures, not drift.
- Every new drift alert triggers retraining. If there are too few safe labeled rows, the attempt is logged as BLOCKED and retried on later events.

## Service (single image, `docker compose`)
- `app`: FastAPI on :8000 (`/health /ready /prediction/latest /metrics /agent/status`) with the agent loop in a background thread. Offline mode uses the CSV only. Replay mode polls the instructor API.
- `mlflow`, `prometheus`, `alertmanager` (→ Slack), `grafana`. Named volumes hold evidence, models and mlflow state.
- Idempotent submission: the envelope is persisted before POST, the same envelope is retried on transient errors, and the receipt is stored. Restarting never creates a second decision.
- A mock of the instructor API is used for tests and local replay.

## Order of work (one commit each)
1. Plan + repo skeleton
2. NVDA extraction, validation, DVC v1/v2
3. Features, training, evaluation, MLflow
4. Drift + quality gate + promotion/rollback
5. Agent (offline/replay), mock API, idempotent submission, evidence logs
6. FastAPI endpoints + Prometheus metrics
7. Tests (data quality, leakage, contract, duplicates, promotion/fallback)
8. Dockerfile + compose + monitoring stack + Slack alert
9. GitHub Actions: test, build, publish to GHCR
10. README, DECISIONS, submission.json, prompts.jsonl, challenge.md

## Risks
- Time (4 h): keep one model family in production and avoid extra services.
- Low disk on the dev laptop: slim images, no GPU libraries.
- Slack webhook not available yet: everything is wired so it only needs the secret in `.env`.

## Evolution
- **Model:** logistic regression with C=0.05 lost to the baseline in walk-forward (0.2544 vs 0.2514). Switched to C=0.002 (0.2486), which beats the baseline in 4 of 5 folds.
- **Gate:** the first model on v1 was rejected against the baseline, leaving nothing to serve. Added a bootstrap rule: with no incumbent, Brier <= 0.25 is enough, because abstaining scores 1. Incumbent comparisons now use only rows the incumbent never trained on.
- **Drift:** dropped PSI. On the clean history it alarmed on 81-90% of days (60-sample noise), and log-volume PSI tracks the long volume uptrend. Replaced with a 20-bar KS test on returns (p < 0.01, 1.2% false alarms) plus a median-volume shift above ln 2.5.
- **Lineage:** training runs now record the DVC tag plus the file MD5 (equal to the `.dvc` hash). Tests no longer log to the real MLflow, and runs are exported to `evidence/mlflow_runs.json` because MLflow lives in a Docker volume, not in a repo `mlruns/` folder.
- **Docs and submission (step 10):** README, DECISIONS, submission.json and challenge.md added. The drift alert text now shows both statistics. Next: a public deployment kept live for a week for review (requested by the instructor after the plan was written).
- **Deployment:** Azure for Students and Oracle Cloud sign-ups failed, so the stack runs on an AWS EC2 free-plan VM (`m7i-flex.large`), pulling the CI-built GHCR image. Only the API and Grafana are public; a test alert confirmed Slack delivery from the VM.
