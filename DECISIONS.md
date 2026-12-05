# DECISIONS — alternatives, risks, debugging, policy rationale

All thresholds below are frozen in [`src/nvda/config.py`](src/nvda/config.py). Runtime settings cannot override them.
The numbers were measured during development on the supplied NVDA history (1259 rows, 2013-02-08 → 2018-02-07).

## 1. Data

| Decision | Alternatives | Why |
|---|---|---|
| Keep only `Name == NVDA` rows (1259) from the 505-ticker file | Train on all tickers | The task is NVDA only, and other tickers would add cross-sectional leakage risk and noise |
| Reject invalid rows, never repair them; reject **all** copies of a duplicate date | Forward-fill or pick the first copy | The brief says "reject unsafe data rather than fabricate". With two copies we can't know which is true |
| If the **as_of bar** is invalid, abstain with `INVALID_DATA`. An invalid *earlier* bar is dropped and the series continues | Abstain whenever any bar in the window is invalid | A single bad historical row would otherwise force about 20 abstentions in a row, and abstentions are scored as Brier 1 |
| The snapshot is authoritative for the dates it covers; earlier valid history is kept separately; the raw snapshot is archived once | Append every snapshot | The brief warns about later repairs and duplicates. Archiving the first copy preserves what was actually received |
| DVC: `data-v1` = the first 1000 rows (to 2017-01-27), `data-v2` = all 1259 rows. The remote is the in-repo `dvc-storage/` | Cloud remote | `dvc pull` works from any clone with no credentials. CI does exactly that |
| A run's data version = DVC tag + file MD5 | Path only | The MD5 equals the hash in `data/nvda.csv.dvc`, so every MLflow run maps to a DVC snapshot |

## 2. Model

**Label:** 1 if the next session's close is higher, else 0 (ties are 0). The last visible row is never used for fitting.
**Features** (13, all from rows ≤ t):
- log returns at lags 1–5;
- 5, 10 and 20-day mean returns;
- 10 and 20-day volatility;
- 20-day volume z-score;
- intraday range (high − low) / close;
- the open-to-close body.

**Selection:** a 5-fold expanding-window `TimeSeriesSplit`, where every test fold is strictly after its training data. The primary metric is Brier, because the replay is scored on Brier relative to the brief's baseline.

| Candidate | Walk-forward Brier | Note |
|---|---|---|
| Logistic regression **C = 0.002** | **0.2486** | beats the baseline in 4 of 5 folds, so **chosen** |
| Logistic regression C = 0.005 / 0.01 / 0.02 | 0.2493 / 0.2504 / 0.2520 | weaker regularisation steadily gets worse |
| Logistic regression C = 0.05 (first attempt) | 0.2544 | worse than the baseline, so rejected |
| HistGradientBoosting (depth 2, 100 iterations) | 0.2551 | overfits noise |
| Baseline: UP rate over the last 60 labels, clipped to [0.05, 0.95] | 0.2514 | the brief's reference |

**Consequence (measured):** the chosen model's probabilities are 0.517–0.571 (5th–95th percentile) and always above 0.5, so it always calls UP. That's acceptable for a Brier-scored task with a 54% UP base rate, and the README states it plainly. A model with more spread lost on Brier in every test we ran.

## 3. Quality gate (promotion and rollback)

A candidate is fitted on the oldest 80% of labeled rows and scored on the newest 20% (the holdout). It is **promoted** only if all of these hold:
1. Its probabilities are finite and within [0, 1].
2. Holdout Brier ≤ the baseline's Brier on the same rows.
3. Holdout Brier ≤ the incumbent's Brier, measured only on holdout rows the incumbent **never trained on**, when there are at least 20 such rows.

**Bootstrap** (no incumbent): Brier ≤ 0.25 is enough. Without a model the service can only abstain, and each abstention scores 1.0. This rule was added after the first v1 candidate was rejected against the baseline and left nothing to serve.

**After a pass:** the same recipe is refit on all labeled rows and deployed, so the newest labels are used.

**After a failure:** the artifact is kept for provenance, and the incumbent keeps serving.

**On load:** the serving model is used only if its SHA-256 matches the registry. Otherwise the agent falls back to the last good promoted model.

**Comparing on unseen rows matters.** The incumbent has usually trained on most of a new holdout, so an in-sample comparison would almost never let a newer model through.

**Recorded outcome:** `nvda-v1` (data-v1) was PROMOTED. `nvda-v2` (data-v2) was REJECTED, scoring 0.2450 against the incumbent's 0.2445 on 248 unseen rows, although it beat the baseline (0.2499). Every decision is in `evidence/models/registry.json`, MLflow and `agent_events.jsonl`.

## 4. Drift and bias

| Signal | Method | Threshold | Calibration evidence |
|---|---|---|---|
| Return distribution | Two-sample KS test: last 20 daily log returns vs the 250 before | p < 0.01 | alarms on 1.2% of clean days; catches 3× volatility after about 15 bars |
| Volume level | \|log median volume\|, last 20 vs the previous 250 | > 0.92 (= ln 2.5) | clean-history 99th percentile 0.83; catches 3× volume after about 10 bars (the demo fired at bar 11) |
| Performance bias | Rolling Brier of the last 20 **matured** predictions vs the baseline's Brier on them | model > baseline + 0.05 | needs 20 matured labels; labels mature only when the target-date bar is visible |

**Rejected alternative, PSI:** on the clean history it alarmed on 81–90% of days at the usual thresholds of 0.2–0.25. That's sampling noise with 60 values, plus log-volume trends upward over the years. Alarming nearly every day would mean retraining constantly, which isn't monitoring.

**Short window (20) vs 60:** the replay may last only tens of events, and a 60-bar window missed a shift confined to the last 20 bars.

**Malformed rows:** these are counted as data-quality failures (their own metric and alert), never as drift, because drift is computed on validated bars only.

**Retraining policy:** every **new** alert (drift going from not-detected to detected) triggers a retrain. The trigger records the DRIFT_CHECK `evidence_id` and its statistics. The retrain runs **after** the event's prediction is submitted, so it can't make a submission late. If there are fewer than 250 labeled, feature-complete rows, the attempt is recorded as `BLOCKED` and retried on later events.

## 5. Agent and submission reliability

- **Persist before sending:** the envelope is saved before the POST. Transient errors (429, 5xx, network) are retried with the identical envelope until the deadline, honouring `Retry-After`.
- **Final errors:** 401/403/409/422 are logged as configuration or contract errors and never retried blindly.
- **Receipts:** an event is ACCEPTED only with a receipt. A restart resends the stored envelope; it never makes a new forecast.
- **One decision per event:** the key is `event_id`, and state resets when `SESSION_ID` changes. This was added after realising a practice session's `evt-0001` would otherwise block the real one.
- **Leakage guard:** a model whose `trained_through` is after `as_of` is never used. The agent abstains with `MODEL_UNAVAILABLE` and retrains on data up to `as_of`.
- **Self-restart:** a crash in one poll iteration is logged as `ERROR` and the listener restarts by itself. Central evidence delivery continues until `evidence_deadline_utc`.

## 6. Risks

| Risk | Mitigation |
|---|---|
| Tiny predictive edge | Once a model is serving, the gate never promotes a candidate worse than the baseline or the incumbent. The first model is the exception: it is admitted at Brier ≤ 0.25 because abstaining scores 1.0. nvda-v1 is 0.0005 worse than the baseline on its holdout and 0.0035 better on walk-forward. Probabilities stay close to the base rate |
| Regime change in the replay | Drift triggers retraining on the visible data, with the same gate |
| Malformed or repaired data | Validation, the snapshot-authoritative merge, the original snapshot archived, and the `INVALID_DATA` abstention |
| Network or server faults | Retries within the deadline, an idempotent envelope, persisted receipts, and a separate evidence queue |
| Secret leakage | `.env` is git-ignored. The Slack webhook only exists inside the Alertmanager container (a 0600 file). Exports are scanned. CI uses `GITHUB_TOKEN` |
| Customer webhook URLs turn the public host into a request relay (SSRF, spam) | https only, every resolved IP must be public (re-checked before each POST), no redirects, no credentials, 100-subscriber cap, 5 s timeout, dead hooks dropped. Delivery runs after submission in its own thread. Residual risk: DNS rebinding between the check and the POST, limited because the internal services speak plain http |
| Low disk on the dev laptop (it started at 2.2 GB free) | Slim base image; the demo stack is torn down with its own volumes |

## 7. Debugging log (what broke and how it was found)

| # | Symptom | Root cause | Fix |
|---|---|---|---|
| 1 | First model on data-v1 rejected; service had no model | The gate demanded beating the baseline even with nothing to serve | Bootstrap rule (Brier ≤ 0.25) |
| 2 | PSI alarmed on 81–90% of clean days | Sampling noise with 60 values; volume trend | KS test plus median-volume shift, recalibrated |
| 3 | Restart test failed | The test's `monkeypatch.undo()` also undid the fixture config | Restore only the patched method |
| 4 | `trained_through` 2018-02-07 > `as_of` 2017-01-30 in a mock replay | Model bootstrapped from the full CSV | Leakage guard, then abstain and retrain up to `as_of` |
| 5 | `nvda_predictions_total` missing before the first event | Labelled counters only appear once used | Pre-initialised at zero |
| 6 | `make test` failed in the container | The mock loaded the relative `data/nvda.csv` at import | Fall back to `DATASET_PATH` |
| 7 | `make train` promotion not served | The offline agent thread exited after one decision | `sync_model()` loop |
| 8 | Retrain trigger cited an internal counter | `evidence_seq` was used instead of the `evidence_id` | `emit()` returns the evidence_id |
| 9 | A pytest run appeared in the real MLflow | The container sets `MLFLOW_TRACKING_URI`; tests inherited it | Tests force tracking off; volumes reset; runs redone |
| 10 | Gate reasons existed only in terminal output | `make train` printed rather than persisted | Gate results stored in the registry, MLflow tag and `agent_events.jsonl` |
| 11 | Drift alert headline showed KS p = 0.56 for a volume-triggered alert | The annotation only showed the KS statistic | The alert text shows both statistics and their thresholds |
| 12 | `prompts.jsonl` timestamps were 5 hours off, and later some post-dated their own commits | Local time (UTC+5) labelled `Z`, then times estimated rather than measured | Re-derived from the session transcript and checked against `git log` |

**Test strength:** the suite (52 tests) was mutation-checked. Accepting duplicate dates, letting a feature use the next day's return, an always-pass gate, and blind 409 retries each make tests fail.
