# Prediction results and why they look the way they do

All numbers below were measured from the committed evidence and the live service. Each table names its source.

## 1. What the service predicts

**Live service** (http://3.26.218.117:8000/prediction/latest, offline mode, the latest row of the dataset):

| as_of | status | direction | probability_up | model |
|---|---|---|---|---|
| 2018-02-07 | PREDICTED | UP | 0.587 | nvda-v1 (trained through 2018-02-07 on the VM) |

**Replay demo against the mock API** ([`evidence/demo_replay/predictions.jsonl`](evidence/demo_replay/predictions.jsonl)). All 14 submissions were accepted (HTTP 201). The "actual" column is the next close compared with this close, taken from the dataset:

| event | as_of | status | direction | probability_up | actual |
|---|---|---|---|---|---|
| evt-0001 | 2017-01-30 | PREDICTED | UP | 0.551 | DOWN |
| evt-0002 | 2017-01-31 | PREDICTED | UP | 0.526 | UP |
| evt-0003 | 2017-02-01 | **ABSTAINED** (`INVALID_DATA`) | – | – | – |
| evt-0004 | 2017-02-02 | PREDICTED | UP | 0.549 | DOWN |
| evt-0005 | 2017-02-03 | PREDICTED | UP | 0.549 | UP |
| evt-0006 | 2017-02-06 | PREDICTED | UP | 0.528 | UP |
| evt-0007 | 2017-02-07 | PREDICTED | UP | 0.542 | DOWN |
| evt-0008 | 2017-02-08 | PREDICTED | UP | 0.549 | DOWN |
| evt-0009 | 2017-02-09 | PREDICTED | UP | 0.536 | DOWN |
| evt-0010 | 2017-02-10 | PREDICTED | UP | 0.567 | DOWN |
| evt-0011 | 2017-02-13 | PREDICTED | UP | 0.554 | UP |
| evt-0012 | 2017-02-14 | PREDICTED | UP | 0.536 | UP |
| evt-0013 | 2017-02-15 | PREDICTED | UP | 0.534 | DOWN |
| evt-0014 | 2017-02-16 | PREDICTED | UP | 0.538 | DOWN (drift detected → retrain → nvda-v2 promoted) |

- **Hit rate:** 5 of 13 (38%).
- **Brier score:** 0.265, against 0.25 for an always-0.5 forecast.
- **Sample size:** 13 days is far too few to judge the model. This was simply a down-heavy stretch: 8 of 13 days fell.

**Measured quality of the serving model** ([`evidence/model_manifest.json`](evidence/model_manifest.json); 196-day holdout, the newest 20% of `data-v1`):

| | Brier ↓ | Accuracy | Balanced accuracy |
|---|---|---|---|
| nvda-v1 (logistic regression) | 0.2463 | 0.592 | 0.510 |
| Brief's baseline (UP rate over the last 60 labels) | 0.2458 | 0.566 | 0.493 |
| Walk-forward over 5 folds: model / baseline | 0.2484 / 0.2519 | | |

## 2. Why the predictions look like this

**1. Every prediction is UP, with probabilities between about 0.52 and 0.59.**
- **Starting point:** the model starts from the historical UP rate. NVDA closed higher on **54.1%** of days (1238 labelled days). The model's intercept alone gives P(UP) = **0.536**.
- **Small feature effects:** the 13 past-only features move that only slightly. The largest effect per standard deviation is just 0.033 in log-odds (10-day volatility).
- **Result:** over the whole history, predictions range from 0.507 to 0.685, with a 5th–95th percentile of 0.517–0.571. **100% of them are above 0.5**, so the direction is always UP.

**2. Why the model is this cautious.**
- **Regularisation:** it uses strong regularisation (C = 0.002), chosen because it scored best on **Brier**, the metric the replay is graded on.
- **Weaker regularisation scored worse:** with C = 0.05 the probabilities spread out, but walk-forward Brier got worse (0.2544, which loses to the baseline).
- **Next-day direction is mostly noise.** A forecaster that bets far from the base rate is usually punished, so the honest answer is "slightly more likely up than down".

**3. Why accuracy (0.59) looks better than the model really is.**
- **Accuracy just equals the UP rate:** the holdout went up on 59.7% of days. Always saying UP gives about that accuracy without any skill.
- **Balanced accuracy shows the skill:** it is **0.51**, almost a coin flip.
- **Against the baseline:** the real edge over the baseline is tiny. On walk-forward the model is 0.0035 Brier better. On this one holdout it is 0.0005 *worse*. It was promoted under the bootstrap rule (Brier ≤ 0.25 when nothing is serving) because an always-abstaining service scores 1.0.

**4. Why the probability moves a little from day to day.**
- **Features that raise P(UP):** high recent volatility (`vol10`, `vol20`) and a wide intraday range (`range`).
- **Feature that lowers it:** a strong 20-day uptrend (`mean20`).
- **Live example:** the live 2018-02-07 prediction (0.587) is above the usual range because early February 2018 was a high-volatility sell-off, and the model reads that as mild mean-reversion.

**5. Why evt-0003 has no prediction.**
- **What was wrong:** its as_of bar (2017-02-01) arrived with a missing close.
- **What the service did:** the validator rejected the bar, and the service **abstained with `INVALID_DATA`** instead of inventing a price, as the brief requires.
- **Monitoring:** this also incremented `nvda_data_validation_failures_total`, and the data-quality alert fired to Slack.

**6. Why the model changed at evt-0014.**
- **The shift:** the mock started serving 3× volume.
- **Detection:** the median-volume drift statistic reached **1.13**, above the 0.92 threshold, so drift was detected.
- **Order of events:** the prediction for that event was submitted first, then the agent retrained on the visible data. The candidate passed the gate and **nvda-v2** was promoted for the following events.

## 3. Note on the live model's version label

- **The live model is a different nvda-v1.** The VM started with empty volumes, so it trained its own `nvda-v1` from the full mounted CSV (trained through 2018-02-07, model sha256 `7d4a3fde…`).
- **The committed manifest describes the original.** That is the lab's `nvda-v1`, trained on DVC snapshot `data-v1` through 2017-01-27 (sha256 `45937851…`).
- **Same recipe:** both use the same model family, features and C, so they behave the same way, with probabilities near the base rate and always UP.
