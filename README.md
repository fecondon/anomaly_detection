# Anomaly Detection with an Autoencoder

An unsupervised anomaly detector for bid-like tabular data. A TensorFlow/Keras
autoencoder is trained exclusively on normal examples; inputs it reconstructs
poorly are flagged as anomalies. Experiments are tracked with MLflow, and the
trained model is served behind a FastAPI endpoint.

## Approach

- **Train on normal data only.** Anomalies are excluded from training and
  validation, so the model learns the structure of normal behavior.
  Anomalous inputs reconstruct with high error because the model has never
  learned to represent them.
- **Scaling without leakage.** A `StandardScaler` is fit on the training split
  only, persisted to disk, and reused for validation, evaluation, and
  inference — never refit.
- **Architecture.** 5 → 64 → 32 → 3 → 32 → 64 → 5, ReLU hidden layers, linear
  output, MSE loss. The 3-unit bottleneck forces a compressed representation.
- **Model selection.** A small one-variable-at-a-time grid over encoding
  dimension, activation, optimizer, and batch size (5 configs), tracked in
  MLflow. Best model chosen by validation loss; only the winner is persisted.
- **Threshold.** Set at the 99.9th percentile of reconstruction error on
  held-out normal validation data, persisted alongside the model and scaler.
- **Reproducibility.** Fixed seed (`tf.keras.utils.set_random_seed(0)`) with
  deterministic ops enabled; re-running training reproduces identical results.

## Results

Evaluated on a fresh 50,000-sample test set (1% anomalies) generated with a
different seed than training — never used for model or threshold selection.

Winning configuration: encoding_dim=3, relu, adam, batch_size=128
(validation loss 0.1664).

| Threshold percentile | Precision | Recall | F1    |
|----------------------|-----------|--------|-------|
| 99.0                 | 0.47      | 1.00   | 0.64  |
| 99.5                 | 0.71      | 1.00   | 0.83  |
| **99.9 (chosen)**    | **0.82**  | **1.00** | **0.90** |

ROC-AUC: 1.0000 · PR-AUC: 0.9999 · Threshold: 1.8550

Confusion matrix at the chosen operating point:

​```
              predicted normal   predicted anomaly
actual normal        49,392               108
actual anomaly            0               500
​```

The synthetic anomalies are well separated from normal data, so ranking
metrics (ROC-AUC, PR-AUC) saturate and recall stays at 1.00 across all
thresholds tested. The meaningful design decision is the operating point:
tightening the threshold from the 99th to the 99.9th percentile cuts false
alarms from 569 to 108 (a 0.22% false-positive rate) at no cost to recall.
On real data, where classes overlap, this tradeoff would bind — and the
threshold would be set by acceptable alert volume.

## Setup

Requires Python 3.12 (pinned in `.python-version`). Dependencies are managed
with [uv](https://docs.astral.sh/uv/):

​```bash
uv sync
​```

Note: NumPy is pinned `<2.6` — NumPy 2.6 (Dec 2026) breaks TensorFlow
2.20–2.22 at import time.

## Usage

Train (runs the grid, logs to MLflow, saves model/scaler/threshold to `models/`):

​```bash
uv run python -m src.train
​```

Evaluate on the held-out test set:

​```bash
uv run python -m src.evaluate
​```

Serve the API:

​```bash
uv run uvicorn src.api:app --reload
​```

​```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [0.1, -0.3, 0.5, 0.0, 1.2]}'
​```

Batch scoring is available at `POST /predict_batch` with
`{"data": [[...], [...]]}`.

## Project structure

​```
src/
  data_loader.py   Synthetic bid data generation
  model.py         Autoencoder architecture
  train.py         Training, grid search, MLflow tracking, artifact persistence
  evaluate.py      Held-out evaluation and threshold computation
  infer.py         Lazy-loaded inference with input validation
  api.py           FastAPI serving layer
​```

## Limitations and next steps

- Data is synthetic and anomalies are well separated; real bid data would
  have subtler, overlapping anomalies and lower ranking metrics.
- No baseline comparison yet — an Isolation Forest or z-score baseline would
  quantify what the autoencoder adds.
- No drift monitoring; in production, reconstruction-error distribution
  should be tracked and the threshold recalibrated as normal behavior shifts.
- Threshold is chosen by percentile, not by alert budget; a production
  system would tie it to acceptable false-alarm volume.