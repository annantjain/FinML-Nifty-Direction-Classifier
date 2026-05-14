# NIFTY 50 Direction Classifier

## Setup

```bash
pip install -r requirements.txt
```

Place raw data files in `data/`:
```
data/
  nifty.csv          # NIFTY 50 daily OHLCV (date,open,high,low,close,volume)
  banknifty.csv      # Bank Nifty daily OHLCV
  vix.csv            # India VIX (date,close)
  starter_features.csv
```

## Pipeline (run in order)

### 1. Data audit
```bash
python data_audit.py \
    --nifty     data/nifty.csv \
    --banknifty data/banknifty.csv \
    --vix       data/vix.csv \
    --starter   data/starter_features.csv \
    --out       audit_report.csv
```
Outputs `audit_report.csv` with all findings.

### 2. Feature engineering
```bash
python feature_engineering.py \
    --nifty     data/nifty.csv \
    --banknifty data/banknifty.csv \
    --vix       data/vix.csv \
    --out       data/model_features.csv
```
Outputs `data/model_features.csv` with 12 features + target.

### 3. Training (walk-forward CV + MLflow + OOS evaluation)
```bash
python train.py --features data/model_features.csv
```

Options:
- `--n-trials 50`    Optuna trials per fold (default 50; use 20 for a quick run)
- `--tune-once`      Tune only on fold 0, reuse params for all folds (faster)

Outputs:
- `results.json`     All metrics for Sections 5 & 6
- `mlruns/`          MLflow experiment (nested runs, one per fold)

### 4. View MLflow UI
```bash
mlflow ui
# Open http://localhost:5000
```

## Key design decisions

- **Walk-forward only** — no k-fold. Standard k-fold is disqualifying on time-series.
- **OOS window (Jul–Dec 2025) never touched** during any tuning or validation step.
- **MLflow from run 0** — every Optuna trial and every fold is logged.
- **Timestamp safety** — all 12 features are computable from end-of-day T data.
  The only `shift(-1)` in the codebase is on the target series.
- **volume_ratio_20d rebuilt from raw OHLCV** — the starter_features.csv version
  had trailing NaNs indicating a forward shift; it was dropped.



