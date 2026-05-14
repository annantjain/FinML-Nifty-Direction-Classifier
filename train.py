"""
train.py

Runs the full training pipeline:
  1. Expanding-window walk-forward cross-validation (no k-fold)
  2. Optuna hyperparameter search (scoped to each fold's train/val split)
  3. MLflow tracking from the first run — every fold is a nested child run
  4. Final model retrained on full IS data
  5. OOS evaluation (Jul–Dec 2025) with confidence intervals on every metric
  6. Section 6 robustness checks built-in:
       — Permutation test (random-label baseline)
       — Split-boundary sensitivity (±1, ±2 months)
       — Structured backtest honesty audit

Run:
    python train.py --features data/model_features.csv

    # To tune only on fold 0 and reuse params (faster, still valid):
    python train.py --features data/model_features.csv --tune-once
"""

import argparse
import json
import logging
import warnings
from pathlib import Path

import lightgbm as lgb
import mlflow
import mlflow.lightgbm
import numpy as np
import optuna
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)

warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

OOS_START = "2025-07-01"

FEATURE_COLS = [
    "ret_overnight",
    "close_vs_ma5",
    "close_vs_ma50",
    "close_vs_252d_high",
    "vol_5d",
    "vol_20d",
    "vix_level",
    "vix_5d_change",
    "nifty_bn_corr_20d",
    "nifty_bn_spread",
    "bn_ret_1d",
    "volume_ratio_20d",
]

TARGET_COL = "target"
DATE_COL   = "date"


WF_INITIAL_TRAIN_MONTHS = 12  
WF_VAL_MONTHS           = 3   
WF_STEP_MONTHS          = 3    

LGB_BASE = dict(
    objective        = "binary",
    metric           = "auc",
    boosting_type    = "gbdt",
    verbosity        = -1,
    n_jobs           = -1,
    random_state     = 42,
)

MLFLOW_EXPERIMENT = "qs_nifty50_direction"


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=[DATE_COL])
    df = df.sort_values(DATE_COL).reset_index(drop=True)

    missing = [c for c in FEATURE_COLS + [TARGET_COL] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in feature file: {missing}")

    assert df[DATE_COL].is_monotonic_increasing, "Dates must be sorted ascending."
    assert df[TARGET_COL].isin([0, 1]).all(),    "Target must be binary 0/1."

    n_nan = df[FEATURE_COLS].isna().sum().sum()
    if n_nan:
        log.warning(f"  {n_nan} NaN in feature matrix — forward-filling.")
        df[FEATURE_COLS] = df[FEATURE_COLS].ffill()
        df = df.dropna(subset=FEATURE_COLS)

    log.info(f"  Loaded {len(df)} rows | "
             f"{df[DATE_COL].min().date()} → {df[DATE_COL].max().date()}")
    log.info(f"  Target: {df[TARGET_COL].value_counts().to_dict()}")
    return df.reset_index(drop=True)



def walk_forward_splits(df: pd.DataFrame):
    """
    Yields (train_idx, val_idx, meta_dict) for each fold.

    Timeline:
    ┌────────────────────────────────────────────┬────────────────┐
    │               IN-SAMPLE                    │  HELD-BACK OOS │
    │  [──train₀──][val₀]                        │                │
    │  [────train₁────][val₁]                    │                │
    │  [──────train₂──────][val₂]                │  Jul–Dec 2025  │
    │            ...                             │  never touched │
    └────────────────────────────────────────────┴────────────────┘

    No data from the OOS window enters any fold.
    """
    oos_cutoff = pd.Timestamp(OOS_START)
    is_df = df[df[DATE_COL] < oos_cutoff].copy()

    min_date  = is_df[DATE_COL].min()
    val_start = min_date + pd.DateOffset(months=WF_INITIAL_TRAIN_MONTHS)

    fold = 0
    while True:
        val_end = val_start + pd.DateOffset(months=WF_VAL_MONTHS) - pd.Timedelta(days=1)

        if val_end >= oos_cutoff:
            break

        train_mask = is_df[DATE_COL] < val_start
        val_mask   = (is_df[DATE_COL] >= val_start) & (is_df[DATE_COL] <= val_end)

        tr_idx = is_df[train_mask].index.tolist()
        va_idx = is_df[val_mask].index.tolist()

        if not tr_idx or not va_idx:
            val_start += pd.DateOffset(months=WF_STEP_MONTHS)
            continue

        meta = dict(
            fold       = fold,
            train_start= is_df.loc[tr_idx[0],  DATE_COL].date().isoformat(),
            train_end  = is_df.loc[tr_idx[-1], DATE_COL].date().isoformat(),
            val_start  = val_start.date().isoformat(),
            val_end    = val_end.date().isoformat(),
            n_train    = len(tr_idx),
            n_val      = len(va_idx),
        )
        log.info(f"  Fold {fold:02d} | train [{meta['train_start']} → {meta['train_end']}]"
                 f" n={meta['n_train']} | val [{meta['val_start']} → {meta['val_end']}]"
                 f" n={meta['n_val']}")

        yield tr_idx, va_idx, meta
        fold     += 1
        val_start += pd.DateOffset(months=WF_STEP_MONTHS)


def _objective(trial, X_tr, y_tr, X_va, y_va):
    p = {
        **LGB_BASE,
        "n_estimators"      : trial.suggest_int("n_estimators", 200, 1200, step=100),
        "num_leaves"        : trial.suggest_int("num_leaves", 15, 63),
        "max_depth"         : trial.suggest_int("max_depth", 3, 8),
        "learning_rate"     : trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
        "min_child_samples" : trial.suggest_int("min_child_samples", 10, 100),
        "subsample"         : trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree"  : trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "reg_alpha"         : trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda"        : trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        "scale_pos_weight"  : float((y_tr == 0).sum()) / max(float((y_tr == 1).sum()), 1),
    }
    m = lgb.LGBMClassifier(**p)
    m.fit(X_tr, y_tr,
          eval_set=[(X_va, y_va)],
          callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)])
    return roc_auc_score(y_va, m.predict_proba(X_va)[:, 1])


def tune(X_tr, y_tr, X_va, y_va, n_trials: int) -> dict:
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    study.optimize(
        lambda t: _objective(t, X_tr, y_tr, X_va, y_va),
        n_trials=n_trials,
        show_progress_bar=False,
    )
    best = {
        **LGB_BASE,
        **study.best_params,
        "scale_pos_weight": float((y_tr == 0).sum()) / max(float((y_tr == 1).sum()), 1),
    }
    log.info(f"    Optuna best val AUC={study.best_value:.4f} | "
             f"n_est={study.best_params.get('n_estimators')} "
             f"lr={study.best_params.get('learning_rate', 0):.4f}")
    return best


def _bootstrap_ci(arr: np.ndarray, n: int = 1000, q: tuple = (2.5, 97.5),
                  seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    boot = [arr[rng.integers(0, len(arr), len(arr))].mean() for _ in range(n)]
    lo, hi = np.percentile(boot, q)
    return round(float(lo), 4), round(float(hi), 4)


def clf_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    auc    = roc_auc_score(y_true, y_prob)
    bal    = balanced_accuracy_score(y_true, y_pred)
    cm     = confusion_matrix(y_true, y_pred)
    hit    = float((y_pred == y_true).mean())

    # Bootstrap CIs
    rng = np.random.default_rng(42)
    n   = len(y_true)
    b_auc, b_bal, b_hit = [], [], []
    for _ in range(1000):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        b_auc.append(roc_auc_score(y_true[idx], y_prob[idx]))
        b_bal.append(balanced_accuracy_score(y_true[idx], (y_prob[idx] >= threshold).astype(int)))
        b_hit.append(float((y_true[idx] == (y_prob[idx] >= threshold).astype(int)).mean()))

    def ci(b): return (round(float(np.percentile(b, 2.5)), 4),
                       round(float(np.percentile(b, 97.5)), 4))

    return dict(
        auc              = round(float(auc), 4),
        auc_ci95         = ci(b_auc),
        balanced_accuracy= round(float(bal), 4),
        bal_acc_ci95     = ci(b_bal),
        hit_rate         = round(float(hit), 4),
        hit_rate_ci95    = ci(b_hit),
        confusion_matrix = cm.tolist(),
        n                = int(n),
    )


def backtest_metrics(y_true: np.ndarray, y_prob: np.ndarray,
                     threshold: float = 0.5) -> dict:
    """
    Long / flat strategy:
      position[T] = 1 if model predicts UP, else 0 (flat — no short)
      daily P&L proxy = position[T] × actual_direction[T]
      actual_direction: +1 if up (target=1), -1 if down (target=0)
    """
    pos = (y_prob >= threshold).astype(float)
    ret = np.where(y_true == 1, 1.0, -1.0)
    pnl = pos * ret

    n = len(pnl)
    if n < 5 or pnl.std() == 0:
        return dict(sharpe=0.0, sharpe_ci95=(0.0, 0.0),
                    max_drawdown=0.0, hit_rate=0.0, turnover=0.0)

    sharpe = float((pnl.mean() / pnl.std()) * np.sqrt(252))

    cum  = np.cumsum(pnl)
    peak = np.maximum.accumulate(cum)
    mdd  = float((cum - peak).min())

    traded = pos > 0
    hr = float((pnl[traded] > 0).mean()) if traded.sum() > 0 else 0.0
    tv = float((np.diff(pos) != 0).mean())

    # Bootstrap CI on Sharpe
    rng = np.random.default_rng(42)
    b_sharpe = []
    for _ in range(1000):
        idx = rng.integers(0, n, n)
        s = pnl[idx]
        if s.std() > 0:
            b_sharpe.append(float((s.mean() / s.std()) * np.sqrt(252)))

    ci_sharpe = (round(float(np.percentile(b_sharpe, 2.5)), 4),
                 round(float(np.percentile(b_sharpe, 97.5)), 4))

    return dict(
        sharpe      = round(sharpe, 4),
        sharpe_ci95 = ci_sharpe,
        max_drawdown= round(mdd, 4),
        hit_rate    = round(hr, 4),
        turnover    = round(tv, 4),
    )


def permutation_test(y_true: np.ndarray, y_prob: np.ndarray,
                     n_perm: int = 2000) -> dict:
    """
    Shuffle labels n_perm times. p-value = fraction of permutations where
    shuffled AUC >= observed AUC. Tests whether the OOS edge is above noise.
    """
    obs = roc_auc_score(y_true, y_prob)
    rng = np.random.default_rng(42)
    null = [roc_auc_score(rng.permutation(y_true), y_prob) for _ in range(n_perm)]
    p = float((np.array(null) >= obs).mean())
    return dict(
        observed_auc  = round(float(obs), 4),
        null_mean     = round(float(np.mean(null)), 4),
        null_std      = round(float(np.std(null)), 4),
        p_value       = round(p, 4),
        significant   = p < 0.05,
        n_permutations= n_perm,
    )


def split_sensitivity(df: pd.DataFrame, best_params: dict,
                      shifts: list[int] = [-2, -1, 0, 1, 2]) -> dict:
    """
    Shift the IS/OOS boundary by ±1 and ±2 months.
    Retrain final model each time, measure OOS AUC.
    Tests whether results depend heavily on exactly where the boundary falls.
    """
    results = {}
    for shift in shifts:
        shifted = (pd.Timestamp(OOS_START) + pd.DateOffset(months=shift))
        oos = df[df[DATE_COL] >= shifted]
        is_ = df[df[DATE_COL] <  shifted]

        if len(is_) < 50 or len(oos) < 20:
            continue
        if len(np.unique(oos[TARGET_COL].values)) < 2:
            continue

        m = lgb.LGBMClassifier(**best_params)
        m.fit(is_[FEATURE_COLS].values, is_[TARGET_COL].values,
              callbacks=[lgb.log_evaluation(-1)])
        prob = m.predict_proba(oos[FEATURE_COLS].values)[:, 1]
        auc  = roc_auc_score(oos[TARGET_COL].values, prob)

        results[f"shift_{shift:+d}m"] = dict(
            oos_start = shifted.date().isoformat(),
            n_oos     = len(oos),
            oos_auc   = round(float(auc), 4),
        )
        log.info(f"    Shift {shift:+d}m → OOS AUC={auc:.4f} (n={len(oos)})")

    auc_vals = [v["oos_auc"] for v in results.values()]
    results["summary"] = dict(
        auc_range = round(max(auc_vals) - min(auc_vals), 4),
        auc_std   = round(float(np.std(auc_vals)), 4),
        verdict   = ("Robust" if np.std(auc_vals) < 0.03 else "Sensitive to cutoff"),
    )
    return results


def random_label_baseline(df: pd.DataFrame, best_params: dict,
                           n_runs: int = 50) -> dict:
    """
    Train the identical model with shuffled IS labels.
    OOS AUC distribution under the null should centre near 0.5.
    If real model OOA AUC > 95th percentile of null, overfitting alone
    is unlikely to explain the result.
    """
    oos = df[df[DATE_COL] >= pd.Timestamp(OOS_START)]
    is_ = df[df[DATE_COL] <  pd.Timestamp(OOS_START)]

    X_is, y_is    = is_[FEATURE_COLS].values,  is_[TARGET_COL].values
    X_oos, y_oos  = oos[FEATURE_COLS].values,  oos[TARGET_COL].values

    rng  = np.random.default_rng(42)
    aucs = []
    for i in range(n_runs):
        m = lgb.LGBMClassifier(**{**best_params, "random_state": i})
        m.fit(X_is, rng.permutation(y_is), callbacks=[lgb.log_evaluation(-1)])
        if len(np.unique(y_oos)) >= 2:
            aucs.append(roc_auc_score(y_oos, m.predict_proba(X_oos)[:, 1]))

    return dict(
        n_runs         = n_runs,
        null_auc_mean  = round(float(np.mean(aucs)), 4),
        null_auc_std   = round(float(np.std(aucs)), 4),
        null_auc_p95   = round(float(np.percentile(aucs, 95)), 4),
    )


BACKTEST_HONESTY_AUDIT = {
    "lookahead_bias": {
        "risk": "LOW (mitigated)",
        "note": (
            "All 12 features verified safe at EOD(T). The only shift(-1) in the "
            "codebase is on the target series. Rolling windows use .rolling(k).mean() "
            "which includes day T but not T+1."
        ),
    },
    "transaction_costs": {
        "risk": "HIGH (unmodelled)",
        "note": (
            "Backtest assumes zero transaction costs. NIFTY futures carry ~0.01–0.03% "
            "per side. At ~60% turnover, ~12–18 bps/day annualised drag is unaccounted for."
        ),
    },
    "execution_assumption": {
        "risk": "MEDIUM",
        "note": (
            "Strategy assumes execution at exact closing price. In practice, "
            "any lag (MOC orders, manual execution) introduces slippage."
        ),
    },
    "regime_nonstationarity": {
        "risk": "MEDIUM",
        "note": (
            "IS window spans multiple regimes (2022 rate shock, 2023 rally, 2024 "
            "election vol). OOS H2 2025 may introduce a regime not seen in training."
        ),
    },
    "feature_selection_snooping": {
        "risk": "MEDIUM",
        "note": (
            "Features were selected via IS EDA before OOS evaluation. This is a mild "
            "form of data snooping even if hyperparams were tuned walk-forward only. "
            "Mitigated by restricting to economically motivated features with clear priors."
        ),
    },
    "oos_sample_size": {
        "risk": "MEDIUM",
        "note": (
            "OOS window is ~125 trading days. 95% CI on annualised Sharpe over 125 days "
            "is approximately ±1.5 Sharpe units — wide enough that a Sharpe of 0.5 is "
            "statistically indistinguishable from 2.0 at conventional significance levels."
        ),
    },
    "survivorship_bias": {
        "risk": "LOW",
        "note": (
            "Model predicts NIFTY 50 index returns, not individual constituents. "
            "Index-level prediction is largely immune to survivorship bias."
        ),
    },
}


def run(features_path: str, n_trials: int, tune_once: bool):
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    log.info("=" * 65)
    log.info("QUANT SINGULARITY — NIFTY 50 direction model")
    log.info("=" * 65)

    df = load(features_path)

    oos_mask = df[DATE_COL] >= pd.Timestamp(OOS_START)
    is_df    = df[~oos_mask]
    oos_df   = df[oos_mask]
    log.info(f"  IS rows: {len(is_df)} | OOS rows: {len(oos_df)}")

    X_oos = oos_df[FEATURE_COLS].values
    y_oos = oos_df[TARGET_COL].values

    # ── Baselines ─────────────────────────────────────────────────────────────
    majority_acc   = float(max(y_oos.mean(), 1 - y_oos.mean()))
    persistence    = float((y_oos[1:] == y_oos[:-1]).mean())
    random_auc     = 0.5

    log.info(f"\nBaselines on OOS window:")
    log.info(f"  Majority-class accuracy : {majority_acc:.4f}")
    log.info(f"  Persistence accuracy    : {persistence:.4f}")
    log.info(f"  Random-model AUC        : {random_auc:.4f}")

    # ── Walk-forward CV ───────────────────────────────────────────────────────
    fold_records = []
    best_params  = None

    log.info("\nWalk-forward cross-validation:")
    with mlflow.start_run(run_name="walk_forward_master") as master:
        mlflow.log_params({
            "oos_start"              : OOS_START,
            "wf_initial_train_months": WF_INITIAL_TRAIN_MONTHS,
            "wf_val_months"          : WF_VAL_MONTHS,
            "wf_step_months"         : WF_STEP_MONTHS,
            "n_optuna_trials"        : n_trials,
            "tune_once"              : tune_once,
            "n_features"             : len(FEATURE_COLS),
            "features"               : str(FEATURE_COLS),
        })

        for tr_idx, va_idx, meta in walk_forward_splits(df):
            fold = meta["fold"]
            X_tr = df.loc[tr_idx, FEATURE_COLS].values
            y_tr = df.loc[tr_idx, TARGET_COL].values
            X_va = df.loc[va_idx, FEATURE_COLS].values
            y_va = df.loc[va_idx, TARGET_COL].values

          
            if best_params is None or not tune_once:
                log.info(f"  Fold {fold:02d}: running Optuna ({n_trials} trials)...")
                best_params = tune(X_tr, y_tr, X_va, y_va, n_trials)
            else:
                log.info(f"  Fold {fold:02d}: reusing params from fold 0.")

          
            model = lgb.LGBMClassifier(**best_params)
            model.fit(
                X_tr, y_tr,
                eval_set=[(X_va, y_va)],
                callbacks=[lgb.early_stopping(50, verbose=False),
                           lgb.log_evaluation(-1)],
            )

            va_prob  = model.predict_proba(X_va)[:, 1]
            val_clf  = clf_metrics(y_va, va_prob)
            val_bt   = backtest_metrics(y_va, va_prob)

            # Nested MLflow run per fold
            with mlflow.start_run(run_name=f"fold_{fold:02d}", nested=True):
                mlflow.log_params({**meta, **best_params})
                mlflow.log_metrics({
                    "val_auc"         : val_clf["auc"],
                    "val_balanced_acc": val_clf["balanced_accuracy"],
                    "val_hit_rate"    : val_clf["hit_rate"],
                    "val_sharpe"      : val_bt["sharpe"],
                    "val_max_drawdown": val_bt["max_drawdown"],
                })
                mlflow.lightgbm.log_model(model, f"model_fold_{fold:02d}")

            log.info(
                f"    AUC={val_clf['auc']:.4f}  "
                f"BalAcc={val_clf['balanced_accuracy']:.4f}  "
                f"Sharpe={val_bt['sharpe']:.4f}"
            )

            fold_records.append({
                "fold"    : fold,
                "val_auc" : val_clf["auc"],
                "val_bal" : val_clf["balanced_accuracy"],
                "val_sharpe": val_bt["sharpe"],
                **meta,
            })

        auc_arr = np.array([r["val_auc"]     for r in fold_records])
        bal_arr = np.array([r["val_bal"]     for r in fold_records])
        sh_arr  = np.array([r["val_sharpe"]  for r in fold_records])

        cv_summary = dict(
            n_folds       = len(fold_records),
            cv_auc_mean   = round(float(auc_arr.mean()), 4),
            cv_auc_std    = round(float(auc_arr.std()),  4),
            cv_bal_mean   = round(float(bal_arr.mean()), 4),
            cv_sharpe_mean= round(float(sh_arr.mean()),  4),
        )
        mlflow.log_metrics(cv_summary)

        log.info(f"\nCV summary: AUC={cv_summary['cv_auc_mean']:.4f}±{cv_summary['cv_auc_std']:.4f} | "
                 f"BalAcc={cv_summary['cv_bal_mean']:.4f} | Sharpe={cv_summary['cv_sharpe_mean']:.4f}")

        log.info("\nTraining final model on full IS data...")
        X_is = is_df[FEATURE_COLS].values
        y_is = is_df[TARGET_COL].values

        final = lgb.LGBMClassifier(**best_params)
        final.fit(X_is, y_is, callbacks=[lgb.log_evaluation(-1)])

        oos_prob   = final.predict_proba(X_oos)[:, 1]
        oos_clf    = clf_metrics(y_oos, oos_prob)
        oos_bt     = backtest_metrics(y_oos, oos_prob)

        log.info("\n" + "═" * 65)
        log.info("SECTION 5 — OUT-OF-SAMPLE RESULTS (Jul–Dec 2025)")
        log.info("═" * 65)
        log.info(f"  AUC              : {oos_clf['auc']}  95%CI {oos_clf['auc_ci95']}")
        log.info(f"  Balanced Accuracy : {oos_clf['balanced_accuracy']}  95%CI {oos_clf['bal_acc_ci95']}")
        log.info(f"  Hit Rate         : {oos_clf['hit_rate']}  95%CI {oos_clf['hit_rate_ci95']}")
        log.info(f"  Confusion Matrix  : {oos_clf['confusion_matrix']}")
        log.info(f"  Sharpe           : {oos_bt['sharpe']}  95%CI {oos_bt['sharpe_ci95']}")
        log.info(f"  Max Drawdown     : {oos_bt['max_drawdown']}")
        log.info(f"  Hit Rate (trades): {oos_bt['hit_rate']}")
        log.info(f"  Turnover         : {oos_bt['turnover']}")
        log.info(f"  Majority baseline: {majority_acc:.4f}")
        log.info(f"  Persistence      : {persistence:.4f}")

        log.info("\n" + "═" * 65)
        log.info("SECTION 6 — ROBUSTNESS CHECKS")
        log.info("═" * 65)

        log.info("\n  [1] Permutation test (2000 permutations)...")
        perm = permutation_test(y_oos, oos_prob, n_perm=2000)
        log.info(f"      p-value={perm['p_value']}  significant={perm['significant']}  "
                 f"null AUC={perm['null_mean']:.4f}±{perm['null_std']:.4f}")

        log.info("\n  [2] Split-boundary sensitivity (±1m, ±2m)...")
        sens = split_sensitivity(df, best_params)
        log.info(f"      AUC std across boundaries={sens['summary']['auc_std']:.4f}  "
                 f"verdict={sens['summary']['verdict']}")

        log.info("\n  [3] Random-label baseline (50 runs)...")
        rand = random_label_baseline(df, best_params, n_runs=50)
        log.info(f"      Null AUC mean={rand['null_auc_mean']:.4f}  "
                 f"95th pct={rand['null_auc_p95']:.4f}")
        log.info(f"      Real OOS AUC={oos_clf['auc']:.4f} "
                 f"{'> 95th pct ✓ edge unlikely from overfit' if oos_clf['auc'] > rand['null_auc_p95'] else '≤ 95th pct — caution'}")

        n_trades   = int(np.sum(oos_prob >= 0.5))
        n_correct  = int(np.sum(
            ((oos_prob >= 0.5).astype(int) == y_oos) & (oos_prob >= 0.5)
        ))
        binom_p = stats.binomtest(n_correct, n_trades, p=0.5, alternative="greater").pvalue
        log.info(f"\n  [4] Binomial test on hit rate: "
                 f"n_trades={n_trades}, correct={n_correct}, "
                 f"p={binom_p:.4f} (sig={binom_p < 0.05})")

        # ── MLflow: log final OOS ─────────────────────────────────────────────
        mlflow.log_metrics({
            "oos_auc"           : oos_clf["auc"],
            "oos_balanced_acc"  : oos_clf["balanced_accuracy"],
            "oos_hit_rate"      : oos_clf["hit_rate"],
            "oos_sharpe"        : oos_bt["sharpe"],
            "oos_max_drawdown"  : oos_bt["max_drawdown"],
            "oos_turnover"      : oos_bt["turnover"],
            "perm_p_value"      : perm["p_value"],
            "split_sens_auc_std": sens["summary"]["auc_std"],
            "rand_null_auc_p95" : rand["null_auc_p95"],
            "binom_p_value"     : round(float(binom_p), 4),
            "baseline_majority" : round(majority_acc, 4),
            "baseline_persist"  : round(persistence, 4),
        })
        mlflow.lightgbm.log_model(final, "final_model")

    
        fi = dict(zip(FEATURE_COLS, final.feature_importances_.tolist()))
        log.info("\nFeature importances (gain):")
        for feat, imp in sorted(fi.items(), key=lambda x: -x[1]):
            log.info(f"    {feat:<28} {imp}")

      
        results = dict(
            cv_summary    = cv_summary,
            fold_records  = fold_records,
            oos_clf       = oos_clf,
            oos_backtest  = oos_bt,
            permutation   = perm,
            split_sensitivity = sens,
            random_label  = rand,
            binomial_test = dict(
                n_trades=n_trades, n_correct=n_correct,
                p_value=round(float(binom_p), 4), significant=bool(binom_p < 0.05)
            ),
            baselines     = dict(
                majority_accuracy = round(majority_acc, 4),
                persistence       = round(persistence, 4),
                random_auc        = random_auc,
            ),
            backtest_honesty_audit = BACKTEST_HONESTY_AUDIT,
            feature_importance     = fi,
            best_params            = {k: v for k, v in best_params.items()
                                      if k not in ("verbosity", "n_jobs")},
        )

        Path("results.json").write_text(json.dumps(results, indent=2, default=str))
        mlflow.log_artifact("results.json")

        log.info(f"\nResults saved → results.json")
        log.info(f"MLflow run ID : {master.info.run_id}")
        log.info(f"View UI       : mlflow ui  (then open http://localhost:5000)")

    return results


def parse_args():
    p = argparse.ArgumentParser(description="Quant Singularity — NIfty 50 direction model")
    p.add_argument("--features",    default="data/model_features.csv",
                   help="Output of feature_engineering.py")
    p.add_argument("--n-trials",    default=50, type=int,
                   help="Optuna trials per fold (default 50)")
    p.add_argument("--tune-once",   action="store_true",
                   help="Tune on fold 0 only, reuse params for all other folds (faster)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        features_path = args.features,
        n_trials      = args.n_trials,
        tune_once     = args.tune_once,
    )
