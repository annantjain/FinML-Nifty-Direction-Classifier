"""
feature_engineering.py

Builds the final 12-feature matrix from raw OHLCV files.
Every feature is computable strictly from end-of-day T data.
No feature uses Close[T+1] or any forward-shifted quantity.

Final 12 features (in order):
  1.  ret_overnight       — Open[T] − Close[T-1]  (gap return)
  2.  close_vs_ma5        — Close[T] / MA5[T] − 1
  3.  close_vs_ma50       — Close[T] / MA50[T] − 1
  4.  close_vs_252d_high  — Close[T] / max(High[T-251:T]) − 1
  5.  vol_5d              — rolling 5d std of daily returns
  6.  vol_20d             — rolling 20d std of daily returns
  7.  vix_level           — India VIX close[T]
  8.  vix_5d_change       — VIX[T] − VIX[T-5]
  9.  nifty_bn_corr_20d   — rolling 20d Pearson corr of NIFTY & BankNifty returns
  10. nifty_bn_spread     — NIFTY ret[T] − BankNifty ret[T]
  11. bn_ret_1d           — BankNifty daily return[T]
  12. volume_ratio_20d    — Volume[T] / mean(Volume[T-19:T])  (clean, from raw CSV)

Target:
  next_day_up = 1 if Close[T+1] > Close[T] else 0
  (created here; shift is applied to label, not to features)

Run:
    python feature_engineering.py \
        --nifty     data/nifty.csv \
        --banknifty data/banknifty.csv \
        --vix       data/vix.csv \
        --out       data/model_features.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


WARMUP_ROWS = 251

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



def load_ohlcv(path: str, prefix: str = "") -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df.columns = df.columns.str.strip().str.lower()
    df = df.sort_values("date").reset_index(drop=True)
    if prefix:
        rename = {c: f"{prefix}_{c}" for c in df.columns if c != "date"}
        df = df.rename(columns=rename)
    return df


def load_vix(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df.columns = df.columns.str.strip().str.lower()
    df = df.sort_values("date").reset_index(drop=True)
    # Normalise: the only price column → vix_close
    price_cols = [c for c in df.columns if c not in ("date",)]
    if len(price_cols) == 1 and price_cols[0] != "vix_close":
        df = df.rename(columns={price_cols[0]: "vix_close"})
    elif "close" in df.columns:
        df = df.rename(columns={"close": "vix_close"})
    return df[["date", "vix_close"]]


def build_features(nifty: pd.DataFrame, bn: pd.DataFrame, vix: pd.DataFrame) -> pd.DataFrame:
    """
    Merge all sources on date, then compute features.
    All rolling windows use .shift(1) only when the feature definition
    explicitly excludes same-day data; otherwise same-day close is correct.
    """
    # Merge on shared trading dates
    df = nifty.merge(bn,  on="date", how="inner", suffixes=("", "_bn"))
    df = df.merge(vix, on="date", how="inner")
    df = df.sort_values("date").reset_index(drop=True)

    # Convenience aliases
    close  = df["close"]
    open_  = df["open"]
    high   = df["high"]
    vol    = df["volume"]
    bn_c   = df["bn_close"]
    vix_c  = df["vix_close"]

    # Daily returns (no shift — close[T] / close[T-1] - 1 is safe at EOD T)
    ret_nifty = close.pct_change()
    ret_bn    = bn_c.pct_change()

    # ── 1. ret_overnight ────────────────────────────────────────────────────
    df["ret_overnight"] = (open_ / close.shift(1)) - 1

    # ── 2. close_vs_ma5 ─────────────────────────────────────────────────────
    ma5 = close.rolling(5).mean()
    df["close_vs_ma5"] = (close / ma5) - 1

    # ── 3. close_vs_ma50 ────────────────────────────────────────────────────
    ma50 = close.rolling(50).mean()
    df["close_vs_ma50"] = (close / ma50) - 1

    # ── 4. close_vs_252d_high ───────────────────────────────────────────────
    high_252 = df["high"].rolling(252).max()
    df["close_vs_252d_high"] = (close / high_252) - 1

    # ── 5. vol_5d ────────────────────────────────────────────────────────────
    df["vol_5d"]  = ret_nifty.rolling(5).std()

    # ── 6. vol_20d ───────────────────────────────────────────────────────────
    df["vol_20d"] = ret_nifty.rolling(20).std()

    # ── 7. vix_level ────────────────────────────────────────────────────────
    df["vix_level"] = vix_c

    # ── 8. vix_5d_change ────────────────────────────────────────────────────
    df["vix_5d_change"] = vix_c - vix_c.shift(5)

    # ── 9. nifty_bn_corr_20d ────────────────────────────────────────────────
    df["nifty_bn_corr_20d"] = ret_nifty.rolling(20).corr(ret_bn)

    # ── 10. nifty_bn_spread ──────────────────────────────────────────────────
    df["nifty_bn_spread"] = ret_nifty - ret_bn

    # ── 11. bn_ret_1d ────────────────────────────────────────────────────────
    df["bn_ret_1d"] = ret_bn

    # ── 12. volume_ratio_20d ────────────────────────────────────────────────
    vol_ma20 = vol.rolling(20).mean()
    df["volume_ratio_20d"] = vol / vol_ma20

    # ── Target ───────────────────────────────────────────────────────────────
    df["target"] = (close.shift(-1) > close).astype(int)

    # ── Select & clean ───────────────────────────────────────────────────────
    out_cols = ["date"] + FEATURE_COLS + ["target"]
    df = df[out_cols].copy()

    df = df.iloc[WARMUP_ROWS:].copy()

    df = df.dropna(subset=["target"])

    # Final NaN check — forward-fill any residual gaps (e.g. VIX holiday mismatches)
    n_before = len(df)
    df = df.ffill()
    remaining_nans = df[FEATURE_COLS].isna().sum().sum()
    if remaining_nans > 0:
        print(f"  WARNING: {remaining_nans} NaN remain after ffill — dropping those rows.")
        df = df.dropna(subset=FEATURE_COLS)
    print(f"  Rows after warm-up + ffill clean: {len(df)} (dropped {n_before - len(df)} warm-up rows)")

    df = df.reset_index(drop=True)
    return df

# Validation: confirm no lookahead by checking correlation structure

def validate_no_lookahead(df: pd.DataFrame) -> None:
    """
    Sanity-check: if any feature has |corr| with target > 0.5,
    print a loud warning — this level of correlation on daily data is implausible
    without leakage and warrants manual inspection.
    """
    print("\nLookahead validation (|corr with target| > 0.5 is suspicious):")
    found = False
    for col in FEATURE_COLS:
        corr = abs(df[col].corr(df["target"]))
        if corr > 0.5:
            print(f"  ⚠ WARNING: {col} has |corr|={corr:.4f} — INVESTIGATE FOR LEAKAGE")
            found = True
    if not found:
        print("  ✓ No feature exceeds |corr|=0.5 with target. Lookahead check passed.")


def print_feature_stats(df: pd.DataFrame) -> None:
    print("\nFeature summary:")
    print(f"  {'Feature':<25} {'mean':>10} {'std':>10} {'NaN':>6} {'|corr(target)|':>16}")
    print("  " + "-" * 72)
    for col in FEATURE_COLS:
        c = df[col]
        corr = abs(c.corr(df["target"]))
        print(f"  {col:<25} {c.mean():>10.4f} {c.std():>10.4f} "
              f"{c.isna().sum():>6} {corr:>16.4f}")
    print(f"\n  Target distribution: {df['target'].value_counts().to_dict()}")
    print(f"  Date range: {df['date'].min().date()} → {df['date'].max().date()}")
    print(f"  Total rows: {len(df)}")


def run(nifty_path, banknifty_path, vix_path, out_path):
    print("Loading raw files...")
    nifty = load_ohlcv(nifty_path, prefix="")
    bn    = load_ohlcv(banknifty_path, prefix="bn")
    vix   = load_vix(vix_path)

    print(f"  NIFTY rows     : {len(nifty)}")
    print(f"  BankNifty rows : {len(bn)}")
    print(f"  VIX rows       : {len(vix)}")

    print("\nBuilding features...")
    df = build_features(nifty, bn, vix)

    validate_no_lookahead(df)
    print_feature_stats(df)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"\nFeature matrix saved → {out_path}")
    return df


def parse_args():
    p = argparse.ArgumentParser(description="Build feature matrix for Quant Singularity project")
    p.add_argument("--nifty",     required=True, help="Path to nifty.csv")
    p.add_argument("--banknifty", required=True, help="Path to banknifty.csv")
    p.add_argument("--vix",       required=True, help="Path to vix.csv")
    p.add_argument("--out",       default="data/model_features.csv")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.nifty, args.banknifty, args.vix, args.out)
