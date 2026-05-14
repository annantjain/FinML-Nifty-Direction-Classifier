"""
data_audit.py

Loads raw OHLCV files (nifty.csv, banknifty.csv, vix.csv) and the
starter_features.csv, then runs a structured audit:

  1. Date alignment & calendar consistency
  2. OHLCV sanity checks (H >= L, H >= O/C, L <= O/C, V > 0)
  3. Missing-value map
  4. Duplicate date detection
  5. Return outlier scan (|z| > 4)
  6. Starter-feature audit — flags lookahead risk, stale NaN tails,
     and constant/near-constant columns
  7. Exports audit_report.csv summarising every finding

Run:
    python data_audit.py \
        --nifty     data/nifty.csv \
        --banknifty data/banknifty.csv \
        --vix       data/vix.csv \
        --starter   data/starter_features.csv \
        --out       audit_report.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd



def load_ohlcv(path: str, name: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df.columns = df.columns.str.strip().str.lower()
    assert {"date", "open", "high", "low", "close", "volume"} <= set(df.columns), \
        f"{name}: expected OHLCV columns, got {df.columns.tolist()}"
    df = df.sort_values("date").reset_index(drop=True)
    df["_src"] = name
    return df


def check_ohlcv_sanity(df: pd.DataFrame, name: str) -> list[dict]:
    findings = []

    def flag(col, mask, msg):
        n = mask.sum()
        if n:
            dates = df.loc[mask, "date"].dt.date.tolist()[:5]
            findings.append({
                "source": name, "check": col,
                "n_violations": int(n),
                "severity": "HIGH",
                "sample_dates": str(dates),
                "note": msg,
            })

    flag("H>=L",  df["high"] < df["low"],   "High < Low")
    flag("H>=O",  df["high"] < df["open"],  "High < Open")
    flag("H>=C",  df["high"] < df["close"], "High < Close")
    flag("L<=O",  df["low"]  > df["open"],  "Low > Open")
    flag("L<=C",  df["low"]  > df["close"], "Low > Close")
    flag("V>0",   df["volume"] <= 0,        "Non-positive volume")

    # Zero-return streaks (possible stale data)
    ret = df["close"].pct_change()
    streak = (ret == 0).rolling(5).sum()
    flag("stale_close", streak >= 5, "5+ consecutive zero returns (stale/repeated close?)")

    # Outlier returns |z| > 4
    z = (ret - ret.mean()) / ret.std()
    flag("outlier_ret", z.abs() > 4, "Return z-score > 4")

    if not findings:
        findings.append({"source": name, "check": "ALL_OHLCV", "n_violations": 0,
                         "severity": "OK", "sample_dates": "", "note": "No OHLCV violations"})
    return findings


def check_missing(df: pd.DataFrame, name: str) -> list[dict]:
    findings = []
    for col in df.columns:
        if col in ("_src",):
            continue
        n = df[col].isna().sum()
        if n:
            findings.append({
                "source": name, "check": f"missing_{col}",
                "n_violations": int(n),
                "severity": "MEDIUM" if col != "date" else "HIGH",
                "sample_dates": "",
                "note": f"{n} NaN in column '{col}'",
            })
    return findings


def check_duplicates(df: pd.DataFrame, name: str) -> list[dict]:
    dupes = df[df.duplicated("date", keep=False)]
    if len(dupes):
        return [{"source": name, "check": "duplicate_dates",
                 "n_violations": len(dupes),
                 "severity": "HIGH",
                 "sample_dates": str(dupes["date"].dt.date.tolist()[:5]),
                 "note": "Duplicate date rows"}]
    return [{"source": name, "check": "duplicate_dates", "n_violations": 0,
             "severity": "OK", "sample_dates": "", "note": "No duplicates"}]


def check_date_alignment(dfs: dict[str, pd.DataFrame]) -> list[dict]:
    """
    Checks that all three OHLCV files share the same trading calendar.
    Any date present in one but absent in another is flagged.
    """
    findings = []
    date_sets = {name: set(df["date"]) for name, df in dfs.items()}
    all_dates = set.union(*date_sets.values())

    for name, dates in date_sets.items():
        missing_in = all_dates - dates
        if missing_in:
            sample = sorted(missing_in)[:5]
            findings.append({
                "source": name, "check": "calendar_alignment",
                "n_violations": len(missing_in),
                "severity": "MEDIUM",
                "sample_dates": str([d.date() for d in sample]),
                "note": f"{len(missing_in)} dates present in other files but missing here",
            })
        else:
            findings.append({
                "source": name, "check": "calendar_alignment",
                "n_violations": 0, "severity": "OK",
                "sample_dates": "", "note": "Perfectly aligned with other sources",
            })
    return findings


KNOWN_LOOKAHEAD_PATTERNS = [
    ("future",   "name suggests forward-looking"),
    ("fwd",      "name suggests forward-looking"),
    ("next",     "name suggests forward-looking"),
    ("lead",     "name suggests forward-looking"),
    ("t+",       "explicit T+N notation"),
    ("shift(-",  "negative shift = future data"),
]

def audit_starter_features(df: pd.DataFrame) -> list[dict]:
    """
    Heuristic audit of starter_features.csv columns.
    Flags:
      - Columns with NaN tails longer than expected warm-up (possible misaligned shift)
      - Constant or near-constant columns (useless signal)
      - Columns whose name pattern suggests lookahead
      - Columns with suspiciously high correlation to the target (if target present)
    """
    findings = []
    n = len(df)
    date_col = "date" if "date" in df.columns else None
    target_col = "target" if "target" in df.columns else None

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if target_col and target_col in numeric_cols:
        numeric_cols = [c for c in numeric_cols if c != target_col]

    for col in numeric_cols:
        series = df[col]

        # 1. Lookahead name pattern
        for pattern, reason in KNOWN_LOOKAHEAD_PATTERNS:
            if pattern in col.lower():
                findings.append({
                    "source": "starter_features", "check": "lookahead_name",
                    "n_violations": 1, "severity": "HIGH",
                    "sample_dates": "",
                    "note": f"Column '{col}' — {reason}. DROP unless construction verified.",
                })

        # 2. NaN analysis — leading vs trailing
        nan_mask = series.isna()
        n_nan = nan_mask.sum()

        if n_nan > 0:
            first_valid = series.first_valid_index()
            leading_nans = df.index.get_loc(first_valid) if first_valid is not None else n

            last_valid = series.last_valid_index()
            trailing_nans = (n - 1 - df.index.get_loc(last_valid)) if last_valid is not None else n

            severity = "OK"
            note = f"{n_nan} NaN total; {leading_nans} leading (warm-up), {trailing_nans} trailing"

            if trailing_nans > 0:
                severity = "HIGH"
                note += " — TRAILING NaNs suggest a FORWARD SHIFT (lookahead). DROP."
            elif leading_nans > 300:
                severity = "MEDIUM"
                note += f" — {leading_nans} leading NaNs; training window must start after row {leading_nans}."

            if severity != "OK":
                findings.append({
                    "source": "starter_features", "check": f"nan_audit_{col}",
                    "n_violations": int(n_nan), "severity": severity,
                    "sample_dates": "", "note": note,
                })

        # 3. Constant / near-constant
        nunique = series.nunique(dropna=True)
        if nunique <= 1:
            findings.append({
                "source": "starter_features", "check": f"constant_{col}",
                "n_violations": 1, "severity": "HIGH",
                "sample_dates": "",
                "note": f"Column '{col}' is constant (nunique={nunique}). Zero information. DROP.",
            })
        elif series.std() > 0:
            cv = abs(series.std() / series.mean()) if series.mean() != 0 else np.inf
            if cv < 0.001:
                findings.append({
                    "source": "starter_features", "check": f"near_constant_{col}",
                    "n_violations": 1, "severity": "MEDIUM",
                    "sample_dates": "",
                    "note": f"Column '{col}' near-constant (CV={cv:.5f}). Likely uninformative.",
                })

        # 4. If target present — flag suspiciously high abs correlation
        if target_col:
            try:
                corr = abs(series.corr(df[target_col]))
                if corr > 0.3:
                    findings.append({
                        "source": "starter_features", "check": f"high_corr_target_{col}",
                        "n_violations": 1, "severity": "HIGH",
                        "sample_dates": "",
                        "note": (
                            f"Column '{col}' has |corr|={corr:.3f} with target. "
                            "Investigate for lookahead leakage before using."
                        ),
                    })
            except Exception:
                pass

    if not findings:
        findings.append({
            "source": "starter_features", "check": "ALL", "n_violations": 0,
            "severity": "OK", "sample_dates": "",
            "note": "No issues detected in starter features.",
        })

    return findings



def print_summary(findings: list[dict]) -> None:
    df = pd.DataFrame(findings)
    highs   = df[df["severity"] == "HIGH"]
    mediums = df[df["severity"] == "MEDIUM"]
    oks     = df[df["severity"] == "OK"]

    print("\n" + "═" * 70)
    print("DATA AUDIT SUMMARY")
    print("═" * 70)
    print(f"  HIGH severity findings   : {len(highs)}")
    print(f"  MEDIUM severity findings : {len(mediums)}")
    print(f"  OK checks                : {len(oks)}")
    print()

    if len(highs):
        print("── HIGH severity ──")
        for _, row in highs.iterrows():
            print(f"  [{row['source']}] {row['check']}: {row['note']}")
        print()

    if len(mediums):
        print("── MEDIUM severity ──")
        for _, row in mediums.iterrows():
            print(f"  [{row['source']}] {row['check']}: {row['note']}")
        print()

    print("═" * 70 + "\n")



def run_audit(nifty_path, banknifty_path, vix_path, starter_path, out_path):
    all_findings = []

    # ── Load OHLCV ──────────────────────────────────────────────────────────
    print("Loading OHLCV files...")
    nifty     = load_ohlcv(nifty_path,     "nifty")
    banknifty = load_ohlcv(banknifty_path, "banknifty")

    vix = pd.read_csv(vix_path, parse_dates=["date"])
    vix.columns = vix.columns.str.strip().str.lower()
    vix = vix.sort_values("date").reset_index(drop=True)

    price_cols = [c for c in vix.columns if c not in ("date",)]
    if len(price_cols) == 1 and price_cols[0] != "close":
        vix = vix.rename(columns={price_cols[0]: "close"})

    print(f"  nifty     : {len(nifty)} rows  "
          f"[{nifty['date'].min().date()} → {nifty['date'].max().date()}]")
    print(f"  banknifty : {len(banknifty)} rows  "
          f"[{banknifty['date'].min().date()} → {banknifty['date'].max().date()}]")
    print(f"  vix       : {len(vix)} rows  "
          f"[{vix['date'].min().date()} → {vix['date'].max().date()}]")


    for df, name in [(nifty, "nifty"), (banknifty, "banknifty")]:
        all_findings += check_ohlcv_sanity(df, name)
        all_findings += check_missing(df, name)
        all_findings += check_duplicates(df, name)

    # VIX: only missing & duplicate checks
    all_findings += check_missing(vix, "vix")
    all_findings += check_duplicates(vix, "vix")

    # ── Calendar alignment ───────────────────────────────────────────────────
    all_findings += check_date_alignment({"nifty": nifty, "banknifty": banknifty, "vix": vix})

    # ── Starter features ─────────────────────────────────────────────────────
    print(f"\nLoading starter_features.csv from {starter_path}...")
    starter = pd.read_csv(starter_path, parse_dates=["date"] if "date" in
                          pd.read_csv(starter_path, nrows=0).columns else [])
    print(f"  {len(starter)} rows × {len(starter.columns)} columns")
    print(f"  Columns: {starter.columns.tolist()}")

    all_findings += audit_starter_features(starter)

    # ── Print & save ─────────────────────────────────────────────────────────
    print_summary(all_findings)

    out_df = pd.DataFrame(all_findings)
    out_df.to_csv(out_path, index=False)
    print(f"Full audit saved → {out_path}")
    return all_findings


def parse_args():
    p = argparse.ArgumentParser(description="Data audit for Quant Singularity screening project")
    p.add_argument("--nifty",     required=True, help="Path to nifty.csv")
    p.add_argument("--banknifty", required=True, help="Path to banknifty.csv")
    p.add_argument("--vix",       required=True, help="Path to vix.csv")
    p.add_argument("--starter",   required=True, help="Path to starter_features.csv")
    p.add_argument("--out",       default="audit_report.csv", help="Output CSV path")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_audit(args.nifty, args.banknifty, args.vix, args.starter, args.out)
