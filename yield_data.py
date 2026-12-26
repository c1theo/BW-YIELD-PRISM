"""
Official Federal Reserve Board Gurkaynak-Sack-Wright (GSW 2007) US Treasury
Zero-Coupon Yield Curve & St. Louis Fed FRED Macro Data Loader for BW-YIELD-PRISM.

Official Sources (7 SHA-256 Pinned CSVs):
  - feds200628.csv: Federal Reserve Board GSW Daily Zero-Coupon Treasury Yields (SVENY01..SVENY30)
  - FEDFUNDS.csv, GS3M.csv, GS6M.csv, CPIAUCSL.csv, INDPRO.csv, UNRATE.csv (FRED)

STRICT REAL-TIME ZERO-LOOKAHEAD PROTOCOL:
  - Yield curve & money-market rates (SVENY*, FEDFUNDS, GS3M, GS6M) are observed at end-of-month t.
  - Real-economy macro indicators (CPIAUCSL, INDPRO, UNRATE) are published in mid-month t+1,
    so month t's information set uses strictly t-1 released macro values!

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
MANIFEST_PATH = DATA_DIR / "manifest_sha256.json"

# 9 Canonical US Treasury Maturities (years)
MATURITIES: List[int] = [1, 2, 3, 5, 7, 10, 15, 20, 30]
MATURITY_COLS: List[str] = [f"SVENY{m:02d}" for m in MATURITIES]
# Additional zero-coupon maturities needed for exact Cochrane-Piazzesi 1-yr forward rates
# & exact 1-year holding-period excess bond returns rx_{t+12}^{(n)} for n in {2, 3, 5, 7, 10}:
AUX_MATURITIES: List[int] = [4, 6, 9]
ALL_SVENY_MATS: List[int] = sorted(set(MATURITIES + AUX_MATURITIES))
ALL_SVENY_COLS: List[str] = [f"SVENY{m:02d}" for m in ALL_SVENY_MATS]

FRED_FILES: List[str] = ["FEDFUNDS.csv", "GS3M.csv", "GS6M.csv", "CPIAUCSL.csv", "INDPRO.csv", "UNRATE.csv"]
ALL_DATA_FILES: List[str] = ["feds200628.csv"] + FRED_FILES

SAMPLE_START = "1985-11"
SAMPLE_END = "2025-12"
OOS_START = "1995-01"

HORIZONS: List[int] = [1, 3, 6, 12]

# Canonical Macro-Monetary Regimes inside 1995-2025 OOS
MONETARY_REGIMES: Dict[str, Tuple[str, str]] = {
    "DotCom_2000_2002": ("2000-01", "2002-12"),
    "GFC_2007_2009": ("2007-07", "2009-12"),
    "ZLB_QE_2010_2019": ("2010-01", "2019-12"),
    "COVID_Shock_2020_2021": ("2020-01", "2021-12"),
    "Hiking_Cycle_2022_2025": ("2022-01", "2025-12"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest() -> Dict[str, str]:
    """Verify all 7 official Federal Reserve / FRED CSVs against pinned SHA-256 digests."""
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Missing manifest: {MANIFEST_PATH}")
    stored = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    digests: Dict[str, str] = {}
    for fn in ALL_DATA_FILES:
        p = DATA_DIR / fn
        if not p.exists():
            raise FileNotFoundError(f"Missing official data file: {p}")
        d = sha256_file(p)
        if fn not in stored or stored[fn] != d:
            raise ValueError(f"SHA-256 mismatch for {fn}: {d} != {stored.get(fn)}")
        digests[fn] = d
    return digests


def _find_gsw_header_row(path: Path) -> int:
    with path.open("r", encoding="utf-8") as f:
        for i in range(25):
            if f.readline().startswith("Date,"):
                return i
    raise ValueError("Could not locate 'Date,' header in feds200628.csv")


def load_monthly_yield_macro_panel(
    data_dir: Path | None = None,
    corrupt_after_ym: str | None = None,
) -> pd.DataFrame:
    """
    Construct the strictly aligned monthly end-of-month US Treasury Yield Curve
    + real-time lagged FRED Macro panel (1985-11 .. 2025-12, 482 months).

    If `corrupt_after_ym` is set (OP-16 Hostile Future-Month Corruption Audit),
    ALL yields and macro indicators on months >= `corrupt_after_ym` are violently
    perturbed (+5000 bps / +/- 1000%) BEFORE any feature or factor construction!
    """
    base = data_dir if data_dir is not None else DATA_DIR
    gsw_path = base / "feds200628.csv"
    skip = _find_gsw_header_row(gsw_path)
    gsw = pd.read_csv(gsw_path, skiprows=skip, usecols=["Date"] + ALL_SVENY_COLS)
    gsw["Date"] = pd.to_datetime(gsw["Date"])
    for col in ALL_SVENY_COLS:
        gsw[col] = pd.to_numeric(gsw[col], errors="coerce")
    gsw = gsw.dropna(subset=ALL_SVENY_COLS).sort_values("Date")
    gsw["ym"] = gsw["Date"].dt.strftime("%Y-%m")

    # End-of-month observation (strictly last trading day of each calendar month)
    monthly = gsw.groupby("ym", as_index=False).last().drop(columns=["Date"])
    monthly = monthly[(monthly["ym"] >= SAMPLE_START) & (monthly["ym"] <= SAMPLE_END)].reset_index(drop=True)

    # Merge official FRED series
    for fn in FRED_FILES:
        col = fn.replace(".csv", "")
        fdf = pd.read_csv(base / fn)
        date_col = fdf.columns[0]
        val_col = fdf.columns[1]
        fdf["ym"] = pd.to_datetime(fdf[date_col]).dt.strftime("%Y-%m")
        fdf[col] = pd.to_numeric(fdf[val_col], errors="coerce")
        fdf = fdf[["ym", col]].dropna()
        monthly = monthly.merge(fdf, on="ym", how="left")

    monthly = monthly.sort_values("ym").reset_index(drop=True)

    # Forward-fill strictly from past months if any single FRED observation is delayed at tail
    for col in ["FEDFUNDS", "GS3M", "GS6M", "CPIAUCSL", "INDPRO", "UNRATE"]:
        monthly[col] = monthly[col].ffill()

    # Hostile future-month corruption injection (OP-16 causality test)
    if corrupt_after_ym is not None:
        rng = np.random.default_rng(20261226)
        mask = monthly["ym"] >= corrupt_after_ym
        n_c = int(mask.sum())
        if n_c > 0:
            for col in ALL_SVENY_COLS + ["FEDFUNDS", "GS3M", "GS6M", "UNRATE"]:
                monthly.loc[mask, col] = monthly.loc[mask, col].to_numpy(dtype=np.float64) + rng.uniform(-50.0, 50.0, size=n_c)
            for col in ["CPIAUCSL", "INDPRO"]:
                monthly.loc[mask, col] = monthly.loc[mask, col].to_numpy(dtype=np.float64) * rng.uniform(0.1, 10.0, size=n_c)

    # Real-time macro publication lag (CPI, INDPRO, UNRATE released mid-month t+1 -> shift +1 month!)
    # Financial yields (SVENY*, FEDFUNDS, GS3M, GS6M) are observed contemporaneously at end-of-month t.
    for col in ["CPIAUCSL", "INDPRO", "UNRATE"]:
        monthly[f"{col}_rt"] = monthly[col].shift(1).bfill() if False else monthly[col].shift(1)
        # Fill index 0 strictly from index 0 itself (pre-1986 warm-up, 10 years before 1995 OOS)
        monthly.loc[0, f"{col}_rt"] = monthly.loc[0, col]

    return monthly
