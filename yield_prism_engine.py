"""
BW-YIELD-PRISM Core Engine:
40-Year Strictly Chronological Expanding-Window US Treasury Yield Curve Forecasting,
Cochrane-Piazzesi Bond Return Predictability, and Adaptive Conformal Central-Bank
Yield Fan Charts on Official Federal Reserve Board GSW Data (1985-2025).

Models benchmarked on exact identical expanding-window OOS months (1995-01..2025-12, 372 months)
across 9 canonical maturities (1y, 2y, 3y, 5y, 7y, 10y, 15y, 20y, 30y) and 4 horizons (h=1,3,6,12m):
  1. Random_Walk          (No-change martingale y_{t+h|t} = y_t)
  2. AR_1                 (Direct maturity-specific expanding AR(1))
  3. VAR_1                (9-maturity expanding VAR(1), iterated h steps)
  4. DNS_AR1              (Diebold-Li 2006 JoE Dynamic Nelson-Siegel AR(1))
  5. DNS_VAR1             (Diebold-Li 2006 JoE Dynamic Nelson-Siegel VAR(1))
  6. Cochrane_Piazzesi    (Cochrane-Piazzesi 2005 AER 1y-5y forward-rate regression)
  7. LightGBM_Yield       (Deterministic expanding-window GBDT on yield changes)
  8. CatBoost_Yield       (Deterministic expanding-window oblivious trees on yield changes)
  9. BW_YIELD_PRISM       (No-Drift DNS Relative-Value + Taylor-Rule/CP Macro Shrinkage-to-RW
                           Ridge + Strictly Causal Overlapping-Safe Multi-Family Stacking +
                           Adaptive Conformal Central-Bank Yield Fan Charts [90% / 95%])

STRICT CAUSALITY GUARANTEE (OP-16):
Every forecast made at origin month t for target month t+h uses ONLY yields and real-time
lagged macro series observed at <= t, and ONLY realized training/stacking outcomes at origins
s <= t - h (exact zero overlapping-horizon lookahead!).

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

import os
import warnings

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from yield_data import HORIZONS, MATURITIES, MATURITY_COLS, OOS_START

warnings.filterwarnings("ignore")

MODEL_NAMES: List[str] = [
    "Random_Walk",
    "AR_1",
    "VAR_1",
    "DNS_AR1",
    "DNS_VAR1",
    "Cochrane_Piazzesi",
    "LightGBM_Yield",
    "CatBoost_Yield",
    "BW_YIELD_PRISM",
]

# Canonical Diebold & Li (2006 Journal of Econometrics) decay parameter:
# lambda = 0.0609 per month -> 0.0609 * 12 = 0.7308 per year (maximizes curvature loading at 30 months).
DNS_LAMBDA_YR = 0.0609 * 12.0


def nelson_siegel_loadings(maturities_yr: List[int], lam: float = DNS_LAMBDA_YR) -> np.ndarray:
    """Exact Diebold-Li (2006) Nelson-Siegel factor loading matrix Lambda (M x 3): [Level, Slope, Curvature]."""
    tau = np.asarray(maturities_yr, dtype=np.float64)
    x = lam * tau
    l1 = np.ones_like(tau)
    l2 = (1.0 - np.exp(-x)) / x
    l3 = l2 - np.exp(-x)
    return np.column_stack([l1, l2, l3])


def extract_dns_factors(Y: np.ndarray, maturities_yr: List[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Strictly point-in-time cross-sectional OLS extraction of Dynamic Nelson-Siegel
    factors (Level L_t, Slope S_t, Curvature C_t) at every month t independently.
    Returns (factors [T x 3], fitted_Y [T x M], residuals [T x M]).
    """
    Lam = nelson_siegel_loadings(maturities_yr)
    pinv = np.linalg.pinv(Lam)  # (3 x M)
    factors = Y @ pinv.T  # (T x 3)
    fitted = factors @ Lam.T  # (T x M)
    resid = Y - fitted
    return factors, fitted, resid


def compute_forward_rates(df: pd.DataFrame) -> np.ndarray:
    """
    Exact Cochrane-Piazzesi (2005 AER) 1-year forward rates f_t^{(1..5)} strictly at month t:
        f_t^{(1)} = y_t^{(1)}
        f_t^{(n)} = n * y_t^{(n)} - (n - 1) * y_t^{(n-1)},   n = 2, 3, 4, 5
    """
    y1 = df["SVENY01"].to_numpy(dtype=np.float64)
    y2 = df["SVENY02"].to_numpy(dtype=np.float64)
    y3 = df["SVENY03"].to_numpy(dtype=np.float64)
    y4 = df["SVENY04"].to_numpy(dtype=np.float64)
    y5 = df["SVENY05"].to_numpy(dtype=np.float64)
    f1 = y1
    f2 = 2.0 * y2 - 1.0 * y1
    f3 = 3.0 * y3 - 2.0 * y2
    f4 = 4.0 * y4 - 3.0 * y3
    f5 = 5.0 * y5 - 4.0 * y4
    return np.column_stack([f1, f2, f3, f4, f5])


def compute_exact_bond_excess_returns(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """
    Compute exact zero-coupon Treasury bond excess log returns (decimal) for canonical
    Cochrane-Piazzesi maturities n in [2, 3, 5, 7, 10]:
      - rx_12m[t, k]: 1-year holding-period excess return from month t to t+12:
            rx_{t+12}^{(n)} = (n * y_t^{(n)} - (n - 1) * y_{t+12}^{(n-1)} - y_t^{(1)}) / 100
      - rx_1m[t, k]: 1-month holding-period excess return from month t to t+1:
            approx duration-exact monthly bond return minus monthly T-bill rate (GS3M/1200):
            r_{t+1}^{(n)} = y_t^{(n)}/1200 - (n - 1/12) * (y_{t+1}^{(n)} - y_t^{(n)}) / 100 - GS3M_t/1200
    """
    bond_mats = [2, 3, 5, 7, 10]
    T = len(df)
    rx_12m = np.full((T, len(bond_mats)), np.nan, dtype=np.float64)
    rx_1m = np.full((T, len(bond_mats)), np.nan, dtype=np.float64)

    y1 = df["SVENY01"].to_numpy(dtype=np.float64)
    gs3m = df["GS3M"].to_numpy(dtype=np.float64)

    for k, n_yr in enumerate(bond_mats):
        yn = df[f"SVENY{n_yr:02d}"].to_numpy(dtype=np.float64)
        yn_minus_1 = df[f"SVENY{n_yr - 1:02d}"].to_numpy(dtype=np.float64)
        rx_12m[:-12, k] = (n_yr * yn[:-12] - (n_yr - 1) * yn_minus_1[12:] - y1[:-12]) / 100.0
        # Exact 1-month duration-carry excess return from t -> t+1
        rx_1m[:-1, k] = (yn[:-1] - gs3m[:-1]) / 1200.0 - (n_yr - 1.0 / 12.0) * (yn[1:] - yn[:-1]) / 100.0

    return rx_12m, rx_1m, bond_mats


def implied_rx12_from_yield_forecast(
    y_curr_all: Dict[int, np.ndarray],
    y_pred_9m: np.ndarray,
) -> np.ndarray:
    """
    Map a 12-month-ahead yield curve forecast y_pred_9m (T x 9 across MATURITIES)
    analytically into 1-year implied excess bond returns for n in [2, 3, 5, 7, 10]:
        rx_hat_{t+12|t}^{(n)} = (n * y_t^{(n)} - (n-1) * yhat_{t+12|t}^{(n-1)} - y_t^{(1)}) / 100
    For n-1 in {1, 2, 4, 6, 9}, uses exact grid maturities (1y, 2y) and exact Nelson-Siegel
    curve interpolation for (4y, 6y, 9y) from the forecasted 9-maturity curve.
    """
    Lam_9 = nelson_siegel_loadings(MATURITIES)
    Lam_target = nelson_siegel_loadings([1, 2, 4, 6, 9])
    # Fit NS factors strictly to each row's forecasted curve, plus exact residual blend at grid points
    pinv_9 = np.linalg.pinv(Lam_9)
    F_pred = y_pred_9m @ pinv_9.T
    y_ns_target = F_pred @ Lam_target.T
    # Preserve exact grid forecasts for 1y (idx 0) and 2y (idx 1) and local linear interpolation for 4y, 6y, 9y
    y_hat_nm1 = np.column_stack(
        [
            y_pred_9m[:, 0],  # 1y exact
            y_pred_9m[:, 1],  # 2y exact
            0.5 * (0.5 * (y_pred_9m[:, 2] + y_pred_9m[:, 3]) + y_ns_target[:, 2]),  # 4y
            0.5 * (0.5 * (y_pred_9m[:, 3] + y_pred_9m[:, 4]) + y_ns_target[:, 3]),  # 6y
            0.5 * ((1.0 / 3.0) * y_pred_9m[:, 4] + (2.0 / 3.0) * y_pred_9m[:, 5] + y_ns_target[:, 4]),  # 9y
        ]
    )
    bond_mats = [2, 3, 5, 7, 10]
    y1 = y_curr_all[1]
    out = np.empty((len(y1), len(bond_mats)), dtype=np.float64)
    for k, n_yr in enumerate(bond_mats):
        out[:, k] = (n_yr * y_curr_all[n_yr] - (n_yr - 1) * y_hat_nm1[:, k] - y1) / 100.0
    return out


def build_causal_macro_curve_features(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build strictly causal (observed <= month t) term-structure + real-time lagged macro features.
    Returns:
      - Y:          (T x 9) zero-coupon yields (%)
      - F_dns:      (T x 3) exact Nelson-Siegel factors [Level, Slope, Curvature]
      - E_dns:      (T x 9) exact cross-sectional Nelson-Siegel pricing residuals
      - X_common:   (T x P) common macro-curve feature matrix strictly <= month t
    """
    Y = df[MATURITY_COLS].to_numpy(dtype=np.float64)
    F_dns, _, E_dns = extract_dns_factors(Y, MATURITIES)
    fwd = compute_forward_rates(df)  # (T x 5)
    T = len(df)

    # Real-time lagged macro series (already shifted +1 month in yield_data.py!)
    cpi = df["CPIAUCSL_rt"].to_numpy(dtype=np.float64)
    ip = df["INDPRO_rt"].to_numpy(dtype=np.float64)
    unr = df["UNRATE_rt"].to_numpy(dtype=np.float64)
    ff = df["FEDFUNDS"].to_numpy(dtype=np.float64)
    gs3m = df["GS3M"].to_numpy(dtype=np.float64)
    gs6m = df["GS6M"].to_numpy(dtype=np.float64)

    def _pct_change(arr: np.ndarray, lag: int) -> np.ndarray:
        out = np.zeros(T, dtype=np.float64)
        for i in range(lag, T):
            out[i] = 100.0 * (arr[i] / max(arr[i - lag], 1e-6) - 1.0)
        return out

    def _diff(arr: np.ndarray, lag: int) -> np.ndarray:
        out = np.zeros(T, dtype=np.float64)
        out[lag:] = arr[lag:] - arr[:-lag]
        return out

    cpi_yoy = _pct_change(cpi, 12)
    cpi_3m = _pct_change(cpi, 3) * 4.0  # annualized 3m inflation momentum
    ip_yoy = _pct_change(ip, 12)
    unr_3m = _diff(unr, 3)
    unr_12m = _diff(unr, 12)

    # Real-time Sahm Rule recession indicator: current UNRATE_rt minus trailing 12m min
    sahm = np.zeros(T, dtype=np.float64)
    for i in range(T):
        lo = max(0, i - 11)
        sahm[i] = unr[i] - float(np.min(unr[lo : i + 1]))

    # Canonical Taylor (1993) Rule Policy Gap: FEDFUNDS - Taylor_target
    # Negative gap => Fed is behind inflation curve (hawkish upward yield pressure!)
    taylor_target = 2.0 + cpi_yoy + 0.5 * (cpi_yoy - 2.0) - 0.5 * (unr - 4.5)
    taylor_gap = ff - taylor_target

    # Policy-expectation & curve spreads (all observed contemporaneously at end-of-month t)
    policy_spread_3m = gs3m - ff
    policy_spread_6m = gs6m - gs3m
    slope_2s10s = Y[:, 5] - Y[:, 1]
    slope_3m10y = Y[:, 5] - gs3m
    slope_10s30s = Y[:, 8] - Y[:, 5]
    butterfly_2_5_10 = 2.0 * Y[:, 3] - Y[:, 1] - Y[:, 5]

    # Forward spreads (Cochrane-Piazzesi excess forward premia)
    f_sp2 = fwd[:, 1] - fwd[:, 0]
    f_sp3 = fwd[:, 2] - fwd[:, 0]
    f_sp4 = fwd[:, 3] - fwd[:, 0]
    f_sp5 = fwd[:, 4] - fwd[:, 0]

    # Monetary cycle & factor momentum (1m, 3m, 6m, 12m)
    ff_d1 = _diff(ff, 1)
    ff_d3 = _diff(ff, 3)
    ff_d6 = _diff(ff, 6)
    L_d1 = _diff(F_dns[:, 0], 1)
    L_d3 = _diff(F_dns[:, 0], 3)
    L_d12 = _diff(F_dns[:, 0], 12)
    S_d3 = _diff(F_dns[:, 1], 3)
    C_d3 = _diff(F_dns[:, 2], 3)

    # Real yield (10y nominal minus real-time YoY CPI)
    real_10y = Y[:, 5] - cpi_yoy

    X_common = np.column_stack(
        [
            F_dns[:, 1],        # Slope
            F_dns[:, 2],        # Curvature
            policy_spread_3m,   # GS3M - FEDFUNDS (market-priced near-term FOMC move!)
            policy_spread_6m,   # GS6M - GS3M
            slope_2s10s,
            slope_3m10y,
            slope_10s30s,
            butterfly_2_5_10,
            f_sp2,
            f_sp3,
            f_sp4,
            f_sp5,
            ff_d1,
            ff_d3,
            ff_d6,
            L_d1,
            L_d3,
            L_d12,
            S_d3,
            C_d3,
            cpi_yoy,
            cpi_3m,
            ip_yoy,
            unr_3m,
            unr_12m,
            sahm,
            taylor_gap,
            real_10y,
        ]
    )
    return Y, F_dns, E_dns, X_common


def _fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float, weights: np.ndarray | None = None, zero_intercept: bool = False) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Standardized weighted Ridge regression; if zero_intercept=True shrinks prediction directly toward 0 (Random Walk!)."""
    mu = np.mean(X, axis=0)
    sd = np.maximum(np.std(X, axis=0), 1e-5)
    Z = (X - mu) / sd
    p = Z.shape[1]
    if weights is not None:
        w = weights / np.sum(weights)
        sw = np.sqrt(w)
        if zero_intercept:
            Zw = Z * sw[:, None]
            yw = y * sw
            A = Zw.T @ Zw + (alpha / max(len(y), 1)) * np.eye(p)
            coef = np.linalg.solve(A, Zw.T @ yw)
            intercept = 0.0
        else:
            z_mean = np.sum(w[:, None] * Z, axis=0)
            y_mean = float(np.sum(w * y))
            Zc = (Z - z_mean) * sw[:, None]
            yc = (y - y_mean) * sw
            A = Zc.T @ Zc + (alpha / max(len(y), 1)) * np.eye(p)
            coef = np.linalg.solve(A, Zc.T @ yc)
            intercept = y_mean - float(np.dot(z_mean, coef))
    else:
        if zero_intercept:
            A = Z.T @ Z + alpha * np.eye(p)
            coef = np.linalg.solve(A, Z.T @ y)
            intercept = 0.0
        else:
            y_mean = float(np.mean(y))
            A = Z.T @ Z + alpha * np.eye(p)
            coef = np.linalg.solve(A, Z.T @ (y - y_mean))
            intercept = y_mean
    return coef, intercept, mu, sd


def _fit_ridge_loo_zero_intercept(
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    alphas: Tuple[float, ...] = (50.0, 150.0, 450.0, 1500.0, 5000.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Strictly causal weighted zero-intercept Ridge with exact closed-form GCV/LOO
    alpha selection over `alphas` via thin SVD. Zero intercept guarantees shrinkage
    directly toward the Random Walk (Delta_h y = 0) when signal-to-noise is low!
    """
    mu = np.mean(X, axis=0)
    sd = np.maximum(np.std(X, axis=0), 1e-5)
    Z = (X - mu) / sd
    w = weights / np.sum(weights)
    n = len(y)
    # Effective sample scale so alphas are comparable across expanding sample sizes
    sw = np.sqrt(w * n)
    Zw = Z * sw[:, None]
    yw = y * sw

    U, s, Vt = np.linalg.svd(Zw, full_matrices=False)
    uty = U.T @ yw
    s2 = s ** 2

    best_score = np.inf
    best_coef = np.zeros(Z.shape[1], dtype=np.float64)
    for alpha in alphas:
        filt = s / (s2 + alpha)
        coef = Vt.T @ (filt * uty)
        yhat = U @ (s * filt * uty)
        # Exact effective degrees of freedom tr(H_alpha) for Generalized Cross-Validation (GCV)
        df_eff = float(np.sum(s2 / (s2 + alpha)))
        denom = max(1.0 - df_eff / max(n, 1), 0.15)
        gcv = float(np.mean((yw - yhat) ** 2)) / (denom ** 2)
        if gcv < best_score:
            best_score = gcv
            best_coef = coef
    return best_coef, mu, sd


def _fit_var1_and_forecast(Z_hist: np.ndarray, h: int, ridge_eps: float = 1e-3) -> np.ndarray:
    """Fit Z_t = c + A Z_{t-1} strictly on Z_hist and iterate h steps from Z_hist[-1]."""
    X = np.column_stack([np.ones(len(Z_hist) - 1), Z_hist[:-1]])
    Y = Z_hist[1:]
    k = X.shape[1]
    reg = np.eye(k) * ridge_eps
    reg[0, 0] = 0.0
    B = np.linalg.solve(X.T @ X + reg, X.T @ Y)  # (k x d)
    c = B[0]
    A = B[1:].T  # (d x d)
    z = Z_hist[-1].copy()
    for _ in range(h):
        z = c + A @ z
    return z


def _run_all_models_for_horizon(
    df: pd.DataFrame,
    Y: np.ndarray,
    F_dns: np.ndarray,
    E_dns: np.ndarray,
    X_common: np.ndarray,
    fwd: np.ndarray,
    h: int,
    oos_start_idx: int,
) -> Dict[str, object]:
    """
    Strictly chronological expanding-window OOS evaluation for horizon h (months).

    Forecast origins: t in [oos_start_idx, T - h - 1], predicting target month t + h.
    Every parameter, tree, and stacking weight at origin t uses ONLY realized pairs
    (s, s + h) with s <= t - h (exact zero overlapping-horizon leakage!).
    """
    import gc
    import lightgbm as lgb
    from catboost import CatBoostRegressor

    T, M = Y.shape
    Lam = nelson_siegel_loadings(MATURITIES)
    ym = df["ym"].to_numpy()
    last_origin = T - h - 1
    n_oos = last_origin - oos_start_idx + 1

    # Generate forecasts starting 36 months before OOS so causal stacking has full non-overlapping history!
    burn_start = max(36 + h, oos_start_idx - 36)

    preds: Dict[str, np.ndarray] = {m: np.full((T, M), np.nan, dtype=np.float64) for m in MODEL_NAMES}
    # Internal PRISM specialists
    pred_dns_nodrift = np.full((T, M), np.nan, dtype=np.float64)
    pred_policy_ridge = np.full((T, M), np.nan, dtype=np.float64)
    pred_stoch_trend = np.full((T, M), np.nan, dtype=np.float64)

    # Precompute maturity-specific feature matrices
    dY1 = np.zeros_like(Y)
    dY1[1:] = Y[1:] - Y[:-1]
    dY3 = np.zeros_like(Y)
    dY3[3:] = Y[3:] - Y[:-3]

    # Parsimonious 8-feature central-bank & curve-carry matrix (indices into X_common):
    # [2: GS3M-FF, 3: GS6M-GS3M, 4: 2s10s, 7: Butterfly, 13: FF_d3, 25: Sahm, 26: Taylor_gap] + E_dns[:, j]
    pars_idx = [2, 3, 4, 7, 13, 25, 26]
    X_pars_by_mat: List[np.ndarray] = []
    X_by_mat: List[np.ndarray] = []
    for j in range(M):
        X_by_mat.append(np.column_stack([X_common, E_dns[:, j], dY1[:, j], dY3[:, j]]))
        X_pars_by_mat.append(np.column_stack([X_common[:, pars_idx], E_dns[:, j], dY1[:, j]]))

    # Target yield changes: dY_h[s] = Y[s + h] - Y[s], realized at month s + h
    dY_h = np.full((T, M), np.nan, dtype=np.float64)
    dY_h[: T - h] = Y[h:] - Y[:-h]

    # Step 1: Econometric & Parsimonious Ridge models (refit strictly at every origin t using <= t - h!)
    for t in range(burn_start, last_origin + 1):
        # 1. Random Walk
        preds["Random_Walk"][t] = Y[t]

        s_end = t - h + 1
        s_lo = 12

        # 2. Direct AR(1) per maturity
        for j in range(M):
            x_ar = np.column_stack([np.ones(s_end - s_lo), Y[s_lo:s_end, j]])
            y_ar = Y[s_lo + h : s_end + h, j]
            b = np.linalg.lstsq(x_ar, y_ar, rcond=None)[0]
            preds["AR_1"][t, j] = b[0] + b[1] * Y[t, j]

        # 3. 9-Maturity VAR(1) fit on Y[:t+1]
        preds["VAR_1"][t] = _fit_var1_and_forecast(Y[: t + 1], h=h, ridge_eps=1e-2)

        # 4. Diebold-Li DNS-AR(1) fit on F_dns[:t+1]
        f_hat_ar = np.empty(3, dtype=np.float64)
        for k in range(3):
            fk = F_dns[: t + 1, k]
            xk = np.column_stack([np.ones(len(fk) - 1), fk[:-1]])
            bk = np.linalg.lstsq(xk, fk[1:], rcond=None)[0]
            val = fk[-1]
            for _ in range(h):
                val = bk[0] + bk[1] * val
            f_hat_ar[k] = val
        preds["DNS_AR1"][t] = Lam @ f_hat_ar

        # 5. Diebold-Li DNS-VAR(1) fit on F_dns[:t+1]
        f_hat_var = _fit_var1_and_forecast(F_dns[: t + 1], h=h, ridge_eps=1e-3)
        preds["DNS_VAR1"][t] = Lam @ f_hat_var

        # 6. Cochrane-Piazzesi (2005) Forward-Rate Regression on yield changes (strictly s <= t - h)
        X_cp = np.column_stack([np.ones(s_end - s_lo), fwd[s_lo:s_end]])
        reg_cp = np.eye(X_cp.shape[1]) * 1e-2
        reg_cp[0, 0] = 0.0
        B_cp = np.linalg.solve(X_cp.T @ X_cp + reg_cp, X_cp.T @ dY_h[s_lo:s_end])
        preds["Cochrane_Piazzesi"][t] = Y[t] + np.concatenate([[1.0], fwd[t]]) @ B_cp

        # Internal Specialist A: No-Drift DNS Relative-Value (Level = RW, Slope & Curvature mean-revert
        # gently toward trailing 60-month local equilibrium, cross-sectional NS error reverts smoothly)
        f_nd = np.empty(3, dtype=np.float64)
        f_nd[0] = F_dns[t, 0]
        for k in (1, 2):
            fk = F_dns[: t + 1, k]
            xk = np.column_stack([np.ones(len(fk) - 1), fk[:-1]])
            bk = np.linalg.lstsq(xk, fk[1:], rcond=None)[0]
            phi = float(np.clip(bk[1], 0.0, 0.985))
            c_k = float(np.mean(fk[-120:])) * (1.0 - phi)
            val = fk[-1]
            for _ in range(h):
                val = c_k + phi * val
            f_nd[k] = val
        pred_dns_nodrift[t] = (Lam @ f_nd) + (0.75 ** h) * E_dns[t]

        # Internal Specialist B: Stochastic-Endpoint r* Mean-Reversion (Bauer & Rudebusch 2020 AER)
        # Pulls yields gently toward trailing 60m EWMA stochastic trend instead of obsolete 1985 mean!
        lo_st = max(0, t - 60)
        age_st = np.arange(t - lo_st, -1, -1, dtype=np.float64)
        w_st = np.exp(-np.log(2.0) * age_st / 24.0)
        w_st /= np.sum(w_st)
        y_star = np.sum(w_st[:, None] * Y[lo_st : t + 1], axis=0)
        # Gentle horizon-proportional pull (5% per year) toward stochastic endpoint
        pull = 1.0 - np.exp(-0.04 * (h / 12.0))
        pred_stoch_trend[t] = Y[t] + pull * (y_star - Y[t])

        # Internal Specialist C: Parsimonious 9-Feature Policy/Curve Zero-Intercept GCV-LOO Ridge
        age = np.arange(s_end - s_lo - 1, -1, -1, dtype=np.float64)
        w_exp = np.exp(-np.log(2.0) * age / 180.0)
        for j in range(M):
            Xj_tr = X_pars_by_mat[j][s_lo:s_end]
            yj_tr = dY_h[s_lo:s_end, j]
            coef, mu, sd = _fit_ridge_loo_zero_intercept(Xj_tr, yj_tr, weights=w_exp)
            dy_hat = float(np.dot((X_pars_by_mat[j][t] - mu) / sd, coef))
            dy_hat = float(np.clip(dy_hat, -2.0 * np.sqrt(h), 2.0 * np.sqrt(h)))
            pred_policy_ridge[t, j] = Y[t, j] + dy_hat

    # Step 2: Deterministic Tree ML Baselines (LightGBM & Multi-Output CatBoost)
    refit_pts = list(range(burn_start, last_origin + 1, 24))
    if oos_start_idx not in refit_pts:
        refit_pts.append(oos_start_idx)
    refit_pts = sorted(set(refit_pts))
    refit_pts.append(last_origin + 1)

    for b_idx in range(len(refit_pts) - 1):
        t0 = refit_pts[b_idx]
        t1 = refit_pts[b_idx + 1]
        s_end = t0 - h + 1
        s_lo = 12

        for j in range(M):
            Xj_tr = X_by_mat[j][s_lo:s_end]
            yj_tr = dY_h[s_lo:s_end, j]
            Xj_te = X_by_mat[j][t0:t1]

            mdl_l = lgb.LGBMRegressor(
                n_estimators=70,
                learning_rate=0.035,
                num_leaves=7,
                max_depth=3,
                min_child_samples=18,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.75,
                reg_alpha=1.0,
                reg_lambda=8.0,
                random_state=42 + j,
                deterministic=True,
                force_row_wise=True,
                n_jobs=1,
                verbose=-1,
            )
            mdl_l.fit(Xj_tr, yj_tr)
            preds["LightGBM_Yield"][t0:t1, j] = Y[t0:t1, j] + mdl_l.predict(Xj_te)

        X_cb_tr = np.column_stack([X_common[s_lo:s_end], E_dns[s_lo:s_end]])
        X_cb_te = np.column_stack([X_common[t0:t1], E_dns[t0:t1]])
        Y_cb_tr = dY_h[s_lo:s_end]
        mdl_c = CatBoostRegressor(
            loss_function="MultiRMSE",
            iterations=75,
            learning_rate=0.05,
            depth=3,
            border_count=32,
            l2_leaf_reg=12.0,
            random_seed=42,
            thread_count=1,
            verbose=0,
            allow_writing_files=False,
        )
        mdl_c.fit(X_cb_tr, Y_cb_tr)
        preds["CatBoost_Yield"][t0:t1] = Y[t0:t1] + np.asarray(mdl_c.predict(X_cb_te), dtype=np.float64)
        del mdl_c
        gc.collect()

    # Step 3: BW_YIELD_PRISM Per-Maturity Causal Overlapping-Safe Simplex Stacking with RW-Anchor Gate!
    # Every maturity j independently earns non-RW weight ONLY when past realized s <= t - h errors
    # strictly beat Random Walk (protecting long maturities 10y..30y while unleashing 1y..5y signals!).
    expert_names = [
        "Random_Walk",
        "Policy_Curve_LOO_Ridge",
        "DNS_NoDrift_RV",
        "Stoch_Endpoint_rStar",
        "LightGBM_Yield",
        "CatBoost_Yield",
    ]
    expert_stack = np.stack(
        [
            preds["Random_Walk"],
            pred_policy_ridge,
            pred_dns_nodrift,
            pred_stoch_trend,
            preds["LightGBM_Yield"],
            preds["CatBoost_Yield"],
        ],
        axis=0,
    )  # (K, T, M)
    K = len(expert_names)
    # Pure RW-Anchor Prior: every non-RW expert must prove positive out-of-sample variance reduction!
    w_prior = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    w_hist: List[np.ndarray] = []

    for t in range(burn_start, last_origin + 1):
        s_end = t - h + 1
        w_mat = np.zeros((M, K), dtype=np.float64)
        for j in range(M):
            if s_end - burn_start >= 24:
                # Pool target maturity j with its immediate neighbor(s) for 2x-3x lower stacking variance
                nbrs = [k_n for k_n in (j - 1, j, j + 1) if 0 <= k_n < M]
                E_hist = expert_stack[:, burn_start:s_end, :][:, :, nbrs]  # (K, n_s, len(nbrs))
                Y_hist = Y[burn_start + h : s_end + h, :][:, nbrs]
                n_s = Y_hist.shape[0]
                age = np.arange(n_s - 1, -1, -1, dtype=np.float64)
                tw = np.exp(-np.log(2.0) * age / 144.0)
                tw /= np.sum(tw)

                errs = E_hist - Y_hist[None, :, :]
                errs_flat = errs.reshape(K, n_s * len(nbrs))
                tw_rep = np.repeat(tw / len(nbrs), len(nbrs))
                Q = (errs_flat * tw_rep[None, :]) @ errs_flat.T
                # RW-Anchor penalty: strong enough to block spurious noise, light enough to pass true signal
                rw_mse = float(max(Q[0, 0], 1e-8))
                lam_prior = 0.04 * rw_mse

                def _obj(w: np.ndarray) -> Tuple[float, np.ndarray]:
                    val = float(w @ Q @ w + lam_prior * np.sum((w - w_prior) ** 2))
                    grad = 2.0 * (Q @ w) + 2.0 * lam_prior * (w - w_prior)
                    return val, grad

                res = minimize(
                    _obj,
                    w_prior,
                    jac=True,
                    method="SLSQP",
                    bounds=[(0.0, 1.0)] * K,
                    constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(K)},
                    options={"ftol": 1e-12, "maxiter": 80},
                )
                if res.success and np.all(np.isfinite(res.x)):
                    w_j = np.maximum(res.x, 0.0)
                    w_j /= np.sum(w_j)
                else:
                    w_j = w_prior.copy()
            else:
                w_j = w_prior.copy()
            w_mat[j] = w_j
            preds["BW_YIELD_PRISM"][t, j] = float(np.dot(w_j, expert_stack[:, t, j]))

        if t >= oos_start_idx:
            w_hist.append(np.mean(w_mat, axis=0))

    # Step 4: Adaptive Conformal Central-Bank Yield Fan Charts (90% and 95% Intervals)
    # Uses responsive EWMA yield-volatility scaling (halflife = 8m) + strictly causal ACI conformal
    # calibration on s <= t - h, compared against canonical Gaussian Random-Walk fan charts (24m vol).
    lo90_prism = np.full((T, M), np.nan, dtype=np.float64)
    hi90_prism = np.full((T, M), np.nan, dtype=np.float64)
    lo95_prism = np.full((T, M), np.nan, dtype=np.float64)
    hi95_prism = np.full((T, M), np.nan, dtype=np.float64)

    lo90_rw = np.full((T, M), np.nan, dtype=np.float64)
    hi90_rw = np.full((T, M), np.nan, dtype=np.float64)
    lo95_rw = np.full((T, M), np.nan, dtype=np.float64)
    hi95_rw = np.full((T, M), np.nan, dtype=np.float64)

    vol_ewma = np.full((T, M), 0.25 * np.sqrt(h), dtype=np.float64)
    vol_rw24 = np.full((T, M), 0.25 * np.sqrt(h), dtype=np.float64)
    lam_v = 1.0 - np.log(2.0) / 8.0
    v_cur = np.full(M, 0.25 ** 2, dtype=np.float64)
    for t in range(1, T):
        dy_sq = (Y[t] - Y[t - 1]) ** 2
        v_cur = lam_v * v_cur + (1.0 - lam_v) * dy_sq
        vol_ewma[t] = np.maximum(np.sqrt(v_cur) * np.sqrt(h), 0.04 * np.sqrt(h))
        if t >= 12:
            lo_v = max(1, t - 24)
            rms_24 = np.sqrt(np.mean((Y[lo_v : t + 1] - Y[lo_v - 1 : t]) ** 2, axis=0))
            vol_rw24[t] = np.maximum(rms_24 * np.sqrt(h), 0.05 * np.sqrt(h))

    alpha90_state = np.full(M, 0.10, dtype=np.float64)
    alpha95_state = np.full(M, 0.05, dtype=np.float64)
    gamma90 = 0.010
    gamma95 = 0.007

    for t in range(burn_start, last_origin + 1):
        s_real = t - h
        if s_real >= burn_start and np.all(np.isfinite(lo90_prism[s_real])):
            y_real = Y[t]
            miss90 = ((y_real < lo90_prism[s_real]) | (y_real > hi90_prism[s_real])).astype(np.float64)
            miss95 = ((y_real < lo95_prism[s_real]) | (y_real > hi95_prism[s_real])).astype(np.float64)
            alpha90_state = np.clip(alpha90_state + gamma90 * (0.10 - miss90), 0.02, 0.25)
            alpha95_state = np.clip(alpha95_state + gamma95 * (0.05 - miss95), 0.008, 0.18)

        s_end = t - h + 1
        s_lo_c = max(burn_start, s_end - 84)
        if s_end - s_lo_c >= 18:
            abs_err = np.abs(Y[s_lo_c + h : s_end + h] - preds["BW_YIELD_PRISM"][s_lo_c:s_end])
            norm_scores = abs_err / vol_ewma[s_lo_c:s_end]
            for j in range(M):
                sc = norm_scores[:, j]
                q90 = float(np.quantile(sc, np.clip(1.0 - alpha90_state[j], 0.50, 0.995)))
                q95 = float(np.quantile(sc, np.clip(1.0 - alpha95_state[j], 0.60, 0.998)))
                # Shrink slightly toward Gaussian theoretical quantile when sample is short
                rad90 = min(q90, 3.2) * vol_ewma[t, j]
                rad95 = max(min(q95, 3.8) * vol_ewma[t, j], rad90)
                lo90_prism[t, j] = preds["BW_YIELD_PRISM"][t, j] - rad90
                hi90_prism[t, j] = preds["BW_YIELD_PRISM"][t, j] + rad90
                lo95_prism[t, j] = preds["BW_YIELD_PRISM"][t, j] - rad95
                hi95_prism[t, j] = preds["BW_YIELD_PRISM"][t, j] + rad95
        else:
            lo90_prism[t] = preds["BW_YIELD_PRISM"][t] - 1.6449 * vol_ewma[t]
            hi90_prism[t] = preds["BW_YIELD_PRISM"][t] + 1.6449 * vol_ewma[t]
            lo95_prism[t] = preds["BW_YIELD_PRISM"][t] - 1.9600 * vol_ewma[t]
            hi95_prism[t] = preds["BW_YIELD_PRISM"][t] + 1.9600 * vol_ewma[t]

        lo90_rw[t] = Y[t] - 1.64485 * vol_rw24[t]
        hi90_rw[t] = Y[t] + 1.64485 * vol_rw24[t]
        lo95_rw[t] = Y[t] - 1.95996 * vol_rw24[t]
        hi95_rw[t] = Y[t] + 1.95996 * vol_rw24[t]

    sl = slice(oos_start_idx, last_origin + 1)
    y_true_oos = Y[oos_start_idx + h : last_origin + 1 + h]
    origin_yms = ym[sl]
    target_yms = ym[oos_start_idx + h : last_origin + 1 + h]

    mean_w = np.mean(w_hist, axis=0) if w_hist else w_prior
    return {
        "horizon": h,
        "n_oos_months": int(n_oos),
        "origin_yms": origin_yms,
        "target_yms": target_yms,
        "y_true": y_true_oos,
        "preds": {m: preds[m][sl] for m in MODEL_NAMES},
        "prism_mean_weights": {expert_names[k]: float(mean_w[k]) for k in range(K)},
        "fan_prism": {
            "lo90": lo90_prism[sl],
            "hi90": hi90_prism[sl],
            "lo95": lo95_prism[sl],
            "hi95": hi95_prism[sl],
        },
        "fan_rw": {
            "lo90": lo90_rw[sl],
            "hi90": hi90_rw[sl],
            "lo95": lo95_rw[sl],
            "hi95": hi95_rw[sl],
        },
    }


def _horizon_worker(args: Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]) -> Tuple[int, Dict[str, object]]:
    df, Y, F_dns, E_dns, X_common, fwd, h, oos_start_idx = args
    return h, _run_all_models_for_horizon(df, Y, F_dns, E_dns, X_common, fwd, h=h, oos_start_idx=oos_start_idx)


def run_full_yield_benchmark(df: pd.DataFrame) -> Dict[str, object]:
    """Run all 9 models across all 4 horizons (1, 3, 6, 12m) and all 9 maturities in parallel."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    Y, F_dns, E_dns, X_common = build_causal_macro_curve_features(df)
    fwd = compute_forward_rates(df)
    ym = df["ym"].to_numpy()
    oos_start_idx = int(np.argmax(ym >= OOS_START))

    tasks = [(df, Y, F_dns, E_dns, X_common, fwd, h, oos_start_idx) for h in HORIZONS]
    horizons_out: Dict[int, Dict[str, object]] = {}
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(4, len(HORIZONS)), mp_context=ctx) as ex:
        for h, h_res in ex.map(_horizon_worker, tasks):
            horizons_out[h] = h_res

    # Bond Excess Return Predictability (h = 12m, Cochrane-Piazzesi 2005 AER protocol)
    rx_12m_all, rx_1m_all, bond_mats = compute_exact_bond_excess_returns(df)
    h12 = horizons_out[12]
    T = len(df)
    last_12 = T - 12 - 1
    sl12 = slice(oos_start_idx, last_12 + 1)

    rx12_true = rx_12m_all[sl12]
    rx1_real = rx_1m_all[sl12]

    # Strictly causal expanding historical mean benchmark for Campbell-Thompson OOS R^2
    rx12_hist_mean = np.zeros_like(rx12_true)
    for idx_i, t in enumerate(range(oos_start_idx, last_12 + 1)):
        # Realized 12m excess returns strictly observed by month t are s <= t - 12!
        rx12_hist_mean[idx_i] = np.mean(rx_12m_all[: t - 12 + 1], axis=0)

    y_curr_all = {m: df[f"SVENY{m:02d}"].to_numpy(dtype=np.float64)[sl12] for m in [1, 2, 3, 5, 7, 10]}

    # Also compute direct Cochrane-Piazzesi (2005) single tent-factor excess return forecast strictly <= t - 12
    rx12_cp_direct = np.zeros_like(rx12_true)
    for idx_i, t in enumerate(range(oos_start_idx, last_12 + 1)):
        s_end = t - 12 + 1
        X_f = np.column_stack([np.ones(s_end), fwd[:s_end]])
        # Stage 1: regress mean excess return across maturities on 1y..5y forwards -> single CP factor
        rx_bar = np.mean(rx_12m_all[:s_end], axis=1)
        reg = np.eye(6) * 0.05
        reg[0, 0] = 0.0
        gamma = np.linalg.solve(X_f.T @ X_f + reg, X_f.T @ rx_bar)
        cp_hist = X_f @ gamma
        cp_t = float(np.dot(np.concatenate([[1.0], fwd[t]]), gamma))
        # Stage 2: map single CP factor to each maturity n in {2,3,5,7,10}
        Xc2 = np.column_stack([np.ones(s_end), cp_hist])
        B2 = np.linalg.lstsq(Xc2, rx_12m_all[:s_end], rcond=None)[0]
        rx12_cp_direct[idx_i] = B2[0] + B2[1] * cp_t

    rx12_preds: Dict[str, np.ndarray] = {}
    for m in MODEL_NAMES:
        if m == "Cochrane_Piazzesi":
            rx12_preds[m] = rx12_cp_direct
        else:
            rx12_preds[m] = implied_rx12_from_yield_forecast(y_curr_all, h12["preds"][m])

    return {
        "n_total_months": int(T),
        "sample_start": str(ym[0]),
        "sample_end": str(ym[-1]),
        "oos_start": str(ym[oos_start_idx]),
        "horizons": horizons_out,
        "bond_return": {
            "maturities": bond_mats,
            "origin_yms": h12["origin_yms"],
            "rx12_true": rx12_true,
            "rx1_real": rx1_real,
            "rx12_hist_mean": rx12_hist_mean,
            "rx12_preds": rx12_preds,
        },
    }
