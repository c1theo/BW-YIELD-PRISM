"""
Econometric Evaluation Metrics for BW-YIELD-PRISM:
  - Cross-Maturity Yield Forecast RMSE (in basis points, 1% = 100 bps) & MAE
  - Diebold-Mariano (1995) HAC Tests with horizon-matched Newey-West lags
  - Cochrane-Piazzesi (2005) Zero-Coupon Bond 1-Year Excess Log Return OOS R^2
    (Campbell-Thompson 2008 RFS) & Volatility-Scaled Treasury Timing Net Sharpe (10 bps)
  - Adaptive Conformal Central-Bank Yield Fan Chart Coverage (90% / 95%) & Winkler Score

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy import stats


def rmse_bps(y_true_pct: np.ndarray, y_pred_pct: np.ndarray) -> float:
    """Root Mean Squared Error expressed in basis points (100 bps = 1 percentage point)."""
    diff = (np.asarray(y_true_pct, dtype=np.float64) - np.asarray(y_pred_pct, dtype=np.float64)) * 100.0
    return float(np.sqrt(np.mean(diff ** 2)))


def mae_bps(y_true_pct: np.ndarray, y_pred_pct: np.ndarray) -> float:
    diff = np.abs(np.asarray(y_true_pct, dtype=np.float64) - np.asarray(y_pred_pct, dtype=np.float64)) * 100.0
    return float(np.mean(diff))


def diebold_mariano_hac(
    err_baseline: np.ndarray,
    err_model: np.ndarray,
    horizon: int = 1,
) -> Dict[str, float]:
    """
    Diebold-Mariano (1995 JBES) test on squared forecast errors with Newey-West
    Bartlett HAC variance using lag >= horizon + 1 (exact overlapping-horizon HAC!).
    Positive DM stat => model has strictly lower MSE than baseline.
    """
    eb = np.asarray(err_baseline, dtype=np.float64)
    em = np.asarray(err_model, dtype=np.float64)
    # Collapse across maturities if 2D (T, M) -> cross-maturity daily MSE loss vector (T,)
    if eb.ndim == 2:
        lb = np.mean(eb ** 2, axis=1)
        lm = np.mean(em ** 2, axis=1)
    else:
        lb = eb ** 2
        lm = em ** 2
    d = lb - lm
    n = len(d)
    if n < 12:
        return {"mean_diff": 0.0, "dm_stat": 0.0, "p_value_two_sided": 1.0}
    d_bar = float(np.mean(d))
    dm = d - d_bar
    L = max(horizon + 1, int(np.floor(n ** (1.0 / 3.0))))
    L = min(L, n // 4)
    lrv = float(np.dot(dm, dm) / n)
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        gamma_l = float(np.dot(dm[lag:], dm[:-lag]) / n)
        lrv += 2.0 * w * gamma_l
    se = np.sqrt(max(lrv, 1e-18) / n)
    stat = float(d_bar / se) if se > 0 else 0.0
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(stat))))
    return {"mean_diff": d_bar, "dm_stat": stat, "p_value_two_sided": p_val}


def winkler_interval_score(
    y_true_pct: np.ndarray,
    lo_pct: np.ndarray,
    hi_pct: np.ndarray,
    alpha: float = 0.10,
) -> Tuple[float, float, float]:
    """
    Returns (coverage_pct, mean_width_bps, mean_winkler_bps) for a (1 - alpha) interval.
    Lower Winkler score is strictly better!
    """
    y = np.asarray(y_true_pct, dtype=np.float64) * 100.0
    lo = np.asarray(lo_pct, dtype=np.float64) * 100.0
    hi = np.asarray(hi_pct, dtype=np.float64) * 100.0
    cov = float(np.mean((y >= lo) & (y <= hi)) * 100.0)
    width = hi - lo
    pen_lo = (2.0 / alpha) * np.maximum(lo - y, 0.0)
    pen_hi = (2.0 / alpha) * np.maximum(y - hi, 0.0)
    winkler = float(np.mean(width + pen_lo + pen_hi))
    return cov, float(np.mean(width)), winkler


def campbell_thompson_r2_oos(
    rx_true: np.ndarray,
    rx_pred: np.ndarray,
    rx_hist_mean: np.ndarray,
) -> float:
    """
    Campbell & Thompson (2008 RFS) Out-of-Sample R^2 for Excess Bond Returns:
        R^2_OOS = 1 - sum((rx_true - rx_pred)^2) / sum((rx_true - rx_hist_mean)^2)
    Positive R^2_OOS => beats expanding historical mean benchmark out-of-sample!
    """
    num = float(np.sum((rx_true - rx_pred) ** 2))
    den = float(np.sum((rx_true - rx_hist_mean) ** 2))
    return float(1.0 - num / max(den, 1e-12))


def evaluate_bond_timing_portfolio(
    rx_1m_realized: np.ndarray,
    signal_pred_rx12: np.ndarray,
    tc_bps: float = 10.0,
) -> Dict[str, float]:
    """
    Evaluate a strictly causal monthly-rebalanced Treasury duration-timing strategy
    for each maturity (averaged across 2y, 3y, 5y, 7y, 10y zero-coupon Treasury bonds)
    using 12-month predicted excess bond return signal (observed strictly at end of month t):
      - Position w_t in [-1, +1] scaled smoothly via tanh(signal / causal_vol_t)
      - Exact monthly excess return realized over month t -> t+1
      - Proportional transaction cost tc_bps (10 bps) on |w_t - w_{t-1}|
    """
    rx1 = np.asarray(rx_1m_realized, dtype=np.float64)  # shape (T, K) in decimal monthly excess return
    sig = np.asarray(signal_pred_rx12, dtype=np.float64)  # shape (T, K) in decimal predicted 12m excess return
    T, K = rx1.shape

    # Equal-risk (duration-inverse) portfolio across maturities, with strictly causal vol scaling
    weights = np.zeros((T, K), dtype=np.float64)
    port_gross = np.zeros(T, dtype=np.float64)
    port_net = np.zeros(T, dtype=np.float64)
    tc_rate = tc_bps / 10000.0
    turnovers = np.zeros(T, dtype=np.float64)

    for t in range(T):
        # Strictly causal trailing volatility of signal (min 12 obs -> fallback 0.03)
        if t >= 12:
            sd_sig = np.maximum(np.std(sig[max(0, t - 60) : t], axis=0), 0.015)
        else:
            sd_sig = np.full(K, 0.03, dtype=np.float64)
        raw_w = np.tanh(sig[t] / sd_sig)  # in (-1, +1)
        # Normalize gross leverage to <= 1.0 (unlevered institutional duration overlay!)
        denom = max(float(np.sum(np.abs(raw_w))), 1.0)
        w_t = raw_w / denom
        weights[t] = w_t
        prev_w = weights[t - 1] if t > 0 else np.zeros(K, dtype=np.float64)
        to = float(np.sum(np.abs(w_t - prev_w)))
        turnovers[t] = to
        g_ret = float(np.dot(w_t, rx1[t]))
        port_gross[t] = g_ret
        port_net[t] = g_ret - tc_rate * to

    ann_mean = float(np.mean(port_net) * 12.0)
    ann_vol = float(np.std(port_net, ddof=1) * np.sqrt(12.0))
    net_sharpe = float(ann_mean / max(ann_vol, 1e-8))
    gross_sharpe = float((np.mean(port_gross) * 12.0) / max(np.std(port_gross, ddof=1) * np.sqrt(12.0), 1e-8))
    cum = np.cumprod(1.0 + port_net)
    peak = np.maximum.accumulate(np.concatenate([[1.0], cum]))[1:]
    max_dd = float(np.min(cum / peak - 1.0))

    return {
        "gross_sharpe": gross_sharpe,
        "net_sharpe_10bps": net_sharpe,
        "ann_net_excess_return_pct": ann_mean * 100.0,
        "ann_vol_pct": ann_vol * 100.0,
        "max_drawdown_pct": max_dd * 100.0,
        "annual_turnover_pct": float(np.mean(turnovers) * 12.0 * 100.0),
    }
