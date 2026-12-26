"""
Generate Publication-Quality 300-DPI 4-Panel US Treasury Yield Curve,
Bond Return Predictability & Central-Bank Conformal Fan Chart Dashboard
for BW-YIELD-PRISM (40-Year Official Federal Reserve GSW 1985-2025).

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
SUMMARY_PATH = RESULTS_DIR / "bw_yield_prism_summary.json"
NPZ_PATH = RESULTS_DIR / "yield_oos.npz"
OUT_PNG = RESULTS_DIR / "bw_yield_prism_dashboard.png"


def main() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    npz = np.load(NPZ_PATH, allow_pickle=False)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.4,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.8,
        "grid.color": "#CBD5E1",
        "grid.linestyle": "--",
        "grid.linewidth": 0.5,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.9), dpi=300)
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel A: Cross-Maturity Mean RMSE (bps) across Horizons h=1,3,6,12m
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    horizons = [1, 3, 6, 12]
    x = np.arange(len(horizons))
    comp_a = [
        ("Random_Walk", "Random Walk", "#64748B"),
        ("DNS_AR1", "Diebold-Li DNS-AR(1)", "#D97706"),
        ("DNS_VAR1", "Diebold-Li DNS-VAR(1)", "#B45309"),
        ("LightGBM_Yield", "LightGBM", "#0F766E"),
        ("BW_YIELD_PRISM", "BW-YIELD-PRISM", "#1D4ED8"),
    ]
    w = 0.16
    for i, (m, lbl, col) in enumerate(comp_a):
        vals = [summary["horizon_summary"][f"h{h}"][m]["mean_rmse_bps"] for h in horizons]
        off = (i - (len(comp_a) - 1) / 2.0) * w
        bars = ax.bar(x + off, vals, width=w * 0.92, label=lbl, color=col, edgecolor="#1E293B", linewidth=0.45)
        if m == "BW_YIELD_PRISM":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2.0, v + 1.8, f"{v:.1f}", ha="center", va="bottom",
                        fontsize=7.0, fontweight="bold", color="#1E3A8A")
    ax.set_xticks(x)
    ax.set_xticklabels(["h = 1m", "h = 3m", "h = 6m", "h = 12m"], fontsize=8.4)
    ax.set_ylabel("Cross-Maturity Mean RMSE (bps, Lower = Better)")
    ax.set_title("A. Out-of-Sample Yield Curve Accuracy (9 Maturities, 1995-2025)")
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.2, loc="upper left")
    ax.grid(axis="y", alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ------------------------------------------------------------------
    # Panel B: Term-Structure RMSE Profile across All 9 Maturities (h = 12m)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    mats = summary["maturities_yr"]
    xi = np.arange(len(mats))
    lines_b = [
        ("BW_YIELD_PRISM", "BW-YIELD-PRISM", "#1D4ED8", "-", 2.2, "o"),
        ("Random_Walk", "Random Walk", "#475569", "--", 1.5, "s"),
        ("DNS_AR1", "Diebold-Li DNS-AR(1)", "#D97706", "-.", 1.5, "^"),
        ("CatBoost_Yield", "CatBoost", "#0F766E", ":", 1.6, "D"),
        ("Cochrane_Piazzesi", "Cochrane-Piazzesi", "#DC2626", ":", 1.3, "v"),
    ]
    for m, lbl, col, ls, lw, mk in lines_b:
        pm = summary["horizon_summary"]["h12"][m]["per_maturity_rmse_bps"]
        yvals = [pm[f"{mat}y"] for mat in mats]
        ax.plot(xi, yvals, color=col, linestyle=ls, linewidth=lw, marker=mk, markersize=4.5, label=lbl)
    ax.set_xticks(xi)
    ax.set_xticklabels([f"{m}y" for m in mats], fontsize=8.0)
    ax.set_xlabel("US Treasury Zero-Coupon Maturity (GSW SVENY)")
    ax.set_ylabel("12-Month-Ahead OOS RMSE (bps)")
    ax.set_title("B. Term-Structure Accuracy Across All 9 Maturities (h = 12 Months)")
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.2, loc="upper right")
    ax.grid(True, alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ------------------------------------------------------------------
    # Panel C: 10-Year Treasury Yield & Adaptive Conformal Fan Chart (2005-2025, h=6m)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    yms = npz["h6__target_yms"]
    mask_c = yms >= "2005-01"
    d_c = yms[mask_c]
    # Maturity index 5 == 10y (MATURITIES = [1,2,3,5,7,10,15,20,30])
    yt = npz["h6__y_true"][mask_c, 5]
    yp = npz["h6__BW_YIELD_PRISM"][mask_c, 5]
    lo90 = npz["h6__fan_prism_lo90"][mask_c, 5]
    hi90 = npz["h6__fan_prism_hi90"][mask_c, 5]
    lo95 = npz["h6__fan_prism_lo95"][mask_c, 5]
    hi95 = npz["h6__fan_prism_hi95"][mask_c, 5]
    xc = np.arange(len(d_c))

    ax.fill_between(xc, lo95, hi95, color="#BFDBFE", alpha=0.45, label="95% Conformal Fan Chart")
    ax.fill_between(xc, lo90, hi90, color="#60A5FA", alpha=0.45, label="90% Conformal Fan Chart")
    ax.plot(xc, yp, color="#1D4ED8", linewidth=1.3, label="BW-YIELD-PRISM 6m Forecast")
    ax.plot(xc, yt, color="#0F172A", linewidth=1.4, label="Realized 10Y Treasury Yield")

    tick_idx = np.linspace(0, len(d_c) - 1, 6, dtype=int)
    ax.set_xticks(tick_idx)
    ax.set_xticklabels([d_c[i][:4] for i in tick_idx], fontsize=8.0)
    ax.set_ylabel("10-Year US Treasury Yield (%)")
    f6 = summary["conformal_fan_charts"]["h6"]
    ax.set_title(f"C. 10Y Treasury 6m Conformal Fan Chart (Cov: {f6['prism_cov90_pct']:.1f}%/90%, {f6['prism_cov95_pct']:.1f}%/95%)")
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.0, loc="upper right")
    ax.grid(True, alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ------------------------------------------------------------------
    # Panel D: Excess Bond Return Economic Value (Net Sharpe @ 10 bps & CT OOS R^2)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    br = summary["bond_excess_return_12m"]
    order_d = sorted(br.keys(), key=lambda m: br[m]["net_sharpe_10bps"])
    short_d = {
        "Random_Walk": "Random Walk",
        "AR_1": "AR(1)",
        "VAR_1": "VAR(1)",
        "DNS_AR1": "DNS-AR(1)",
        "DNS_VAR1": "DNS-VAR(1)",
        "Cochrane_Piazzesi": "Cochrane-Piazzesi",
        "LightGBM_Yield": "LightGBM",
        "CatBoost_Yield": "CatBoost",
        "BW_YIELD_PRISM": "BW-YIELD-PRISM",
    }
    srs = [br[m]["net_sharpe_10bps"] for m in order_d]
    r2s = [br[m]["mean_ct_oos_r2"] * 100.0 for m in order_d]
    cols_d = ["#1D4ED8" if m == "BW_YIELD_PRISM" else ("#0F766E" if "Yield" in m else ("#D97706" if "DNS" in m or "Cochrane" in m else "#94A3B8")) for m in order_d]

    yp_d = np.arange(len(order_d))
    bars_d = ax.barh(yp_d, srs, color=cols_d, height=0.64, edgecolor="#1E293B", linewidth=0.5)
    ax.set_yticks(yp_d)
    ax.set_yticklabels([short_d[m] for m in order_d], fontsize=8.0)
    ax.axvline(0.0, color="#334155", linewidth=0.8)
    span = max(max(srs) - min(min(srs), 0.0), 0.5)
    for idx, (bar, sr, r2) in enumerate(zip(bars_d, srs, r2s)):
        is_p = order_d[idx] == "BW_YIELD_PRISM"
        xpos = max(sr, 0.0) + span * 0.025
        ax.text(
            xpos,
            bar.get_y() + bar.get_height() / 2.0,
            f"SR {sr:+.2f} (R2 {r2:+.1f}%)",
            va="center",
            ha="left",
            fontsize=7.1,
            fontweight="bold" if is_p else "normal",
            color="#1E3A8A" if is_p else "#334155",
        )
    ax.set_xlim(min(min(srs) - 0.12, -0.05), max(srs) + span * 0.58)
    ax.set_xlabel("Annualized Net Sharpe Ratio (10 bps TC, 2y-10y Treasury Timing)")
    ax.set_title("D. Bond Excess Return Economic Value (1995-2025 OOS, 10 bps TC)")
    ax.grid(axis="x", alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    audit = summary["op16_hostile_future_corruption_audit"]
    a4 = summary["aggregate_4h"]["BW_YIELD_PRISM"]
    fig.suptitle(
        "BW-YIELD-PRISM: 40-Year Official Federal Reserve GSW US Treasury Yield Curve & Bond Return Benchmark (Deen Aslam, Theo Coleman)",
        fontsize=10.6,
        fontweight="bold",
        color="#0F172A",
        y=0.985,
    )
    fig.text(
        0.5,
        0.008,
        f"OP-16 Verified: 7 SHA-256 Official Fed/FRED Series (1985-2025) | 372 OOS Months (1995-2025) | Hostile Future-Month (>=2015) Drift = {audit['max_abs_drift_overall']:.2e} | "
        f"4H Mean RMSE = {a4['mean_4h_rmse_bps']:.2f} bps ({a4['mean_4h_rel_rmse_vs_rw']:.3f}x RW) | USD 0.00 Cloud Spend",
        ha="center",
        fontsize=7.6,
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )

    plt.tight_layout(rect=[0.0, 0.032, 1.0, 0.958])
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"Saved 300-DPI dashboard: {OUT_PNG} ({OUT_PNG.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
