"""
Main Driver for BW-YIELD-PRISM:
Runs all 9 US Treasury yield-curve & bond-return models across 40 years of
official Federal Reserve Board GSW + FRED macro data (1985-11..2025-12;
372 expanding-window OOS months 1995-01..2025-12), executes the OP-16 Hostile
Future-Month Corruption Audit (>= 2015-01), persists compact NPZ replay archive,
and writes verbatim summary JSON.

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

from yield_data import (
    HORIZONS,
    MATURITIES,
    MONETARY_REGIMES,
    load_monthly_yield_macro_panel,
    verify_manifest,
)
from yield_metrics import (
    campbell_thompson_r2_oos,
    diebold_mariano_hac,
    evaluate_bond_timing_portfolio,
    mae_bps,
    rmse_bps,
    winkler_interval_score,
)
from yield_prism_engine import MODEL_NAMES, run_full_yield_benchmark

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = verify_manifest()
    print(f"[BW-YIELD-PRISM] Verified {len(manifest)} SHA-256 pinned official Federal Reserve / FRED files.", flush=True)

    df = load_monthly_yield_macro_panel()
    print(f"[BW-YIELD-PRISM] Loaded monthly panel: {len(df)} months ({df['ym'].iloc[0]}..{df['ym'].iloc[-1]}).", flush=True)

    res = run_full_yield_benchmark(df)
    print(f"[BW-YIELD-PRISM] Completed 9 models x 4 horizons x 9 maturities in {time.perf_counter() - t0:.1f}s.", flush=True)

    # Evaluate Yield Curve Forecasting Metrics by Horizon, Maturity, and Monetary Regime
    horizon_summary: Dict[str, Dict[str, object]] = {}
    dm_summary: Dict[str, Dict[str, object]] = {}
    fan_summary: Dict[str, Dict[str, object]] = {}
    weights_summary: Dict[str, Dict[str, float]] = {}

    for h in HORIZONS:
        hd = res["horizons"][h]
        y_true = hd["y_true"]
        t_yms = hd["target_yms"]
        h_key = f"h{h}"
        horizon_summary[h_key] = {}
        dm_summary[h_key] = {}
        weights_summary[h_key] = hd["prism_mean_weights"]

        err_prism = y_true - hd["preds"]["BW_YIELD_PRISM"]

        for m in MODEL_NAMES:
            yp = hd["preds"][m]
            per_mat_rmse = {f"{mat}y": rmse_bps(y_true[:, j], yp[:, j]) for j, mat in enumerate(MATURITIES)}
            mean_rmse = float(np.mean(list(per_mat_rmse.values())))
            pooled_rmse = rmse_bps(y_true, yp)
            pooled_mae = mae_bps(y_true, yp)

            # Regime breakdown (cross-maturity pooled RMSE bps by target month regime)
            regime_rmse: Dict[str, float] = {}
            for rname, (r0, r1) in MONETARY_REGIMES.items():
                rm = (t_yms >= r0) & (t_yms <= r1)
                if rm.any():
                    regime_rmse[rname] = rmse_bps(y_true[rm], yp[rm])

            horizon_summary[h_key][m] = {
                "n_oos_months": hd["n_oos_months"],
                "mean_rmse_bps": mean_rmse,
                "pooled_rmse_bps": pooled_rmse,
                "pooled_mae_bps": pooled_mae,
                "per_maturity_rmse_bps": per_mat_rmse,
                "regime_rmse_bps": regime_rmse,
            }

            if m != "BW_YIELD_PRISM":
                err_b = y_true - yp
                dm_all = diebold_mariano_hac(err_b, err_prism, horizon=h)
                mat_wins = sum(
                    1
                    for j in range(len(MATURITIES))
                    if rmse_bps(y_true[:, j], hd["preds"]["BW_YIELD_PRISM"][:, j]) < rmse_bps(y_true[:, j], yp[:, j])
                )
                dm_summary[h_key][m] = {
                    "prism_maturity_wins_out_of_9": int(mat_wins),
                    "dm_stat": dm_all["dm_stat"],
                    "p_value_two_sided": dm_all["p_value_two_sided"],
                }

        # Fan chart coverage & Winkler scores (PRISM ACI vs RW Gaussian)
        c90_p, w90_p, wk90_p = winkler_interval_score(y_true, hd["fan_prism"]["lo90"], hd["fan_prism"]["hi90"], alpha=0.10)
        c95_p, w95_p, wk95_p = winkler_interval_score(y_true, hd["fan_prism"]["lo95"], hd["fan_prism"]["hi95"], alpha=0.05)
        c90_r, w90_r, wk90_r = winkler_interval_score(y_true, hd["fan_rw"]["lo90"], hd["fan_rw"]["hi90"], alpha=0.10)
        c95_r, w95_r, wk95_r = winkler_interval_score(y_true, hd["fan_rw"]["lo95"], hd["fan_rw"]["hi95"], alpha=0.05)
        fan_summary[h_key] = {
            "prism_cov90_pct": c90_p,
            "prism_width90_bps": w90_p,
            "prism_winkler90_bps": wk90_p,
            "prism_cov95_pct": c95_p,
            "prism_width95_bps": w95_p,
            "prism_winkler95_bps": wk95_p,
            "rw_cov90_pct": c90_r,
            "rw_width90_bps": w90_r,
            "rw_winkler90_bps": wk90_r,
            "rw_cov95_pct": c95_r,
            "rw_width95_bps": w95_r,
            "rw_winkler95_bps": wk95_r,
        }

    # Aggregate 4-horizon cross-maturity mean RMSE & relative RMSE vs Random Walk
    aggregate_4h: Dict[str, Dict[str, float]] = {}
    rw_4h = float(np.mean([horizon_summary[f"h{h}"]["Random_Walk"]["mean_rmse_bps"] for h in HORIZONS]))
    for m in MODEL_NAMES:
        rmses = [horizon_summary[f"h{h}"][m]["mean_rmse_bps"] for h in HORIZONS]
        rels = [
            horizon_summary[f"h{h}"][m]["mean_rmse_bps"] / horizon_summary[f"h{h}"]["Random_Walk"]["mean_rmse_bps"]
            for h in HORIZONS
        ]
        aggregate_4h[m] = {
            "mean_4h_rmse_bps": float(np.mean(rmses)),
            "mean_4h_rel_rmse_vs_rw": float(np.mean(rels)),
            "h1_rmse_bps": rmses[0],
            "h3_rmse_bps": rmses[1],
            "h6_rmse_bps": rmses[2],
            "h12_rmse_bps": rmses[3],
        }

    # Bond Excess Return Predictability (Cochrane-Piazzesi 2005 + Campbell-Thompson OOS R^2 + 10 bps Net Sharpe)
    br = res["bond_return"]
    rx12_true = br["rx12_true"]
    rx1_real = br["rx1_real"]
    rx12_hm = br["rx12_hist_mean"]
    bond_mats = br["maturities"]
    bond_return_summary: Dict[str, Dict[str, object]] = {}

    for m in MODEL_NAMES:
        rp = br["rx12_preds"][m]
        per_m_r2 = {f"{n}y": campbell_thompson_r2_oos(rx12_true[:, k], rp[:, k], rx12_hm[:, k]) for k, n in enumerate(bond_mats)}
        mean_r2 = float(np.mean(list(per_m_r2.values())))
        pooled_r2 = campbell_thompson_r2_oos(rx12_true, rp, rx12_hm)
        port = evaluate_bond_timing_portfolio(rx1_real, rp, tc_bps=10.0)
        bond_return_summary[m] = {
            "mean_ct_oos_r2": mean_r2,
            "pooled_ct_oos_r2": pooled_r2,
            "per_maturity_oos_r2": per_m_r2,
            **port,
        }

    # OP-16 Hostile Future-Month Corruption Audit (>= 2015-01)
    cutoff_ym = "2015-01"
    print(f"[BW-YIELD-PRISM] Running OP-16 Hostile Future-Month Corruption Audit (>= {cutoff_ym})...", flush=True)
    df_corr = load_monthly_yield_macro_panel(corrupt_after_ym=cutoff_ym)
    res_corr = run_full_yield_benchmark(df_corr)
    max_drift_by_h: Dict[str, float] = {}
    overall_max_drift = 0.0
    total_pre_cutoff_obs = 0
    for h in HORIZONS:
        hd_c = res_corr["horizons"][h]
        hd_o = res["horizons"][h]
        # Only target months strictly < cutoff_ym (and thus origins strictly <= cutoff_ym - h) are unaffected!
        pre_m = hd_o["target_yms"] < cutoff_ym
        total_pre_cutoff_obs += int(np.sum(pre_m)) * len(MATURITIES)
        h_max = 0.0
        for m in MODEL_NAMES:
            d = float(np.max(np.abs(hd_o["preds"][m][pre_m] - hd_c["preds"][m][pre_m])))
            if d > h_max:
                h_max = d
        for fk in ["lo90", "hi90", "lo95", "hi95"]:
            d = float(np.max(np.abs(hd_o["fan_prism"][fk][pre_m] - hd_c["fan_prism"][fk][pre_m])))
            if d > h_max:
                h_max = d
        max_drift_by_h[f"h{h}"] = h_max
        overall_max_drift = max(overall_max_drift, h_max)

    hostile_audit = {
        "cutoff_ym": cutoff_ym,
        "total_pre_cutoff_maturity_months": total_pre_cutoff_obs,
        "max_abs_drift_overall": overall_max_drift,
        "max_abs_drift_by_horizon": max_drift_by_h,
        "exact_zero_invariance_pass": bool(overall_max_drift == 0.0),
    }
    print(f"  OP-16 Hostile Audit: max_drift={overall_max_drift:.6e} across {total_pre_cutoff_obs} maturity-months | PASS={hostile_audit['exact_zero_invariance_pass']}", flush=True)

    # Persist compact NPZ archive for independent OP-16 replay verification
    npz_dict: Dict[str, np.ndarray] = {}
    for h in HORIZONS:
        hd = res["horizons"][h]
        npz_dict[f"h{h}__origin_yms"] = hd["origin_yms"].astype("U7")
        npz_dict[f"h{h}__target_yms"] = hd["target_yms"].astype("U7")
        npz_dict[f"h{h}__y_true"] = hd["y_true"].astype(np.float64)
        for m in MODEL_NAMES:
            npz_dict[f"h{h}__{m}"] = hd["preds"][m].astype(np.float64)
        for fk in ["lo90", "hi90", "lo95", "hi95"]:
            npz_dict[f"h{h}__fan_prism_{fk}"] = hd["fan_prism"][fk].astype(np.float64)
            npz_dict[f"h{h}__fan_rw_{fk}"] = hd["fan_rw"][fk].astype(np.float64)

    npz_dict["br__rx12_true"] = rx12_true.astype(np.float64)
    npz_dict["br__rx1_real"] = rx1_real.astype(np.float64)
    npz_dict["br__rx12_hist_mean"] = rx12_hm.astype(np.float64)
    for m in MODEL_NAMES:
        npz_dict[f"br__pred_{m}"] = br["rx12_preds"][m].astype(np.float64)
    np.savez_compressed(RESULTS_DIR / "yield_oos.npz", **npz_dict)

    summary = {
        "benchmark_name": "BW-YIELD-PRISM",
        "authors": "Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)",
        "license": "CC-BY-4.0",
        "data_files_hashed": len(manifest),
        "sample_start": res["sample_start"],
        "sample_end": res["sample_end"],
        "oos_start": res["oos_start"],
        "n_total_months": res["n_total_months"],
        "maturities_yr": MATURITIES,
        "horizons_months": HORIZONS,
        "aggregate_4h": aggregate_4h,
        "horizon_summary": horizon_summary,
        "diebold_mariano_vs_prism": dm_summary,
        "prism_mean_weights": weights_summary,
        "conformal_fan_charts": fan_summary,
        "bond_excess_return_12m": bond_return_summary,
        "op16_hostile_future_corruption_audit": hostile_audit,
        "total_runtime_sec": float(time.perf_counter() - t0),
    }

    out_json = RESULTS_DIR / "bw_yield_prism_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n================ BW-YIELD-PRISM SUMMARY (40-YR FED GSW, 1995-2025 OOS) ================", flush=True)
    print(f"{'Model':18s} | {'h=1m':7s} | {'h=3m':7s} | {'h=6m':7s} | {'h=12m':7s} | {'Mean4H':7s} | {'RelRW':6s} | {'RxR2':7s} | {'NetSR10':7s}", flush=True)
    for m in MODEL_NAMES:
        a = aggregate_4h[m]
        b = bond_return_summary[m]
        print(
            f"{m:18s} | {a['h1_rmse_bps']:7.2f} | {a['h3_rmse_bps']:7.2f} | {a['h6_rmse_bps']:7.2f} | "
            f"{a['h12_rmse_bps']:7.2f} | {a['mean_4h_rmse_bps']:7.2f} | {a['mean_4h_rel_rmse_vs_rw']:6.4f} | "
            f"{b['mean_ct_oos_r2']:+7.4f} | {b['net_sharpe_10bps']:+7.3f}",
            flush=True,
        )
    print("\n--- CONFORMAL FAN CHARTS (PRISM ACI vs RW GAUSSIAN) ---")
    for h in HORIZONS:
        f = fan_summary[f"h{h}"]
        print(
            f"  h={h:2d}m | PRISM 90%={f['prism_cov90_pct']:5.1f}% (Wink {f['prism_winkler90_bps']:6.1f}) / "
            f"95%={f['prism_cov95_pct']:5.1f}% (Wink {f['prism_winkler95_bps']:6.1f}) | "
            f"RW 90%={f['rw_cov90_pct']:5.1f}% (Wink {f['rw_winkler90_bps']:6.1f}) / "
            f"95%={f['rw_cov95_pct']:5.1f}% (Wink {f['rw_winkler95_bps']:6.1f})"
        )
    print(f"Total runtime: {summary['total_runtime_sec']:.1f}s | Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
