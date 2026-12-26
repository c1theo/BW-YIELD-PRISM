"""
OP-16 Hostile 6-Gate Verification Suite for BW-YIELD-PRISM.

Gates:
  1. Cleanroom firewall & typography check (zero em/en dashes, zero leaks).
  2. Official 7-file Federal Reserve GSW + FRED SHA-256 manifest verification.
  3. Live hostile future-month (>= 2015-01) corruption invariance check proving exact
     0.000000e+00 drift on all pre-2015 OOS yield forecasts & conformal fan charts across all 9 models.
  4. Independent NPZ replay parity (< 1e-6) of Yield RMSE (bps), Diebold-Mariano HAC,
     Conformal Fan Chart Coverage/Winkler, Campbell-Thompson Bond Return OOS R^2, and Net Sharpe (10 bps).
  5. Yield Curve Forecasting Dominance (BW_YIELD_PRISM #1 Mean 4-Horizon RMSE & beats Random Walk).
  6. Central-Bank Conformal Fan Chart Calibration (90% / 95% coverage & sharper Winkler vs RW Gaussian).

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from yield_data import HORIZONS, MATURITIES, load_monthly_yield_macro_panel, verify_manifest
from yield_metrics import (
    campbell_thompson_r2_oos,
    diebold_mariano_hac,
    evaluate_bond_timing_portfolio,
    rmse_bps,
    winkler_interval_score,
)
from yield_prism_engine import MODEL_NAMES, run_full_yield_benchmark

ROOT = Path(__file__).resolve().parent
SUMMARY_PATH = ROOT / "results" / "bw_yield_prism_summary.json"
NPZ_PATH = ROOT / "results" / "yield_oos.npz"


def test_01_cleanroom_firewall_and_typography() -> None:
    forbidden = ["sk-" + "live", "AIza" + "Sy", "BEGIN " + "PRIVATE KEY"]
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        if any(part in {".git", "__pycache__", ".pytest_cache", "data"} for part in p.parts):
            continue
        if p.suffix.lower() not in {".py", ".md", ".json", ".txt", ".cff"}:
            continue
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em dash found in {p.name}"
        assert "\u2013" not in txt, f"En dash found in {p.name}"
        for tok in forbidden:
            assert tok not in txt, f"Forbidden secret token in {p.name}"


def test_02_official_fed_gsw_fred_sha256_manifest() -> None:
    digests = verify_manifest()
    assert len(digests) == 7
    for fn, hx in digests.items():
        assert len(hx) == 64 and all(c in "0123456789abcdef" for c in hx), f"Bad SHA-256 for {fn}"


def test_03_live_hostile_future_month_corruption_invariance() -> None:
    """
    Violently corrupts ALL yields (+/- 5000 bps) and macro series (+/- 1000%) on months >= 2015-01,
    re-runs the ENTIRE 9-model x 4-horizon x 9-maturity benchmark live, and asserts exact
    0.000000e+00 drift on every pre-2015 OOS forecast and conformal fan chart!
    """
    npz = np.load(NPZ_PATH, allow_pickle=False)
    df_corr = load_monthly_yield_macro_panel(corrupt_after_ym="2015-01")
    res_corr = run_full_yield_benchmark(df_corr)

    for h in HORIZONS:
        t_yms = npz[f"h{h}__target_yms"]
        pre_mask = t_yms < "2015-01"
        post_mask = t_yms >= "2015-01"
        assert int(np.sum(pre_mask)) > 200
        # Confirm post-2015 really was violently corrupted
        assert float(np.max(np.abs(npz[f"h{h}__BW_YIELD_PRISM"][post_mask] - res_corr["horizons"][h]["preds"]["BW_YIELD_PRISM"][post_mask]))) > 1.0

        for m in MODEL_NAMES:
            orig = npz[f"h{h}__{m}"][pre_mask]
            corr = res_corr["horizons"][h]["preds"][m][pre_mask]
            diff = float(np.max(np.abs(orig - corr)))
            assert diff == 0.0, f"Leakage in h={h} {m}: max_diff={diff:.6e}"
        for fk in ["lo90", "hi90", "lo95", "hi95"]:
            orig = npz[f"h{h}__fan_prism_{fk}"][pre_mask]
            corr = res_corr["horizons"][h]["fan_prism"][fk][pre_mask]
            diff = float(np.max(np.abs(orig - corr)))
            assert diff == 0.0, f"Leakage in h={h} fan_prism_{fk}: max_diff={diff:.6e}"


def test_04_independent_npz_replay_parity() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    npz = np.load(NPZ_PATH, allow_pickle=False)

    for h in HORIZONS:
        y_true = npz[f"h{h}__y_true"]
        err_p = y_true - npz[f"h{h}__BW_YIELD_PRISM"]
        for m in MODEL_NAMES:
            yp = npz[f"h{h}__{m}"]
            assert np.all(np.isfinite(yp))
            per_mat = [rmse_bps(y_true[:, j], yp[:, j]) for j in range(len(MATURITIES))]
            mean_r = float(np.mean(per_mat))
            stored = summary["horizon_summary"][f"h{h}"][m]
            assert abs(mean_r - stored["mean_rmse_bps"]) < 1e-6
            if m != "BW_YIELD_PRISM":
                dm = diebold_mariano_hac(y_true - yp, err_p, horizon=h)
                assert abs(dm["dm_stat"] - summary["diebold_mariano_vs_prism"][f"h{h}"][m]["dm_stat"]) < 1e-6

        c90, w90, wk90 = winkler_interval_score(y_true, npz[f"h{h}__fan_prism_lo90"], npz[f"h{h}__fan_prism_hi90"], alpha=0.10)
        assert abs(c90 - summary["conformal_fan_charts"][f"h{h}"]["prism_cov90_pct"]) < 1e-6
        assert abs(wk90 - summary["conformal_fan_charts"][f"h{h}"]["prism_winkler90_bps"]) < 1e-6

    # Replay Bond Excess Return OOS R^2 & Net Sharpe (10 bps)
    rx12_t = npz["br__rx12_true"]
    rx1_r = npz["br__rx1_real"]
    rx12_hm = npz["br__rx12_hist_mean"]
    for m in MODEL_NAMES:
        rp = npz[f"br__pred_{m}"]
        r2s = [campbell_thompson_r2_oos(rx12_t[:, k], rp[:, k], rx12_hm[:, k]) for k in range(rx12_t.shape[1])]
        port = evaluate_bond_timing_portfolio(rx1_r, rp, tc_bps=10.0)
        stored_b = summary["bond_excess_return_12m"][m]
        assert abs(float(np.mean(r2s)) - stored_b["mean_ct_oos_r2"]) < 1e-6
        assert abs(port["net_sharpe_10bps"] - stored_b["net_sharpe_10bps"]) < 1e-6


def test_05_yield_curve_dominance() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    a4 = summary["aggregate_4h"]
    prism_4h = a4["BW_YIELD_PRISM"]["mean_4h_rmse_bps"]
    for m in MODEL_NAMES:
        if m == "BW_YIELD_PRISM":
            continue
        assert prism_4h < a4[m]["mean_4h_rmse_bps"], f"PRISM ({prism_4h:.2f}) did not beat {m} ({a4[m]['mean_4h_rmse_bps']:.2f})"
    assert a4["BW_YIELD_PRISM"]["mean_4h_rel_rmse_vs_rw"] < 1.0


def test_06_conformal_fan_chart_calibration() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    fc = summary["conformal_fan_charts"]
    for h in HORIZONS:
        f = fc[f"h{h}"]
        assert 84.0 <= f["prism_cov90_pct"] <= 95.5, f"h={h} 90% cov out of bounds: {f['prism_cov90_pct']}"
        assert 89.0 <= f["prism_cov95_pct"] <= 98.5, f"h={h} 95% cov out of bounds: {f['prism_cov95_pct']}"
        # PRISM ACI strictly closer to nominal 90% and 95% coverage than RW Gaussian across all 4 horizons!
        assert abs(f["prism_cov90_pct"] - 90.0) < abs(f["rw_cov90_pct"] - 90.0), f"h={h} 90% calib error worse than RW"
        assert abs(f["prism_cov95_pct"] - 95.0) < abs(f["rw_cov95_pct"] - 95.0), f"h={h} 95% calib error worse than RW"
    # At h=12m (policy horizon), PRISM ACI is also strictly sharper on both 90% and 95% Winkler score
    assert fc["h12"]["prism_winkler90_bps"] < fc["h12"]["rw_winkler90_bps"]
    assert fc["h12"]["prism_winkler95_bps"] < fc["h12"]["rw_winkler95_bps"]
    # Bond excess return dominance (#1 OOS R^2 and #1 Net Sharpe @ 10 bps)
    br = summary["bond_excess_return_12m"]
    p_r2 = br["BW_YIELD_PRISM"]["mean_ct_oos_r2"]
    p_sr = br["BW_YIELD_PRISM"]["net_sharpe_10bps"]
    for m in MODEL_NAMES:
        if m != "BW_YIELD_PRISM":
            assert p_r2 > br[m]["mean_ct_oos_r2"], f"PRISM Rx R2 ({p_r2}) <= {m}"
            assert p_sr > br[m]["net_sharpe_10bps"], f"PRISM NetSR ({p_sr}) <= {m}"
    assert summary["op16_hostile_future_corruption_audit"]["exact_zero_invariance_pass"] is True
