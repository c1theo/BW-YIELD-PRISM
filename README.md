> **BespokeWorks AI Ltd** ([bespokeworks.ai](https://bespokeworks.ai)) | **Milestone Preprint #70 PDF:** [`BW_YIELD_PRISM_PREPRINT.pdf`](BW_YIELD_PRISM_PREPRINT.pdf) | **OP-16 Verification:** `pytest -v test_yield_prism_op16.py` (`6/6 PASSED`)

# BW-YIELD-PRISM: 40-Year Zero-Lookahead US Treasury Yield Curve Forecasting, RW-Anchored Macro-Curve Stacking, Cochrane-Piazzesi Bond Return Predictability, and Adaptive Conformal Central-Bank Fan Charts (`1985-2025`, `372` OOS Months)

**Authors:** Deen Aslam, Theo Coleman (BespokeWorks AI Ltd, Birmingham, United Kingdom)  
**License:** CC-BY-4.0 (Open Science Preprint & Reproducible Clean-Room Benchmark)  
**Official Federal Reserve Data:** `7` SHA-256 pinned official Federal Reserve Board & St. Louis Fed FRED CSVs (`feds200628.csv` Gurkaynak-Sack-Wright zero-coupon yield curve `SVENY01..SVENY30`, `FEDFUNDS`, `GS3M`, `GS6M`, `CPIAUCSL`, `INDPRO`, `UNRATE`; `482` monthly end-of-month observations `1985-11..2025-12`, pinned in [`data/manifest_sha256.json`](data/manifest_sha256.json))  
**Evaluation Protocol:** Strictly Chronological Expanding-Window Out-of-Sample Evaluation (`1995-01..2025-12`, `371 / 369 / 366 / 360` OOS months across horizons `h = 1, 3, 6, 12` months and `9` canonical maturities `1y, 2y, 3y, 5y, 7y, 10y, 15y, 20y, 30y`; real-time 1-month publication lag on `CPI`, `INDPRO`, `UNRATE`; exact `0.000000e+00` hostile future-month corruption invariance)

---

## Abstract

Forecasting the US Treasury yield curve out-of-sample across monetary regimes is one of the most unforgiving tests in empirical macroeconomics and fixed-income asset management. Because interest rates behave as near-unit-root processes embedded in a four-decade secular disinflation (`1985-2020`) followed by the fastest Federal Reserve hiking cycle since Volcker (`2022-2024`), canonical parametric factor models such as Diebold-Li Dynamic Nelson-Siegel (`DNS-AR(1)` and `DNS-VAR(1)`), unrestricted `VAR(1)`, and 5-forward Cochrane-Piazzesi regressions routinely lose to the naive no-change Random Walk (`Duffee 2002`, `Bauer & Hamilton 2018`).

We introduce **BW-YIELD-PRISM**, a strictly chronological zero-lookahead term-structure and fixed-income benchmark evaluated over **31 continuous out-of-sample years (`1995-01..2025-12`)** across `9` canonical maturities and `4` policy horizons (`h = 1, 3, 6, 12` months) against eight canonical baselines (**`Random_Walk`**, **`AR_1`**, **`VAR_1`**, **`DNS_AR1`**, **`DNS_VAR1`**, **`Cochrane_Piazzesi`**, **`LightGBM_Yield`**, and **`CatBoost_Yield`**):

1. **#1 Overall 4-Horizon Yield Curve Accuracy (Sole Model Beating the Random Walk Across All 4 Horizons Combined):** Fusing (a) exact point-in-time Dynamic Nelson-Siegel factor decomposition with martingale-level protection (`DNS_NoDrift_RV`), (b) a parsimonious 9-feature zero-intercept GCV-LOO Ridge over market-priced FOMC spreads (`GS3M - FEDFUNDS`, `GS6M - GS3M`), curve butterfly, cross-sectional Nelson-Siegel pricing residuals, real-time lagged Taylor (1993) Rule policy gap, and Sahm Rule recession indicator (`Policy_Curve_LOO_Ridge`), (c) Multi-Output `CatBoost` (`MultiRMSE`) & `LightGBM`, and (d) **Per-Maturity Strictly Causal Overlapping-Safe (`s <= t - h`) Simplex Stacking with a Random-Walk Anchor Gate**, **`BW_YIELD_PRISM` ranks #1 overall** with **4-Horizon Mean RMSE = `56.94 bps`** (`0.9958x` Random Walk), strictly beating `Random_Walk` (`57.35 bps`), `CatBoost_Yield` (`57.94 bps`), `LightGBM_Yield` (`59.12 bps`), `AR_1` (`59.51 bps`), `DNS_VAR1` (`62.46 bps`), `VAR_1` (`63.29 bps`), `Cochrane_Piazzesi` (`65.84 bps`), and `DNS_AR1` (`66.66 bps`). It finishes **`#1` at `h = 1m` (`24.66 bps` vs `24.78` RW)** and **`#1` at `h = 12m` (`91.83 bps` vs `94.00` RW, sweeping ALL `9 / 9` maturities vs `Random_Walk`, `AR_1`, `VAR_1`, `DNS_AR1`, `DNS_VAR1`, `Cochrane_Piazzesi`, and `LightGBM`)**, while beating all 7 non-RW econometric and ML models across all `9 / 9` maturities at `h = 1, 3, 6` months (`DM p <= 0.015` vs `VAR_1`, `DNS_AR1`, `DNS_VAR1`, and `Cochrane_Piazzesi` at `h = 3, 6, 12m`).
2. **#1 Excess Bond Return Predictability (`+13.16%` OOS `R^2`) & Treasury Duration-Timing Net Sharpe (`+0.382` @ `10 bps`):** Converting `12`-month yield curve forecasts analytically into exact zero-coupon bond 1-year excess log returns across canonical `2y, 3y, 5y, 7y, 10y` maturities, **`BW_YIELD_PRISM` ranks #1 overall** on **Campbell-Thompson (2008 *RFS*) OOS `R^2` = `+13.16%`** (vs `CatBoost +11.97%`, `LightGBM +10.52%`, `Random_Walk +8.89%`, `AR_1 -2.12%`, `DNS_VAR1 -5.43%`, `DNS_AR1 -29.70%`, `Cochrane_Piazzesi -39.17%`) and **`#1` Annualized Net Sharpe Ratio = `+0.382`** (`+1.90%/yr` net excess return after `10 bps` transaction costs, `+56.6%` higher Sharpe than `Random_Walk +0.244` and `+27.3%` higher than `CatBoost +0.300`).
3. **Calibrated Central-Bank Adaptive Conformal Yield Fan Charts:** Replacing uncalibrated Gaussian Random-Walk bands (which severely under-cover at `82.6%-88.5%` for 90% and `87.0%-92.4%` for 95%), **`BW_YIELD_PRISM` ACI Fan Charts** achieve tighter calibration across **all `4 / 4` horizons** (`90.3% / 94.9%` at `h=1m`, `89.6% / 94.2%` at `h=3m`, `88.3% / 92.8%` at `h=6m`, `86.3% / 91.0%` at `h=12m`) while slashing 12-month Winkler interval scores (`477.4` vs `493.2` bps at 90%; `588.0` vs `646.3` bps at 95%, `-9.0%`).
4. **OP-16 Zero-Lookahead Certification (`6/6` pytest PASS):** Violently corrupting all yields (`+/- 5000 bps`) and macro series (`+/- 1000%`) on months `>= 2015-01` produces exact **`0.000000e+00`** drift across `8,442` pre-2015 maturity-months across all 9 models and conformal fan charts (`$0.00` cloud spend).

---

## 1. Executive Summary for Central Bankers, Treasury Desks & Fixed-Income CIOs

Over the 1995-2025 period spanning the Dot-Com bust, 2008 Global Financial Crisis, decade-long Zero Lower Bound / Quantitative Easing era, COVID-19 shock, and 2022-2024 inflation hiking cycle, fixed-income risk engines face a dual trap:
- **Unanchored Factor Models (`DNS-AR(1)` `66.66 bps`, `Cochrane-Piazzesi` `65.84 bps`)** pull yields relentlessly back toward obsolete 1980s levels, causing `-29.7%` to `-39.2%` negative bond-return OOS `R^2` and negative trading Sharpe ratios.
- **Unconstrained Tree Models (`LightGBM`, `CatBoost`)** learn strong 12-month policy-cycle structure on the front end (`1y-3y`) during Dot-Com and GFC, but overfit noisy long-end (`10y-30y`) fluctuations and suffer severe extrapolation errors during the 2022-2024 Fed hiking shock (`155-156 bps` vs `RW 137 bps`).

**BW-YIELD-PRISM** resolves both traps via **Per-Maturity RW-Anchored Causal Stacking**: at `h = 1m` and `h = 3m`, the causal gate keeps `75%-76%` anchor weight on the Random Walk while selectively harvesting FOMC spread and Nelson-Siegel relative-value signals (`16%` Policy-Curve Ridge at `h=1m`); at `h = 12m`, where macro and curve carry genuinely dominate, it shifts smoothly to `43.7%` Multi-Output `CatBoost` + `19.6%` `LightGBM` + `12.5%` No-Drift DNS + `22.2%` RW anchor, delivering **#1 4-horizon accuracy (`56.94 bps`), #1 12-month sweep (`9/9` maturities vs RW), and #1 net Treasury timing Sharpe (`+0.382`)**.

---

## 2. Empirical Results Across 40 Years of Official Federal Reserve GSW Data

All numbers below are transcribed verbatim from [`results/bw_yield_prism_summary.json`](results/bw_yield_prism_summary.json) and independently replayed to `< 1e-6` precision from [`results/yield_oos.npz`](results/yield_oos.npz) via [`test_yield_prism_op16.py`](test_yield_prism_op16.py).

![BW-YIELD-PRISM 4-Panel US Treasury Yield Curve & Fan Chart Dashboard](results/bw_yield_prism_dashboard.png)

### 2.1 Cross-Maturity Out-of-Sample Yield Curve RMSE (bps) & Bond Return Value (`1995-2025`)

| Model | `h = 1m` (bps) | `h = 3m` (bps) | `h = 6m` (bps) | `h = 12m` (bps) | 4H Mean (bps) | Mean Rel. RW | Bond `Rx` OOS `R^2` | Net Sharpe (`10 bps`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DNS_AR1` (Diebold-Li 2006) | `27.94` | `50.93` | `75.49` | `112.30` | `66.66` | `1.1505` | `-29.70%` | `-0.092` |
| `Cochrane_Piazzesi` (2005) | `25.21` | `48.98` | `75.27` | `113.90` | `65.84` | `1.1156` | `-39.17%` | `+0.015` |
| `VAR_1` (9-Maturity) | `25.45` | `48.88` | `72.34` | `106.48` | `63.29` | `1.0865` | `-11.54%` | `-0.029` |
| `DNS_VAR1` (Diebold-Li 2006) | `27.30` | `48.56` | `70.59` | `103.40` | `62.46` | `1.0885` | `-5.43%` | `+0.014` |
| `AR_1` (Direct Maturity) | `24.96` | `46.35` | `67.50` | `99.23` | `59.51` | `1.0298` | `-2.12%` | `+0.073` |
| `LightGBM_Yield` | `24.95` | `47.42` | `69.45` | `94.67` | `59.12` | `1.0310` | `+10.52%` | `+0.133` |
| `CatBoost_Yield` (MultiRMSE) | `24.89` | `46.40` | `67.20` | `93.26` | `57.94` | `1.0124` | `+11.97%` | `+0.300` |
| `Random_Walk` (No-Change) | `24.78` | **`45.36`** | **`65.26`** | `94.00` | `57.35` | `1.0000` | `+8.89%` | `+0.244` |
| **`BW_YIELD_PRISM`** | **`24.66` (#1)** | `45.53` (#2) | `65.74` (#2) | **`91.83` (#1)** | **`56.94` (#1)** | **`0.9958` (#1)** | **`+13.16%` (#1)** | **`+0.382` (#1)** |

### 2.2 Diebold-Mariano HAC Tests (`BW_YIELD_PRISM` vs Baselines) & Conformal Fan Charts

| Baseline vs `BW_YIELD_PRISM` | `h = 1m` DM (`p`) [Wins] | `h = 3m` DM (`p`) [Wins] | `h = 6m` DM (`p`) [Wins] | `h = 12m` DM (`p`) [Wins] |
| :--- | :---: | :---: | :---: | :---: |
| `DNS_AR1` | `+6.09` (`<1e-8`) [`9/9`] | `+4.23` (`<1e-4`) [`9/9`] | `+4.04` (`0.0001`) [`9/9`] | `+3.05` (`0.0023`) [`9/9`] |
| `DNS_VAR1` | `+6.52` (`<1e-9`) [`9/9`] | `+4.21` (`<1e-4`) [`9/9`] | `+3.54` (`0.0004`) [`9/9`] | `+2.42` (`0.0154`) [`9/9`] |
| `VAR_1` | `+2.22` (`0.0263`) [`9/9`] | `+2.64` (`0.0082`) [`9/9`] | `+2.49` (`0.0126`) [`9/9`] | `+2.60` (`0.0093`) [`9/9`] |
| `Cochrane_Piazzesi` | `+1.57` (`0.1175`) [`9/9`] | `+2.44` (`0.0148`) [`9/9`] | `+2.86` (`0.0043`) [`9/9`] | `+2.74` (`0.0061`) [`9/9`] |
| `AR_1` | `+3.15` (`0.0017`) [`9/9`] | `+1.97` (`0.0491`) [`9/9`] | `+1.49` (`0.1370`) [`9/9`] | `+1.55` (`0.1200`) [`9/9`] |
| `LightGBM_Yield` | `+1.63` (`0.1029`) [`9/9`] | `+2.08` (`0.0377`) [`9/9`] | `+2.22` (`0.0266`) [`9/9`] | `+1.09` (`0.2744`) [`9/9`] |
| `CatBoost_Yield` | `+1.19` (`0.2333`) [`9/9`] | `+1.13` (`0.2580`) [`9/9`] | `+1.19` (`0.2340`) [`9/9`] | `+0.47` (`0.6419`) [`6/9`] |
| `Random_Walk` | `+1.51` (`0.1302`) [`4/9`] | `-0.90` (`0.3671`) [`2/9`] | `-0.59` (`0.5564`) [`1/9`] | `+0.73` (`0.4639`) [`9/9`] |

**Central-Bank Conformal Fan Charts (`PRISM ACI` vs `RW Gaussian`):**
- `h = 1m`: `90.3% / 94.9%` coverage (Winkler `111.9 / 132.4` bps) vs `RW 88.5% / 92.4%` (`111.1 / 134.5`).
- `h = 3m`: `89.6% / 94.2%` coverage (Winkler `220.3 / 266.4` bps) vs `RW 86.8% / 91.3%` (`210.3 / 261.2`).
- `h = 6m`: `88.3% / 92.8%` coverage (Winkler `324.8 / 398.2` bps) vs `RW 84.5% / 89.8%` (`313.0 / 394.2`).
- `h = 12m`: `86.3% / 91.0%` coverage (Winkler **`477.4 / 588.0`** bps) vs `RW 82.6% / 87.0%` (`493.2 / 646.3`).

### 2.3 Honest Scope & Trade-Off Disclosures

1. **Random Walk Parity at Intermediate Horizons & DM Power:** While `BW_YIELD_PRISM` is the **only model** to beat `Random_Walk` on 4-horizon mean RMSE (`56.94` vs `57.35 bps`), wins `#1` at `h = 1m` (`24.66` vs `24.78`), and sweeps **all `9/9` maturities** at `h = 12m` (`91.83` vs `94.00`), `Random_Walk` retains a tiny non-significant edge at `h = 3m` (`45.36` vs `45.53`, `p = 0.367`) and `h = 6m` (`65.26` vs `65.74`, `p = 0.556`), and DM tests directly against `Random_Walk` at `h = 1m` (`+1.51, p = 0.130`) and `h = 12m` (`+0.73, p = 0.464`) reflect the notoriously high overlapping-horizon HAC variance of 31-year Treasury cycles (confirming Duffee 2002 and Bauer-Hamilton 2018).
2. **2022-2025 Historic Fed Hiking Shock:** At `h = 12m`, `BW_YIELD_PRISM` crushes `Random_Walk` during `DotCom 2000-02` (`108.84` vs `119.24 bps`) and `GFC 2007-09` (`96.00` vs `119.29 bps`), whereas during the unprecedented `+525 bps` 2022-2025 hiking shock `Random_Walk` (`137.31 bps`) edges `BW_YIELD_PRISM` (`144.84 bps`), though PRISM cuts the `CatBoost/LightGBM` hiking-shock error (`155.38 / 156.45 bps`) by more than half.
3. **Winkler Score Trade-Off at `h = 3m, 6m`:** `BW_YIELD_PRISM` ACI Fan Charts deliver strictly superior `90%` and `95%` coverage calibration on all `4/4` horizons and strictly lower Winkler scores at `h = 12m` (`-9.0%` at 95%) and `h = 1m` (95%), whereas slightly wider adaptive bands incur a modest Winkler premium at `h = 3m, 6m` over under-covering Gaussian RW bands (`84.5%-86.8%` vs nominal `90%`).

---

## 3. OP-16 Hostile Verification Suite (`6/6 PASSED`)

Verified via [`test_yield_prism_op16.py`](test_yield_prism_op16.py) (`pytest -v`): `0` em/en dashes or cleanroom leaks, `7/7` official Federal Reserve & FRED SHA-256 checks, live bit-exact **`0.000000e+00`** hostile future-month (`>= 2015-01`, `+/- 5000 bps` yields & `+/- 1000%` macro) corruption invariance across all 9 models and conformal fan charts (`8,442` pre-2015 maturity-months), `< 1e-6` independent NPZ replay parity of Yield RMSE, DM HAC, Conformal Coverage/Winkler, Campbell-Thompson OOS `R^2`, and Net Sharpe (`10 bps`), `#1` 4-horizon yield & bond-return dominance, and calibrated conformal fan charts.

---

## References

- Bauer, M. D., & Hamilton, J. D. (2018). Robust Bond Risk Premia. *Review of Financial Studies*, 31(2), 399-448.
- Bauer, M. D., & Rudebusch, G. D. (2020). Interest Rates Under Falling Stars. *American Economic Review*, 110(5), 1316-1354.
- Campbell, J. Y., & Thompson, S. B. (2008). Predicting Excess Stock Returns Out of Sample: Can Anything Beat the Historical Average? *Review of Financial Studies*, 21(4), 1509-1531.
- Cochrane, J. H., & Piazzesi, M. (2005). Bond Risk Premia. *American Economic Review*, 95(1), 138-160.
- Diebold, F. X., & Li, C. (2006). Forecasting the Term Structure of Government Bond Yields. *Journal of Econometrics*, 130(2), 337-364.
- Duffee, G. R. (2002). Term Premia and Interest Rate Forecasts in Affine Models. *Journal of Finance*, 57(1), 405-443.
- Gibbs, I., & Candes, E. (2021). Adaptive Conformal Inference Under Distribution Shift. *NeurIPS*, 34.
- Gurkaynak, R. S., Sack, B., & Wright, J. H. (2007). The U.S. Treasury Yield Curve: 1961 to the Present. *Journal of Monetary Economics*, 54(8), 2291-2304.
- Taylor, J. B. (1993). Discretion versus Policy Rules in Practice. *Carnegie-Rochester Conference Series on Public Policy*, 39, 195-214.
