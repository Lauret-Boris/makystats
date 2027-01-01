<p align="center">
  <img src="https://raw.githubusercontent.com/Lauret-Boris/makystats/main/docs/logo_makystats.png" alt="makystats logo" width="280"/>
</p>

# makystats

[![PyPI version](https://img.shields.io/pypi/v/makystats)](https://pypi.org/project/makystats/)
[![Python versions](https://img.shields.io/pypi/pyversions/makystats)](https://pypi.org/project/makystats/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![GitHub stars](https://img.shields.io/github/stars/Lauret-Boris/makystats)](https://github.com/Lauret-Boris/makystats/stargazers)
[![GitHub last commit](https://img.shields.io/github/last-commit/Lauret-Boris/makystats)](https://github.com/Lauret-Boris/makystats/commits/main)
[![Downloads](https://img.shields.io/pypi/dm/makystats)](https://pypi.org/project/makystats/)

**Econometrics toolkit for Python** — ARMA (constant variance), ARMA–GARCH (MLE), VAR (native OLS), VECM / Johansen / Pantula, **ARDL** (bounds test, ECM, forecasts), and **unit-root / stationarity tests** (ADF, sequential ADF, KPSS, PP, DF-GLS, ZA, Engle–Granger).

| | |
|---|---|
| **Install** | `pip install makystats` |
| **Python** | >= 3.9 (tested up to 3.15) |
| **License** | MIT |
| **Version** | 0.2.2 |


### Why makystats (without stacking four libraries)

1. **One toolkit** — ARMA, GARCH, VAR, VECM/Johansen, ARDL bounds/ECM, unit-root tests under a consistent API.
2. **EViews-oriented conventions** where empiricists expect them (conditional ARMA, VAR AIC scale, fixed `df=`, ARDL `order=0` levels).
3. **Documented parity** — Validation page and `exemples/comparisons/06–08_*_eviews.ipynb` checklists (F, COINTEQ, Johansen traces, GARCH LL) ready for side-by-side screenshots via `makystats.tools.side_by_side`.
4. **Research workflow** — order grids + `fit_from_*_order_table` without re-running the full search.

**Documentation:** [Online user guide (EN/FR)](https://Lauret-Boris.github.io/makystats/).

Full technical guides: [VECM](https://github.com/Lauret-Boris/makystats/blob/main/makystats/vecm/DOCUMENTATION.md), [VAR](https://github.com/Lauret-Boris/makystats/blob/main/makystats/var_model/README.md), [ARMA-GARCH](https://github.com/Lauret-Boris/makystats/blob/main/makystats/armagarch/DOCUMENTATION.md), [ARMA](https://github.com/Lauret-Boris/makystats/blob/main/makystats/arma/README.md), [ARDL](https://github.com/Lauret-Boris/makystats/blob/main/makystats/ardl/DOCUMENTATION.md), [stationarity / unit-root](https://github.com/Lauret-Boris/makystats/blob/main/makystats/stationarity_test/README.md) (also shipped inside the installed package).

*Version française :* [`README.fr.md`](https://github.com/Lauret-Boris/makystats/blob/main/README.fr.md).

**Contact**

- **Author:** ANDRIANITOVIANA Lauret Boris
- **E-mail:** boris.andrianitoviana@gmail.com



---

## Features

**ARMA (`makystats.arma`)**

- Homoskedastic ARMA / AR / ARX / HAR (MLE) — same mean API as `arma_garch`, **no** GARCH dynamics
- Deterministics `trend` = `n` / `c` / `t` / `ct`; order selection via `select_arma_order`
- Multi-step forecast SE from exact MA(∞) ψ-weights (integrated for `d ≥ 1`)
- Use when only the mean equation is needed; switch to `arma_garch` for conditional volatility / VaR

**Volatility (`makystats.armagarch`)**

- Joint MLE of mean (ARMA / ARX / HAR) and variance (GARCH, GJR/TARCH, EGARCH, APARCH, FIGARCH)
- Innovations: normal, Student-t, Hansen skew-t, GED
- Deterministic terms in the mean: `trend` = `n` / `c` / `t` / `ct` (constant and/or linear trend)
- Unconstrained BFGS on a reparameterised space; OPG standard errors by default
- Automatic **domain repair** when α/β (or GJR α+γ) leave the admissible region; optional `nonneg_var` / `stationary_var`
- FIGARCH truncation uses full lag window + backcast (aligned with `arch`)
- Fluent API in the spirit of [arch](https://github.com/bashtage/arch)

**VAR (`makystats.var_model`)**

- Native OLS VAR in levels; deterministics `n` / `c` / `t` / `ct` / `ctt`
- Order selection (`select_var_order`), IRF, FEVD, Granger, JB, whiteness, diagnostics
- `forecast(..., variables=...)` subset of series (default: all)

**Cointegration (`makystats.vecm`)**

- Johansen reduced-rank regression and rank tests
- Eight deterministic cases, including **JHJ** dual constant/trend (`3a`, `4a`, `5a`)
- MacKinnon–Haug–Michelis (1999) continuous p-values and critical values
- Native multi-step forecasts (`variables=` filter), IRF, FEVD, diagnostics

**ARDL (`makystats.ardl`)**

- Native OLS ARDL, UECM, long-run multipliers, Pesaran / Narayan bounds test, ECM
- Cases 1–5 (PSS deterministics); CUSUM; conditional forecasts and restricted ECM
- Order selection via `select_ardl_order` with **common sample** (comparable AIC/BIC); helpers `fit_from_ardl_order_table`

**Unit-root / stationarity (`makystats.stationarity_test`)**

- Native **ADF** (MacKinnon), **KPSS**, **Phillips–Perron** (Z(τ) / Z(ρ)), **DF-GLS** (ERS), **Zivot–Andrews**, **Engle–Granger**
- **Sequential ADF** strategy (models 3→2→1, Φ joint tests, decision-tree plot)
- **`integration_order`** — I(0)/I(1)/I(2) decision table (sequential ADF + KPSS) for ARDL/VECM workflows
- Inspectable OLS tables (`.ols` / `.regression.summary()`), multi-spec compares, plots
- Guide: [`makystats/stationarity_test/README.md`](https://github.com/Lauret-Boris/makystats/blob/main/makystats/stationarity_test/README.md)

---


## Release 0.2.2

- **GARCH filter performance**: specialized pure-Python paths for GARCH(1,1) / GJR(1,1) / EGARCH(1,1); `eps/sqrt(σ²)` for EGARCH (not `σ²**(-0.5)`, preserves AIC on poorly scaled data; degenerate σ² uses `z=0` and `log(1e-12)` fallback). With `pip install "makystats[numba]"`, the filter is JIT-compiled (~100–200× on the recursion; full GARCH/EGARCH fits near `arch` on n=1000). FIGARCH remains heavy without numba — use `figarch_trunc=` or install numba.
- **Hansen skew-t CDF / quantiles (fix)**: corrected left/right CDF formula (no 0.5 jump at the mode threshold, including λ=0). VaR/ES quantiles now match the unit-variance Student when λ=0 and agree with numerical integration of the Hansen density.
- **`integration_order`**: I(0)/I(1)/I(2) decision workflow (sequential ADF + KPSS). Default `conflict='difference'` requires both tests; compact table with short labels / flags and footnotes; warning when n < 50.
- **ARDL `plot_long_run_fitted`**: optional `hline` / `vline` reference lines. `hline='auto'` draws 0 for PSS cases 1/2/4 and nothing for 3/5; date strings, `Period`, `Index`, and `range` supported for `vline`.
- **ARDL `summary()`**: one-line bounds F + decision (Pesaran 5%); full table remains in `summary_bounds()`.
- **ARDL `ecm()` SE / t on α**: delta-method from the ARDL (same as UECM table and `bounds_test` t on α). Free OLS SE on the ECM design is no longer used (it overstated significance of COINTEQ).
- **ARDL UECM `order=0` labels**: contemporaneous level uses the **bare name** (`ibo`, not `ibo.L0`) in UECM/ECM displays — EViews-style; levels ARDL still uses `x.L0`.
- **`pantula_johansen`**: joint Johansen rank + deterministic case (Pantula); `method='both'`, `case_order='auto'`, `ranks_by_case`, `sensitivity`, `decision_notes`, `.plot()`, `.to_latex()` / markdown; suggests VECM `det_case`.
- **Order validation**: non-integer lag orders (floats such as `1.5`, bools) rejected across ARMA / GARCH / ARDL / VAR / VECM / Pantula (negatives were already rejected).
- **Validation page**: ARDL Danish money demand vs EViews (F, t, COINTEQ, SSR, R² digit match); VECM rank notes; GARCH performance guidance.
- **Comparison notebooks** (`exemples/comparisons/06–08`): ARDL / VECM / GARCH checklists with `side_by_side` slots for EViews screenshots.
- **Frozen CI checks**: Danish ARDL and Johansen traces in `tests/test_validation_frozen.py` (+ `tests/data/danish_money.csv`).
- **Docs / site**: EN+FR validation, stationarity, ARDL, VECM/Pantula pages refreshed; badges → 0.2.2.

## Release 0.2.1

Patch release on top of 0.2.0:

- **DF-GLS p-values**: expanded ERS-style interpolation grid (no longer capped at 0.20 / 0.001 in the non-rejection region); 1/5/10% critical values unchanged.
- **Phillips–Perron**: documented MacKinnon p-value mapping (aligned with `statsmodels.mackinnonp`); regression tests.
- **SARIMA**: log-likelihood parity with statsmodels when `enforce_stationarity/invertibility=True`; exact-path seasonal labels use absolute lags (`SMA(12)` not `SMA(1)`).
- **ARDL UECM `order=0`**: contemporaneous level with **bare name** `x` (on x_t, EViews-style `IBO`), no `D.x` term; for `order ≥ 1`, lagged level `x.L1` + `D.x.L0`…`D.x.L(q-1)`. Bardsen UECM residual = ARDL residual. Optional `select_ardl_order(..., min_lags=1)` excludes p=0 (EViews-sized grids).
- **FIGARCH**: optional `figarch_trunc=` (default 1000, same as `arch`); shorter values speed pure-Python fits; one-time warning if FIGARCH runs without numba.
- **GARCH optimizer**: BFGS continues to use finite-difference gradients (experimental analytical score remains in the tree but is **disabled** until it matches numeric jac in regression tests).
- **ARDL summaries**: `summary` / `summary_uecm` / `summary_ecm` / `summary_restrict_ecm` headers aligned with statsmodels OLS (two-column layout); ECM coef table includes `[0.025, 0.975]`; residual diagnostics on UECM/ECM.
- **Hygiene / CI**: import-smoke / pyflakes undefined-name guard (`ruff` F821 job); mixin import fixes; public API smoke tests (`summary` / `forecast` / `irf`).

## Release 0.2.0

Stability-focused release:

- **ADF Schwert lag**: `ceil(12*(T/100)^0.25)` (aligned with statsmodels); constant/near-constant series raise `ValueError`.
- **Order validation**: negative AR/MA/ARCH/GARCH orders rejected early (`ValueError`).
- **VAR rank warning** when the design matrix is rank-deficient (exact collinearity).
- **Domain repair**: only accepted when constrained LL is within 0.5 of free MLE (avoids silently worsening the fit).

- **ARMA default likelihood**: `likelihood='conditional'` (burn-in / prediction-error, EViews-style). Numbers can differ slightly from statsmodels SARIMAX (`exact` Kalman). Use `likelihood='exact'` for Gaussian ARMA aligned with statsmodels; non-Gaussian forces `conditional`.
- **VAR AIC scale**: primary system AIC is **per observation** (−2ℓ/T + penalty), close to EViews. `summary()` also reports a **log-det** line (Lütkepohl / statsmodels scale). Order rankings usually match; absolute levels differ.
- **FIGARCH + Student-t / skew-t**: full truncation (`FIGARCH_TRUNC_DEFAULT`, typically 1000) makes a single fit take tens of seconds — expected cost, not a bug. Prefer `dist='normal'` for grids; keep long FIGARCH fits under the pytest `slow` marker.
- **Exact ARMA std residuals**: standardized by √(σ² F) (unit variance; matches statsmodels plots).
- **ARDL `summary()`** residual block uses the same compact ARMA/statsmodels layout.
- **`side_by_side`** notebook helper (`makystats.tools`); vertical stacks via list/tuple columns.
- Docstrings / technical docs: ν logistic bounds, `n_starts`, import conventions.


- **Modular package layout (no API break)**: `armagarch` → `constants`, `transforms`, `utils`, `filters`, `reparam_mixin`, `optimize_mixin`, `likelihood_mixin`, `pack_mixin`, `estimation_mixin`, `order_mixin`, `results_mixin`, `risk_mixin`, `forecast_mixin`, `plot_mixin`, `model`, `order_selection` (`core.py` facade). `arma` → `exact`, `fit_mixin`, `results_mixin`, `forecast_mixin`, `order_selection`. `ardl` → `helpers`, `ecm_mixin`, `results_mixin`, `forecast_mixin`, `order_selection`. `vecm` → `johansen`, `fit_mixin`, `results_mixin`, `forecast_mixin`, `diagnostics_mixin`. `var_model` → `irf`, `results`, `order_selection`. `stationarity_test` per test (`adf`, `kpss`, `phillips_perron`, `dfgls`, `zivot_andrews`, `engle_granger`, `sequential` + `sequential_joint`, `base`, `mackinnon`, `summary`). Public imports unchanged; `NU_MAX_T` / `NU_MIN_T` / `NU_MAX_GED` / `NU_MIN_GED` / `FIGARCH_TRUNC_DEFAULT` re-exported from `makystats.armagarch.model` and `makystats.armagarch`.
- **Bugfixes after the split**: restore `from scipy.stats import norm` in `risk_mixin` (fixes `forecast`, `expected_shortfall`, `var_series`, `var_backtest`, `direction_probability`); restore `import warnings` in `utils` (multi-column DataFrame `y` warning). Regression tests for public risk/forecast methods.
- **`summary()` returns `str` only** (no side-effect print): ARMA, ARMA–GARCH, ARDL, VECM, Johansen — same pattern as VAR/stationarity. Use `print(res.summary())` (avoids the old double display / trailing `None`).
- **`results_frame()` on VAR / VECM**: in-sample DataFrame of endogenous / fitted / residuals (estimation index), aligned with the univariate API.
- **Notebook helper**: `from makystats.tools import side_by_side` — display summaries / images side by side in Jupyter (`makystats[notebook]`).
- **Hygiene**: exclude `__pycache__` (`.gitignore` + `MANIFEST.in`); fix Johansin→Johansen; schedule removal of deprecated `makystats.stationarity` in **0.3.0**; document ARMA `likelihood='conditional'` vs statsmodels and VAR AIC (−2ℓ/T) vs log-det; soften GARCH polish/convergence messages when SciPy reports False but the fit remains usable.
- **Packaging**: SPDX `license = "MIT"` + `license-files`; CI workflow (`.github/workflows/tests.yml`) runs `pytest -m "not slow"` on Python 3.10 and 3.12.
- Carries forward all **0.1.8** features (exact ARMA likelihood, domain repair, ARDL `common_sample`, MA(∞) forecast SE, Engle–Granger MacKinnon N=2, docs/site parameter tables).

### Earlier releases

- **0.1.8** — ARMA–GARCH starts (`precise`/`fast`); conditional polish; QMLE SE; ARDL `common_sample`; ARMA/ARIMA MA(∞) forecast SE; domain repair; FIGARCH truncation/backcast; multi-start `n_starts`; exact Gaussian ARMA likelihood (`likelihood='exact'`); Engle–Granger MacKinnon N=2; warning hygiene; expanded parameter tables (EN/FR).
- **0.1.7** — ARDL bounds F = Wald/q; `long_run` = CE only + `long_run_levels`; ECM order=0 mixed dating; `restrict_ecm` Bardsen when empty drop.
- **0.1.6** — ARMA–GARCH free AR/MA (inverted roots); `nonneg_var` / `stationary_var`; APARCH/FIGARCH forecast recursion; `res.optimization`; ADF lag selection on a common sample.
- **0.1.5** — Stationarity suite (KPSS / PP / DF-GLS / ZA APIs, sequential ADF, MAIC / Perron–Qu); expanded `stationarity_test` README.
- **0.1.4** — ARDL ECM intercept for PSS cases 3–5; UECM exact for `order=0`; notebook summary layout.


## Import conventions

| Need | Preferred import |
|------|------------------|
| Estimators | `from makystats import arma, arma_garch, ardl, VAR, VECM` |
| Unit-root tests | `from makystats.stationarity_test import adf, kpss, …` (avoid deprecated `makystats.stationarity`) |
| Notebook layout | `from makystats.tools import side_by_side` |

Subpackages (`makystats.arma`, `makystats.armagarch`, …) remain supported. Invalid lag orders (negative `p`/`q`/`lags`/…) raise `ValueError` on all public constructors and order grids, including `select_arma_order(..., likelihood="exact")`.

## Installation

```bash
pip install makystats
pip install "makystats[numba]"   # strongly recommended: JIT GARCH/EGARCH/FIGARCH filter
pip install "makystats[plot]"    # matplotlib (diagnostics & forecast plots)
```

From a source checkout:

```bash
pip install -e ".[numba,plot,test]"
```

---

## Online documentation

User-facing pages (EN/FR): [https://Lauret-Boris.github.io/makystats/](https://Lauret-Boris.github.io/makystats/)  
Built from the `website/` folder (GitHub Pages). The repository `docs/` folder holds formula images for this README and is **not** the Pages root.

## Documentation on this page

Table of contents:

| Section | Content |
|---------|---------|
| [Quick start — VAR](#quick-start--var) | Order selection, fit, IRF, forecast |
| [Quick start — VECM](#quick-start--vecm) | Rank test, estimation, forecast |
| [VECM reference](#vecm-reference) | Parameters, API, JHJ, forecasts, diagnostics |
| [Quick start — ARMA](#quick-start--arma) | Homoskedastic ARMA |
| [Quick start — ARDL](#quick-start--ardl) | Bounds test, ECM, forecasts |
| [Quick start — unit-root tests](#quick-start--unit-root--stationarity-tests) | ADF, sequential ADF, KPSS, PP, DF-GLS, ZA |
| [Quick start — ARMA–GARCH](#quick-start--arma-garch) | Fit, order selection |
| [§1–§8](#1-statistical-model) | Full ARMA–GARCH technical guide |

After install, extended markdown guides are also shipped **inside the package**:

```text
python -c "import makystats.vecm, pathlib; print(pathlib.Path(makystats.vecm.__file__).parent / 'DOCUMENTATION.md')"
python -c "import makystats.armagarch, pathlib; print(pathlib.Path(makystats.armagarch.__file__).parent / 'DOCUMENTATION.md')"
```

In-process help: `help(VAR)`, `help(VECM)`, `help(ardl)`, `help(arma)`, `help(arma_garch)`, `help(select_var_order)`, `help(select_coint_rank)`, `help(select_ardl_order)`.


---

## Quick start — ARMA

Homoskedastic ARMA / ARIMA / SARIMA (constant variance). Time index of `y` is preserved.

```python
from makystats import arma, arima, sarima, select_arma_order

res = arma(y, mean='ARMA', ar=1, ma=1, trend='c').fit()
print(res.params['AR(1)'], res.bse, res.pvalues)
print(res.cov_params())
print(res.arroots, res.maroots)          # |root| > 1 preferred
res.test_normality()
res.test_serial_correlation(10)
print(res.forecast(steps=5, conf_int=True))

# ARIMA (d=1) and SARIMA
res = arima(prices, order=(1, 1, 1), trend='c').fit()
res = arma(ylog, mean='ARMA', ar=0, ma=1, d=1,
           seasonal_order=(0, 1, 1, 12), trend='n').fit()

tab = select_arma_order(y, p_range=range(0, 4), q_range=range(0, 3), criterion='bic')
tab = select_arma_order(ylog, d=1, seasonal_order=(0, 1, 1, 12),
                        p_range=range(0, 3), q_range=range(0, 2))
```

For conditional volatility, VaR, or GARCH-M, use `arma_garch` instead.  
Details: [makystats/arma/README.md](makystats/arma/README.md).

---

## Quick start — VAR

```python
from makystats import VAR, select_var_order

order = select_var_order(data, maxlags=4, det='c', criterion='bic')
res = VAR(data, k_ar=order.best, det='c').fit()
res.summary()
print(res.forecast(5))
print(res.forecast(5, variables='DTS'))          # one series
print(res.forecast(5, conf_int=True, variables=['DTS', 'FMG']))
res.irf(10).plot()
res.fevd(10).to_wide()['DTS']
res.plot_diagnostics()
```

---

## Quick start — VECM

```python
from makystats import VECM, select_coint_rank, select_var_order
from makystats.vecm import summarize_johansen, information_criteria_table

# data: DataFrame or ndarray (T x n) in LEVELS
p = select_var_order(data, maxlags=4, criterion='bic').best
k = p - 1   # k_ar_diff = VAR order - 1 (may be 0)

summarize_johansen(data, k_ar_diff=k, signif=0.05)          # all 5 test cases (CV-based rank)
rank = select_coint_rank(data, k_ar_diff=k, test_case='3') # MHM p-values
rank.summary()

model = VECM(data, k_ar_diff=k, coint_rank=max(rank.rank, 1), det_case='3a').fit()
model.summary()

# Native forecast + confidence intervals (optional variable filter)
print(model.forecast(steps=8, conf_int=True, method='analytic'))
print(model.forecast(steps=8, conf_int=True, method='bootstrap',
                     sim_reps=1000, seed=1, variables='DTS'))
model.plot_forecast(steps=8, method='bootstrap', sim_reps=1000, variables='DTS')
model.fitted_values(level=True)    # levels
model.fitted_values(level=False)   # differences
model.irf(10).plot()
model.plot_diagnostics()

information_criteria_table(data, k_ar_diff=k)  # optional AIC/BIC by rank & case
```

---

## VECM reference

### Parameters (makystats API — not statsmodels names)

| Parameter | Values | Role |
|-----------|--------|------|
| `test_case` | `'1'` … `'5'` | Deterministic specification of the **rank test** |
| `det_case` | `'1'`, `'2'`, `'3a'`, `'3b'`, `'4a'`, `'4b'`, `'5a'`, `'5b'` | Deterministic specification of **VECM estimation** (default `'3a'`) |
| `k_ar_diff` | int | Lags in differences (= VAR order in levels − 1) |
| `coint_rank` | int | Cointegration rank r |

| `test_case` | Meaning |
|-------------|---------|
| `'1'` | No deterministic terms |
| `'2'` | Restricted constant (inside cointegration) |
| `'3'` | Unrestricted constant |
| `'4'` | Unrestricted constant + restricted trend |
| `'5'` | Unrestricted constant and trend |

| `det_case` | Meaning |
|------------|---------|
| `'3a'` / `'4a'` / `'5a'` | **JHJ** dual deterministic terms (Johansen–Hendry–Juselius) |
| `'3b'` / `'4b'` / `'5b'` | Classical single-term counterparts |

### Rank: p-values vs critical values

| Function | Selection rule |
|----------|----------------|
| `select_coint_rank` | Continuous **MHM p-values** |
| `summarize_johansen` | Tabulated **MHM critical values** |

Near the boundary the displayed ranks may differ by one unit.

### Imports

```python
from makystats import VECM, select_coint_rank

from makystats.vecm import (
    VECMModel, JohansenTest, vecm, VECM,
    select_coint_rank, summarize_johansen,
    information_criteria_table, mhm_pvalue, mhm_critical,
)
```

At the package root only `VECM` is exported (not `vecm`), so the submodule `makystats.vecm` stays importable.

### Forecasts and confidence intervals

Point forecasts use the makystats recursion (including JHJ deterministics).  
Intervals (`conf_int=True`) support three methods — **parameters held fixed** (innovation uncertainty only):

| `method` | Construction |
|----------|----------------|
| `'analytic'` (default) | Lütkepohl MSE via MA representation + normal quantiles |
| `'bootstrap'` | Resample residual **rows** (preserves contemporaneous correlation); empirical percentiles |
| `'gaussian'` | Draws from N(0, Σ_u); empirical percentiles |

Aliases: `'simulation'` → bootstrap; `'mc'` / `'normal'` → gaussian.

Analytic MSE at horizon h (levels VAR equivalent, Lütkepohl):

![Forecast MSE](https://raw.githubusercontent.com/Lauret-Boris/makystats/main/docs/formulas/mse_vecm.png)

### Diagnostics, IRF and FEVD

`irf`, `fevd`, `test_whiteness`, `test_normality`, Granger causality, and `plot_diagnostics` are **native** (same design as `makystats.VAR`, via the levels VAR equivalent and reduced-rank residuals). Granger uses an F-test on the levels VAR (may differ numerically from statsmodels’ VECM Wald form). Forecast tools support `variables=` to return a subset of series (default: all).

### JHJ estimation sketch

1. Classical reduced-rank → estimates of α, β, Γ  
2. Orthogonalise cointegration residuals on dual deterministic regressors  
3. Re-estimate short-run equation with detrended ECT → outside deterministics and all SEs refreshed; α and Γ unchanged  

---


---

## Quick start — ARDL

Native OLS ARDL with Pesaran bounds test, long-run multipliers, ECM, and conditional forecasts.

```python
from makystats import ardl, select_ardl_order
import numpy as np

res = ardl(y, x=x, lags=2, order=2, case=3).fit(verbose=False)

res.summary()            # ARDL + residual diagnostics
res.summary_uecm()       # UECM + long-run table
res.summary_ecm()        # error-correction term α
res.summary_bounds()     # Pesaran / Narayan critical values

print(res.params, res.bse, res.pvalues)
print(res.cov_params())
print(res.diagnostic_summary())   # JB + Ljung-Box + ARCH-LM

print(res.bounds["f_stat"])
print(res.long_run_table)
df_lr = res.long_run_fitted()    # y, fitted_lr, ect
res.plot_long_run_fitted()

# Order selection (homogeneous or per-variable maxorder)
tab = select_ardl_order(y, x=x, maxlag=4, maxorder=2, case=3, ic="bic", verbose=False)
# tab = select_ardl_order(y, x=x, maxlag=3, maxorder={"R": 2, "oil": 1}, case=3)
tab.best_model.summary_bounds()

# Fixed regressors (outside the cointegrating relation)
# res = ardl(y, x=x, lags=2, order=2, case=3, fixed=z).fit(verbose=False)

# Restricted ECM then forecast (levels)
res.restrict_ecm(pvalue=0.10, keep_levels=True)
exog_f = np.full((8, x.shape[1] if hasattr(x, "shape") else 1), 0.0)  # scenario for x
print(res.forecast(steps=8, exog_future=exog_f, conf_int=True))
print(res.forecast_ecm(steps=8, exog_future=exog_f, restricted=True, level=True, conf_int=True))
```

`case=1…5` follows the PSS specification (None / Rest. Constant / Constant / Rest. Trend / Trend).  
See [makystats/ardl/README.md](makystats/ardl/README.md) and [DOCUMENTATION.md](makystats/ardl/DOCUMENTATION.md).


## Quick start — ARMA–GARCH

```python
from makystats import arma_garch, select_order, ARMAGarch

res = arma_garch(y, mean='AR', ar=1, ma=1, vol='GARCH', trend='c').fit()
print(res.coef_table)
res.plot_diagnostics()

# lag selection helper
order = select_order(y, max_ar=3, max_ma=3, vol='GARCH')
```

The sections below are the full technical documentation of the volatility submodule.

---

## 1. Statistical model

### 1.1 Mean equation

For observations y_t, t = 1, …, n:

![Mean equation](https://raw.githubusercontent.com/Lauret-Boris/makystats/main/docs/formulas/mean.png)

- Index sets I_AR, I_MA may be consecutive {1, …, p} or sparse (e.g. {5} only).
- **ARX**: AR terms + exogenous x_t, no MA.
- **ARMAX**: AR + MA + x_t.
- **GARCH-M (ARCH-M)**: `in_mean='sigma'|'var'|'log'` — λ·f(σ_t) in the mean (`'var'` = variance form); coefficient label `archm`. Also on `select_order(..., in_mean=)`. Careful if σ² is nearly flat (const ↔ λ).
- **Post-fit without re-passing y/x**: `forecast()`, `var()`, `results_frame()`, … reuse series from `fit()`; future `x` defaults to last row.
- **VaR / ES**: `var()` / `expected_shortfall()` with `aggregation="marginal"` (quantile of y_{T+h}, default) or `"cumulative"` (Monte Carlo sum over h days; `n_sims`, `seed`). In-sample 1-step only: `var_series()` → `var_fitted_`, `var_backtest()` (Kupiec), `plot_var(..., window=, style=)`. Methods: parametric or FHS.
- **Exogenous names**: pass `x` as a `DataFrame` so `coef_table` uses column names; with an `ndarray`, use `fit(..., x_names=[...])`.
- **LS**: intercept + x_t only.
- **HAR / HARX** (Corsi-style): regressors are causal rolling means of y at user horizons (default 1, 5, 22); estimation proceeds as LS + GARCH on the residual scale.

**Deterministic terms (`trend`).** Independently of `mean`, set:

| `trend` | Constant | Linear trend τ_t = 1…T | `coef_table` labels |
|---------|----------|------------------------|---------------------|
| `'n'` | no | no | — |
| `'c'` (default) | yes | no | `const` |
| `'t'` | no | yes | `trend` |
| `'ct'` | yes | yes | `const`, `trend` |

Mean path: μ_t = c + δ·τ_t. The AR applies to (y_t − μ_t).  
`mean='Zero'` means *no constant* (AR/MA via `ar=`/`ma=` remain allowed); with default `trend='c'` it becomes `trend='n'`.  
`mean='Zero'` + `trend='ct'` is rejected; `trend='t'` is allowed.

**Centring.** When `center=True` (default) and a constant is present without a trend, y is demeaned for numerical conditioning; the intercept is restored on the original scale after convergence. Centring is turned off automatically when `trend` is `'t'` or `'ct'`.

### 1.2 Conditional variance

![Innovation](https://raw.githubusercontent.com/Lauret-Boris/makystats/main/docs/formulas/eps_sigma_z.png)

with z_t i.i.d. under the chosen distribution (mean 0, variance 1 after standardisation where required).

**GARCH(r, s)**

![GARCH](https://raw.githubusercontent.com/Lauret-Boris/makystats/main/docs/formulas/garch.png)

**ARCH** — GARCH with s = 0.

**GJR / TARCH** — GARCH plus the asymmetry term

![GJR](https://raw.githubusercontent.com/Lauret-Boris/makystats/main/docs/formulas/gjr.png)

**EGARCH** (Nelson 1991)

![EGARCH](https://raw.githubusercontent.com/Lauret-Boris/makystats/main/docs/formulas/egarch.png)

**APARCH** (Ding–Granger–Engle)

![APARCH](https://raw.githubusercontent.com/Lauret-Boris/makystats/main/docs/formulas/aparch.png)

**FIGARCH(p, d, q)** (Baillie–Bollerslev–Mikkelsen)

![FIGARCH](https://raw.githubusercontent.com/Lauret-Boris/makystats/main/docs/formulas/figarch.png)

(truncated lag polynomial for the fractional weights; default truncation 1000)

**EGARCH display forms.** Internally the filter uses the *centred* Nelson specification (magnitude term |z| − E|z|). Setting `egarch_form='raw'` shifts the reported intercept only:

![EGARCH omega raw](https://raw.githubusercontent.com/Lauret-Boris/makystats/main/docs/formulas/omega_raw.png)

so that the printed equation matches the non-centred writing

![EGARCH raw display](https://raw.githubusercontent.com/Lauret-Boris/makystats/main/docs/formulas/egarch_raw_display.png)

Likelihood and other coefficients are unchanged.

**Sign restrictions.** By default, multi-lag GARCH individual α_k, β_ℓ are **not** forced positive (only ω > 0 via exp); negative coefficients remain admissible provided σ_t² stays positive in the filter (clamped only for numerical safety). This is unrestricted multi-lag ML (individual α_k, β_ℓ may be signed). Set ``nonneg_var=True`` on ``arma_garch`` / ``ARMAGarch`` to force **α ≥ 0**, **β ≥ 0** via an ``exp`` reparameterisation (non-negativity constraints, closer to packages such as `arch`). Set ``stationary_var=True`` to enforce persistence strictly below one: ``sum(α)+sum(β)<1`` (GARCH); ``sum(α)+½sum(γ)+sum(β)<1`` (GJR/TARCH, γ scaled if needed); APARCH uses a ``sum(α)+sum(β)<1`` proxy only. Both flags can be combined. After ``fit()``, ``res.optimization``, ``res.converged`` and ``res.fit_result`` expose BFGS diagnostics. APARCH γ is mapped to (−1, 1) via tanh; FIGARCH d is soft-bounded (with ``nonneg_var``, FIGARCH β ≥ 0).

### 1.3 Innovation distributions

Standardised residuals z_t = ε_t / σ_t contribute to the log-likelihood as follows (up to constants independent of parameters).

**normal**

![Normal density](https://raw.githubusercontent.com/Lauret-Boris/makystats/main/docs/formulas/normal_dens.png)

**Student-t** — form with ν > 2, scaled so that Var(z) = 1.

**skew-t** (Hansen 1994) — ν > 2, skewness λ ∈ (−1, 1).

**GED** — shape ν > 0; ν = 2 recovers the Gaussian.

Shape parameters are reparameterised so that BFGS stays in an open unconstrained domain, e.g.

![Student-t df map](https://raw.githubusercontent.com/Lauret-Boris/makystats/main/docs/formulas/nu_map.png)

for the t law.

---

## 2. Likelihood construction and sample handling

### 2.1 Log-likelihood

The objective maximised is the conditional Gaussian / t / skew-t / GED log-likelihood

![Log-likelihood](https://raw.githubusercontent.com/Lauret-Boris/makystats/main/docs/formulas/loglik.png)

where b is the burn-in (see below) and ℓ uses ε_t(θ) and σ_t²(θ) from the joint filter.

### 2.2 Burn-in and `adjust_sample`

| Flag | Behaviour |
|------|-----------|
| `adjust_sample=True` (default) | b = max(AR lags, MA lags, hold_back). The first b observations initialise lags; they **do not** enter L. Same idea as “sample adjusted” in classical ARMA practice. |
| `adjust_sample=False` | b = 0. All n terms enter L; pre-sample AR/MA/variance states are filled by backcast. Appropriate when the reference sample is 1…n with no adjustment. |

HAR forces at least b = max(horizons) when `adjust_sample=True`, because early rolling means are incomplete.

### 2.3 MA pre-sample (Bjørnstad-type / reverse recursion)

When MA terms are present, pre-sample innovations are **not** set to zero. The implementation:

1. Builds AR-only residuals u_t on the estimation window.
2. Runs a **backward** recursion to obtain a Bjørn–Johansen-style backcast path e^{bc}_t.
3. Extends that path **before** the sample (zero driving noise) to form pre-sample MA states e^{ps}.
4. Runs the **forward** ARMA recursion using e^{ps} for lags that fall before the burn index.

This avoids the bias of zero-innovation start-up for pure MA or ARMA models and is material for likelihood levels on short effective samples.

### 2.4 Variance backcast

Pre-sample conditional variance uses exponential smoothing of squared residuals (parameter λ = `backcast`, default 0.7):

![Variance backcast](https://raw.githubusercontent.com/Lauret-Boris/makystats/main/docs/formulas/backcast.png)

with j = 0 the **oldest** residual in the estimation window (weights decay toward the present). λ = 1 collapses to h_0 = ē². Inside the filter, both lagged ε² and lagged σ² that fall in the burn region are replaced by h_0 (GARCH-family recursions).

For GARCH-type models, h_0 is also **recomputed from current residuals** inside each likelihood evaluation so that the backcast stays consistent with the current mean parameters.

---

## 3. Optimisation strategy

### 3.1 Unconstrained BFGS + reparameterisation

Parameters θ live in an unconstrained space; a smooth map θ ↦ ψ yields the economic coefficients ψ (AR, MA, variance, shape):

| Block | Map (illustrative) |
|-------|---------------------|
| AR / MA coefficients | stationarity-friendly box (see image) |
| ω (GARCH family) | see image |
| α, β (multi-lag GARCH) | free (signed); filter clamps σ_t² > 0 |
| EGARCH β | positive, scaled to keep persistence < 1 |
| APARCH γ | tanh into (−1, 1) |
| FIGARCH d | soft map into a stable interval |
| t degrees of freedom | see image |

![AR/MA map](https://raw.githubusercontent.com/Lauret-Boris/makystats/main/docs/formulas/phi_map.png)

![Omega map](https://raw.githubusercontent.com/Lauret-Boris/makystats/main/docs/formulas/omega_map.png)

![Student-t df map](https://raw.githubusercontent.com/Lauret-Boris/makystats/main/docs/formulas/nu_map.png)

No inequality constraints are passed to SciPy; BFGS (with finite-difference gradient) operates on θ only. Arguments of `exp` are clipped to avoid overflow during exploratory steps.

**Polish step.** If the first BFGS run does not report success (common with numerical gradients: “precision loss”), a second BFGS run restarts from the current point.

### 3.2 Starting values

- Dense ARMA: preliminary ARIMA (statsmodels) when lags are 1…p, 1…q.
- Sparse AR/MA: neutral defaults / method-of-moments style starts.
- Variance: small α, moderate β, ω scaled to residual variance (APARCH uses ω proportional to σ̂^δ).

### 3.3 Standard errors

Default **OPG** / BHHH (outer product of gradients):

![OPG variance](https://raw.githubusercontent.com/Lauret-Boris/makystats/main/docs/formulas/opg.png)

with g_t = ∂ℓ_t / ∂θ evaluated numerically at the MLE (mapped to the economic parameter scale for reporting). Alternatives: `cov_type='hessian'` (numerical Hessian) or `cov_type='qml'` / `'robust'` (QMLE sandwich, Bollerslev–Wooldridge). Starting values: `start='precise'` (ARIMA pre-fit) or `start='fast'` (Yule–Walker / Hannan–Rissanen; used by `select_order` grids).

---

## 4. Post-estimation

### 4.1 Output series (length n)

| Attribute | Content |
|-----------|---------|
| `residuals` | ε̂_t |
| `std_resid` | ε̂_t / σ̂_t |
| `conditional_vol` | σ̂_t |
| `fitted_values` | y_t − ε̂_t (one-step mean prediction) |
| `coef_table` | coefficients, SE, z, p-values, 95% CI |

### 4.2 Diagnostics

- **`plot_diagnostics()`**: 2×3 figure — residual path, histogram + N(0,1) + KDE, normal QQ plot, ACF of z_t, ACF of z_t², conditional volatility path.

### 4.3 Forecasts

`forecast(y, h, threshold=0.0, x=None)` returns a DataFrame with columns `mean`, `variance`, `vol`, `p_up` for horizons 1…h:

- Mean: multi-step ARMA recursion; future shocks set to zero (minimum MSE under symmetric loss).
- Variance: recurse the chosen variance equation with ε_{T+k}² replaced by σ_{T+k}² for k ≥ 1 where needed.
- `p_up` = P(y_{T+h} > threshold) under the fitted innovation law (normal / t CDF; GED / skew-t use consistent approximations).
- Exogenous forecasts require future x (`x` with h rows); if omitted, the exogenous contribution is set to zero.

### 4.4 Order selection (`select_order`)

Grid search over AR/MA orders with information criteria (AIC / BIC).  
**Limitation:** the grid uses dense orders 0, 1, …. Sparse specifications such as `ma=[5]` must be estimated directly.

---

## 5. Numerical and implementation notes

1. **Single filter path.** Residuals and σ_t² are produced by one combined ARMA + variance recursion per likelihood evaluation.
2. **Clamping.** σ_t² is kept in a large positive range to prevent log-domain NaNs; this is a numerical guard, not an economic constraint.
3. **Numba (optional).** `pip install "makystats[numba]"` can accelerate the filter on long series.
4. **Missing data.** Series should be cleaned before estimation; the backend expects a contiguous numeric sample.
5. **Persistence.** Reported persistence is Σα + Σβ (GARCH), Σα + (1/2)Σγ + Σβ (GJR), or the analogous EGARCH / APARCH summaries.

---

## 6. API sketch

```python
from makystats import arma_garch, select_order, ARMAGarch

res = arma_garch(
    y,
    mean='ARMA',      # 'Zero', 'Constant', 'AR', 'ARMA', 'ARX', 'ARMAX', 'HAR', 'HARX', 'LS'
    ar=1, ma=1,
    vol='GARCH',      # 'GARCH', 'GJR', 'TARCH', 'EGARCH', 'APARCH', 'FIGARCH'
    dist='normal',    # 'normal', 't', 'skewt', 'ged'
    adjust_sample=True,
).fit()

print(res.coef_table)
print(res.llf, res.aic, res.bic)
res.plot_diagnostics()
fc = res.forecast(y, h=10)
```

In-process documentation: `help(arma_garch)`, `help(ARMAGarch.fit)`, `help(select_order)`.

---

## 7. Package layout and tests

```text
makystats/
  __init__.py                 # public API (arma, arma_garch, VAR, VECM, ardl, …)
  arma/                       # ARMA / ARIMA mean (constant variance, MLE)
    __init__.py
    core.py
    README.md
  armagarch/                  # ARMA–GARCH family (joint MLE)
    __init__.py
    core.py
    README.md
    DOCUMENTATION.md
  ardl/                       # ARDL, UECM, bounds test, ECM
    __init__.py
    core.py
    critical_values.py
    README.md
    DOCUMENTATION.md
  var_model/                  # VAR (OLS)
    __init__.py
    core.py
    README.md
  vecm/                       # VECM / Johansen cointegration
    __init__.py
    core.py
    vecm_model.py
    mhm_tables.npz            # MHM (1999) tables
    README.md
    DOCUMENTATION.md
  stationarity_test/          # unit-root / stationarity tests
    __init__.py
    core.py
    README.md
  stationarity/               # deprecated alias → stationarity_test
    __init__.py
```

Supporting folders (repository root):

```text
tests/                        # pytest suite (ARMA, GARCH, ARDL, VAR, VECM, stationarity, …)
exemples/                     # notebooks by topic (ARMA, ARMA_GARCH, ARDL, stationarity, pipelines, …)
website/                      # GitHub Pages user guide (EN/FR)
docs/                         # formula images for README (not the Pages root)
pyproject.toml
README.md
README.fr.md
```

```bash
python -m pytest tests/ -q
```

---

## 8. References (methods implemented)

- Bollerslev, T. (1986), Generalized autoregressive conditional heteroskedasticity, *Journal of Econometrics*.
- Glosten, L., Jagannathan, R., Runkle, D. (1993), On the relation between the expected value and the volatility of the nominal excess return on stocks, *Journal of Finance* (GJR).
- Nelson, D. (1991), Conditional heteroskedasticity in asset returns: a new approach, *Econometrica* (EGARCH).
- Ding, Z., Granger, C., Engle, R. (1993), A long memory property of stock market returns and a new model, *Journal of Empirical Finance* (APARCH).
- Baillie, R., Bollerslev, T., Mikkelsen, H. (1996), Fractionally integrated generalized autoregressive conditional heteroskedasticity, *Journal of Econometrics* (FIGARCH).
- Hansen, B. (1994), Autoregressive conditional density estimation, *International Economic Review* (skew-t).
- Corsi, F. (2009), A simple approximate long-memory model of realized volatility, *Journal of Financial Econometrics* (HAR).
- Berndt, E., Hall, B., Hall, R., Hausman, J. (1974), Estimation and inference in nonlinear structural models, *Annals of Economic and Social Measurement* (BHHH / OPG).
- Johansen, S. (1995), *Likelihood-Based Inference in Cointegrated Vector Autoregressive Models*.
- MacKinnon, J. G., Haug, A. A., & Michelis, L. (1999), Numerical distribution functions of likelihood ratio tests for cointegration, *Journal of Applied Econometrics*.
- Lütkepohl, H. (2005), *New Introduction to Multiple Time Series Analysis*.
- Pesaran, M. H., Shin, Y., & Smith, R. J. (2001), Bounds testing approaches to the analysis of level relationships, *Journal of Applied Econometrics* (ARDL).
- Dickey, D. A., & Fuller, W. A. (1979), Distribution of the estimators for autoregressive time series with a unit root, *Journal of the American Statistical Association* (ADF).
- Kwiatkowski, D., Phillips, P. C. B., Schmidt, P., & Shin, Y. (1992), Testing the null hypothesis of stationarity against the alternative of a unit root, *Journal of Econometrics* (KPSS).
- Phillips, P. C. B., & Perron, P. (1988), Testing for a unit root in time series regression, *Biometrika* (PP).
- Elliott, G., Rothenberg, T. J., & Stock, J. H. (1996), Efficient tests for an autoregressive unit root, *Econometrica* (DF-GLS).
- Zivot, E., & Andrews, D. W. K. (1992), Further evidence on the great crash, the oil-price shock, and the unit-root hypothesis, *Journal of Business & Economic Statistics* (ZA).

---

## License

MIT. Version **0.2.2**.
