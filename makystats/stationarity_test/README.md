# makystats.stationarity_test — unit-root and stationarity tests

Native implementations (no runtime dependency on third-party unit-root
engines for the core statistics). The subpackage is named
`stationarity_test` on purpose so it is not confused with estimation
modules such as `arma`, `ardl`, `var_model`, or `vecm`.

```python
from makystats import (
    adf, adf_sequential,
    kpss, kpss_compare,
    pp, pp_compare,
    dfgls, dfgls_compare,
    za, za_compare,
    engle_granger, unit_root_summary,
)
# aliases: phillips_perron, zivot_andrews_test, df_gls, ers, kpss_test
```

---

## Integration order

```python
from makystats import integration_order
res = integration_order(df[["lrm", "lry", "ibo"]])  # conflict='difference' (default)
print(res.summary())
print(res.orders())  # {'lrm': 'I(1)', ...}
res.detail_frame()   # full ADF conclusions per stage
```

For each series: sequential ADF + KPSS on levels, then Δ and Δ² until stationarity
(or **I(2+)** / **I(1+)** if still non-stationary).

**Default rule** (`conflict='difference'`): stationary only if ADF concludes **I(0)** *and*
KPSS does not reject. Alternatives: `conflict='adf'` or `'inconclusive'`.
The compact table uses short ADF labels and `flag` codes; full conflict text is under **Notes:**.
KPSS edge p-values display as `>0.10` / `<0.01`. Samples below 50 obs emit one global warning.


## Overview

| Test | H₀ | Main outputs |
|------|----|----------------|
| **ADF** | unit root | τ, MacKinnon p-values, OLS via `.ols` / `.regression` |
| **ADF sequential** | unit root (strategy) | models 3→2→1, Φ₁/Φ₂/Φ₃, path plot |
| **KPSS** | *stationarity* | η, Newey–West lags, OLS demean/detrend, plot |
| **Phillips–Perron** | unit root | Z(τ), Z(ρ), Newey–West, OLS |
| **DF-GLS (ERS)** | unit root | GLS-detrended ADF, MAIC, OLS on \(y^d\) |
| **Zivot–Andrews** | unit root *without* break | endogenous break, OLS, plot |
| **Engle–Granger** | no cointegration | residual ADF + MacKinnon N=2 CV / p-values |

Helpers: `kpss_compare`, `pp_compare`, `dfgls_compare`, `za_compare`,
`unit_root_summary`, `adf_joint_test`, `adf_dx_regression`.

All scalar tests return a `StationarityResult` with `.statistic`, `.pvalue`,
`.critical_values`, `.lags`, `.nobs`, `.reject_null(alpha)`, `.summary()`,
and (where applicable) `.ols` / `.regression.summary()`, `.plot()`,
`.breakpoint` (ZA).

---

## ADF

```python
res = adf(y, regression="ct", maxlag=None, autolag="AIC")
print(res.summary())
print(res.ols.summary())          # ADF regression table
print(res.statistic, res.pvalue)
```

| `regression` | Deterministics |
|--------------|----------------|
| `"n"` | none |
| `"c"` | constant |
| `"ct"` | constant + linear trend |
| `"ctt"` | constant + trend + quadratic trend |

`autolag`: `"AIC"`, `"BIC"`, or `None` / `"NONE"` (fixed `maxlag`).

When `autolag` is `"AIC"` or `"BIC"`, candidate lag orders are compared on a
**common estimation sample** (the observations available under `maxlag`), so
that information criteria are comparable. The final ADF regression is then
re-estimated at the selected lag on the maximal sample for that lag. This
matches the statsmodels `adfuller` convention.

The time index of `y` is stored for plotting when available.

---

## Sequential ADF strategy

Decision tree over models with trend (3), constant (2), and none (1),
including Dickey–Fuller Φ joint tests:

```python
seq = adf_sequential(y, maxlag=4, alpha=0.05)
print(seq.summary())
print(seq.conclusion, seq.model)   # e.g. I(0) around trend / ct
seq.plot()                         # coloured path on the decision tree

# Inspect a model on the path
print(seq.adf_model(3).summary())
print(seq.adf_model(3).regression.summary())

# Phi joint tests used on the path (when computed)
print(seq.joint("phi3").summary())
# or compute manually:
from makystats import adf_joint_test
print(adf_joint_test(y, hypothesis="phi3", lags=2).summary())
```

---

## KPSS (null = stationarity)

```python
res = kpss(y, regression="c", nlags="auto")
print(res.summary())
print(res.ols.summary())   # demeaning or detrending regression
res.plot()

print(kpss_compare(y).summary())   # c vs ct side by side
```

| `regression` | H₀ |
|--------------|-----|
| `"c"` | level stationarity |
| `"ct"` | trend stationarity |

| `nlags` | Rule |
|---------|------|
| `"auto"` | Hobijn data-dependent |
| `"legacy"` | Schwert-style |
| `int` | fixed Newey–West lag |

---

## Phillips–Perron

Non-parametric (Newey–West / Bartlett) correction of the DF regression.
Reports **Z(τ)** (main statistic) and **Z(ρ)**.

```python
res = pp(y, regression="ct", lags="auto")
print(res.summary())
print(res.extra["z_rho"], res.extra["t_rho_ols"])
print(res.ols.summary())
print(pp_compare(y, regressions=("n", "c", "ct")).summary())
```

Specs: `"n"`, `"c"`, `"ct"`, `"ctt"`.  
`lags`: `"auto"` (Newey–West bandwidth), `"legacy"`, or `int`.

---

## DF-GLS (Elliott–Rothenberg–Stock)

GLS detrending, then ADF **without** constant on the detrended series.

```python
res = dfgls(y, regression="ct", maxlag=None, autolag="MAIC")
print(res.summary())
print(res.ols.summary())           # ADF on y^d
print(res.extra["rho_bar"], res.extra["beta_gls"])
print(dfgls_compare(y).summary())  # c vs ct
```

| `autolag` | Meaning |
|-----------|---------|
| `"AIC"` / `"BIC"` | information criteria |
| `"MAIC"` | Ng–Perron modified AIC (recommended for DF-GLS) |
| `None` | fixed `maxlag` |

When lag length is selected automatically, the search uses the
**OLS-detrended** series (Perron–Qu), while the reported statistic is
always computed on the **GLS-detrended** series (`extra["lag_policy"]`).
AIC / BIC / MAIC candidates are evaluated on a **common sample** under
`maxlag` (same convention as ADF / statsmodels).

---

## Zivot–Andrews

Unit-root test allowing **one** endogenous structural break.

```python
res = za(y, regression="ct", maxlag=None, autolag="t-stat")
print(res.summary())
print(res.breakpoint, res.ols.summary())
res.plot()
print(za_compare(y).summary())   # models c / t / ct
```

---

## Engle–Granger (two series)

```python
res = engle_granger(y, x, trend="c", maxlag=None, autolag="AIC")
print(res.summary())   # H0: no cointegration
print(res.extra["coint_coef"])  # stage-1 OLS coefficients
```

| Parameter | Description |
|-----------|-------------|
| `trend` | Deterministics in the *cointegrating* equation: `"n"` / `"nc"` none, `"c"` constant, `"ct"` constant + trend |
| `maxlag`, `autolag` | Residual ADF lag selection (same meaning as `adf`) |

**Implementation notes (0.2.0)**

- Stage 1: native OLS of `y` on `x` (+ deterministics).
- Stage 2: residual ADF with `regression="n"` (standard residual-based design).
- **Critical values and p-values**: MacKinnon (1994, 2010) response surfaces for **N=2**, finite-sample CV with `nobs-1` (same convention as statsmodels `coint` / Stata `egranger`).
- Continuous p-values (not truncated at 0.01 / 0.10).
- For `trend='n'`, MacKinnon (2010) **critical values** are not published for N>2 (returned as NaN, same as statsmodels `coint`); the asymptotic **p-value** remains available.
- Residual ADF lag selection follows the native `adf` policy (common-sample IC);
  with `autolag` the lag may therefore differ from statsmodels `coint`, while the
  MacKinnon mapping of a given statistic remains identical. Use `maxlag=k, autolag=None`
  for an exact statistic match.
- `extra` holds `coint_coef`, `r_squared`, `adf_nobs`, `mackinnon` reference.

---

## Battery table

```python
print(unit_root_summary(y, regression="c"))
# columns: test, stat, pvalue, lags, ...
```

---

## Design notes

- **Native OLS** for ADF / PP / DF-GLS / ZA / KPSS residual constructions.
- Critical values and p-values follow standard references (MacKinnon for
  ADF/PP; Kwiatkowski et al. for KPSS; ERS for DF-GLS; published ZA tables).
- Results are intended to be **inspectable**: regression tables, residual
  processes, and multi-specification comparisons where useful.
- Optional plotting requires `matplotlib` (`pip install "makystats[plot]"`).

Further examples: notebooks under `exemples/` and the online guide
[https://Lauret-Boris.github.io/makystats/](https://Lauret-Boris.github.io/makystats/).

## Package layout (0.2.0)

| Module | Role |
|--------|------|
| `base.py` | `StationarityResult`, OLS helpers, `ArrayLike` |
| `mackinnon.py` | MacKinnon unit-root & cointegration surfaces |
| `adf.py` | ADF |
| `kpss.py` | KPSS |
| `phillips_perron.py` | Phillips–Perron |
| `dfgls.py` | DF-GLS / ERS |
| `zivot_andrews.py` | Zivot–Andrews |
| `engle_granger.py` | Engle–Granger |
| `sequential.py` | Sequential ADF, joint Φ-tests, Δy trend |
| `summary.py` | `unit_root_summary` |
| `core.py` | Compatibility facade (re-exports) |

Public imports unchanged: `from makystats import adf, kpss, engle_granger, …`.
