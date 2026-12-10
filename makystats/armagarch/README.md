<p align="center">
  <img src="https://raw.githubusercontent.com/Lauret-Boris/makystats/main/docs/logo_makystats.png" alt="makystats" width="160"/>
</p>

# makystats.armagarch — ARMA + GARCH (MLE)

Sous-package de **makystats** pour l’estimation conjointe d’une moyenne
linéaire (ARMA / ARX / HAR) et d’une variance conditionnelle
(GARCH, GJR, EGARCH, APARCH, FIGARCH).

**Documentation technique complète :** [`DOCUMENTATION.md`](DOCUMENTATION.md)

---

## Layout (0.2.0)

Estimation is split across mixins: `reparam` → `optimize` → `likelihood` → `pack` → `estimation`,
plus `order` / `results` / `risk` / `forecast` / `plot`. The public API is unchanged.

Bounds: `NU_MIN_T`, `NU_MAX_T`, `NU_MIN_GED`, `NU_MAX_GED`, `FIGARCH_TRUNC_DEFAULT`
(`from makystats.armagarch import NU_MAX_T`).


## Installation

```bash
pip install makystats
pip install "makystats[numba]"   # JIT optionnel
pip install "makystats[plot]"    # plot_diagnostics
```

---

## Imports

```python
from makystats import arma_garch, select_order, ARMAGarch
# ou : from makystats.armagarch import arma_garch, ARMAGarch, select_order
```

---


---

## ARIMA-GARCH (`d`)

Pour une série **en niveau** souvent I(1), sans différencier à la main :

```python
res = arma_garch(prices, mean='Constant', vol='GARCH', p=1, q=1, d=1).fit()
fc = res.forecast(h=10)
print(fc[['mean', 'mean_diff', 'mean_level', 'vol']])
```

| | |
|--|--|
| `d=0` (défaut) | ARMA-GARCH classique (rendements / série stationnaire) |
| `d=1` ou `2` | Différenciation interne ; GARCH estimé sur Δ^d y |
| `mean` / `vol` | Toujours sur l’échelle **Δ^d** |
| `forecast` | `mean` = échelle d’estimation ; **`mean_level`** = niveaux reconstitués |
| VaR | Sur l’échelle d’estimation (Δ^d), pas en niveau |

Éviter de combiner `d>0` avec `transform='logdiff'` sauf intention claire.



## Options de variance (contraintes optionnelles)

| Argument | Rôle |
|----------|------|
| `nonneg_var=True` | Force α, β ≥ 0 (reparam) |
| `stationary_var=True` | Force la persistance &lt; 1 (GARCH : α+β ; GJR : α+½γ+β) |
| `power` | Puissance APARCH δ |
| `threshold_order` | Ordre d’asymétrie GJR (défaut = r) |

## Optimisation et covariance

| Argument | Rôle |
|----------|------|
| `start='precise'` | Départs AR/MA via ARIMA (statsmodels) si lags denses (défaut) |
| `start='fast'` | Yule–Walker + Hannan–Rissanen, sans statsmodels (grilles, MC) |
| `cov_type='opg'` | SE par OPG/BHHH (défaut) |
| `cov_type='hessian'` | SE par Hessienne numérique |
| `cov_type='qml'` | SE sandwich QMLE (alias : `robust`, `bollerslev`) |

`select_order` utilise `start='fast'` sur la grille. Le polish BFGS est
conditionnel (sauté si le gradient est déjà petit). Après `fit()` :
`res.ar_roots` / `res.ma_roots`, `res.near_cancellation`,
`res.identification`, `res.converged` /
`res.optimization` (`polished`, `polish_skipped`, `method`, …).

Les coefficients AR/MA sont **libres** ; la stationnarité / invertibilité se
lit sur les racines (modules &lt; 1). Si `near_cancellation` est vrai,
envisager une moyenne plus simple ou `cov_type='qml'`.

## Workflow minimal

Après `fit()`, **`y` et `x` sont mémorisés** (`res._y`, `res._x_user`) :
`forecast()`, `var()`, `results_frame()`, `walk_forward_calibration()`, etc.
peuvent omettre `y` / `x`. Pour `forecast`/`var` multi-pas, si `x` futur
est omis, la **dernière ligne** des régresseurs est répétée (avec warning).

## Workflow minimal (détail)

```python
from makystats import arma_garch, select_order

res = arma_garch(y, mean='AR', ar=1, ma=1, vol='GARCH', dist='normal', trend='c').fit()
print(res.coef_table)   # const, AR(1), MA(1), omega, ...
print(res.loglik, res.aic, res.bic)
print(res.forecast(y, h=5))
fig = res.plot_diagnostics(lags=20)

# Constante + tendance
res_ct = arma_garch(y, mean='AR', ar=1, vol='GARCH', trend='ct').fit()

# ARMA à moyenne nulle (pas de constante)
res0 = arma_garch(y, mean='Zero', ar=1, ma=1, vol='GARCH').fit()

tab = select_order(y, p_range=range(0, 3), q_range=range(0, 3),
                   criterion='bic', n_jobs=1)
print(tab.attrs['best'])

# d et saisonnalité fixes pour toute la grille
tab = select_order(
    ylog, p_range=range(0, 3), q_range=range(0, 2),
    r_range=[1], s_range=[1], d=1,
    seasonal_order=(0, 1, 1, 12), criterion='aic',
)
tab, best = select_order(..., return_best=True)  # best refitté sur y original
```

---

## `summary()`

`res.summary()` **returns** the full estimation block as a `str`. Display with ``print(res.summary())`` (notebooks show the return value if it is the last expression).

## Fitted values & `results_frame`

```python
res.fitted_values          # prédiction 1-pas de la moyenne
res.residuals              # y - fitted_values
res.results_               # DataFrame in-sample créé à la fin de fit()
res.results_frame()        # sans re-passer y
res.results_frame(include_x=True, index=dates)
```

Identité du filtre : `y = fitted_values + residuals`.

## API en bref

| Argument | Valeurs / rôle |
|----------|----------------|
| `x` | `DataFrame` / array (n×k) ; noms de colonnes → labels |
| `mean` | `Constant`, `Zero`, `AR`, **`ARMA`**, `ARX`, `ARMAX`, `HAR`, `HARX`, `LS`. **`ARMA` = AR+MA sans X** ; `ARMAX` = AR+MA+X (exige `x=`) ; `ARX` = AR+X sans MA. `Zero` = pas de constante. |
| `in_mean` | `None` / `sigma` / `var` / `log` — **GARCH-M** : λ·f(σ_t) dans la moyenne ; coef `archm` |
| `trend` | `n` / `c` (défaut) / `t` / `ct` — déterministes : aucun / constante / tendance / les deux. Labels : `const`, `trend`. |
| `vol` | `GARCH`, `ARCH`, `GJR`/`TARCH`, `EGARCH`, `APARCH`, `FIGARCH` |
| `dist` | `normal`, `t`, `skewt`, `ged` |
| `ar` / `ma` | ordres ou listes de lags (ex. `[1, 3]`, `ma=[5]`) |
| `r` / `s` ou `p` / `q` | ordres ARCH / GARCH (`r=s=0` → variance constante) |
| `d` | différences régulières 0, 1 ou 2 (ARIMA-GARCH) |
| `seasonal_order` | `(P, D, Q, s)` saison **additive** (lags `k·s` + diff `D`) |
| `o` | ordre d’asymétrie (GJR / EGARCH / APARCH) |
| `backcast` | λ pré-échantillon variance (souvent `0.7`) |
| `adjust_sample` | `True` : burn-in hors LL ; `False` : échantillon complet |
| `egarch_form` | `centered` (défaut) ou `raw` |
| `center` | déméanisation numérique ; désactivé automatiquement si `trend` ∈ {`t`,`ct`} |

---

## Régresseurs exogènes (`x`) — noms dans `coef_table`

| Forme de `x` | Labels des coefficients |
|--------------|-------------------------|
| `pandas.DataFrame` | noms des **colonnes** |
| `pandas.Series` | `Series.name` |
| `ndarray` + `fit(..., x_names=[...])` | noms fournis |
| `ndarray` seul | `x1`, `x2`, … |

```python
# Recommandé : DataFrame
x = df[["Visiteurs", "Ouverture", "Crise", "Change"]]
res = arma_garch(y, x=x, mean="LS", vol="GARCH", r=1, s=1).fit()
print(res.coef_table)  # const, Visiteurs, Ouverture, …

# ndarray : passer les noms explicitement
res = arma_garch(y, x=x.values, mean="LS", vol="GARCH").fit(
    x_names=["Visiteurs", "Ouverture", "Crise", "Change"]
)
```


## GARCH-M (ARCH-M)

```python
res = arma_garch(y, mean="AR", ar=1, ma=1, vol="GARCH", in_mean="var").fit()
# in_mean: None | "sigma" | "var" (forme variance) | "log"
# coefficient label: archm (λ)
```

Avec `select_order` (même `in_mean` pour toute la grille) :

```python
tab, best = select_order(y, p_range=range(0, 3), q_range=range(0, 2),
                         in_mean="var", return_best=True)
```

Si σ² varie peu, `const` et `archm` peuvent échanger du niveau (quasi
non-identification). Préférer la significativité de `archm` et le niveau
`c + λ·E[σ²]`, pas `const` seul.

## Value-at-Risk / Expected Shortfall

- **Prévision** : `var` / `expected_shortfall` — `aggregation="marginal"` (défaut) ou `"cumulative"` (MC).
- **In-sample 1-pas** : `var_series` → `var_fitted_`, `var_backtest`, `plot_var` (pas de cumul multi-jours).

```python
res = arma_garch(y, mean="AR", ar=1, ma=1, vol="GARCH").fit()

# VaR / ES horizon h (prévision)
res.var(alpha=0.05, h=1, method="parametric")              # marginale (défaut)
res.var(alpha=0.05, h=10, aggregation="cumulative", n_sims=10000, seed=1)  # somme sur 10 pas
res.expected_shortfall(alpha=0.05)

# Fitted VaR in-sample (DataFrame) → aussi res.var_fitted_
df = res.var_series(alpha=0.05)
df = res.var_series(alphas=(0.05, 0.01), index=dates)

# Backtest (Kupiec)
res.var_backtest(alpha=0.05)

# Graphique des dépassements
res.plot_var(alphas=(0.05, 0.01), method="parametric")
res.plot_var(alphas=(0.05, 0.01), window=300)          # dernières 300 obs.
res.plot_var(alphas=(0.05, 0.01), window=(100, 400))   # intervalle
res.plot_var(alphas=(0.05, 0.01), window=slice(-200, None))
res.plot_var(alphas=(0.05, 0.01), style={
    "var_lines": {0.05: {"color": "darkorange", "lw": 2}},
    "exceedance": {0.01: {"marker": "x", "c": "crimson", "s": 30}},
    "no_exceedance": {"s": 8},
})
ax, data = res.plot_var(alphas=(0.05, 0.01), return_data=True)
```

- VaR = μ̂ + σ̂ · q_α(Z) ; `as_loss=True` → −VaR_raw (convention perte).
- Horizon h = quantile de **y_{T+h}** (pas du cumul multi-périodes).
- Styles par défaut : `ARMAGarch._default_plot_var_style()`.


## Fichiers

| Fichier | Rôle |
|---------|------|
| `DOCUMENTATION.md` | Documentation technique complète |
| `__init__.py` | Exports publics |
| `core.py` | `ARMAGarch`, `arma_garch`, `select_order` |


---

## Réparation de domaine (domain repair)

Quand `nonneg_var=False` et que l’optimum libre sort hors domaine
(α < 0, β < 0, ou GJR/TARCH α+γ < 0), `fit()` relance une fois avec
contraintes de non-négativité. Pour le GJR, δ = α+γ ≥ 0 est imposé
pendant cette relance. Acceptation si domaine OK, NLL finie, et perte
≤ 50 unités de log-vraisemblance vs l’optimum libre.

```python
res = arma_garch(y, vol="GJR", p=1, o=1, q=1).fit()  # domain_repair=True by default
print(res.optimization["domain_retry"],
      res.optimization["domain_retry_accepted"])
# keep unrestricted α even if negative:
res = arma_garch(y, vol="GARCH", domain_repair=False).fit()
# propagated on the order grid:
# select_order(y, domain_repair=False, nonneg_var=False)
```

## FIGARCH

Par défaut le filtre somme la fenêtre `FIGARCH_TRUNC_DEFAULT` (1000), comme `arch`.
Les lags avant l’échantillon utilisent le backcast `h0`.
Le paramètre `d` est borné à (0.001, 0.999) dans le filtre.

Troncature configurable (v0.2.1+) :

```python
arma_garch(y, vol="FIGARCH", figarch_trunc=200).fit()  # plus rapide (approx.)
```

Sans `numba`, FIGARCH est lent — installer `makystats[numba]` ou réduire `figarch_trunc`.


## Recommended presets

| Goal | Settings | Effect |
|------|----------|--------|
| **Unrestricted ML** (default) | `nonneg_var=False`, `domain_repair=True`, `n_starts=1` | Free α, β; optional one constrained retry if out of classical domain |
| **Fully free optimum** | `domain_repair=False` | Never replace the unrestricted solution |
| **Constrained variance** | `nonneg_var=True`, optional `stationary_var=True` | α, β ≥ 0; closer to constrained solvers (e.g. `arch`) |
| **Robust SE** | `cov_type='qml'` | Bollerslev–Wooldridge sandwich |
| **Less start-dependent** | `n_starts=4` | Several variance starts; each polished + domain-repaired; best **final** LL |

```python
# unconstrained default
arma_garch(y, vol="GARCH").fit()
# constrained variance + sandwich SE
arma_garch(y, vol="GARCH", nonneg_var=True, stationary_var=True, cov_type="qml").fit()
# multi-start
arma_garch(y, vol="GARCH", n_starts=4).fit()
```


When a domain-repair retry is **accepted**, `res.converged` is re-assessed on the
repaired solution (`polish_delta=0` for the practical flag), so accepted repairs
are not reported as failed.

## Multi-start (`n_starts`)

```python
# default: single start (β≈0.85) — same as before
res = arma_garch(y, vol="GARCH").fit()

# try 4 variance starts, keep the best log-likelihood
res = arma_garch(y, vol="GARCH", n_starts=4).fit()
print(res.optimization["best_start_idx"], res.optimization["n_starts_tried"])
```

`select_order(..., n_starts=1)` by default (grid stays fast). Pass `n_starts>1` to apply multi-start on every candidate and on `return_best`.

## Package layout (0.2.0)

| Module | Role |
|--------|------|
| `constants.py` | Truncation, ν bounds, variance-model codes, Numba flag |
| `transforms.py` | Soft maps for Student-t / GED shape |
| `utils.py` | Index helpers, seasonal lags, endogenous extraction |
| `filters.py` | ARMA–GARCH recursion (Python + optional Numba) |
| `model.py` | `ARMAGarch` shell + `arma_garch()` factory |
| `estimation_mixin.py` | fit, NLL, polish, domain repair, starts |
| `risk_mixin.py` | VaR, ES, path simulation |
| `forecast_mixin.py` | multi-step forecast, direction, calibration |
| `plot_mixin.py` | `plot_var`, `plot_diagnostics` |
| `order_selection.py` | `select_order`, `fit_from_order_table` |
| `core.py` | Compatibility facade (re-exports for historical imports) |

Public imports are unchanged: `from makystats import arma_garch, select_order`.

### Performance note (FIGARCH + heavy-tailed distributions)

FIGARCH uses a long truncation window (`FIGARCH_TRUNC_DEFAULT`, typically 1000).
Combined with Student-t / skew-t densities, a single fit can take tens of seconds.
Prefer `dist='normal'` for order grids; mark long FIGARCH fits as slow in CI.
