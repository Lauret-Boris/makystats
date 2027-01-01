# ARDL — documentation technique (makystats)

Moteur **natif OLS** : ARDL en niveaux, reparamétrisation UECM, test aux bornes
Pesaran–Shin–Smith (PSS) et valeurs critiques Narayan (petits échantillons),
ECM, prévisions conditionnelles.

Layout (0.2.0) : `helpers`, `ecm_mixin`, `results_mixin`, `forecast_mixin`, `order_selection`, `core` (classe + factory).

## 1. Modèle ARDL en niveaux

\[
y_t = c + \delta t + \sum_{i=1}^{p} \phi_i y_{t-i}
+ \sum_{j=1}^{k} \sum_{\ell=0}^{q_j} \beta_{j,\ell} x_{j,t-\ell}
+ \gamma' z_t + \varepsilon_t
\]

- \(z_t\) : régresseurs **fixed** (hors cointégration), contemporains uniquement.
- `case` (1…5) détermine la présence de \(c\) et \(t\) (spécification PSS).

## 2. UECM (reparamétrisation)

\[
\Delta y_t = c' + \delta' t + \alpha y_{t-1} + \sum_{j=1}^{k} \pi_j x_{j,t-1}
+ \text{dynamique de court terme} + \varepsilon_t
\]

avec \(\alpha = \sum_i \phi_i - 1\) (vitesse d’ajustement) et \(\pi_j = \sum_{\ell=0}^{q_j} \beta_{j\ell}\).

**Niveaux et court terme (aligné ARDL / EViews / `ecm()`)** :

| Order \(q_j\) | Termes UECM pour \(x_j\) |
|---------------|--------------------------|
| \(q_j = 0\) | niveau **contemporain** \(x_{j,t}\) (nom nu `x`, style EViews) — **pas** de `D.x` |
| \(q_j \ge 1\) | niveau retardé \(x_{j,t-1}\) (`x.L1`) + `D.x.L0` … `D.x.L(q_j-1)` |

Avec \(q=0\), le coefficient de `x` (niveau contemporain) est exactement \(\beta_0\) de l’ARDL ; la SSR UECM (Bardsen) coïncide avec la SSR ARDL.

Les `fixed` restent en niveau contemporain dans l’UECM ; ils **ne** font **pas**
partie des restrictions du F aux bornes.

## 3. Multiplicateurs de long terme

\[
\theta_j = \frac{\sum_{\ell=0}^{q_j} \beta_{j,\ell}}{1 - \sum_{i=1}^{p} \phi_i}
\]

Écart-types par **delta method** (matrice de covariance OLS).

**Affichage (aligné coefficients de cointégration)**

| Attribut | Contenu |
|----------|---------|
| `long_run` / `long_run_table` | **CE uniquement** : déterministes *restreints* + x (cases 1/3/5 : pas de const/trend ; case 2 : const ; case 4 : trend) |
| `long_run_levels` / `long_run_levels_table` | *Levels equation* complète (tous les multiplicateurs) |

ECT (dans le CE) et équilibre levels :

\[
\mathrm{ECT}_t = y_t - \big(\theta_{\mathrm{CE},0} + \theta_{\mathrm{CE},t}\, t + \sum_j \theta_j x_{j,\tau_j}\big),
\qquad
y^{\mathrm{levels}}_t = \theta_0 + \theta_t t + \sum_j \theta_j x_{j,t}
\]

où \(\tau_j = t\) si \(q_j=0\) et \(\tau_j = t-1\) si \(q_j\ge 1\) (datation mixte).

API : `long_run_fitted()`, `plot_long_run_fitted(hline='auto', vline=None)`, `plot_long_run()`.

- `hline='auto'` : ligne horizontale à 0 sur le panneau ECT pour les cas PSS **1, 2, 4** ; aucune ligne pour **3, 5** (constante hors CE). Passer `hline=None` pour forcer l’absence de ligne, ou une valeur / séquence.
- `vline` : droite(s) verticale(s) sur les deux panneaux ; chaînes de dates, `Period`, `Timestamp`, index numériques et `range` acceptés.

## 4. Test aux bornes (PSS)

Statistique **F = Wald / q** sur les coefficients **ARDL** (delta method) :

- \(H_0\) : \(\sum_i \phi_i = 1\) (soit \(\alpha=0\)) et \(\sum_\ell \beta_{j\ell}=0\) (soit \(\pi_j=0\)) pour chaque \(j\)
- Case 2 : const = 0 en plus ; case 4 : trend = 0 en plus
- Cases 3 et 5 : const / trend libres sous \(H_0\)

Cette forme reste valide avec des régresseurs `order=0` (contrairement à un F SSR
emboîtant ARDL et design UECM libre).

- CV **Pesaran et al.** (asymptotiques) ; tables **Narayan (2005)** (petits \(n\), cases 2–5)
- Interprétation à 5 % : F > I(1) → cointégration ; F < I(0) → pas de long terme ; zone grise sinon
- `k` = nombre de variables dans `x` uniquement (`fixed` hors test)

## 4bis. Parité EViews (Danish money demand)

Sur ARDL(3,1,0) case 3 (Lütkepohl / Danish money) :

| Grandeur | EViews | makystats |
|----------|--------|-----------|
| F-bounds | 12.34632 | 12.34632 |
| t (α) | −4.437311 | −4.437311 |
| COINTEQ α | −0.274699 | −0.274699 |
| D(LRM(−1)), D(LRM(−2)), D(LRY), C | identiques | identiques |
| SSR / LL | 0.018570 / 132.589 | 0.018570 / 132.589 |

Les CV asymptotiques (PSS) et Narayan diffèrent légèrement de la table interne EViews ; la **décision** de cointégration est la même. L’AIC EViews affiché dans la vue EC est souvent AIC/\(n\) (−4.83) ; notre `aic` est l’échelle totale (−251.18 = −4.83 × 52).

`min_lags` de `select_ardl_order` ne restreint que **p** (retards de y). Les `order` de x peuvent rester à 0.

## 5. ECM et `restrict_ecm`

L’ECM affiché place const/trend *non restreints* hors du CE (cases 3–5 / 5) et
utilise la datation mixte pour `order=0` (pas de `D.x.L0` séparé).

`restrict_ecm(drop=..., pvalue=..., keep_levels=True)` :

- Sans retrait → transformée de Bardsen du modèle non restreint
- Avec retrait → OLS libre sur les colonnes UECM conservées
- \(\alpha\) (`y.L1`) protégé sauf `force_drop_alpha=True`
- Le F aux bornes de `fit()` **n’est pas** recalculé

## 5bis. Résumés UECM / ECM

- ``summary_uecm()`` : libellé complet ``UECM(p, q1, …)``, échantillon, diagnostics résiduels.
- ``summary_ecm()`` : libellé ``ECM(p, q1, …)``, tableau de coef **avec IC [0.025, 0.975]**,
  en-tête style statsmodels OLS (R², Adj. R², F, Prob(F), LL, AIC, BIC, df), diagnostics.
- ``summary_restrict_ecm()`` : après ``restrict_ecm()``, même structure (IC + R²/F/SSR + diagnostics).

## 6. Prévisions

### ARDL niveaux — `forecast`

Récurrence exacte de l’équation en niveaux.  
**Conditionnelle** aux trajectoires `exog_future` (et `fixed_future` si besoin).

IC gaussiens : variance multi-pas via poids \(\psi\) de la partie AR sur \(y\)
(les x futurs sont traités comme connus).

### UECM / ECM — `forecast_ecm`

\[
\widehat{\Delta y}_{T+h} \rightarrow
\hat y_{T+h} = y_T + \sum_{m=1}^{h} \widehat{\Delta y}_{T+m}
\]

- `level=True` (défaut) : `forecast` = **niveau**
- `level=False` : `forecast` = **Δy**
- Colonnes toujours présentes : `forecast_level`, `forecast_diff`
- `restricted=True` : coefficients de `restrict_ecm()` si disponible

Sans `x` futurs alors que le modèle en contient → `ValueError`.

## 7. Diagnostics

| Méthode | Contenu |
|---------|---------|
| `diagnostic_summary(lags_lb=10, nlags_arch=5)` | Tableau unique : JB + Ljung-Box + ARCH-LM |
| `test_normality()` | Jarque–Bera, skew, kurtosis |
| `test_serial_correlation(lags)` | Ljung–Box (+ ACF) |
| `test_heteroskedasticity(nlags)` | ARCH-LM (Engle) |
| `plot_diagnostics()` | Graphiques résiduels |
| `cusum` / `plot_cusum(alpha=0.05)` | CUSUM et CUSUM of Squares (bandes 5 % ou 10 %) |

Les p-values de `diagnostic_summary` coïncident avec celles des tests
individuels (dernier lag pour LB et ARCH-LM).

## 8. Récupération des coefficients

Après `fit()` :

```python
res.params["y.L1"]
res.bse; res.pvalues; res.tvalues
res.cov_params()
res.conf_int(alpha=0.05)
res.rsquared; res.rsquared_adj; res.sigma2
```

## 9. Références

- Pesaran, M.H., Shin, Y., Smith, R.J. (2001), Bounds testing approaches to the
  analysis of level relationships, *Journal of Applied Econometrics*.
- Narayan, P.K. (2005), The saving and investment nexus for China…, *Applied Economics*.
- Pesaran, M.H., Shin, Y. (1999), An autoregressive distributed lag modelling
  approach to cointegration analysis.

## ECM standard errors (0.2.2)

`ecm()` reports coefficient standard errors via the **Bardsen / delta-method**
transform of the ARDL (same source as `summary_uecm()` and the bounds **t** on α).
They are **not** free OLS standard errors on the ECM design matrix: that would
treat constrained reparameterized coefficients as if they were unrestricted OLS
fits and inflate the apparent significance of `COINTEQ` / α.
