# Comparison of future LTV approaches

Synthetic example, seed 53: 9,000 players; 2,500 training, 1,250 validation, 750 later test players. All predictions cover D8–D90 and all nine are scored on the same 750-player test group. Actual synthetic revenue: **$17,118.77**. Earlier benchmark in README uses a different generator and is not directly comparable.

| Method | Predicted total | Total error | MAE / player | RMSE / player |
|---|---:|---:|---:|---:|
| Cohort multiplier | $18,344.77 | +7.16% | $35.07 | $73.22 |
| Historical mean | $18,217.47 | +6.42% | $25.49 | $40.55 |
| Direct ridge | $18,524.67 | +8.21% | $25.23 | $40.05 |
| Logistic × Gamma | $18,117.49 | +5.83% | $24.95 | $39.90 |
| CatBoost two-part | $19,428.58 | +13.49% | $26.27 | $42.64 |
| First-gap survival | $316.67 | -98.15% | $22.69 | $46.30 |
| Active/inactive Markov | $18,164.79 | +6.11% | $25.43 | $40.53 |
| Empirical Bayes | $38,127.00 | +122.72% | $43.30 | $66.43 |
| BG/NBD + Gamma-Gamma hybrid | $15,225.76 | -11.06% | $26.96 | $49.33 |

No test-set performance claim should be treated as general evidence: this is one synthetic data-generating process, one seed and one held-out period. Later-cohort composition, activity and repeat-purchase mechanisms determine these results. Hyperparameters for ridge and CatBoost were selected on validation; other models use fixed, illustrative settings. Signup cohorts 0–99 train, 190–239 validate, 330–359 test; D90 outcomes for each earlier group are mature before the next group is scored on D7. Data has one purchase at most per player/day and no refunds, taxes or ads. Currency is fictional USD. Gross equals net only under those assumptions.

## What each result means

- Cohort multiplier is training future revenue divided by training D0–D7 spend, applied to player D0–D7 spend. It predicts zero for early nonpayers, so it is not a suitable individual LTV model; the aggregate can work by coincidence.
- Survival defines the first inactive day as terminal and counts revenue only before that point. It therefore misses returners. Low MAE can be misleading for zero-heavy revenue. It is an intentionally misspecified stress test, not a complete churn model.
- Markov has two states: active and inactive. It learns pooled daily transition probabilities and mean active-day revenue from matured training players; it allows reactivation but assumes stationary transitions and a pooled reward. No intervention is simulated.
- The empirical Bayes model uses a pooled fixed Beta prior for daily purchase probability and inverse-Gamma prior for mean positive amount under exponential-spend and independent-day assumptions. Priors are fixed empirical choices, not a fitted hierarchical Bayesian model. Its D8–D90 forecasts overstate revenue here because daily stationarity ignores changing activity. Its posterior interval below describes expected revenue conditional on its model, **not** a predictive interval or a confidence guarantee.
- BG/NBD and Gamma-Gamma use D0–D7 purchase histories of early payers (including those with no repeat); Gamma-Gamma is fitted using early repeat payers only. Early nonpayers use a separate logistic × Gamma model so the same test population is covered. This hybrid assumes stable purchase behavior; spending amounts ignore refunds. Numerical BG/NBD calculation produced nonfinite values for **48 of 220 early test payers**; these players use mean future training revenue among early payers as a fallback. That weakens the comparison and requires investigation before use.
- CatBoost uses the same early snapshot and a probability × conditional amount model. None of the predictors establishes the effect of an intervention.

**Empirical Bayes posterior interval for conditional expected cohort revenue:** $33,139.00–$43,047.96. This interval uses fixed empirical priors and independent players, and omits future outcome noise, prior estimation and model misspecification; it is not a future revenue prediction interval.

The JSON additionally contains paired test-player bootstrap intervals for mean prediction error, conditional on fixed models; they are not predictive intervals and do not account for retraining, tuning or temporal dependence.

## Run

```bash
pip install -r requirements-comparison.txt
python compare_methods.py --seed 53 --players 9000 --output results/comparison.json
python -m unittest discover -s tests -v
```

BG/NBD can emit a numerical warning. Fallback counts are recorded instead of concealing failed individual forecasts. Use real event timing, multiple time-based backtests, mature labels, privacy safeguards, refunds, cross-window transactions and a validated predictive interval before practical use.
